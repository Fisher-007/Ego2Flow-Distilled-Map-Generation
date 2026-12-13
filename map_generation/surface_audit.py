"""Compare the declared road and ground extents with physical surfaces in local ENU metres."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import chain

import numpy as np
import shapely
from shapely.ops import substring
from scripts.scene.build_assets import BOOLEAN_GRID_M

from .access_fusion import restore_partition_boundaries
from .av2_surfaces import mesh_triangles, plane_z, surveyed_boundary_mesh
from .bridge_decks import bridge_sections
from .curb_fronts import curb_fronts
from .driving_edges import driving_surface_openings, junction_driving_steps, opposing_cycleway_grades
from .mesh_geometry import spatial_union
from .native_surface_comparison import clip_to_height_band, clip_to_road_grade
from .pavement_profiles import pavement_folds, terrain_joints, profile_controls
from .pavement_intrusions import intrusion_probes, registered_clearance_probes, terrain_intrusions
from .pavement_contacts import clearance_findings, source_clearance_regions
from .roadside_profiles import (cross_section_xy, curb_sections, fit_to_pavement, joined_strip, lane_edges, measure_section, paved_margin_regions,
                               margin_grade_at, profile_rise, ramp_intervals, roadside_inventory, sidewalk_end_contacts, surveyed_paved_margins)
from .roadside_context import plan_frontages, registered_frontage
from .roadside_grading import contact_edges


class TopSurface:
    def __init__(self, meshes):
        faces = [(i,mesh_triangles(m)) for i,m in enumerate(meshes) if len(m['faces'])]
        tri = np.concatenate([t for _,t in faces]) if faces else np.empty((0, 3, 3))
        nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
        self.tri = tri[nz > 1e-12]
        self.mesh_index = np.repeat(np.array([i for i,_ in faces],dtype=int),[len(t) for _,t in faces])[nz > 1e-12]
        self.polys = shapely.polygons(self.tri[:, :, :2])
        self.tree = shapely.STRtree(self.polys)
        shapely.prepare(self.polys)

    def _hits(self, xy, reference, band, top):
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            empty = np.empty(0, dtype=int)
            return empty, empty, np.empty(0)
        ref = np.broadcast_to(reference, (len(xy),))
        point_rows, face_rows = [], []
        for start in range(0, len(xy), 2048):
            samples = xy[start:start+2048]
            sample, face = self.tree.query(shapely.points(samples))
            positions = samples[sample]
            inside = shapely.intersects_xy(self.polys[face], positions[:, 0], positions[:, 1])
            point_rows.append(start + sample[inside])
            face_rows.append(face[inside])
        point, index = np.concatenate(point_rows), np.concatenate(face_rows)
        values = plane_z(self.tri[index], xy[point])
        distance = abs(values-ref[point])
        order = np.lexsort((-values if top else distance, point))
        order = order[distance[order] <= band]
        points, first = np.unique(point[order], return_index=True)
        return points, index[order[first]], values[order[first]]

    def heights(self, xy, reference, band, *, top=False):
        points, _, values = self._hits(xy, reference, band, top)
        result = np.full(np.size(xy)//2, np.nan)
        result[points] = values
        return result

    def top_meshes(self, xy, reference, band):
        points, faces, _ = self._hits(xy, reference, band, True)
        result = np.full(np.size(xy)//2, -1, dtype=int)
        result[points] = self.mesh_index[faces]
        return result

    def footprint(self, domain, line=None, band=None, grid_size=BOOLEAN_GRID_M):
        ids = self.tree.query(domain, predicate='intersects')
        if line is not None and len(ids):
            inside, partial = clip_to_road_grade(self.tri[ids], line, band)
            polygons = list(self.polys[ids[inside]])
            polygons.extend(shapely.Polygon(part[:, :2]) for part in partial)
        else:
            polygons = self.polys[ids]
        return spatial_union(polygons, grid_size=grid_size)

    def section_edges(self, starts, ends, reference, band, precision, grade_tolerance, *, all_changes=False):
        lines = shapely.linestrings(np.stack((starts,ends),axis=1))
        sample, face = self.tree.query(lines,predicate='intersects')
        tri = self.tri[face]
        local = (tri[:,:,2].min(axis=1) <= reference[sample]+band) & (tri[:,:,2].max(axis=1) >= reference[sample]-band)
        sample,face = sample[local],face[local]
        cuts = shapely.intersection(lines[sample],self.polys[face])
        xy, parent = shapely.get_coordinates(cuts,return_index=True)
        direction = ends-starts
        length = np.linalg.norm(direction,axis=1)
        unit = direction/length[:,None]
        station = np.einsum('ij,ij->i',xy-starts[sample[parent]],unit[sample[parent]])
        low, high = np.full(len(cuts),np.inf), np.full(len(cuts),-np.inf)
        np.minimum.at(low,parent,station)
        np.maximum.at(high,parent,station)
        footprint_start, footprint_end = low.copy(), high.copy()
        positive = np.flatnonzero(high-low>1e-8)
        if len(positive):
            i = sample[positive]
            t = self.tri[face[positive]]
            a,b = low[positive],high[positive]
            za = plane_z(t,starts[i]+a[:,None]*unit[i])-reference[i]
            zb = plane_z(t,starts[i]+b[:,None]*unit[i])-reference[i]
            dz = zb-za
            enter,leave = np.zeros(len(i)),np.ones(len(i))
            sloping = abs(dz)>1e-12
            u,v = (-band-za[sloping])/dz[sloping],(band-za[sloping])/dz[sloping]
            enter[sloping] = np.maximum(0.,np.minimum(u,v))
            leave[sloping] = np.minimum(1.,np.maximum(u,v))
            leave[~sloping & (abs(za)>band)] = -1.
            low[positive],high[positive] = a+(b-a)*enter,a+(b-a)*leave
        current, finish = None, 0.
        gaps = []
        for j in np.lexsort((low,sample)):
            i = int(sample[j])
            if high[j] - low[j] <= 1e-8:
                continue
            if i == current and low[j] - finish > precision:
                gaps.append((i, starts[i]+unit[i]*(finish+low[j])/2, float(low[j]-finish)))
            finish = max(finish,high[j]) if i==current else high[j]
            current = i
        use = high-low>1e-8
        starts_on_edge = use & (low <= footprint_start + 1e-8)
        ends_on_edge = use & (high >= footprint_end - 1e-8)
        ids = np.r_[sample[starts_on_edge],sample[ends_on_edge]]
        at = np.r_[footprint_start[starts_on_edge],footprint_end[ends_on_edge]]
        offset = min(.0005,max(2*BOOLEAN_GRID_M,precision))
        inside = (at>offset) & (at<length[ids]-offset)
        knots = np.unique(np.column_stack((ids[inside],np.round(at[inside],8))),axis=0)
        rows = knots[:,0].astype(int)
        middle = starts[rows]+unit[rows]*knots[:,1,None]
        points = middle[:,None]+np.array([-offset,offset])[None,:,None]*unit[rows,None]
        z = self.heights(points.reshape(-1,2),np.repeat(reference[rows],2),band,top=True).reshape(-1,2)
        delta = abs(z[:,1]-z[:,0])
        order = np.flatnonzero(delta>grade_tolerance)
        order = order[np.lexsort((-delta[order],rows[order]))]
        if not all_changes:
            _,first = np.unique(rows[order],return_index=True)
            order = order[first]
        changes = [(int(rows[i]),middle[i],points[i],z[i]) for i in order]
        return gaps,changes


def _polygons(shape):
    if shape.geom_type == 'Polygon':
        if not shape.is_empty:
            yield shape
    else:
        for part in getattr(shape, 'geoms', []):
            yield from _polygons(part)


def road_domains(lanes, bounds):
    domains = {}
    for lane in lanes:
        left, right = lane_edges(lane)
        if len(left) < 2 or len(right) < 2:
            continue
        ring = np.vstack((left[:, :2], right[::-1, :2]))
        domain = shapely.union_all(list(_polygons(shapely.make_valid(shapely.Polygon(ring)))))
        domain = domain.intersection(bounds)
        if domain.area > 1e-8:
            domains[lane['id']] = domain
    return domains


def _missing(domain, covered, tolerance):
    missing = domain.difference(covered)
    for part in _polygons(missing):
        if part.area > tolerance**2 and not part.buffer(-tolerance / 2).is_empty:
            yield part


def _gap(kind, owner, part, reference_z=None, inferred=False):
    p = shapely.maximum_inscribed_circle(part, tolerance=.005)
    xy = list(p.coords[0])[:2]
    return dict(kind=kind, owner=owner, location_xy_m=xy, reference_z_m=reference_z,
                area_m2=part.area, width_at_probe_m=2*p.length,
                geometry=shapely.geometry.mapping(part), inferred_boundary=inferred)


def ground_gaps(bounds, road, ground, extra_tops, tile_m, tolerance, workers=1):
    xmin, ymin, xmax, ymax = bounds.bounds
    tiles = (bounds.intersection(shapely.box(x, y, min(x + tile_m, xmax), min(y + tile_m, ymax)))
             for x in np.arange(xmin, xmax, tile_m) for y in np.arange(ymin, ymax, tile_m))
    cells = list(enumerate((t for t in tiles if t.area > 0), 1))

    def measure(cell):
        index, tile = cell
        owner = 'tile-%d' % index
        pavement = road.footprint(tile)
        earth = ground.footprint(tile)
        visible = tile.intersection(earth).difference(pavement)
        control = None
        if visible.area:
            point = max(_polygons(visible),key=lambda p:p.area).representative_point()
            xy = [point.x, point.y]
            z = ground.heights([xy], 0., np.inf)[0]
            if np.isfinite(z):
                control = dict(owner=owner,location_xy_m=xy,reference_z_m=float(z))
        cover = shapely.union_all([pavement,earth,*[layer.footprint(tile) for layer in extra_tops]])
        return [_gap('ground_gap',owner,p) for p in _missing(tile,cover,tolerance)], control

    if workers > 1 and len(cells) > 1:
        with ThreadPoolExecutor(max_workers=min(workers,len(cells))) as pool:
            results = list(pool.map(measure,cells))
    else:
        results = list(map(measure,cells))
    return len(cells), [gap for gaps,_ in results for gap in gaps], [row for _,row in results if row is not None]


def bind_ground_gap_heights(holes, observations):
    registered = {}
    for observation in observations:
        point = np.asarray(observation['point_enu_m'], dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or not observation.get('evidence'):
            raise ValueError('A ground gap reference needs one measured ENU position and its source')
        registered.setdefault(tuple(point[:2]), []).append(observation)
    for row in holes:
        if row['reference_z_m'] is None:
            sources = registered.get(tuple(row['location_xy_m']), [])
            if sources:
                row['registered_ground_references'] = sources
                levels = {float(s['point_enu_m'][2]) for s in sources}
                if len(levels) == 1:
                    row['reference_z_m'] = levels.pop()


def closest_planes(surface, xy, reference, tolerance):
    points = shapely.points(xy)
    row,face = surface.tree.query(points,predicate='dwithin',distance=tolerance)
    values = plane_z(surface.tri[face],xy[row])
    ref = np.broadcast_to(reference,(len(xy),))
    distance = shapely.distance(surface.polys[face],points[row])
    order = np.lexsort((face,abs(values-ref[row]),distance,row))
    index,first = np.unique(row[order],return_index=True)
    selected = np.full(len(xy),-1,dtype=int)
    selected[index] = face[order[first]]
    return selected


def connection_end_section(patch, boundary, parent, cap, tolerance):
    line = shapely.LineString(cap[:,:2])
    if line.length == 0:
        return None
    match = 2e-6
    rim = shapely.points(shapely.get_coordinates(boundary))
    near = rim[shapely.distance(rim,line)<=match]
    extent = shapely.line_locate_point(line,near)
    if not len(extent) or np.ptp(extent)<=match:
        return None
    vertices = shapely.points(parent.tri[:,:,:2].reshape(-1,2))
    knots = shapely.line_locate_point(line,vertices[shapely.distance(vertices,line)<=match])
    knots = np.unique(np.r_[extent,knots[(knots>extent.min()) & (knots<extent.max())]])
    starts,ends = knots[:-1],knots[1:]
    middle = shapely.line_interpolate_point(line,(starts+ends)/2)
    xy = shapely.get_coordinates(middle)
    ref = cap[:,2].mean()
    a = closest_planes(patch,xy,ref,match)
    b = closest_planes(parent,xy,ref,match)
    inside = (ends-starts>match) & (shapely.distance(boundary,middle)<=match) & (a>=0) & (b>=0)
    if not inside.any():
        return None
    intervals = np.c_[starts[inside],ends[inside]]
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line,intervals.ravel()))
    za = plane_z(np.repeat(patch.tri[a[inside]],2,axis=0),xy)
    zb = plane_z(np.repeat(parent.tri[b[inside]],2,axis=0),xy)
    diff = np.abs(za-zb)
    i = int(np.argmax(diff))
    span = intervals[:,1]-intervals[:,0]
    affected = intervals[diff.reshape(-1,2).max(1)>tolerance]
    runs = np.split(affected,np.flatnonzero(affected[1:,0]-affected[:-1,1]>match)+1)
    return dict(length_m=float(span.sum()), max_grade_difference_m=float(diff[i]),
                point_xy_m=xy[i].tolist(), connector_z_m=float(za[i]), parent_z_m=float(zb[i]),
                affected_intervals_m=[[float(run[0,0]),float(run[-1,1])] for run in runs if len(run)],
                cap_xy_m=cap[:,:2].tolist())


def connector_grade_changes(patch, parents, caps, angle_deg):
    centers = patch.tri.mean(axis=1)
    normals = np.cross(patch.tri[:,1]-patch.tri[:,0],patch.tri[:,2]-patch.tri[:,0])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    points = shapely.points(centers[:,:2])
    angles = []
    for parent,cap in zip(parents,caps):
        line = shapely.LineString(cap)
        end = shapely.get_coordinates(shapely.line_interpolate_point(line,shapely.line_locate_point(line,points)))
        ids = closest_planes(parent,end,centers[:,2],2e-6)
        valid = ids>=0
        tri = parent.tri[ids[valid]]
        ref = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        ref /= np.linalg.norm(ref,axis=1)[:,None]
        angle = np.full(len(points),np.nan)
        angle[valid] = np.degrees(np.arccos(np.clip((ref*normals[valid]).sum(axis=1),-1.,1.)))
        angles.append(angle)
    departure = np.minimum(angles[0],angles[1])
    steep = departure>angle_deg
    if steep.any():
        index = int(np.nanargmax(departure))
        return dict(affected_faces=int(steep.sum()),max_departure_deg=float(departure[index]),
                    face_tilt_deg=float(np.degrees(np.arccos(np.clip(normals[index,2],-1.,1.)))),
                    point_enu_m=centers[index].tolist())


def connection_end_grades(roads, tolerance, angle_deg=15.):
    meshes = {mesh['id']:mesh for mesh in roads['meshes'] if 'id' in mesh}
    records = {row['id']:row for row in roads.get('connection_closure',{}).get('patches',[])}
    count = measured = 0
    candidates = []
    grade_changes = []
    unmeasured = []
    for mesh in meshes.values():
        if mesh.get('kind')!='connection_closure' or not mesh['faces']:
            continue
        record = records.get(mesh['id'],{})
        parents = [meshes.get(mesh[key+'_mesh_id'],{}) for key in ('from','to')]
        lanes = [mesh.get(key+'_source_lane_id') or record.get(key+'_source') or parent.get('source_lane_id')
                 for key,parent in zip(('from','to'),parents)]
        if not lanes[0] or lanes[0]!=lanes[1]:
            continue
        count += 1
        patch = TopSurface([mesh])
        boundary = shapely.union_all(patch.polys,grid_size=1e-11).boundary
        ends = {}
        surfaces = []
        for key,parent,station in zip(('from','to'),parents,(-1,0)):
            section = None
            if parent.get('faces') and parent.get('left_boundary') and parent.get('right_boundary'):
                cap = np.asarray([parent[side][station] for side in ('left_boundary','right_boundary')])
                surface = TopSurface([parent])
                section = connection_end_section(patch,boundary,surface,cap,tolerance)
            if section is None:
                unmeasured.append(dict(mesh=mesh['id'],end=key))
            else:
                measured += 1
                ends[key] = dict(parent=parent['id'],**section)
                surfaces.append(surface)
        if any(section['affected_intervals_m'] for section in ends.values()):
            candidates.append(dict(mesh=mesh['id'],source_lane_id=lanes[0],ends=ends))
        if len(surfaces)==2:
            steep = connector_grade_changes(patch,surfaces,[ends[key]['cap_xy_m'] for key in ('from','to')],angle_deg)
            if steep:
                grade_changes.append(dict(mesh=mesh['id'],source_lane_id=lanes[0],**steep))
    return dict(same_lane_connectors=count,measured_ends=measured,unmeasured=unmeasured,
                tolerance_m=tolerance,candidates=candidates,angle_tolerance_deg=angle_deg,grade_changes=grade_changes)


def _line_z(line, point):
    return float(line.interpolate(line.project(shapely.Point(point))).z)


def surveyed_pavement(part, surveyed, road, band):
    observed, covered = [], []
    for i in surveyed.tree.query(part, predicate='intersects'):
        region = surveyed.polys[i].intersection(part)
        if not region.area:
            continue
        observed.append(region)
        faces = road.tree.query(region, predicate='intersects')
        native = road.tri[faces]
        source = surveyed.tri[i]
        normal = np.cross(source[1] - source[0], source[2] - source[0])
        dz = (native - source[0]) @ (normal / normal[2])
        inside, partial = clip_to_height_band(native, dz, band)
        patches = list(road.polys[faces[inside]])
        patches.extend(shapely.Polygon(face[:, :2]) for face in partial)
        if patches:
            covered.append(region.intersection(shapely.union_all(patches)))
    return shapely.union_all(observed), shapely.union_all(covered)


def surveyed_transition_gap(part, row, surveyed, road, tolerance, band):
    z = surveyed.heights([row['location_xy_m']], row['reference_z_m'], np.inf)[0]
    if not np.isfinite(z) or abs(z - row['reference_z_m']) <= band:
        return None
    domain, surface = surveyed_pavement(part, surveyed, road, band)
    remaining = []
    for opening in _missing(domain, surface, tolerance):
        heights = []
        for i in surveyed.tree.query(opening, predicate='intersects'):
            xy = shapely.get_coordinates(opening.intersection(surveyed.polys[i]))
            heights.extend(plane_z(np.broadcast_to(surveyed.tri[i], (len(xy), 3, 3)), xy))
        remaining.append(dict(geometry=shapely.geometry.mapping(opening), area_m2=opening.area,
                              z_range_m=[float(min(heights)), float(max(heights))]))
    return dict(reference_z_m=float(z), surveyed_area_m2=domain.area,
                outside_survey_m2=part.difference(domain).area, paved_area_m2=surface.area,
                reported_uncovered_m2=sum(p['area_m2'] for p in remaining), uncovered_parts=remaining)


def surveyed_path_domain(surveyed, domain, path, band):
    xyz = np.asarray(path['samples_enu_m'], dtype=float)
    stations = np.asarray(path['stations_m'], dtype=float)
    width = path['width_m']
    if (len(stations) < 2 or xyz.shape != (len(stations), 3) or width <= 0 or
            not (np.all(np.diff(stations) > 0) or np.all(np.diff(stations) < 0))):
        raise ValueError('Register the native lane width, ordered OpenDRIVE stations and their ENU positions')
    corridor = shapely.LineString(xyz[:,:2]).buffer(width/2, cap_style='flat').intersection(domain)
    valid = []
    for start, end in zip(xyz, xyz[1:]):
        delta = end[:2] - start[:2]
        length2 = delta @ delta
        if length2 == 0:
            continue
        strip = shapely.LineString([start[:2], end[:2]]).buffer(width/2).intersection(corridor)
        faces = surveyed.tree.query(strip, predicate='intersects')
        tri = surveyed.tri[faces]
        along = (tri[:,:,:2] - start[:2]) @ delta / length2
        dz = tri[:,:,2] - (start[2] + along * (end[2]-start[2]))
        inside, partial = clip_to_height_band(tri, dz, band)
        polygons = list(surveyed.polys[faces[inside]])
        polygons.extend(shapely.Polygon(p[:, :2]) for p in partial)
        valid.extend(strip.intersection(p) for p in polygons)
    return shapely.union_all(valid)


def measured_path_region(row, floor, region, tolerance):
    for survey in row['ground_observations']:
        xyz = np.asarray(survey['samples_enu_m'], dtype=float)
        if not survey.get('log_id') or xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3:
            raise ValueError(f"{row['owner']}: supply a measured patch from the original ground raster")
        heights = floor.heights(xyz[:, :2], xyz[:, 2], tolerance)
        if not np.isfinite(heights).all():
            raise ValueError(f"{row['owner']}: ground observations disagree with the surveyed drivable area")
        region = region.intersection(shapely.MultiPoint(xyz[:, :2]).convex_hull)
    return region


def bind_surveyed_transitions(lanes, originals, domains, registrations, band, *, assets=()):
    owners = {r['id']:r for r in lanes}
    sources = {r['id']:r for r in originals if r.get('source') == 'av2'}
    areas = {a['id']:a for a in assets if a.get('source') == 'av2' and a.get('kind') == 'drivable_area'
             and a.get('height_status') == 'source_measured'}
    bindings = {}
    floors = {}
    for row in registrations:
        owner = row['owner']
        lane = owners.get(owner, {})
        if owner not in domains or not row.get('evidence') or not row.get('native_paths'):
            raise ValueError(f'{owner}: a transition floor needs its original AV2 boundaries and surveyed navigation')
        target = domains[owner].intersection(shapely.geometry.shape(row['geometry']))
        tolerance = band
        if 'source_drivable_id' in row:
            key = row['source_drivable_id']
            roles = set(lane.get('allowed_classes', ()))
            if (lane.get('source') != 'osm_sumo' or 'bicycle' not in roles or roles - {'bicycle','pedestrian'}
                    or any(p.get('lane_type') != 'Biking' for p in row['native_paths']) or key not in areas):
                raise ValueError(f'{owner}: register the mapped cycle path on its measured AV2 drivable area')
            if not row.get('ground_observations') or not 0 < row['ground_tolerance_m'] <= band:
                raise ValueError(f'{owner}: supply the independent AV2 ground observations and their tolerance')
            tolerance = row['ground_tolerance_m']
            if key not in floors:
                floors[key] = TopSurface([surveyed_boundary_mesh(areas[key])])
            target = measured_path_region(row, floors[key], target, tolerance)
            provenance = 'surveyed_source_area'
        else:
            key = row['source_lane']
            source = sources.get(key, {})
            if (lane.get('source') != 'source_conflict_transition' or lane.get('original_source') != 'av2'
                    or not source.get('left_boundary') or not source.get('right_boundary') or
                    'source_lane_id' not in lane or str(source.get('source_lane_id')) != str(lane['source_lane_id'])):
                raise ValueError(f'{owner}: a transition floor needs its original AV2 boundaries and surveyed navigation')
            if key not in floors:
                ring = np.vstack((source['left_boundary'], source['right_boundary'][::-1]))
                floors[key] = TopSurface([surveyed_boundary_mesh(dict(boundary=ring))])
            provenance = 'surveyed_source_lane'
        entry = bindings.setdefault(owner, dict(source=key, provenance=provenance, floor=floors[key],
                                                domain=shapely.Polygon(), survey_domain=shapely.Polygon(), registrations=[]))
        if entry['source'] != key:
            raise ValueError(f'{owner}: registrations disagree on the original AV2 surface')
        domain = shapely.union_all([surveyed_path_domain(entry['floor'], target, path, tolerance)
                                    for path in row['native_paths']])
        if domain.area == 0:
            raise ValueError(f'{owner}: registered navigation does not share the surveyed road floor')
        entry['domain'] = entry['domain'].union(domain)
        survey = target.intersection(shapely.union_all(entry['floor'].polys))
        entry['survey_domain'] = entry['survey_domain'].union(survey)
        entry['registrations'].append(dict(row, measured_area_m2=domain.area, surveyed_area_m2=survey.area))
    return bindings


def transition_contacts(contacts, bindings, band, tolerance):
    result = []
    for contact in contacts:
        if 'observed_floor_tolerance_m' in contact:
            result.append(contact)
            continue
        archived = contact.get('archived_points_enu_m', contact['points_enu_m'])
        if 'archived_points_enu_m' in contact:
            contact = dict(contact, points_enu_m=archived)
            contact.pop('surveyed_source_lane', None)
            contact.pop('surveyed_source_area', None)
        entry = bindings.get(contact.get('source_owner'))
        if (entry and contact.get('source_revision') is not None and contact['surface']=='road' and
                len(archived)==1 and contact.get('evidence','').startswith('road_gap-')):
            x,y,z = archived[0]
            if entry['domain'].covers(shapely.Point(x,y)):
                measured = float(entry['floor'].heights([[x,y]], z, np.inf)[0])
                if abs(measured-z)>band:
                    contact = dict(contact, archived_points_enu_m=archived, points_enu_m=[[x,y,measured]],
                                   **{entry['provenance']:entry['source']})
        result.append(contact)
    fresh_controls = []
    for owner, entry in bindings.items():
        for region in _missing(entry['domain'], shapely.Polygon(), tolerance):
            center = region.representative_point()
            xy = [center.x, center.y]
            z = float(entry['floor'].heights([xy], 0., np.inf)[0])
            identity = f'surveyed-floor/{owner}/{xy[0]:.9f},{xy[1]:.9f},{z:.9f}'
            fresh_controls.append(dict(id=identity, surface='road', points_enu_m=[[*xy,z]],
                               require_exposed=True, source_owner=owner, **{entry['provenance']:entry['source']},
                               evidence=entry['registrations'][0]['evidence']))
    known = {(c['id'],tuple(map(tuple,c['points_enu_m']))) for c in result}
    for control in fresh_controls:
        if (control['id'],tuple(map(tuple,control['points_enu_m']))) not in known:
            result.append(control)
    return result


def road_controls(lanes, bounds, bindings=None):
    items = {}
    for lane in lanes:
        line = shapely.LineString(lane['centerline'])
        for ratio in (.25,.5,.75):
            p = line.interpolate(ratio, normalized=True)
            if not bounds.covers(p):
                continue
            key = (lane.get('source','unknown'), int(np.floor(p.x/60)), int(np.floor(p.y/60)))
            if key in items:
                continue
            xy = [p.x,p.y]
            row = dict(owner=lane['id'], location_xy_m=xy, reference_z_m=p.z)
            entry = (bindings or {}).get(lane['id'])
            if entry and entry['domain'].covers(p):
                row.update(archived_reference_z_m=p.z, **{entry['provenance']:entry['source']},
                           reference_z_m=float(entry['floor'].heights([xy],p.z,np.inf)[0]))
            items[key] = row
    return list(items.values())


def register_inferred_road_controls(controls, lanes, assets, registrations, plan_tolerance):
    if not registrations:
        return
    from pathlib import Path
    import orjson
    from scripts.scene.transfer_native_signals import _station

    owners = {lane['id']: lane for lane in lanes}
    measured = [shapely.make_valid(shapely.Polygon(np.asarray(a['boundary'])[:, :2]))
                for a in assets if a.get('source') == 'av2' and a.get('kind') == 'drivable_area'
                and a.get('height_status') == 'source_measured']
    surveyed = shapely.STRtree(measured)
    mappings = {}
    for entry in registrations:
        owner = entry['owner']
        lane = owners[owner]
        xy = shapely.Point(entry['location_xy_m'])
        matches = [r for r in controls if r['owner'] == owner
                   and xy.distance(shapely.Point(r['location_xy_m'])) <= plan_tolerance]
        if (len(matches) != 1 or lane.get('source') != 'osm_sumo' or not entry.get('evidence')
                or 'unobserved height prior' not in lane.get('height_source', '')
                or 'ele' in lane.get('source_tags', {}) or 'archived_reference_z_m' in matches[0]):
            raise ValueError(f'{owner}: register the original OSM control where the source grade is inferred')
        control = matches[0]
        point = shapely.Point(control['location_xy_m'])
        if len(surveyed.query(point, predicate='intersects')):
            raise ValueError(f'{owner}: use the measured AV2 surface at this position')
        path = Path(entry['road_mapping'])
        if path not in mappings:
            mappings[path] = orjson.loads(path.read_bytes())['lane_to_road_intervals']
        station = shapely.LineString(lane['centerline']).project(point)
        spans = []
        for span in mappings[path].get(owner, ()):
            low, high = sorted([span['source_s_start_m'], span['source_s_end_m']])
            if ((span['road_id'], span['lane_id']) == (entry['road_id'], entry['lane_id'])
                    and low <= station <= high):
                spans.append(span)
        if len(spans) != 1 or not entry.get('lane_type') or min(entry['wheel_offset_m'], entry['support_tolerance_m']) <= 0:
            raise ValueError(f'{owner}: register the matching source interval, lane and wheel positions')
        control['inferred_navigation'] = dict(entry, source_height=lane['height_source'],
            source_station_m=station, native_station_m=_station(spans[0], station, source_to_road=True))


def road_gaps(lanes, domains, road, tolerance, band, original_lanes=(), bindings=None):
    originals = {r['id']: r for r in original_lanes if r.get('source') == 'av2'}
    floors = {}
    rows = []
    for lane in lanes:
        domain = domains.get(lane['id'])
        if domain is None:
            continue
        line = shapely.LineString(lane['centerline'])
        inferred = lane.get('source') != 'av2'
        cover = road.footprint(domain, line, band)
        entry = (bindings or {}).get(lane['id'])
        if entry:
            survey, paved = surveyed_pavement(entry['survey_domain'], entry['floor'], road, band)
            ordinary = domain.difference(entry['domain'])
            openings = [(p, False) for p in _missing(ordinary, cover, tolerance)]
            openings.extend((p, True) for p in _missing(survey, paved, tolerance))
        else:
            openings = [(p, False) for p in _missing(domain, cover, tolerance)]
        for p, rebound in openings:
            row = _gap('road_gap', lane['id'], p, inferred=inferred and not rebound)
            row['reference_z_m'] = _line_z(line, row['location_xy_m'])
            if rebound:
                row['archived_reference_z_m'] = row['reference_z_m']
                row['reference_z_m'] = float(entry['floor'].heights([row['location_xy_m']], row['reference_z_m'], np.inf)[0])
                row[entry['provenance']] = entry['source']
                row['within_verified_navigation_m2'] = p.intersection(entry['domain']).area
            xy = np.asarray(row['location_xy_m'])
            station = line.project(shapely.Point(xy))
            forward = np.asarray(line.interpolate(min(line.length,station+.05)).coords[0])[:2]
            back = np.asarray(line.interpolate(max(0.,station-.05)).coords[0])[:2]
            tangent = forward-back
            normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
            radius = row['width_at_probe_m']/2 + .08
            hits = road.heights([xy+radius*normal, xy-radius*normal], row['reference_z_m'], band)
            row['between_road_faces'] = bool(np.isfinite(hits).all())
            row['centerline_intersection_m'] = line.intersection(p).length
            if not rebound and lane.get('source') == 'source_conflict_transition' and lane.get('original_source') == 'av2':
                keys = (lane.get('source_conflict_parent_lane_id'), lane.get('source_parent_lane_id'),
                        'av2:' + str(lane.get('source_lane_id')))
                source = next((originals[k] for k in keys if k in originals and
                               str(originals[k].get('source_lane_id')) == str(lane.get('source_lane_id'))), None)
                if source and source.get('left_boundary') and source.get('right_boundary'):
                    key = source['id']
                    if key not in floors:
                        ring = np.vstack((source['left_boundary'], source['right_boundary'][::-1]))
                        floors[key] = TopSurface([surveyed_boundary_mesh(dict(boundary=ring))])
                    comparison = surveyed_transition_gap(p, row, floors[key], road, tolerance, band)
                    if comparison:
                        row['surveyed_floor'] = dict(source_lane=key, **comparison)
            rows.append(row)
    return rows


def reviewed_pavement_gaps(regions, bounds, road, tolerance, band):
    gaps = []
    for row in regions:
        if not row.get('evidence'):
            raise ValueError('A retained pavement region requires source evidence')
        domain = shapely.Polygon(row['polygon_xy_m'],row.get('holes_xy_m',[])).intersection(bounds)
        if not domain.area:
            continue
        if 'reference_line_xyz_m' in row:
            line = shapely.LineString(row['reference_line_xyz_m'])
        else:
            x0,y0,x1,y1 = domain.bounds
            line = shapely.LineString([[x0,y0,row['reference_z_m']],[x1,y1,row['reference_z_m']]])
        for part in _missing(domain,road.footprint(domain,line,band),tolerance):
            gap = _gap('road_gap',row['id'],part)
            gaps.append(dict(gap,reference_z_m=_line_z(line,gap['location_xy_m']),between_road_faces=False,
                             centerline_intersection_m=0.,source_layer=str(row.get('layer','0')),evidence=row['evidence']))
    return gaps


def margin_cross_section(point, reference, road, ground, band, search_m):
    if np.isfinite(road.heights([[point.x, point.y]], reference, band, top=True)[0]):
        return None
    ids = road.tree.query(point, predicate='dwithin', distance=search_m)
    for i in ids[np.argsort(shapely.distance(road.polys[ids], point))]:
        link = shapely.shortest_line(road.polys[i], point)
        if link.length < BOOLEAN_GRID_M:
            continue
        edge, outside = np.asarray(link.coords)
        if abs(plane_z(road.tri[i:i+1], edge[None, :])[0] - reference) > band:
            continue
        direction = (outside-edge) / link.length
        xy = edge + np.array([-.008, .008])[:, None] * direction
        inner = road.heights(xy[:1], reference, band, top=True)[0]
        outer = ground.heights(xy[1:], reference, band, top=True)[0]
        return dict(xy_m=xy.tolist(), road_and_ground_heights_m=_json_heights([inner,outer]),
                    rise_m=float(outer-inner) if np.isfinite([inner,outer]).all() else None)
    return None


def margin_target(section, source_ids, areas, profiles, band, threshold):
    a,b = np.asarray(section['xy_m'])
    edge = shapely.Point((a+b)/2)
    road_z = section['road_and_ground_heights_m'][0]
    if road_z is None:
        return
    missing_heights = []
    for i in source_ids:
        coords = np.asarray(areas[i]['boundary'], dtype=float)
        polygon = shapely.make_valid(shapely.Polygon(coords[:,:2]))
        if polygon.distance(edge) > .02:
            continue
        outline = shapely.LineString(np.vstack((coords,coords[0])))
        z = shapely.get_z(outline.interpolate(outline.project(edge)))
        if not np.isfinite(z):
            missing_heights.append(areas[i]['id'])
        elif abs(z-road_z) <= band:
            break
    else:
        if missing_heights:
            section['unmeasured_source_heights'] = missing_heights
        return
    section.update(expected_rise_m=0., tolerance_m=threshold, basis='registered drivable surface')
    for strip,line in profiles:
        station = line.project(edge)
        if line.distance(edge) > .08 or abs(line.interpolate(station).z-road_z) > band:
            continue
        inside,_,outside = cross_section_xy(line,np.array([station]),strip['side'],.008)[0]
        if (outside-inside) @ (b-a) <= 0:
            continue
        rise = profile_rise(strip,station,ramp_intervals(strip,line),.008)
        section.update(expected_rise_m=float(rise),tolerance_m=float(strip.get('tolerance_m',.03)),
                       basis=strip['id'])
        return


def source_fringe_overlaps(assets, gaps, road=None, ground=None, band=1., strips=(), threshold=.06,
                           sidewalks=()):
    areas = [a for a in assets if a.get('source') == 'av2' and a.get('kind') == 'drivable_area']
    polygons = [shapely.make_valid(shapely.Polygon(np.asarray(a['boundary'], dtype=float)[:, :2]))
                for a in areas]
    tree = shapely.STRtree(polygons)
    full_strips = (joined_strip(s)[0] for s in strips)
    profiles = [(s,shapely.LineString(s['polyline_local_xyz_m'])) for s in full_strips]
    for gap in gaps:
        if not gap['inferred_boundary'] or gap['between_road_faces'] or gap['centerline_intersection_m'] > .02:
            continue
        domain = shapely.geometry.shape(gap['geometry'])
        overlaps = []
        indices = []
        for i in tree.query(domain, predicate='intersects'):
            part = domain.intersection(polygons[i])
            if part.area > BOOLEAN_GRID_M**2:
                overlaps.append(part)
                indices.append(i)
        if overlaps:
            overlap = shapely.union_all(overlaps)
            gap['source_drivable_overlap_m2'] = float(overlap.area)
            gap['source_drivable_ids'] = [areas[i]['id'] for i in indices]
            sample = shapely.force_2d(max(_polygons(overlap), key=lambda p:p.area).representative_point())
            gap['source_drivable_xy_m'] = list(sample.coords[0])
            if road is not None:
                samples = {'width_probe':shapely.Point(gap['location_xy_m']), 'source_overlap':sample}
                gap['margin_sections'] = {
                    k:margin_cross_section(pt, gap['reference_z_m'], road, ground, band,
                                           gap['width_at_probe_m'] + 1.) for k,pt in samples.items()}
                for k, section in gap['margin_sections'].items():
                    if not section or overlap.distance(samples[k]) > BOOLEAN_GRID_M:
                        continue
                    margin_target(section,indices,areas,profiles,band,threshold)
                    if 'expected_rise_m' in section:
                        xy = section['xy_m'][1]
                        surfaces = [road]
                        if section['basis'] != 'registered drivable surface':
                            surfaces.extend(sidewalks)
                        z = [s.heights([xy],gap['reference_z_m'],band,top=True)[0] for s in surfaces]
                        inside,outer = section['road_and_ground_heights_m']
                        tops = [v for v in [outer,*z] if v is not None and np.isfinite(v)]
                        if inside is not None and tops:
                            section['road_and_ground_heights_m'][1] = float(max(tops))
                            section['rise_m'] = float(max(tops)-inside)


def _sample_steps(lanes, domains, roads, step, band, threshold, precision, grade_tolerance):
    owners = list(domains)
    by_id = {l['id']: l for l in lanes}
    centers = {k: shapely.LineString(by_id[k]['centerline']) for k in owners}
    tree = shapely.STRtree(list(domains.values()))
    probes, seams, changes, tested = [], [], [], 0
    for key in owners:
        lane = by_id[key]
        for side, edge in zip(('left','right'), lane_edges(lane)):
            line = shapely.LineString(edge)
            n = max(1, int(np.ceil(line.length/step)))
            stations = (np.arange(n)+.5)*line.length/n
            xy = cross_section_xy(line, stations, side, .075)
            ref = shapely.get_z(shapely.line_interpolate_point(line, stations))
            pairs = tree.query(shapely.points(xy[:,2]), predicate='covered_by')
            eligible = np.zeros(n, dtype=bool)
            for i,j in zip(*pairs):
                other = owners[j]
                if other != key and _same_road_level(lane, by_id[other]) and abs(_line_z(centers[other], xy[i,2])-ref[i]) <= band:
                    eligible[i] = True
            ids = np.flatnonzero(eligible)
            if not len(ids):
                continue
            gaps,crossings = roads.section_edges(xy[ids,0],xy[ids,2],ref[ids],band,precision,grade_tolerance)
            for j,point,width in gaps:
                i = ids[j]
                seams.append(dict(kind='pavement_seam',owner=key,side=side,station_m=float(stations[i]),
                                  reference_z_m=float(ref[i]),location_xy_m=point.tolist(),width_m=width))
            for run in np.split(np.arange(len(crossings)),np.flatnonzero(np.diff([ids[c[0]] for c in crossings])>1)+1):
                if not len(run):
                    continue
                first,last = crossings[run[0]],crossings[run[-1]]
                j,point,section,heights = max((crossings[k] for k in run),key=lambda c:abs(c[3][1]-c[3][0]))
                changes.append(dict(owner=key,side=side,stations=len(run),
                    station_range_m=[float(stations[ids[first[0]]]),float(stations[ids[last[0]]])],
                    ends_xy_m=[first[1].tolist(),last[1].tolist()],peak_xy_m=point.tolist(),
                    peak_step_m=float(abs(heights[1]-heights[0])),section_xy_m=section.tolist(),heights_m=heights.tolist()))
            z = roads.heights(xy[ids].reshape(-1,2), np.repeat(ref[ids],3), band, top=True).reshape(-1,3)
            valid = np.isfinite(z).all(axis=1)
            tested += int(valid.sum())
            for j in np.flatnonzero(valid & (np.ptp(z,axis=1) > threshold)):
                i = ids[j]
                points = np.linspace(xy[i,0], xy[i,2], 25)
                values = roads.heights(points, ref[i], band, top=True)
                pairs = np.isfinite(values[1:]) & np.isfinite(values[:-1])
                if not pairs.any():
                    continue
                delta = np.where(pairs, abs(np.diff(values)), 0.)
                peak = int(delta.argmax())
                if delta[peak] <= threshold:
                    continue
                contact = points[peak:peak+2]
                probes.append(dict(kind='road_step', owner=key, side=side, xy=contact.tolist(),
                                   location_xy_m=contact.mean(axis=0).tolist(), reference_z_m=float(ref[i]),
                                   station_m=float(stations[i]), rise_m=float(values[peak+1]-values[peak]),
                                   tolerance_m=threshold))
    return tested, probes, seams, changes


def _same_road_level(a, b):
    tags_a, tags_b = a.get('source_tags', {}), b.get('source_tags', {})
    if tags_a.get('layer', '0') != tags_b.get('layer', '0'):
        return False
    paths = {'footway', 'pedestrian', 'steps', 'path'}
    return (tags_a.get('highway') in paths) == (tags_b.get('highway') in paths)


def driving_edge_checks(lanes, selections, roads, spacing, band, precision, grade_tolerance):
    by_id = {lane['id']: lane for lane in lanes}
    results = []
    for rule in selections:
        side = rule['side']
        if side not in ('left', 'right') or not rule.get('evidence'):
            raise ValueError('A driving edge needs a lane side and evidence of continuous pavement')
        line = shapely.LineString(lane_edges(by_id[rule['owner']])[int(side == 'right')])
        lo, hi = rule['station_range_m']
        if not 0 <= lo < hi <= line.length + 1e-6:
            raise ValueError('Driving edge interval outside its lane: ' + rule['id'])
        stations = np.linspace(lo, hi, int(np.ceil((hi - lo) / spacing)) + 1)
        xy = cross_section_xy(line, stations, side, .075)
        ref = shapely.get_z(shapely.line_interpolate_point(line, stations))
        support = roads.heights(xy[:, [0, 2]].reshape(-1, 2), np.repeat(ref, 2), band, top=True)
        missing = ~np.isfinite(support.reshape(-1, 2)).all(axis=1)
        gaps, steps = roads.section_edges(xy[:, 0], xy[:, 2], ref, band, precision, grade_tolerance)
        results.append(dict(condition=rule, stations=len(stations), unsupported_stations_m=stations[missing].tolist(),
                            gaps=[dict(station_m=float(stations[i]), xy_m=p.tolist(), width_m=w) for i,p,w in gaps],
                            steps=[dict(station_m=float(stations[i]), xy_m=p.tolist(), rise_m=float(z[1]-z[0]))
                                   for i,p,_,z in steps], passed=not (missing.any() or gaps or steps)))
    return results


def _strip_profiles(lanes, inventory, selected, height, regions=(), level_band=1.):
    strips = list(selected)
    margins = paved_margin_regions(selected, regions)
    by_side = {}
    for region, surface in surveyed_paved_margins(regions):
        for lane_id in region['source_lane_ids']:
            by_side.setdefault((lane_id, region['side']), []).append(surface)
    by_lane = {l['id']:l for l in lanes}
    for row in inventory:
        if row['kind'] == 'unknown':
            continue
        lane = by_lane[row['lane_id']]
        edge = lane_edges(lane)[0 if row['side'] == 'left' else 1]
        line = shapely.LineString(edge)
        lo, hi = row['station_m']
        remaining = substring(line, lo, hi)
        carved = shapely.force_2d(remaining)
        for s in selected:
            if s['side'] == row['side'] and row['lane_id'] in s.get('source_lane_ids', []):
                carved = carved.difference(shapely.LineString(s['polyline_local_xyz_m']).buffer(.2))
                if s['id'] in margins:
                    carved = carved.difference(margins[s['id']][0])
        for shape, grade in by_side.get((row['lane_id'], row['side']), ()):
            other_levels = []
            on_margin = False
            for part in shapely.get_parts(carved.intersection(shape)):
                if part.geom_type != 'LineString' or not part.length:
                    continue
                points = shapely.points(shapely.get_coordinates(shapely.segmentize(part, 1.)))
                stations = shapely.line_locate_point(line, points)
                lane_z = shapely.get_z(shapely.line_interpolate_point(line, stations))
                if np.all(np.abs(lane_z - margin_grade_at(grade, points)) <= level_band):
                    on_margin = True
                else:
                    other_levels.append(part)
            if on_margin:
                carved = shapely.line_merge(shapely.union_all([carved.difference(shape), *other_levels]))
        for part in shapely.get_parts(carved):
            if part.geom_type != 'LineString' or part.length < .2:
                continue
            ends = [line.project(shapely.Point(x)) for x in (part.coords[0],part.coords[-1])]
            segment = substring(line, min(ends), max(ends))
            way_side = row['side']
            if str(lane.get('source_edge_id', lane.get('edge_id',''))).startswith('-'):
                way_side = 'right' if way_side == 'left' else 'left'
            strips.append(dict(id='%s/%s/%.2f' % (row['lane_id'],row['side'],min(ends)),
                               polyline_local_xyz_m=list(segment.coords), side=row['side'], width_m=1.5,
                               curb_height_m=height if row['kind']=='raised' else 0., ramps=[],
                               source_lane_ids=[row['lane_id']], evidence=row['evidence'],
                               osm_side=way_side, roadside_tags={k:v for k,v in lane.get('source_tags',{}).items()
                                                                 if k.startswith(('kerb','sidewalk'))},
                               height_source='inferred from OSM roadside class',fit_road_edge=True))
    return strips


def _json_heights(values):
    return [float(z) if np.isfinite(z) else None for z in values]


def measure_curbs(strips, road, ground, sidewalks, step_m, band, grades=None):
    grades = grades or {}
    sections = list(chain.from_iterable(curb_sections(s,step_m,grades.get(s['id'])) for s in strips))
    if not sections:
        return []
    xy = np.asarray([s['xy'] for s in sections])
    refs = np.asarray([s['reference_z_m'] for s in sections])
    inside = road.heights(xy[:,:2].reshape(-1,2), np.repeat(refs,2), band, top=True).reshape(-1,2)
    parking = np.asarray([s['inside_surface'] in ('parking','paved_margin') for s in sections])
    if parking.any():
        z = ground.heights(xy[parking,:2].reshape(-1,2), np.repeat(refs[parking],2), band, top=True)
        inside[parking] = np.fmax(inside[parking], z.reshape(-1,2))
    outer = ground.heights(xy[:,2], refs, band, top=True)
    for group in sidewalks:
        other = group.heights(xy[:,2], refs, band, top=True)
        outer = np.fmax(outer, other)
    flush = np.asarray([s['expected_rise_m'] <= s['tolerance_m'] for s in sections])
    if flush.any():
        apron = road.heights(xy[flush,2], refs[flush], band, top=True)
        outer[flush] = np.fmax(outer[flush],apron)
    return [measure_section(s, _json_heights(z)) for s,z in zip(sections, np.column_stack((inside,outer)))]


def boundary_support(surfaces, point, band, tolerance):
    directions = np.array([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
    offsets = BOOLEAN_GRID_M * directions / np.linalg.norm(directions, axis=1)[:, None]
    xy = np.stack((point[:2] - offsets, point[:2] + offsets), axis=1)
    values = np.fmax.reduce([s.heights(xy.reshape(-1, 2), point[2], band, top=True)
                             for s in surfaces]).reshape(-1, 2)
    valid = np.isfinite(values).all(axis=1) & (abs(values[:, 1] - values[:, 0]) <= tolerance)
    for i in np.flatnonzero(valid):
        return dict(xy_m=xy[i].tolist(), heights_m=values[i].tolist(), distance_m=BOOLEAN_GRID_M)
    return None


def native_edge_witness(point, domain, road, ground, sidewalks, band):
    xy = np.asarray(point[:2], dtype=float)
    client = xy.astype(np.float32)
    def engine(q):
        return (q*100).astype(np.float32).astype(float)/100
    encoded = engine(client)
    if not domain.contains(shapely.Point(xy)) or domain.covers(shapely.Point(encoded)):
        return None
    grid = [np.nextafter(client, np.float32(-np.inf)), client, np.nextafter(client, np.float32(np.inf))]
    inputs = np.array(np.meshgrid(*np.asarray(grid).T)).reshape(2,-1).T
    native = engine(inputs)
    inside = shapely.contains(domain, shapely.points(native))
    if not inside.any():
        return None
    i = np.argmin(np.where(inside, np.linalg.norm(native-xy,axis=1), np.inf))
    pair = np.array([native[i],encoded])
    floor = road.heights(pair,point[2],band,top=True)
    other = np.array([s.heights(pair,point[2],band,top=True) for s in (ground,*sidewalks)])
    left, right = np.fmax.reduce(other,axis=0)
    if not np.isfinite(floor[0]) or left > floor[0] or not np.isfinite(right) or floor[1] >= right:
        return None
    outer = ['Sidewalks'] if np.nanargmax(other[:,1]) else ['Terrain','Ground']
    return dict(input_xy_m=[inputs[i].astype(float).tolist(),client.astype(float).tolist()],
                engine_xy_m=pair.tolist(), signed_source_distance_m={key:domain.boundary.distance(shapely.Point(p))*sign
                for key,p,sign in (('requested',xy,1),('inside',pair[0],1),('outside',encoded,-1))},
                expected_labels=[['Roads'],outer], expected_z_m=[float(floor[0]),float(right)])


def contact_points(contact):
    xyz = np.asarray(contact['points_enu_m'], dtype=float)
    if not contact.get('evidence') or xyz.shape not in ((1, 3), (2, 3)):
        raise ValueError(f"Surface contact {contact.get('id', '(unnamed)')} needs evidence and one point or a pair in ENU metres")
    return xyz


def observed_floor_result(contact, heights):
    if 'observed_floor_tolerance_m' not in contact:
        return {}
    tolerance = float(contact['observed_floor_tolerance_m'])
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Observed floor tolerance must be finite and nonnegative')
    observed = np.asarray(contact['points_enu_m'], dtype=float)[:, 2]
    errors = np.asarray(heights, dtype=float) - observed
    return dict(observed_floor_error_m=_json_heights(errors),
                observed_floor_passed=bool(np.all(np.abs(errors) <= tolerance)))


def contact_checks(contacts, road, ground, band, threshold, sidewalks=(), assets=()):
    rows = []
    drivable = {a['id']:a for a in assets if a.get('kind')=='drivable_area'}
    domains = {}
    measurements = {}
    for contact in contacts:
        xyz = contact_points(contact)
        kind = contact['surface']
        limit = float(contact.get('tolerance_m',threshold))
        expected = float(contact.get('expected_rise_m', xyz[-1,2]-xyz[0,2]))
        sources = tuple(contact.get('source_drivable_ids', ()))
        condition = (xyz.tobytes(), kind, contact.get('receiving_surface'),
                     contact.get('source_revision') is not None,
                     bool(contact.get('require_exposed')), sources, expected, limit,
                     contact.get('observed_floor_tolerance_m'))
        if condition in measurements:
            rows.append(dict(contact, **deepcopy(measurements[condition])))
            continue
        if contact.get('receiving_surface')=='terrain':
            receiver = [ground,road,*sidewalks] if contact.get('source_revision') is not None else [ground]
            surfaces_at = [[road] if kind=='road_margin' else sidewalks,receiver]
            z = np.array([np.fmax.reduce([s.heights([p[:2]],p[2],band,top=True)[0] for s in surfaces],
                                          initial=np.nan) for p,surfaces in zip(xyz,surfaces_at)])
        elif kind=='road_margin' or (kind=='walkway' and contact.get('receiving_surface')=='paved_access'):
            surfaces_at = [[road] if kind=='road_margin' else [ground,*sidewalks], [road,ground,*sidewalks]]
            if len(xyz) != 2:
                raise ValueError('An adjoining pavement contact requires two ENU points')
            z = np.array([np.fmax.reduce([s.heights([p[:2]],p[2],band,top=True)[0] for s in surfaces])
                          for p,surfaces in zip(xyz,surfaces_at)])
        else:
            surfaces = {'road': [road], 'ground': [ground], 'support': [ground, road],
                        'walkway':[ground,*sidewalks]}[kind]
            surfaces_at = [surfaces]*len(xyz)
            z = np.fmax.reduce([s.heights(xyz[:,:2], xyz[:,2], band, top=True) for s in surfaces])
        exposed = {}
        if contact.get('require_exposed'):
            if kind != 'road':
                raise ValueError('Exposed pavement contacts require a road surface')
            other = np.fmax.reduce([s.heights(xyz[:,:2], xyz[:,2], band, top=True) for s in (ground,*sidewalks)])
            clear = np.isfinite(z) & (~np.isfinite(other) | (other <= z + .0001))
            exposed = dict(exposed=bool(clear.all()), adjacent_surface_z_m=_json_heights(other))
            if sources:
                if sources not in domains:
                    domains[sources] = shapely.union_all([shapely.make_valid(shapely.Polygon(
                        np.asarray(drivable[s]['boundary'])[:,:2])) for s in sources])
                pairs = {str(i):w for i,p in enumerate(xyz)
                         if (w:=native_edge_witness(p,domains[sources],road,ground,sidewalks,band))}
                if pairs:
                    exposed['native_boundary_pairs'] = pairs
        witnesses = {}
        for index in np.flatnonzero(~np.isfinite(z)):
            proof = boundary_support(surfaces_at[index], xyz[index], band, limit)
            if proof:
                z[index] = np.mean(proof['heights_m'])
                witnesses[str(index)] = proof
        delta = float(z[1]-z[0]) if len(z)==2 and np.isfinite(z).all() else None
        floor = observed_floor_result(contact, z)
        measurement = dict(exposed, **floor, heights_m=_json_heights(z), boundary_witnesses=witnesses,
                           rise_m=delta, expected_rise_m=expected, tolerance_m=limit,
                           passed=bool(exposed.get('exposed',True) and floor.get('observed_floor_passed',True) and np.isfinite(z).all() and
                                       (delta is None or abs(delta-expected) <= limit)))
        measurements[condition] = measurement
        rows.append(dict(contact, **measurement))
    return rows


def pavement_domains(scene, domains, conditions):
    vehicles = {'passenger','bus','delivery','truck','taxi','bicycle','motorcycle','emergency','all'}
    lanes = scene['fusion_map']['lanes']
    driving = [domains[l['id']] for l in lanes if l['id'] in domains
               and (not l.get('allowed_classes') or vehicles.intersection(l['allowed_classes']))]
    driving.extend(shapely.make_valid(shapely.Polygon(np.asarray(a['boundary'])[:,:2]))
                   for a in scene.get('assets',[]) if a.get('kind')=='drivable_area' and len(a.get('boundary',[]))>=3)
    driving.extend(shapely.Polygon(r['polygon_xy_m']) for r in conditions.get('pavement_regions',[])
                   if r.get('polygon_xy_m'))
    walking = [domains[l['id']] for l in lanes if l['id'] in domains
               and l.get('allowed_classes') and not vehicles.intersection(l['allowed_classes'])]
    return driving, walking


def audit(scene, roads, terrain, conditions, sidewalk_meshes=(), *, workers=1):
    scene = restore_partition_boundaries(scene)
    options = conditions.get('sampling', {})
    step = float(options.get('station_spacing_m', 2.))
    band = float(options.get('level_tolerance_m', 1.))
    tolerance = float(options.get('plan_tolerance_m', .02))
    threshold = float(options.get('road_step_tolerance_m', .06))
    seam_precision = float(options.get('shared_edge_precision_m',.0002))
    grade_tolerance = float(options.get('shared_edge_height_tolerance_m',.005))
    turn_tolerance = float(options.get('junction_step_tolerance_m',.02))
    clearance = float(options.get('terrain_protrusion_tolerance_m',.003))
    if min(step, band, tolerance, threshold, seam_precision, clearance, grade_tolerance, turn_tolerance) <= 0:
        raise ValueError('Surface sampling distances must be positive')
    bounds = shapely.box(*np.asarray(scene['map_region_bbox_local_xy']).reshape(4))
    for excluded in conditions.get('open_ground', []):
        if not excluded.get('evidence'):
            raise ValueError('An open ground region needs source evidence')
    ground_bounds = bounds.difference(shapely.union_all([
        shapely.Polygon(row['polygon_xy_m']) for row in conditions.get('open_ground', [])]))
    lanes = scene['fusion_map']['lanes']
    domains = road_domains(lanes, bounds)
    if not domains:
        raise ValueError('The declared map contains no fused road footprints')
    road = TopSurface(roads['meshes'])
    decks = bridge_sections(scene, road, bounds, band, threshold, conditions.get('bridge_decks'))
    turns = junction_driving_steps(lanes,roads['meshes'],road,band,seam_precision,turn_tolerance,
                                   conditions.get('junction_driving_lanes',{}),conditions.get('junction_source_lanes'),
                                   workers=workers)
    ground = TopSurface([terrain])
    covers = []
    protrusions = terrain_intrusions(terrain,road,band,clearance,cover_controls=covers,workers=workers)
    regions = source_clearance_regions(conditions.get('pavement_clearance_regions',[]),domains)
    clearances = clearance_findings(terrain,road,regions,band)
    sidewalks = [TopSurface(sidewalk_meshes)] if sidewalk_meshes else []
    references = []
    for observed in conditions.get('measured_pavement_grades',[]):
        if not observed.get('evidence'):
            raise ValueError('A measured pavement profile needs its survey source')
        references.append(TopSurface([observed]))
    driving_domains, walking_domains = pavement_domains(scene, domains, conditions)
    driving = shapely.STRtree(driving_domains)
    folds = pavement_folds(road,roads['meshes'],bounds,band,references,driving)
    travel = shapely.STRtree([*driving_domains, *walking_domains])
    joints = terrain_joints(ground,road,roads['meshes'],terrain,sidewalk_meshes,ground_bounds,band,travel,sidewalks)
    checks = profile_controls(folds,joints,conditions.get('profile_probes',[]),road,ground,sidewalks,band)
    inventory = roadside_inventory(lanes, domains, bounds)
    selected = [s for s in conditions.get('strips', []) if s.get('kind') != 'inferred_street_curb']
    strips = _strip_profiles(lanes, inventory, selected, conditions.get('inferred_curb_height_m', .12),
                             conditions.get('pavement_regions', ()), band)
    if any(not s.get('evidence') for s in strips):
        raise ValueError('Each reviewed curb profile needs source or inference evidence')
    tiles, holes, ground_controls = ground_gaps(ground_bounds, road, ground, sidewalks, 60., tolerance,workers)
    if holes:
        input_ground = TopSurface([scene['terrain']])
        heights = input_ground.heights([r['location_xy_m'] for r in holes], 0., np.inf)
        for row, h in zip(holes, heights):
            row['reference_z_m'] = float(h) if np.isfinite(h) else None
        bind_ground_gap_heights(holes, conditions.get('ground_gap_references', ()))
    originals = scene.get('lanes', ())
    bindings = bind_surveyed_transitions(lanes, originals, domains, conditions.get('surveyed_transition_floors', ()),
                                         band, assets=scene.get('assets', ()))
    gaps = road_gaps(lanes, domains, road, tolerance, band, originals, bindings)
    source_fringe_overlaps(scene.get('assets', []), gaps, road, ground, band, strips, threshold, sidewalks)
    gaps.extend(reviewed_pavement_gaps(conditions.get('pavement_regions',[]),bounds,road,tolerance,band))
    tested, steps, seams, changes = _sample_steps(lanes, domains, road, step, band, threshold, seam_precision,grade_tolerance)
    openings, junctions = driving_surface_openings(changes, lanes, roads['meshes'], terrain, sidewalk_meshes, road, band)
    checked_edges = driving_edge_checks(lanes, conditions.get('driving_edges', []), road, step, band,
                                       seam_precision, grade_tolerance)
    previous = conditions.get('previous_curb_stations',{})
    reviewed = [dict(s,additional_stations_m=[*s.get('additional_stations_m',[]),*previous.get(s['id'],[])])
                for s in strips] if previous else strips
    grades = {}
    for strip in strips:
        if strip.get('fit_road_edge') and strip.get('end_joins'):
            full,_ = joined_strip(strip)
            fitted = fit_to_pavement(full,road,ground,band,keep_reference_if_missing=True)
            xyz = np.asarray(fitted['polyline_local_xyz_m'])
            grades[strip['id']] = np.r_[0.,np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1).cumsum()],xyz[:,2]
    curbs = measure_curbs(reviewed,road,ground,sidewalks,step,band,grades)
    walks = sidewalks[0] if sidewalks else TopSurface([])
    _, frontage = plan_frontages(scene,road,ground,walks,conditions,propose=False,installed=sidewalk_meshes or (),
                                terrain_mesh=terrain)
    _,frontage['ground_contacts'] = contact_edges(scene,roads['meshes'],sidewalk_meshes or (),terrain,
        road,ground,walks,band,options.get('ground_join_tolerance_m',.06),
        protected_ground=registered_frontage(scene,conditions,include_curb_faces=True))
    for section in frontage['sections']:
        xy = np.asarray(section['xy'])
        ref = section['reference_z_m']
        z = road.heights(xy[:2],ref,band,top=True)
        support = ground if section.get('outer_surface')=='existing_terrain_curb' else walks
        outer = support.heights(xy[2:],ref,band,top=True)
        curbs.append(measure_section(section,_json_heights(np.r_[z,outer])))
    front_coverage, front_probes = curb_fronts(terrain, sidewalk_meshes, strips)
    contacts = list(conditions.get('contacts',[]))
    registered = {c['id'] for c in contacts}
    contacts.extend(c for c in frontage['ground_contacts']['controls'] if c['id'] not in registered)
    for strip in strips:
        contacts.extend(sidewalk_end_contacts(strip,bounds,grades.get(strip['id'])))
    contacts = transition_contacts(contacts, bindings, band, tolerance)
    controls = road_controls(lanes, bounds, bindings)
    register_inferred_road_controls(controls, lanes, scene.get('assets', ()),
                                    conditions.get('inferred_road_controls', ()), tolerance)
    return dict(bounds_xy_m=list(bounds.bounds), road_lanes=len(domains), road_sources=dict(Counter(
                l.get('source','unknown') for l in lanes if l['id'] in domains)), ground_tiles=tiles,
                controls=controls,
                surveyed_transition_floors=[r for b in bindings.values() for r in b['registrations']],
                same_level_sections=tested, level_tolerance_m=band, plan_tolerance_m=tolerance,
                driving_edge_grade_changes=changes,driving_edge_checks=checked_edges,shared_edge_height_tolerance_m=grade_tolerance,
                opposing_road_openings=openings,junction_sightlines=junctions,junction_driving=turns,
                opposing_cycleway_grade_candidates=opposing_cycleway_grades(lanes,seams,tolerance,threshold),
                road_step_tolerance_m=threshold, roadside_inventory=inventory, roadside_context=frontage, strips=strips,
                ground_gaps=holes, ground_controls=ground_controls, road_gaps=gaps, road_steps=steps, pavement_seams=seams,
                shared_edge_precision_m=seam_precision, connection_end_grades=connection_end_grades(roads,seam_precision),
                pavement_folds=folds, open_terrain_joints=joints, profile_probes=checks, bridge_sections=decks,
                measured_pavement_grades=conditions.get('measured_pavement_grades', []),
                pavement_regions=conditions.get('pavement_regions', []),
                curb_sections=curbs,
                curb_front_coverage=front_coverage, curb_front_probes=front_probes,
                terrain_protrusion_tolerance_m=clearance,terrain_intrusions=protrusions,pavement_clearances=clearances,
                terrain_clearance_probes=(intrusion_probes(protrusions)+covers+
                                         registered_clearance_probes(conditions.get('terrain_clearance_probes',[]))),
                contacts=contact_checks(contacts,road,ground,band,threshold,sidewalks,scene.get('assets',[])))
