"""Resolve native terrain contacts at the edge of same-level road meshes."""
import numpy as np
import shapely

from .av2_surfaces import plane_z
from .surface_repair import carve_added_surfaces, fit_approach_grades, retain_pavement_material


JOIN_RADIUS_M = .002


def refine_terrain_collision_edges(terrain, selections, level_m):
    result = terrain
    reports = []
    for edge in selections:
        region = shapely.Polygon(edge['polygon_xy_m'], edge.get('holes_xy_m', []))
        if not edge.get('evidence') or not edge.get('native_points_enu_m'):
            raise ValueError('Select a measured native collision at the pavement edge')
        offsets = edge['support_offsets_m']
        if not offsets or offsets[0] <= 0 or any(b <= a for a, b in zip(offsets, offsets[1:])):
            raise ValueError('Supply increasing positive support distances from the pavement edge')
        boundaries = [region.buffer(distance) for distance in offsets]
        vertices = np.asarray(result['vertices'], dtype=float)
        faces = np.asarray(result['faces'], dtype=int)
        triangles = vertices[faces]
        limits = boundaries[-1].bounds
        z_ref = edge['reference_z_m']
        band = edge.get('height_band_m', level_m)
        low, high = triangles.min(axis=1), triangles.max(axis=1)
        candidates = np.flatnonzero((high[:, 0] >= limits[0]) & (low[:, 0] <= limits[2]) &
                                    (high[:, 1] >= limits[1]) & (low[:, 1] <= limits[3]) &
                                    (high[:, 2] >= z_ref-band) & (low[:, 2] <= z_ref+band))
        added = []
        parents = []
        split = []
        for index in candidates:
            tri = triangles[index]
            if np.cross(tri[1]-tri[0], tri[2]-tri[0])[2] <= 1e-12:
                continue
            original = shapely.Polygon(tri[:, :2])
            inside = original.intersection(boundaries[-1])
            if inside.area <= 1e-14:
                continue
            center = np.asarray(inside.representative_point().coords)
            if abs(plane_z(tri[None], center)[0]-z_ref) > band:
                continue
            remaining = original
            parts = []
            for boundary in boundaries:
                near = remaining.intersection(boundary)
                if near.area > 1e-14:
                    parts.append(near)
                    remaining = remaining.difference(boundary)
                if remaining.is_empty:
                    break
            if remaining.area > 1e-14:
                parts.append(remaining)
            if len(parts) < 2:
                continue
            split.append(index)
            for part in parts:
                pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(part))
                pieces = pieces[shapely.area(pieces) > 1e-14]
                xy = shapely.get_coordinates(shapely.orient_polygons(pieces)).reshape(-1, 4, 2)[:, :3]
                z = plane_z(np.repeat(tri[None], xy.size//2, axis=0), xy.reshape(-1, 2))
                added.extend(np.dstack((xy, z.reshape(-1, 3))).reshape(-1, 3).tolist())
                parents.extend([index]*len(pieces))
        if split:
            keep = np.ones(len(faces), dtype=bool)
            keep[split] = False
            extra_faces = (len(vertices)+np.arange(len(added))).reshape(-1, 3)
            updated = dict(result, vertices=result['vertices']+added,
                           faces=np.vstack((faces[keep], extra_faces)).tolist())
            retain_pavement_material(result, updated, np.r_[np.flatnonzero(keep), parents])
            result = updated
        reports.append(dict(id=edge['id'], original_faces_split=len(split), new_faces=len(parents),
                            support_offsets_m=offsets, native_points=len(edge['native_points_enu_m'])))
    return result, reports


def selected_pavement(pavement, region, band):
    if not region.get('evidence') or region.get('clearance_m',.003) <= 0:
        raise ValueError('A pavement clearance region needs source evidence and a positive depth')
    footprint = (shapely.geometry.shape(region['source_geometry']) if region.get('source_lane_ids')
                 else shapely.Polygon(region['polygon_xy_m'],region.get('holes_xy_m',[])))
    ids = pavement.tree.query(footprint,predicate='intersects')
    parts,owners = shapely.get_parts(shapely.intersection(pavement.polys[ids],footprint),return_index=True)
    valid = shapely.area(parts)>1e-12
    faces,parts_at = shapely.get_parts(shapely.constrained_delaunay_triangles(parts[valid]),return_index=True)
    xy = shapely.get_coordinates(shapely.orient_polygons(faces)).reshape(-1,4,2)[:,:3,:]
    tris = pavement.tri[ids[owners[valid][parts_at]]]
    z = plane_z(np.repeat(tris,3,axis=0),xy.reshape(-1,2)).reshape(-1,3)
    keep = abs(z.mean(1)-region['reference_z_m']) <= region.get('level_tolerance_m',band)
    vertices = np.dstack((xy,z))[keep].reshape(-1,3)
    if not len(vertices):
        raise ValueError('No physical road at the selected elevation in '+region['id'])
    return dict(id=region['id'],vertices=vertices.tolist(),faces=np.arange(len(vertices)).reshape(-1,3).tolist())


def source_clearance_regions(regions, domains):
    result = []
    for region in regions:
        ids = region.get('source_lane_ids')
        if ids:
            banks = [domains[k] for k in ids]
            if 'observed_pavement' in region:
                footprint = shapely.geometry.shape(region['observed_pavement'])
                if any(not footprint.intersects(bank) for bank in banks):
                    raise ValueError('The observed pavement must meet each registered lane in '+region['id'])
            else:
                footprint = shapely.union_all(banks)
            region = dict(region,source_geometry=shapely.geometry.mapping(footprint))
        result.append(region)
    return result


def clearance_findings(terrain, pavement, regions, band):
    from .pavement_intrusions import terrain_intrusions
    from .surface_audit import TopSurface
    rows = []
    for region in regions:
        mesh = selected_pavement(pavement,region,band)
        faces = terrain_intrusions(terrain,TopSurface([mesh]),band,-region.get('clearance_m',.003))
        rows.append(dict(region=region,faces=faces))
    return rows


def clear_registered_pavement(terrain, pavement, region, band):
    skin = selected_pavement(pavement,region,band)
    return carve_added_surfaces(terrain,[skin],band,lower=-max(.03,2*region.get('clearance_m',.003)),
                                close_edges=False)


def keep_pavement_exposed(terrain, pavement, regions, band, clearance, findings=None):
    from .pavement_intrusions import clear_intrusions, terrain_intrusions
    for region in regions:
        terrain = clear_registered_pavement(terrain,pavement,region,band)
    if regions or findings is None:
        findings = terrain_intrusions(terrain,pavement,band,clearance)
    return clear_intrusions(terrain,pavement,findings,band,clearance), findings


def nearby_pavement(pavement, xyz, radius, level_m):
    x,y,z = xyz
    box = shapely.box(x-radius,y-radius,x+radius,y+radius)
    indices = pavement.tree.query(box,predicate='intersects')
    at_center = plane_z(pavement.tri[indices],np.tile([x,y],(len(indices),1)))
    indices = indices[abs(at_center-z) <= level_m]
    covered = shapely.union_all(pavement.polys[indices],grid_size=1e-7).intersection(box)
    joined = covered.buffer(JOIN_RADIUS_M,quad_segs=4).buffer(-JOIN_RADIUS_M,quad_segs=4)
    return box,indices,covered,joined


def exterior_section(domain, xyz, precision):
    point = shapely.Point(xyz[:2])
    if domain.is_empty or domain.distance(point) <= precision:
        return None
    if any(shapely.Polygon(poly.exterior).covers(point) for poly in shapely.get_parts(domain)):
        return None
    edge = np.asarray(shapely.get_point(shapely.shortest_line(domain,point),0).coords[0])
    delta = np.asarray(point.coords[0])-edge
    across = .05*delta/np.linalg.norm(delta)
    inside,outside = edge-across,edge+across
    if domain.covers(shapely.Point(inside)) and not domain.covers(shapely.Point(outside)):
        return inside.tolist(),outside.tolist()
    return None


def _contact_domain(pavement, xyz, points, level_m):
    radius = .25
    while True:
        box,indices,covered,joined = nearby_pavement(pavement,xyz,radius,level_m)
        interior = joined.buffer(-.01)
        missing = shapely.get_parts(joined.difference(covered).intersection(interior))
        parts = [a for a in missing if a.area > 1e-9 and any(a.distance(p) < .016 for p in points)]
        gap = shapely.union_all(parts)
        if gap.is_empty or gap.distance(box.boundary) > .03:
            return indices, gap, gap.buffer(.02).intersection(interior)
        radius *= 3


def _grade_mesh(pavement, indices, domain, name):
    faces = shapely.get_parts(shapely.constrained_delaunay_triangles(shapely.segmentize(domain,.15)))
    faces = faces[shapely.area(faces)>1e-14]
    coords = shapely.get_coordinates(shapely.orient_polygons(faces)).reshape(-1,4,2)[:,:3]
    xy,tri = np.unique(coords.reshape(-1,2),axis=0,return_inverse=True)
    tree = shapely.STRtree(pavement.polys[indices])
    nearest = indices[tree.nearest(shapely.points(xy))]
    z = plane_z(pavement.tri[nearest],xy)
    return dict(id=name,kind='road_gap_support',vertices=np.column_stack((xy,z)).tolist(),
                faces=tri.reshape(-1,3).tolist(),traffic_lane=True)


def repair_native_contacts(roads, terrain, geometry, native, selection):
    from .surface_audit import TopSurface
    if native['revision'] != geometry['revision']:
        raise ValueError('Use geometry and native contacts measured on the same revision')
    failed = {row['id']:row for row in native['results']
              if row['kind']=='terrain_clearance' and not row['passed'] and row['road_z_m'] is not None}
    meshes = list(roads['meshes'])
    bands = {}
    for item in selection.get('native_contacts',[]):
        row = failed[item['id']]
        if not item.get('evidence'):
            raise ValueError('Identify the measured road and its inferred approach at a native contact')
        bands[row['id']] = fit_approach_grades(meshes,np.asarray(row['point_enu_m'][:2]),
                                              item['source_apron'],geometry['level_tolerance_m'])
    pavement = TopSurface(meshes)
    masks, records = [], []
    for name,row in failed.items():
        x,y,_ = row['point_enu_m']
        xyz = [x,y,row['road_z_m']]
        points = [shapely.Point(p[:2]) for p in row['oblique_ground_hits']]
        if row['ground_z_m'] is not None and row['ground_z_m'] > xyz[2]+geometry['terrain_protrusion_tolerance_m']:
            points.append(shapely.Point(x,y))
        indices,gap,mask = _contact_domain(pavement,xyz,points,geometry['road_step_tolerance_m'])
        record = dict(id=name,gap_area_m2=gap.area,grade_fits=bands.get(name,[]))
        if not gap.is_empty:
            patch = _grade_mesh(pavement,indices,gap,'pavement_contact:'+name)
            meshes.append(patch)
            masks.append(_grade_mesh(pavement,indices,mask,'terrain_contact:'+name))
            record.update(road_mesh=patch['id'],clearance_area_m2=mask.area,
                          bounds_xy_m=list(gap.bounds))
        records.append(record)
    terrain = carve_added_surfaces(terrain,masks,geometry['level_tolerance_m'],lower=-.03)
    return dict(roads,meshes=meshes),terrain,records
