"""Trace exposed pavement edges from the source traffic lanes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from scipy.spatial import cKDTree

from .av2_surfaces import mesh_triangles, plane_z
from .curb_fronts import surface_ray_hits
from .roadside_profiles import lane_edges


def _has_physical_divider(tags):
    return (tags.get('dual_carriageway') == 'yes' or tags.get('median', 'no') not in ('no', 'none', '0')
            or tags.get('divider') in ('median', 'barrier', 'kerb', 'curb', 'raised', 'concrete', 'grass'))


def opposing_cycleway_grades(lanes, seams, plan_tolerance, step_tolerance):
    owners = {}
    for lane in lanes:
        modes = set(lane.get('allowed_classes', ()))
        edge = str(lane.get('source_edge_id') or lane.get('edge_id') or '')
        if (lane.get('source') != 'osm_sumo' or lane.get('internal') or not edge
                or 'bicycle' not in modes or modes - {'bicycle', 'pedestrian'}):
            continue
        tags = lane.get('source_tags', {})
        if _has_physical_divider(tags):
            continue
        level = tuple(str(tags.get(key, default)) for key, default in
                      (('layer', '0'), ('bridge', 'no'), ('tunnel', 'no')))
        owners[lane['id']] = (edge.lstrip('-'), level, edge.startswith('-'))

    boundaries = defaultdict(lambda: ([], []))
    for seam in seams:
        if seam['owner'] in owners and seam.get('reference_z_m') is not None:
            edge, level, reverse = owners[seam['owner']]
            boundaries[edge, level, seam['side']][reverse].append(seam)

    summary = {}
    for (edge, level, side), (forward, reverse) in boundaries.items():
        if not forward or not reverse:
            continue
        tree = cKDTree([row['location_xy_m'] for row in reverse])
        nearby = tree.query_ball_point([row['location_xy_m'] for row in forward], 2 * plan_tolerance)
        for a, indices in zip(forward, nearby):
            for index in indices:
                b = reverse[index]
                difference = abs(a['reference_z_m'] - b['reference_z_m'])
                if difference <= step_tolerance:
                    continue
                key = (a['owner'], b['owner'], side)
                group = summary.setdefault(key, dict(source_edge_id=edge, layer=level[0], side=side,
                    owners=list(key[:2]), paired_registrations=0, max_reference_difference_m=0.))
                group['paired_registrations'] += 1
                if difference > group['max_reference_difference_m']:
                    group.update(max_reference_difference_m=float(difference),
                                 peak_xy_m=a['location_xy_m'], opposite_xy_m=b['location_xy_m'],
                                 reference_heights_m=[a['reference_z_m'], b['reference_z_m']],
                                 stations_m=[a['station_m'], b['station_m']])
    return [summary[key] for key in sorted(summary)]


def _turn_tracks(lane):
    center = shapely.LineString(lane['centerline'])
    line = shapely.force_2d(center)
    widths = lane.get('end_widths_m') or [lane.get('width_m')]
    if widths[0] is None:
        middle = line.interpolate(.5, normalized=True)
        widths = [sum(shapely.LineString(edge).distance(middle) for edge in lane_edges(lane))]
    for fraction in (-.375, -.24, 0., .24, .375):
        offset = min(widths) * fraction
        track = shapely.offset_curve(line, offset, join_style='mitre') if offset else line
        for part in shapely.get_parts(track):
            xy = shapely.get_coordinates(shapely.segmentize(part, .75))
            lengths = np.linalg.norm(np.diff(xy,axis=0),axis=1)
            use = lengths > .002
            if not use.any():
                continue
            a, b = xy[:-1][use], xy[1:][use]
            stations = shapely.line_locate_point(center,shapely.points((a+b)/2))
            ref = shapely.get_z(shapely.line_interpolate_point(center,stations))
            extension = .001 * (b-a) / lengths[use,None]
            yield offset, a-extension, b+extension, ref


def _measure_turns(turns, driving, roads, pavement, registered, band, precision, tolerance):
    checked, findings = {}, []
    for key, junctions in turns:
        tracks = list(_turn_tracks(driving[key]))
        if not tracks:
            continue
        offsets = np.concatenate([np.full(len(a),off) for off,a,_,_ in tracks])
        starts, ends, refs = (np.concatenate([t[i] for t in tracks]) for i in (1,2,3))
        checked[key] = len(starts)
        _, changes = pavement.section_edges(starts,ends,refs,band,precision,tolerance,all_changes=True)
        if not changes:
            continue
        points = np.array([row[2] for row in changes]).reshape(-1,2)
        heights = np.array([row[3] for row in changes]).ravel()
        owners = pavement.top_meshes(points, heights, band).reshape(-1,2)
        seen = set()
        for (segment,xy,pair,z),(a,b) in zip(changes,owners):
            if min(a,b)<0:
                continue
            sides = (roads[a],roads[b])
            junction = sides[0].get('junction_id')
            matched = (a!=b and junction in junctions and sides[1].get('junction_id')==junction
                       and all(m.get('source_lane_id') in driving for m in sides))
            if not matched and key not in registered:
                continue
            if not matched:
                junction = next((m['junction_id'] for m in sides if m.get('junction_id') in junctions),min(junctions))
            location = (offsets[segment], *np.round(xy,6))
            if location in seen:
                continue
            seen.add(location)
            findings.append(dict(junction=junction,lane=key,offset_m=float(offsets[segment]),
                meshes=[m['id'] for m in sides],xy_m=xy.tolist(),section_xy_m=pair.tolist(),
                heights_m=z.tolist(),step_m=float(abs(z[1]-z[0]))))
    return checked, findings


def junction_driving_steps(lanes, roads, pavement, band, precision, tolerance, registered, previous_lanes=None, *, workers=1):
    driving = {lane['id']:lane for lane in lanes if 'passenger' in lane.get('allowed_classes',())}
    for source, assignments in (('junction_driving_lanes',registered),('junction_source_lanes',previous_lanes or {})):
        invalid = assignments.keys() - driving.keys()
        if invalid:
            examples = ', '.join(sorted(invalid)[:3])
            raise ValueError(f'{source} contains {len(invalid)} IDs outside the current passenger lanes: {examples}. '
                             'Register each turn by its source lane; keep other surfaces in the mesh inventory.')
    source_lanes = defaultdict(set)
    for mesh in roads:
        key, junction = mesh.get('source_lane_id'), mesh.get('junction_id')
        if key in driving and junction not in (None,-1,'-1'):
            source_lanes[key].add(junction)
    for assignments in (previous_lanes or {},registered):
        for key,junctions in assignments.items():
            source_lanes[key].update(junctions if isinstance(junctions,list) else [junctions])
    turns = sorted(source_lanes.items())

    def measure(group):
        return _measure_turns(group, driving, roads, pavement, registered, band, precision, tolerance)

    if workers > 1 and len(turns) > 1:
        size = max(1, (len(turns) + 4*workers - 1) // (4*workers))
        groups = (turns[start:start+size] for start in range(0, len(turns), size))
        checked, findings = {}, []
        with ThreadPoolExecutor(max_workers=min(workers, len(turns))) as pool:
            for counts, rows in pool.map(measure, groups):
                checked.update(counts)
                findings.extend(rows)
    else:
        checked, findings = measure(turns)
    assignments = {k:sorted(source_lanes[k]) for k in checked}
    registered_keys = set(registered).union(r['lane'] for r in findings)
    return dict(checked_lanes=checked,source_lanes=assignments,registered_lanes={k:assignments[k] for k in sorted(registered_keys)},
                tolerance_m=tolerance,steps=findings)


def approach_eye(key, target, distance, lines, incoming, pavement, band):
    line = lines[key]
    station = line.project(shapely.Point(target)) - distance
    travelled = {key}
    while station < 0:
        parents = [k for k in incoming[key] if k not in travelled]
        if not parents:
            return None
        key = parents[0]
        travelled.add(key)
        line = lines[key]
        station += line.length
    eye = np.asarray(line.interpolate(station).coords[0])
    ahead = np.asarray(line.interpolate(min(line.length, station + .4)).coords[0])[:2] - eye[:2]
    toward = target - eye[:2]
    if ahead @ toward <= .68 * np.linalg.norm(ahead) * np.linalg.norm(toward):
        return None
    height = pavement.heights([eye[:2]], eye[2], band, top=True)[0]
    if np.isfinite(height):
        eye[2] = height + 1.45
        return eye
    return None


def junction_views(indices, changes, pairs, roads, lanes, pavement, tris, tree, band):
    if not indices:
        return []
    lines = {l['id']:shapely.LineString(l['centerline']) for l in lanes if 'passenger' in l.get('allowed_classes',())}
    incoming = defaultdict(list)
    for l in lanes:
        if l['id'] in lines:
            for successor in l.get('successors',()):
                incoming[successor].append(l['id'])
    results = []
    for i in indices:
        row = changes[i]
        xy = np.asarray(row['peak_xy_m'])
        section = np.asarray(row['section_xy_m'])
        across = section[1] - section[0]
        side = .06 * across / np.linalg.norm(across)
        adjacent = np.stack((xy-side,xy+side))
        z = pavement.heights(adjacent, row['heights_m'], band, top=True)
        if not np.isfinite(z).all():
            continue
        target = np.r_[xy,np.mean(row['heights_m'])]
        targets = np.vstack((target,np.column_stack((adjacent,z))))
        a,b = (roads[n] for n in pairs[i])
        views = []
        for key in dict.fromkeys((row['owner'],a.get('source_lane_id'),b.get('source_lane_id'))):
            if key not in lines:
                continue
            for distance in (6.,12.):
                eye = approach_eye(key, xy, distance, lines, incoming, pavement, band)
                if eye is None:
                    continue
                direction = targets - eye
                depth = np.linalg.norm(direction,axis=1)
                direction /= depth[:,None]
                reach = float(depth.max()+25.)
                rays,_,back = surface_ray_hits(eye+reach*direction, direction, tris, tree, reach)
                first = np.full(3,np.inf)
                np.minimum.at(first,rays,reach-back)
                offset = first - depth
                if offset[0]>.7 and np.max(abs(offset[1:]))<.4:
                    views.append(dict(lane=key, eye_enu_m=eye.tolist(), target_enu_m=target.tolist(),
                                      control_points_enu_m=targets[1:].tolist(), target_distance_m=float(depth[0]),
                                      first_hit_m=float(first[0]) if np.isfinite(first[0]) else None,
                                      trace_length_m=reach))
        if views:
            results.append(dict(junction_id=a['junction_id'],meshes=[a['id'],b['id']],grade_change_index=int(i),views=views))
    return results


def driving_surface_openings(changes, lanes, roads, terrain, sidewalks, pavement, band):
    if not changes:
        return [], []
    driving = {l['id'] for l in lanes if 'passenger' in l.get('allowed_classes',())}
    sources = {}
    service_lanes = set()
    for lane in lanes:
        tags = lane.get('source_tags', {})
        classes = set(lane.get('allowed_classes', ()))
        service = (tags.get('highway') == 'service' and
                   bool(classes & {'delivery', 'truck', 'trailer', 'taxi', 'bus', 'emergency'}) and
                   tags.get('surface') not in {'unpaved', 'dirt', 'earth', 'grass', 'gravel', 'sand', 'ground'})
        if (lane.get('source') == 'osm_sumo' and not lane.get('internal') and not _has_physical_divider(tags) and
                (lane['id'] in driving or service) and lane.get('source_edge_id')):
            sources[lane['id']] = lane['source_edge_id']
            if service and lane['id'] not in driving:
                service_lanes.add(lane['id'])
    if not driving and not sources:
        return [], []
    meshes = [*roads, terrain, *sidewalks]
    if terrain.get('seam_faces'):
        meshes.append(dict(vertices=terrain['seam_vertices'], faces=terrain['seam_faces']))
    material = [mesh_triangles(m) for m in meshes if m['faces']]
    owner = np.repeat([i for i,m in enumerate(meshes) if m['faces']], [len(t) for t in material])
    tris = np.concatenate(material)
    upward = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0])[:,2] > 1e-12
    tree = shapely.STRtree(shapely.polygons(tris[:,:,:2]))
    xy = np.asarray([r['section_xy_m'] for r in changes])
    z = np.asarray([r['heights_m'] for r in changes])
    positions = xy.reshape(-1, 2)
    points, faces = tree.query(shapely.points(positions), predicate='covered_by')
    points, faces = points[upward[faces]], faces[upward[faces]]
    height = plane_z(tris[faces], positions[points])
    near = np.flatnonzero(abs(height-z.ravel()[points]) <= band)
    order = near[np.lexsort((-height[near], points[near]))]
    keys, first = np.unique(points[order], return_index=True)
    visible = np.full(len(positions), -1, dtype=int)
    visible[keys] = owner[faces[order[first]]]
    pairs = visible.reshape(-1, 2)
    source_pairs, junctions = [], set()
    for i,(a,b) in enumerate(pairs):
        if min(a,b)<0 or max(a,b)>=len(roads) or a==b:
            continue
        sa,sb = (sources.get(roads[n].get('source_lane_id')) for n in (a,b))
        if sa and sb and (sa=='-'+sb or sb=='-'+sa):
            source_pairs.append(i)
        elif (roads[a].get('junction_id') is not None and roads[a]['junction_id']==roads[b].get('junction_id') and
              roads[a].get('source_lane_id') in driving and roads[b].get('source_lane_id') in driving):
            source_pairs.append(i)
            junctions.add(i)
    if not source_pairs:
        return [], []
    across = xy[source_pairs,1] - xy[source_pairs,0]
    normal = np.column_stack((across / np.linalg.norm(across,axis=1)[:,None], np.zeros(len(across))))
    middle = np.column_stack((xy[source_pairs].mean(axis=1), z[source_pairs].mean(axis=1)))
    reach = .01
    hits,_,_ = surface_ray_hits(middle+reach/2*normal, normal, tris, tree, reach)
    open_sections = np.ones(len(source_pairs), dtype=bool)
    open_sections[hits] = False
    grouped = defaultdict(list)
    open_junctions = []
    for i in np.asarray(source_pairs)[open_sections]:
        if i in junctions:
            open_junctions.append(int(i))
        else:
            grouped[tuple(sorted(pairs[i]))].append(int(i))
    results = []
    for (a,b), indices in grouped.items():
        peak = max(indices, key=lambda i: changes[i]['peak_step_m'])
        names = sorted((roads[a]['id'],roads[b]['id']))
        results.append(dict(id='/'.join(names), source_edge_id=sources[roads[a]['source_lane_id']].lstrip('-'),
                            meshes=names, grade_change_indices=indices,
                            source_use='service_access' if roads[a]['source_lane_id'] in service_lanes else 'passenger_road',
                            peak_step_m=changes[peak]['peak_step_m'], sample_xy_m=changes[peak]['peak_xy_m']))
    return results, junction_views(open_junctions, changes, pairs, roads, lanes, pavement, tris, tree, band)
