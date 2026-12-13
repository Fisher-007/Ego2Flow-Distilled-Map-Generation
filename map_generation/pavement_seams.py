"""Trace gaps between adjacent lanes to the pavement edges."""
from collections import defaultdict
from math import dist

import numpy as np
import shapely
from shapely.ops import substring

from .av2_surfaces import surveyed_boundary_mesh as _observed_floor
from .pavement_opening import opening_plan_measurements
from .roadside_profiles import cross_section_xy, lane_edges
from .surface_audit import TopSurface, road_domains


def _av2_origin(lane):
    return lane.get('source') == 'av2' or lane.get('original_source') == 'av2'


def _registered_osm_way(ways, way_id, lanes):
    origins = [str(lane.get('edge_id', '')).lstrip('-').split('#')[0] for lane in lanes]
    if way_id not in ways or any('osm:way:' + origin != way_id for origin in origins):
        raise ValueError(f'Both registered flanks must belong to the selected original OSM way: {way_id}')
    way = ways[way_id]
    if any(way['tags'].get(k, 'no') not in ('no', 'none', '0')
           for k in ('median', 'divider', 'separation', 'barrier', 'dual_carriageway')):
        raise ValueError(f'Review the tagged road separation before joining its pavement: {way_id}')
    return way


def _same_carriageway_edge(lane, neighbor, side, way):
    edge = lane['edge_id']
    indices = []
    for part in (lane, neighbor):
        origin, _, index = str(part.get('source_lane_id', '')).rpartition('_')
        if (part.get('source') != 'osm_sumo' or part.get('internal')
                or part.get('edge_id') != edge or origin != edge or not index.isdecimal()):
            raise ValueError('Select two original lanes on one directed external SUMO edge')
        indices.append(int(index))
    if indices[1] - indices[0] != (1 if side == 'left' else -1):
        raise ValueError('Select the immediately adjacent source lane on the registered side')
    modes = [part.get('allowed_classes', ()) for part in (lane, neighbor)]
    motor = [i for i, allowed in enumerate(modes) if 'passenger' in allowed]
    if len(motor) != 2:
        if len(motor) != 1 or 'bicycle' not in modes[1 - motor[0]]:
            raise ValueError('Select two motor lanes or a source-mapped cycle lane beside a motor lane')
        cycle_on_right = indices[1 - motor[0]] < indices[motor[0]]
        source_side = 'right' if cycle_on_right != edge.startswith('-') else 'left'
        key = 'cycleway:' + source_side
        tags = way['tags']
        if tags.get(key, tags.get('cycleway:both')) != 'lane':
            raise ValueError('The original OSM way must identify the on-road cycle lane on the selected side')
        inward = 'left' if source_side == 'right' else 'right'
        separation = [tags.get(prefix + suffix)
                      for prefix in ('cycleway:both', key)
                      for suffix in (':separation', ':separation:' + inward)]
        if any(value not in (None, 'none', 'no', 'line', 'painted', 'dashed_line', 'solid_line') for value in separation):
            raise ValueError('Inspect the source separation between the cycle lane and motor traffic')
    return shapely.LineString(lane_edges(neighbor)[side == 'left'])


def _shared_cycle_boundary(lane, neighbor, side):
    opposite = 'left' if side == 'right' else 'right'
    pair = (lane, neighbor)
    if not all(_av2_origin(l) for l in pair) or {l.get('lane_type') for l in pair} != {'VEHICLE', 'BIKE'}:
        return False
    if lane.get(side+'_neighbor') != neighbor['id'] or neighbor.get(opposite+'_neighbor') != lane['id']:
        return False
    mark = lane.get(side+'_mark_type')
    if mark not in ('DASHED_WHITE', 'SOLID_WHITE') or mark != neighbor.get(opposite+'_mark_type'):
        return False
    a, b = lane.get(side+'_boundary'), neighbor.get(opposite+'_boundary')
    return bool(a and b and shapely.LineString(a).equals(shapely.LineString(b)))


def _onroad_cycle_neighbors(scene):
    ways = {r['id']:r for r in scene.get('roads', ()) if r.get('source') == 'osm'}
    edges = defaultdict(lambda: defaultdict(list))
    for lane in scene['fusion_map']['lanes']:
        if lane.get('source') != 'osm_sumo' or lane.get('internal'):
            continue
        edge, _, index = str(lane.get('source_lane_id', '')).rpartition('_')
        if edge == lane.get('edge_id') and index.isdecimal():
            edges[edge][int(index)].append(lane)
    for edge_id, parts in edges.items():
        way_id = 'osm:way:' + edge_id.lstrip('-').split('#')[0]
        if way_id not in ways:
            continue
        cycling = [(i,l) for i,group in parts.items() for l in group
                   if 'bicycle' in l.get('allowed_classes', ()) and 'passenger' not in l['allowed_classes']]
        for index, bike in cycling:
            neighbors = [(side,m) for side,i in [('right',index+1), ('left',index-1)]
                         for m in parts.get(i, ()) if 'passenger' in m.get('allowed_classes', ())]
            for side, motor in neighbors:
                if bike.get('source_tags',{}).get('layer','0') != motor.get('source_tags',{}).get('layer','0'):
                    continue
                try:
                    way = _registered_osm_way(ways, way_id, (motor, bike))
                    cycle_edge = _same_carriageway_edge(motor, bike, side, way)
                except ValueError:
                    continue
                yield way_id, motor, bike, side, cycle_edge


def coarse_cycle_pavement_profiles(scene, spacing_m=2., level_change_m=.06, edge_distance_m=.225):
    checked, findings = 0, []
    for way_id, motor, bike, side, cycle_edge in _onroad_cycle_neighbors(scene):
        motor_edge = shapely.LineString(lane_edges(motor)[side=='right'])
        if cycle_edge.is_empty or motor_edge.is_empty:
            continue
        limits = [motor_edge.project(shapely.Point(cycle_edge.coords[j])) for j in (0,-1)]
        if limits[1] <= limits[0]:
            continue
        stations = np.r_[np.arange(*limits, spacing_m), limits[1]]
        motor_points = shapely.line_interpolate_point(motor_edge, stations)
        cycle_stations = shapely.line_locate_point(cycle_edge, motor_points)
        cycle_points = shapely.line_interpolate_point(cycle_edge, cycle_stations)
        dz = shapely.get_z(cycle_points) - shapely.get_z(motor_points)
        adjacent_points = (shapely.distance(motor_points,cycle_points) <= edge_distance_m) & np.isfinite(dz)
        if not adjacent_points.any():
            continue
        checked += 1
        failed = np.flatnonzero(adjacent_points & (abs(dz) > level_change_m))
        if not len(failed):
            continue
        intervals = []
        for block in np.split(failed, np.flatnonzero(np.diff(failed)>1)+1):
            peak = block[np.argmax(abs(dz[block]))]
            intervals.append(dict(station_range_m=stations[block[[0,-1]]].tolist(),
                                  sample_count=len(block),peak_xy_m=list(motor_points[peak].coords[0][:2]),
                                  motor_z_m=float(shapely.get_z(motor_points[peak])),
                                  cycle_z_m=float(shapely.get_z(cycle_points[peak])),
                                  peak_signed_difference_m=float(dz[peak])))
        findings.append(dict(source_way_id=way_id,owner=motor['id'],side=side,neighbor=bike['id'],
                             adjacent_samples=int(adjacent_points.sum()),intervals=intervals))
    return dict(checked_pairs=checked,spacing_m=spacing_m,maximum_plan_distance_m=edge_distance_m,
                reported_height_change_m=level_change_m,pairs_with_height_changes=findings)


def _cycle_border(lane, neighbor, side, originals, families, bounds, width):
    pair = (lane, neighbor)
    source_pair = [originals.get(part.get('source_lane_id'), part) for part in pair]
    if not all(_av2_origin(part) for part in pair) or not _shared_cycle_boundary(*source_pair, side):
        raise ValueError('Select the common painted AV2 cycle-lane boundary and its surveyed drivable ground')
    edge = shapely.LineString(source_pair[0][side+'_boundary'])
    sections = [families.get(part.get('source_lane_id'), [part]) for part in pair]
    family_ids = [{part['id'] for part in group} for group in sections]
    layer = lane.get('source_tags', {}).get('layer', '0')
    sides = (side, 'left' if side == 'right' else 'right')
    members, domains = [], []
    common = edge
    for i, group in enumerate(sections):
        lane_type = source_pair[i]['lane_type']
        vehicle = 'bicycle' if lane_type == 'BIKE' else 'passenger'
        eligible = [part for part in group if part.get('lane_type') == lane_type
                    and vehicle in part.get('allowed_classes', (vehicle,))
                    and part.get(sides[i]+'_neighbor') in family_ids[1-i]
                    and part.get('source_tags', {}).get('layer', '0') == layer]
        footprints = road_domains(eligible, bounds)
        domain = shapely.union_all(list(footprints.values()))
        domains.append(domain)
        members.extend((key, sides[i]) for key in footprints)
        common = common.intersection(domain.buffer(.02))
    spans = [p for p in shapely.get_parts(common) if p.geom_type == 'LineString' and p.length > 0]
    usable = shapely.union_all(spans).buffer(width, cap_style='flat')
    return edge, domains, members, usable


def _receiving_sections(owner, receiver, side, rows, family, bounds, height_band, road):
    domain = road_domains([receiver], bounds).get(receiver['id'], shapely.Polygon())
    if owner.get(side+'_neighbor') != receiver['id'] or len(family) < 2 or not rows:
        return domain, {}
    sections = [lane for lane in family if 'passenger' in lane.get('allowed_classes', [])
                and lane.get('source_tags', {}).get('layer', '0') == receiver.get('source_tags', {}).get('layer', '0')]
    domains = road_domains(sections, bounds)
    axes = {lane['id']: shapely.LineString(lane['centerline']) for lane in sections}
    edge = shapely.LineString(lane_edges(owner)[side == 'right'])
    stations = np.asarray([r['station_m'] for r in rows])
    cross = cross_section_xy(edge, stations, side, .075)
    outward = cross[:, 2] - cross[:, 0]
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    centers = np.asarray([r['location_xy_m'] for r in rows])
    offsets = np.asarray([r['width_m']*.5 + .002 for r in rows])
    probes = centers[:, None] + (offsets[:, None] + np.linspace(0., .075, 4))[:, :, None]*outward[:, None]
    ref = np.repeat([r['reference_z_m'] for r in rows], probes.shape[1])
    support = road.heights(probes.reshape(-1, 2), ref, height_band, top=True).reshape(probes.shape[:2])
    resolved = {}
    for row, bank, surface in zip(rows, shapely.points(probes), support):
        for point, z in zip(bank, surface):
            if not np.isfinite(z):
                break
            hits = [key for key, part in domains.items() if part.covers(point)
                    and abs(axes[key].interpolate(axes[key].project(point)).z-z) <= height_band]
            if hits:
                if len(hits) == 1 and hits[0] != receiver['id']:
                    resolved[row['id']] = hits[0]
                break
    return shapely.union_all([domain, *(domains[key] for key in set(resolved.values()))]), resolved


def match_reviewed_seam_sites(rows, sites, plan_tolerance_m, level_tolerance_m):
    lane_sides = defaultdict(list)
    for row in rows:
        lane_sides[row['owner'], row['side']].append(row)
    matches = []
    for site in sites:
        candidates = []
        for row in lane_sides[site['owner'], site['side']]:
            station = row.get('original_station_m', row['station_m'])
            if (abs(station - site['station_m']) <= plan_tolerance_m
                    and dist(row['location_xy_m'], site['location_xy_m']) <= plan_tolerance_m
                    and row['reference_z_m'] is not None and site['reference_z_m'] is not None
                    and abs(row['reference_z_m'] - site['reference_z_m']) <= level_tolerance_m):
                candidates.append(row['id'])
        matches.append(dict(source_id=site['id'], owner=site['owner'], side=site['side'],
                            station_m=site['station_m'], location_xy_m=site['location_xy_m'],
                            reference_z_m=site['reference_z_m'], candidates=candidates,
                            current_id=candidates[0] if len(candidates) == 1 else None))
    return matches


def trace_lane_seams(scene, meshes, geometry, selections):
    lanes = {row['id']: row for row in scene['fusion_map']['lanes']}
    bounds = shapely.box(*geometry['bounds_xy_m'])
    observed = {a['id']: a for a in scene.get('assets', []) if a.get('kind') == 'drivable_area' and a.get('source') == 'av2'}
    observed_ids = list(observed)
    source = [shapely.make_valid(shapely.Polygon(np.asarray(a['boundary'])[:,:2])) for a in observed.values()]
    source_tree = shapely.STRtree(source)
    floors = {}
    ways = {way['id']:way for way in scene.get('roads', []) if way.get('source')=='osm'}
    road = TopSurface(meshes)
    seams = defaultdict(list)
    for row in geometry['pavement_seams']:
        seams[row['owner'], row['side']].append(row)
    families = defaultdict(list)
    for lane in lanes.values():
        if _av2_origin(lane) and lane.get('source_lane_id') is not None:
            families[lane['source_lane_id']].append(lane)
    originals = {lane['source_lane_id']: lane for lane in scene.get('lanes', [])
                 if _av2_origin(lane) and lane.get('source_lane_id') is not None}
    height_band = geometry['level_tolerance_m']
    grade_tolerance = geometry['road_step_tolerance_m']
    output, reports = [], []
    for rule in selections:
        key, side = rule['owner'], rule['side']
        lane = lanes[key]
        neighbor_id = rule.get('neighbor') or lane.get(side+'_neighbor')
        if side not in ('left', 'right') or not rule.get('evidence') or neighbor_id in (None,key):
            raise ValueError('A pavement seam needs two documented neighboring vehicle lanes and its side')
        if neighbor_id not in lanes:
            raise ValueError('Select the current receiving lane at the measured source edge: '+neighbor_id)
        neighbor = lanes[neighbor_id]
        cycle_border = rule.get('shared_cycle_lane_pavement', False)
        service_mode = rule.get('service_pavement_mode')
        same_direction = rule.get('same_direction_pavement', False)
        way_id = rule.get('source_way_id')
        registration = rule.get('registered_sites', rule.get('registered_ids'))
        if same_direction and (cycle_border or service_mode or not way_id
                               or not registration or not rule.get('station_range_m')):
            raise ValueError('A same-direction carriageway repair needs a source way, findings and station range')
        service_way = None
        if service_mode:
            service_way = _registered_osm_way(ways, way_id, (lane, neighbor))
            if (service_way['tags'].get('highway') != 'service' or service_mode not in ('bicycle', 'delivery')
                    or any(service_mode not in l.get('allowed_classes', []) for l in (lane, neighbor))):
                raise ValueError('Select a service road with the same permitted mode on both flanks')
            if not registration or not rule.get('station_range_m'):
                raise ValueError('Select the measured service-road openings and their street interval')
        if not (cycle_border or service_mode or same_direction) and any('passenger' not in l.get('allowed_classes', []) for l in (lane,neighbor)):
            raise ValueError('Vehicle pavement requires two passenger lanes: '+key)
        if lane.get('source_tags',{}).get('layer','0') != neighbor.get('source_tags',{}).get('layer','0'):
            raise ValueError('The selected roads belong to different levels: '+key)
        width = rule.get('maximum_gap_m',.225)
        if width <= 0:
            raise ValueError('The maximum transverse gap must be positive')
        if cycle_border:
            if not rule.get('source_drivable_ids'):
                raise ValueError('Select the surveyed drivable ground on the common painted AV2 cycle-lane boundary')
            edge, (first, second), members, strip = _cycle_border(lane, neighbor, side, originals, families, bounds, width)
            rows = [dict(r, original_station_m=r['station_m'], station_m=edge.project(shapely.Point(r['location_xy_m'])))
                    for member in members for r in seams[member]]
            resolved = {}
        else:
            edge = shapely.LineString(lane_edges(lane)[side=='right'])
            strip = edge.buffer(width,cap_style='flat')
            rows = seams[key, side]
            if same_direction:
                way = _registered_osm_way(ways, way_id, (lane, neighbor))
                receiving_edge = _same_carriageway_edge(lane, neighbor, side, way)
                opposite = 'right' if side=='left' else 'left'
                rows = [dict(r, original_station_m=r['station_m'], station_m=edge.project(shapely.Point(r['location_xy_m'])))
                        for pair in ((key, side), (neighbor_id, opposite)) for r in seams[pair]]
        if 'station_range_m' in rule:
            lo, hi = rule['station_range_m']
            rows = [r for r in rows if lo <= r['station_m'] <= hi]
        site_matches = []
        if 'registered_sites' in rule:
            site_matches = match_reviewed_seam_sites(rows, rule['registered_sites'],
                                                     geometry.get('plan_tolerance_m', .02), height_band)
            selected_ids = {match['current_id'] for match in site_matches if match['current_id'] is not None}
            rows = [r for r in rows if r['id'] in selected_ids]
        elif 'registered_ids' in rule:
            selected_ids = set(rule['registered_ids'])
            rows = [r for r in rows if r['id'] in selected_ids]
        if not cycle_border:
            first = road_domains([lane], bounds)[key]
            family = families.get(neighbor.get('source_lane_id'), []) if _av2_origin(neighbor) else []
            second, resolved = _receiving_sections(lane, neighbor, side, rows, family, bounds, height_band, road)
        near_both = first.buffer(width).intersection(second.buffer(width))
        allowed = first.union(second)
        area_ids = rule.get('source_drivable_ids', [])
        surveyed_join = _av2_origin(lane) or _av2_origin(neighbor)
        if area_ids or (surveyed_join and not way_id):
            if not area_ids:
                area_ids = [observed_ids[i] for i in source_tree.query(strip, predicate='intersects')]
            if any(area not in observed for area in area_ids):
                raise ValueError('Select an original AV2 drivable area present in the scene: '+key)
            for area in area_ids:
                if area not in floors:
                    floors[area] = TopSurface([_observed_floor(observed[area])])
            allowed = shapely.union_all([floors[area].footprint(strip, edge, height_band) for area in area_ids])
        if same_direction:
            shared = near_both.intersection(receiving_edge.buffer(width, cap_style='flat'))
            allowed = allowed.intersection(shared) if area_ids else shared
        elif service_way is not None or (way_id and not area_ids):
            way = service_way or _registered_osm_way(ways, way_id, (lane, neighbor))
            axis = shapely.LineString(np.asarray(way['reference_line'],dtype=float)[:,:2])
            along_way = near_both.intersection(axis.buffer(width,cap_style='flat'))
            allowed = allowed.intersection(along_way) if area_ids else along_way
        scope = strip.intersection(near_both).intersection(allowed)
        if 'station_range_m' in rule:
            scope = scope.intersection(substring(edge,lo,hi).buffer(width,cap_style='flat'))
        report = dict(owner=key, side=side, neighbor=neighbor_id, seeds=len(rows), openings=[], held=[])
        if site_matches:
            report['registered_sites'] = site_matches
            report['held'].extend(dict(source_id=m['source_id'], reason='no unique current seam at the reviewed site',
                                       candidates=m['candidates']) for m in site_matches if m['current_id'] is None)
        if cycle_border:
            report['released_border_sections'] = [part for part, _ in members]
        if service_mode:
            report.update(source_way_id=way_id, service_pavement_mode=service_mode)
        if same_direction:
            report.update(source_way_id=way_id, same_direction_pavement=True)
        if resolved:
            report['receiving_sections'] = resolved
        reports.append(report)
        if scope.is_empty or not rows:
            report['held'].extend(dict(id=r['id'], reason='no shared same-floor source extent in the reviewed interval')
                                  for r in rows)
            continue
        footprint = road.footprint(scope,edge,height_band,grid_size=1e-8)
        missing = shapely.get_parts(scope.difference(footprint))
        polygons = missing[(shapely.get_type_id(missing)==3) & (shapely.area(missing)>1e-9)]
        tree = shapely.STRtree(polygons)
        points = shapely.points([r['location_xy_m'] for r in rows])
        seed,part = tree.query(points,predicate='covered_by')
        inside = set(seed)
        report['held'].extend(dict(id=r['id'],reason='outside uncovered source pavement')
                              for i,r in enumerate(rows) if i not in inside)
        for index in np.unique(part):
            ids = seed[part==index]
            region = polygons[index]
            selected = [rows[i] for i in ids]
            original = [r['id'] for r in selected]
            stations = np.asarray([r['station_m'] for r in selected])
            xy = cross_section_xy(edge,stations,side,.075)
            tangent = xy[:,2]-xy[:,0]
            tangent /= np.linalg.norm(tangent,axis=1)[:,None]
            probe_directions = tangent
            if cycle_border or same_direction:
                probe_directions = []
                for r in selected:
                    measured_edge = shapely.LineString(lane_edges(lanes[r['owner']])[r['side']=='right'])
                    cross = cross_section_xy(measured_edge,np.array([r['original_station_m']]),r['side'],.075)[0]
                    probe_directions.append(cross[-1]-cross[0])
            dimensions = opening_plan_measurements(region, scope, selected, probe_directions)
            if not region.buffer(-width/2).is_empty:
                report['held'].append(dict(ids=original,reason='opening widens beyond the reviewed seam',
                                           plan_measurements=dimensions))
                continue
            center = np.asarray([r['location_xy_m'] for r in selected])
            bank_probe_m = .002
            half = np.asarray([r['width_m']/2+bank_probe_m for r in selected])
            if same_direction:
                tangent = np.asarray(probe_directions)
                tangent = tangent / np.linalg.norm(tangent, axis=1)[:,None]
            flank = center[:,None]+half[:,None,None]*np.array([-1.,1.])[None,:,None]*tangent[:,None]
            ref = np.asarray([r['reference_z_m'] for r in selected])
            z = road.heights(flank.reshape(-1,2),np.repeat(ref,2),height_band,top=True).reshape(-1,2)
            parent = road.top_meshes(flank.reshape(-1,2),np.repeat(ref,2),height_band).reshape(-1,2)
            banks = [dict(id=r['id'],xy_m=xy.tolist(),heights_m=[float(v) if np.isfinite(v) else None for v in heights],
                          meshes=[meshes[j]['id'] if j >= 0 else None for j in parts])
                     for r,xy,heights,parts in zip(selected,flank,z,parent)]
            if not np.isfinite(z).all() or (abs(z[:,0]-z[:,1])>grade_tolerance).any():
                sample_xy = np.stack((flank[:, 0], center, flank[:, 1]), axis=1).reshape(-1, 2)
                for area in area_ids:
                    surveyed_z = floors[area].heights(sample_xy, np.repeat(ref, 3), height_band).reshape(-1, 3)
                    for bank, native_pair, observed_triplet in zip(banks, z, surveyed_z):
                        if np.isfinite(native_pair).all() and np.isfinite(observed_triplet).all():
                            bank.setdefault('av2_cross_sections', []).append(dict(
                                drivable_id=area, heights_m=observed_triplet.tolist(),
                                surveyed_rise_m=float(observed_triplet[2]-observed_triplet[0]),
                                native_rise_m=float(native_pair[1]-native_pair[0])))
                report['held'].append(dict(ids=original,reason='neighboring asphalt needs a grade or floor review',
                                           polygon_xy_m=shapely.get_coordinates(region.exterior).tolist(),
                                           holes_xy_m=[shapely.get_coordinates(ring).tolist() for ring in region.interiors],
                                           banks=banks, plan_measurements=dimensions))
                continue
            if same_direction:
                materials = [meshes[j].get('material') if j >= 0 else None for j in np.unique(parent)]
                if not isinstance(materials[0], str) or not materials[0] or any(m != materials[0] for m in materials):
                    report['held'].append(dict(ids=original, reason='adjoining pavement materials need source review',
                                               banks=banks, plan_measurements=dimensions))
                    continue
            rim = shapely.get_coordinates(region.boundary)
            line_ref = shapely.get_z(shapely.line_interpolate_point(edge,
                            shapely.line_locate_point(edge,shapely.points(rim))))
            rim_z = road.heights(rim,line_ref,height_band,top=True)
            levels = np.r_[z.ravel(),rim_z[np.isfinite(rim_z)]]
            bottom,top = float(levels.min()-grade_tolerance),float(levels.max()+grade_tolerance)
            record = dict(id=original[0],evidence=rule['evidence'],reference_z_m=(bottom+top)/2,
                          height_band_m=(top-bottom)/2,
                          pavement_grade=dict(line_xyz_m=list(edge.coords), height_band_m=height_band,
                                              bank_probe_m=bank_probe_m),
                          polygon_xy_m=shapely.get_coordinates(region.exterior).tolist(),
                          holes_xy_m=[shapely.get_coordinates(r).tolist() for r in region.interiors])
            if cycle_border or service_mode or same_direction:
                record['surface_only'] = True
            if same_direction:
                record['pavement_material'] = materials[0]
            output.append(record)
            report['openings'].append(dict(gap=original[0],registered_ids=original,area_m2=region.area,
                                            banks=banks, plan_measurements=dimensions,
                                            maximum_measured_width_m=max(r['width_m'] for r in selected),
                                            maximum_flank_height_difference_m=float(abs(z[:,0]-z[:,1]).max())))
    return output,reports
