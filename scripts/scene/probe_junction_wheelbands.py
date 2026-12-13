"""Measure suspected steps on the registered lane and road level in a loaded CARLA map."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import orjson
from shapely import LineString, Point

from map_generation.native_surface_rays import PAVED, SUPPORT, exposed_support
from scripts.scene.transfer_native_signals import _station


def read(path):
    return orjson.loads(Path(path).read_bytes())


def source_waypoints(native, intervals, lane, xy):
    axis = LineString(lane['centerline'])
    station = axis.project(Point(xy))
    bindings = []
    for span in intervals:
        lo, hi = sorted((span['source_s_start_m'], span['source_s_end_m']))
        if not lo - .02 <= station <= hi + .02:
            continue
        road_s = _station(span, station, source_to_road=True)
        wp = native.get_waypoint_xodr(int(span['road_id']), int(span['lane_id']), road_s)
        if wp is None:
            continue
        pose = wp.transform
        forward = pose.get_forward_vector()
        direction = np.array([forward.x, -forward.y])
        direction /= np.linalg.norm(direction)
        delta = xy - [pose.location.x, -pose.location.y]
        bindings.append(dict(road=wp.road_id, lane=wp.lane_id, station_m=wp.s, native_z_m=pose.location.z,
                             signed_offset_m=float(delta @ [-direction[1], direction[0]]),
                             longitudinal_error_m=float(delta @ direction),
                             width_m=wp.lane_width, kind=str(wp.lane_type)))
    return bindings


def wheel_profile(center, direction, threshold, support):
    def sample(offset):
        return support(center + direction * offset)

    offsets = (-.075, -.04, -.02, 0., .02, .04, .075)
    sweep = [(s, sample(s)) for s in offsets]
    steps = []
    for (start, left), (end, right) in zip(sweep, sweep[1:]):
        if left is None or right is None or abs(right[1] - left[1]) <= threshold:
            continue
        count = int(np.ceil((end - start) / .005))
        fine = [(s, sample(s)) for s in np.linspace(start, end, count + 1)]
        for (lo, a), (hi, b) in zip(fine, fine[1:]):
            if a is None or b is None or abs(b[1] - a[1]) <= threshold:
                continue
            points = center + np.outer([lo, hi], direction)
            steps.append(dict(offsets_m=[lo, hi], xy_enu_m=points.tolist(), support=[a, b],
                              difference_m=abs(b[1] - a[1])))
    return sweep, steps


def waypoint_profile(waypoint, lateral_limits, spacing, first_surface):
    pose = waypoint.transform
    p = pose.location
    forward = pose.get_forward_vector()
    left = np.array([forward.y, forward.x], dtype=float)
    left /= np.linalg.norm(left)
    low, high = lateral_limits if lateral_limits is not None else (-waypoint.lane_width / 2, waypoint.lane_width / 2)
    if not low <= 0 <= high or spacing <= 0:
        raise ValueError('The measured interval must contain the lane center and use positive spacing')
    offsets = np.r_[np.linspace(low, 0., int(np.ceil(-low/spacing)) + 1)[:-1],
                    np.linspace(0., high, int(np.ceil(high/spacing)) + 1)]
    center = np.array([p.x, -p.y])
    samples = []
    center_gap = None
    for offset in offsets:
        xy = center + offset * left
        hit = first_surface(xy, p.z)
        rise_per_m = None
        if samples and hit and samples[-1]['first_surface']:
            previous = samples[-1]
            rise_per_m = (hit[1] - previous['first_surface'][1]) / (offset - previous['lateral_m'])
        if offset == 0 and hit:
            center_gap = p.z - hit[1]
        samples.append(dict(lateral_m=float(offset), xy_enu_m=xy.tolist(), first_surface=hit,
                            rise_per_m_from_previous=rise_per_m))
    return dict(native_xyz_enu_m=[p.x, -p.y, p.z], native_s_m=waypoint.s, lane_type=str(waypoint.lane_type),
                lane_width_m=waypoint.lane_width, navigation_minus_first_surface_m=center_gap, samples=samples)


def travel_grades(rows):
    previous = {}
    segments = []
    for index, row in enumerate(rows):
        name = row['site'].get('travel_path')
        if not name:
            continue
        start = previous.get(name)
        previous[name] = index
        if start is None:
            continue
        segment = dict(path=name, from_row=start, to_row=index, tracks=[])
        segments.append(segment)
        profiles = [rows[start]['profile'], row['profile']]
        if any(profile is None for profile in profiles):
            continue
        ends = []
        for profile in profiles:
            samples = profile['samples']
            center = next(s for s in samples if s['lateral_m'] == 0.)
            ends.append((samples[0], center, samples[-1]))
        for side, a, b in zip(('right', 'center', 'left'), *ends):
            distance = float(np.linalg.norm(np.subtract(b['xy_enu_m'], a['xy_enu_m'])))
            rise = None
            if a['first_surface'] and b['first_surface']:
                rise = b['first_surface'][1] - a['first_surface'][1]
            segment['tracks'].append(dict(position=side, distance_xy_m=distance, rise_m=rise,
                                         grade=rise/distance if rise is not None and distance else None))
    return segments


def measured_sections(geometry, section_kind):
    if section_kind == 'lane-edge':
        for row in geometry['road_steps']:
            yield dict(row, lane=row['owner'], xy_m=row['location_xy_m'],
                       section_xy_m=row['xy'], step_m=abs(row['rise_m']))
    else:
        yield from geometry['junction_driving']['steps']


def prepare_sections(geometry, mapping, native, threshold, routes, route_only, section_kind='junction'):
    scene = read(geometry['inputs']['scene'])
    lanes = {lane['id']: lane for lane in scene['fusion_map']['lanes']}
    counts = Counter()
    sections = []
    for raw in measured_sections(geometry, section_kind):
        if raw['step_m'] <= threshold:
            continue
        counts['original_candidates'] += 1
        lane = lanes[raw['lane']]
        spans = mapping.get(lane['id'], ())
        if route_only and not any((s['road_id'], s['lane_id']) in routes for s in spans):
            continue
        xy = np.array(raw['xy_m'])
        bindings = source_waypoints(native, spans, lane, xy)
        legal = [r for r in bindings if r['kind'] == 'Driving'
                 and abs(r['signed_offset_m']) <= r['width_m']/2 and abs(r['longitudinal_error_m']) <= .4]
        if not legal:
            counts['outside_registered_driving_interval'] += 1
            continue
        scenes = sorted({name for r in legal for lo, hi, name in routes.get((r['road'], r['lane']), ())
                         if lo - .2 <= r['station_m'] <= hi + .2})
        if route_only and not scenes:
            continue
        axis = LineString(lane['centerline'])
        source_z = axis.interpolate(axis.project(Point(xy))).z
        reference = min(legal, key=lambda r: abs(r['native_z_m'] - source_z))['native_z_m']
        a, b = np.asarray(raw['section_xy_m'])
        direction = (b - a) / np.linalg.norm(b - a)
        sections.append((dict(raw=raw, legal=legal, source_z_m=source_z, reference_m=reference,
                              scenes=scenes), xy, direction))
    return sections, counts


def measure(geometry_path, mapping_path, host, port, map_name, episode, threshold,
            routes, route_only, workers, section_kind='junction', waypoints_path=None, across_spacing=.15):
    import carla

    def connect():
        client = carla.Client(host, port, 1)
        client.set_timeout(90)
        return client

    client = connect()
    world = client.get_world()
    native = world.get_map()
    if native.name.rsplit('/', 1)[-1] != map_name.rsplit('/', 1)[-1]:
        raise ValueError(f'Expected {map_name}, loaded {native.name}')
    if episode is not None and episode != world.id:
        raise ValueError(f'Expected CARLA episode {episode}, loaded {world.id}')
    episode = world.id
    if waypoints_path is not None:
        down = carla.Vector3D(z=-1)
        rows = []
        for site in read(waypoints_path):
            road, lane = site['road_id'], site['lane_id']
            waypoint = native.get_waypoint_xodr(road, lane, site['station_m'])
            row = dict(site=site, profile=None)
            if waypoint is not None and (waypoint.road_id, waypoint.lane_id) == (road, lane):
                band = site.get('height_band_m', 1.)
                if band <= 0:
                    raise ValueError('Supply a positive vertical measurement band for the registered level')
                def first_surface(xy, z):
                    origin = carla.Location(x=float(xy[0]), y=float(-xy[1]), z=z+band)
                    hit = world.project_point(origin, down, 2*band)
                    return (str(hit.label).split('.')[-1], hit.location.z) if hit else None
                row['profile'] = waypoint_profile(waypoint, site.get('lateral_limits_m'), across_spacing, first_surface)
            rows.append(row)
        if client.get_world().id != episode:
            raise ValueError('Map changed during registered lane measurements')
        counts = dict(registered=len(rows), located=sum(r['profile'] is not None for r in rows))
        return dict(world=episode, map=native.name, registered_waypoints=str(waypoints_path),
                    across_spacing_m=across_spacing, counts=counts, rows=rows, travel_grades=travel_grades(rows))
    geometry = read(geometry_path)
    if threshold is None:
        threshold = (geometry['road_step_tolerance_m'] if section_kind == 'lane-edge'
                     else geometry['junction_driving']['tolerance_m'])
    if threshold <= 0 or workers < 1:
        raise ValueError('Supply a positive height threshold and client count')
    sections, counts = prepare_sections(geometry, read(mapping_path)['lane_to_road_intervals'],
                                        native, threshold, routes, route_only, section_kind)
    print(f'{native.name} episode {episode}, {len(sections)} registered wheel sections', flush=True)

    def batch(group):
        local_client = connect()
        local_world = local_client.get_world()
        if local_world.id != episode:
            raise ValueError('Map changed before measuring this group')
        cache = {}
        covered = {}
        down = carla.Vector3D(z=-1)

        def support(xy, reference, examined):
            x, y = xy
            key = round(x, 6), round(y, 6), round(reference, 3)
            if key not in cache:
                high = carla.Location(x=x, y=-y, z=reference + 1.3)
                low = carla.Location(x=x, y=-y, z=reference - 1.5)
                hits = [(str(h.label).split('.')[-1], h.location.z) for h in local_world.cast_ray(high, low)]
                cache[key], evidence = exposed_support(local_world, high, low, down, hits)
                if evidence is not None:
                    covered[key] = dict(xy_enu_m=[x, y], **evidence)
            if key in covered:
                examined[key] = covered[key]
            return cache[key]

        result = []
        for row, center, direction in group:
            examined = {}
            sweep, steps = wheel_profile(center, direction, threshold, lambda xy:support(xy, row['reference_m'], examined))
            kind = 'no_measured_step'
            if any(all(h[0] in PAVED for h in step['support']) for step in steps):
                kind = 'paved_step'
            elif any(not h['blocking'] or h['blocking'][0] not in SUPPORT for h in examined.values()):
                kind = 'requires_surface_attribution'
            elif steps:
                kind = 'other_support_step'
            elif any(hit is None for _, hit in sweep):
                kind = 'missing_support_in_profile'
            result.append(dict(row, sweep=sweep, sharp=steps, result=kind,
                               **({'blocking_checks': list(examined.values())} if examined else {})))
        return result, set(cache)

    rows, verticals = [], set()
    groups = (sections[n:n+160] for n in range(0, len(sections), 160))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for values, points in pool.map(batch, groups):
            rows.extend(values)
            verticals.update(points)
    if client.get_world().id != episode:
        raise ValueError('Map changed during wheel measurements')
    counts.update(r['result'] for r in rows)
    return dict(world=episode, map=native.name, threshold_m=threshold, public_only=route_only, section_kind=section_kind,
                measured_width_m=.15, dense_spacing_max_m=.005, unique_verticals=len(verticals),
                counts=counts, turns=str(geometry_path), mapping=str(mapping_path), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--source-mapping', type=Path)
    parser.add_argument('--registered-waypoints', type=Path,
                        help='Measure the actual lane center and transverse profile at listed road_id/lane_id/station_m sites')
    parser.add_argument('--across-spacing-m', type=float, default=.15, help='Maximum spacing across a registered waypoint')
    parser.add_argument('--map', required=True, dest='map_name')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=2000, type=int)
    parser.add_argument('--world-id', type=int)
    parser.add_argument('--section-kind', choices=['junction','lane-edge'], default='junction',
                        help='Use the measured passenger turns or the boundaries of adjoining lanes')
    parser.add_argument('--min-height', type=float, help='Defaults to the selected measurement tolerance in the geometry report')
    parser.add_argument('--route-intervals', type=Path, help='JSON array with scene, road_id, lane_id, start_m, end_m')
    parser.add_argument('--ray-workers', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.registered_waypoints and not (args.geometry and args.source_mapping):
        parser.error('Supply --geometry and --source-mapping, or --registered-waypoints')
    routes = defaultdict(list)
    if args.route_intervals:
        for r in read(args.route_intervals):
            lo, hi = sorted((r['start_m'], r['end_m']))
            routes[r['road_id'], r['lane_id']].append((lo, hi, r['scene']))
    result = measure(args.geometry, args.source_mapping, args.host, args.port, args.map_name,
                     args.world_id, args.min_height, routes, bool(args.route_intervals), args.ray_workers, args.section_kind,
                     args.registered_waypoints, args.across_spacing_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.writing')
    tmp.write_bytes(orjson.dumps(result, option=orjson.OPT_SERIALIZE_NUMPY))
    tmp.replace(args.output)
    print(dict(result['counts']), flush=True)


if __name__ == '__main__':
    main()
