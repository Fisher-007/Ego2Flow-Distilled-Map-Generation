"""Locate standing terrain between two driving lanes in the installed surface audit."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import orjson


def carla_lane(nav, point):
    import carla
    x, y, z = point
    wp = nav.get_waypoint(carla.Location(x, -y, z), project_to_road=False, lane_type=carla.LaneType.Driving)
    if wp is None:
        return None
    pose = wp.transform
    right = pose.get_right_vector()
    lateral = (x - pose.location.x) * right.x + (-y - pose.location.y) * right.y
    return dict(road=wp.road_id, lane=wp.lane_id, s_m=wp.s, height_m=pose.location.z,
                azimuth=pose.rotation.yaw, junction=wp.is_junction, width_m=wp.lane_width, lateral_m=lateral)


def angle_gap(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def adjacent_lanes(row, locate, offset_m=.35, level_band_m=.30):
    nx, ny = row['normal'][:2]
    length = math.hypot(nx, ny)
    if length < .9:
        return 'inclined', None
    x, y = row['point_enu_m'][:2]
    z = row['road_z_m']
    banks = [locate((x + s * (nx / length), y + s * (ny / length), z)) for s in (-offset_m, offset_m)]
    if not all(banks):
        return 'no_pair', None
    if any(abs(lane['height_m'] - z) > level_band_m for lane in banks):
        return 'check_height', None
    first, second = banks
    if (first['road'], first['lane']) == (second['road'], second['lane']):
        return 'one_lane', None
    angle = angle_gap(first['azimuth'], second['azimuth'])
    if min(angle, 180. - angle) > 18.:
        return 'intersecting', None
    if abs(angle_gap(first['azimuth'], math.degrees(math.atan2(-ny, nx))) - 90.) > 25.:
        return 'across_stream', None
    direction = 'opposite' if angle > 90. else 'parallel'
    if first['junction'] or second['junction']:
        direction += '_junction'
    return direction, sorted(banks, key=lambda lane: (lane['road'], lane['lane']))


def screen(geometry, native, locate, interval_m=2.):
    if geometry['revision'] != native['revision']:
        raise ValueError('Use geometry and terrain measurements from the same revision')
    probes = {r['id']: r for r in native['results'] if r['kind'] == 'terrain_clearance'}
    counts = Counter()
    groups = defaultdict(list)
    for row in geometry['terrain_intrusions']:
        if row['rise_m'] <= geometry['road_step_tolerance_m']:
            counts['below_step_screen'] += 1
            continue
        direction, banks = adjacent_lanes(row, locate)
        counts[direction] += 1
        if banks is None:
            continue
        pair = tuple((a['road'], a['lane']) for a in banks)
        sample = probes.get(row['id'])
        if sample and math.dist(row['point_enu_m'], sample['point_enu_m']) > .001:
            sample = None
        groups[direction, pair].append(dict(
            id=row['id'], road_z_m=row['road_z_m'], point_enu_m=row['point_enu_m'], rise_m=row['rise_m'],
            face=row['face_index'], field=row['field'], normal=row['normal'], banks=banks,
            native_sidetrace=sample['oblique_ground_hits'] if sample else None))

    windows = []
    for (direction, pair), rows in groups.items():
        runs = []
        for row in sorted(rows, key=lambda r: r['banks'][0]['s_m']):
            if not runs or row['banks'][0]['s_m'] - runs[-1][-1]['banks'][0]['s_m'] > interval_m:
                runs.append([])
            runs[-1].append(row)
        for run in runs:
            start, end = run[0]['banks'][0]['s_m'], run[-1]['banks'][0]['s_m']
            windows.append(dict(direction=direction, pair=pair, range_m=[start, end], length_m=end-start,
                                samples=len(run), highest=max(run, key=lambda r: r['rise_m']),
                                matched_native_probes=sum(r['native_sidetrace'] is not None for r in run),
                                side_observations=sum(bool(r['native_sidetrace']) for r in run), rows=run))
    windows.sort(key=lambda r: (r['side_observations'], r['length_m']), reverse=True)
    summary = dict(sites=counts, lane_pair_windows=len(windows),
                   matched_current_horizontal_returns=sum(bool(r['side_observations']) for r in windows),
                   directions=Counter(r['direction'] for r in windows))
    return dict(summary=summary, windows=windows, interval_m=interval_m, revision=native['revision'],
                map=native['map'], world_id=native.get('world_id'),
                scope='Candidate locations for source, visibility, and physical checks.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--opendrive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import carla
    report = orjson.loads(args.audit.read_bytes())
    geometry = orjson.loads((args.audit.parent / report['geometry']).read_bytes())
    native = orjson.loads((args.audit.parent / report['native']).read_bytes())
    name = native['map'].rsplit('/', 1)[-1]
    if report['revision'] != native['revision'] or report['map'].rsplit('/', 1)[-1] != name:
        raise ValueError('The installed surface report and native measurements refer to different maps')
    nav = carla.Map(name, args.opendrive.read_text())
    result = screen(geometry, native, lambda point: carla_lane(nav, point))
    result.update(source=str(args.audit), navigation=str(args.opendrive))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(orjson.dumps(result))
    print(result['summary'])


if __name__ == '__main__':
    main()
