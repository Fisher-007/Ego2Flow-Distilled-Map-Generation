"""Locate cross-lane height changes on directed bridge decks for driver review."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson
import shapely

from map_generation.bridge_decks import _bridge
from map_generation.native_surface_rays import PAVED, read_partition


def neighbours(lanes):
    groups = defaultdict(list)
    for lane in lanes:
        if not _bridge(lane) or lane.get('internal'):
            continue
        if not {'passenger', 'all'}.intersection(lane.get('allowed_classes', ())):
            continue
        edge, _, index = lane.get('source_lane_id', '').rpartition('_')
        if edge != lane['edge_id'] or not index.isdecimal():
            continue
        tags = lane['source_tags']
        if any(tags.get(k, 'no') not in ('no', 'none', '0') for k in
               ('median', 'separator', 'divider', 'separation', 'barrier')):
            continue
        groups[edge, tags.get('layer'), int(index)].append(lane)
    for (edge, layer, index), right in groups.items():
        for a in right:
            for b in groups.get((edge, layer, index + 1), ()):
                yield a, b


def sections(a, b, spacing):
    line, peer = (shapely.LineString(lane['centerline']) for lane in (a, b))
    s = np.linspace(0., line.length, max(3, int(np.ceil(line.length / spacing)) + 1))
    pts = shapely.line_interpolate_point(line, s)
    t = shapely.line_locate_point(peer, pts)
    x = shapely.get_coordinates(pts, include_z=True)
    y = shapely.get_coordinates(shapely.line_interpolate_point(peer, t), include_z=True)
    delta = y[:, :2] - x[:, :2]
    distance = np.linalg.norm(delta, axis=1)
    v = np.gradient(x[:, :2], axis=0)
    left = (v[:, 0]*delta[:, 1] - v[:, 1]*delta[:, 0]) / np.maximum(np.linalg.norm(v, axis=1), 1.e-6)
    width = .5 * (a['width_m'] + b['width_m'])
    paired = (abs(distance - width) <= .22) & (left > .96 * distance) & (np.gradient(t) > 0.)
    return zip(s[paired], t[paired], x[paired], y[paired])


def runs(rows, rise, spacing):
    group = []
    for row in rows:
        dz = row['left_minus_right_m']
        keep = dz is not None and abs(dz) >= rise
        if group and (not keep or row['extent'] != group[-1]['extent']
                      or row['s_m'] - group[-1]['s_m'] > 1.5 * spacing
                      or group[-1]['left_minus_right_m'] * dz < 0):
            yield group
            group = []
        if keep:
            group.append(row)
    if group:
        yield group


def screen(lanes, project, spacing, rise, bounds=None):
    region = shapely.box(*bounds) if bounds is not None else None
    pairs = []
    for a, b in neighbours(lanes):
        rows = []
        for s, t, x, y in sections(a, b, spacing):
            right, left = project(x), project(y)
            dz = left['enu_m'][2] - right['enu_m'][2] if right and left else None
            extent = 'unspecified'
            if region is not None and dz is not None:
                section = shapely.LineString([right['enu_m'], left['enu_m']])
                extent = 'inside' if region.covers(section) else 'boundary' if region.intersects(section) else 'outside'
            rows.append(dict(s_m=s, peer_s_m=t, extent=extent, source_enu_m=[x, y], right=right, left=left,
                             left_minus_right_m=dz))
        windows = []
        for group in runs(rows, rise, spacing):
            peak = max(group, key=lambda r: abs(r['left_minus_right_m']))
            windows.append(dict(range_m=[group[0]['s_m'], group[-1]['s_m']], extent=peak['extent'], peak=peak))
        pairs.append(dict(edge=a['edge_id'], lane_ids=[a['id'], b['id']], samples=rows, windows=windows))
    return pairs


def transverse(peak, step=.025):
    a, b = (np.asarray(peak[key]['enu_m']) for key in ('right', 'left'))
    n = int(np.ceil(np.linalg.norm((b-a)[:2]) / step))
    return [tuple(p) for p in np.linspace(a, b, n+1)]


def trace(points, returns):
    heights = []
    for point in points:
        levels = [z for kind, z in returns[point] if kind in PAVED]
        heights.append(min(levels, key=lambda z: abs(z-point[2]), default=None))
    jumps = [(abs(a-b), i) for i, (a, b) in enumerate(zip(heights, heights[1:]))
             if a is not None and b is not None]
    dz, i = max(jumps, default=(None, None))
    return dict(points_enu_m=points, returns=[returns[p] for p in points], nearest_paved_z_m=heights,
                missing=heights.count(None), max_step_m=dz, step_start_index=i)


def main():
    import carla

    ap = argparse.ArgumentParser(description=__doc__)
    for option in ('scene', 'opendrive', 'output'):
        ap.add_argument('--' + option, type=Path, required=True)
    ap.add_argument('--spacing-m', type=float, default=.5)
    ap.add_argument('--rise-m', type=float, required=True, help='Select profiles for inspection, in metres')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int)
    ap.add_argument('--world-id', type=int)
    args = ap.parse_args()
    if (args.world_id is None) != (args.port is None):
        ap.error('Supply both --world-id and --port for native traces')
    if min(args.rise_m, args.spacing_m) <= 0:
        ap.error('Use positive sampling distances')
    world_map = carla.Map(args.opendrive.stem, args.opendrive.read_text())

    def project(pos):
        x, y, z = pos
        wp = world_map.get_waypoint(carla.Location(float(x), float(-y), float(z)),
                                    project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            return None
        loc = wp.transform.location
        if np.hypot(x-loc.x, y+loc.y) <= .18:
            return dict(road=wp.road_id, lane=wp.lane_id, s_m=wp.s, enu_m=[loc.x, -loc.y, loc.z])

    scene = orjson.loads(args.scene.read_bytes())
    bounds = scene.get('map_region_bbox_local_xy')
    pairs = screen(scene['fusion_map']['lanes'], project, args.spacing_m, args.rise_m, bounds)
    windows = [w for pair in pairs for w in pair['windows']]
    if args.world_id is not None and windows:
        lines = [transverse(w['peak']) for w in windows]
        points = list(dict.fromkeys(pt for line in lines for pt in line))
        hits = dict(read_partition(args.host, args.port, args.world_id, points))
        for window, line in zip(windows, lines):
            window['physical'] = trace(line, hits)
    report = dict(scene=str(args.scene), opendrive=str(args.opendrive), world_id=args.world_id,
                  spacing_m=args.spacing_m, rise_m=args.rise_m, bounds_xy_m=bounds, pairs=pairs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(orjson.dumps(report, option=orjson.OPT_SERIALIZE_NUMPY))
    print(f'{len(pairs)} lane pairs, {len(windows)} intervals selected for cross-section review')


if __name__ == '__main__':
    main()
