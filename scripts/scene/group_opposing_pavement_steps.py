"""Group pavement steps along undivided OSM streets."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson
import shapely

from map_generation.pavement_seams import _registered_osm_way


def group_sections(scene, geometry, native, axis_distance_m, station_gap_m, min_span_m):
    ways = {w['id']: w for w in scene['roads'] if w.get('source') == 'osm'}
    sources = {}
    for lane in scene['fusion_map']['lanes']:
        if lane.get('source') != 'osm_sumo' or lane.get('internal') or 'passenger' not in lane.get('allowed_classes', ()):
            continue
        edge = lane['edge_id'].lstrip('-')
        way_id = 'osm:way:' + edge.split('#')[0]
        way = ways.get(way_id)
        if not way:
            continue
        tags = way['tags']
        motor_access = tags.get('motorcar', tags.get('motor_vehicle', tags.get('vehicle', tags.get('access'))))
        if (tags.get('oneway') in ('yes','1','-1','true') or tags.get('junction') in ('roundabout','circular')
                or motor_access == 'no'
                or tags.get('bridge','no') not in ('no','0','false')
                or tags.get('tunnel','no') not in ('no','0','false') or str(tags.get('layer', '0')) != '0'):
            continue
        try:
            _registered_osm_way(ways, way_id, [lane])
        except ValueError:
            continue
        sources[lane['id']] = (way_id, edge, lane['edge_id'].startswith('-'))
    measurements = {r['id']: r for r in native['results'] if r['kind'] == 'road_step'}
    grouped = defaultdict(list)
    for row in geometry['road_steps']:
        if row['side'] == 'left' and row['owner'] in sources:
            way_id, edge, reverse = sources[row['owner']]
            grouped[way_id, edge].append((row, reverse))
    runs = []
    for (way_id, edge), rows in grouped.items():
        axis = shapely.LineString([p[:2] for p in ways[way_id]['reference_line']])
        xy = shapely.points([r['location_xy_m'] for r, _ in rows])
        idx = np.flatnonzero(shapely.distance(axis, xy) <= axis_distance_m)
        distances = shapely.line_locate_point(axis, xy[idx])
        order = np.argsort(distances, kind='stable')
        stations, idx = distances[order], idx[order]
        reverse = np.array([rows[i][1] for i in idx], dtype=bool)
        paired = np.zeros(len(idx), dtype=bool)
        for sign in (False, True):
            other = stations[reverse != sign]
            if len(other):
                ours = stations[reverse == sign]
                right = np.searchsorted(other, ours)
                near = np.minimum(abs(ours - other[np.maximum(0, right-1)]),
                                  abs(ours - other[np.minimum(len(other)-1, right)]))
                paired[reverse == sign] = near <= station_gap_m
        idx, stations = idx[paired], stations[paired]
        for block in np.split(np.arange(len(idx)), np.flatnonzero(np.diff(stations) > station_gap_m) + 1):
            if not len(block) or stations[block[-1]] - stations[block[0]] < min_span_m:
                continue
            records = []
            for j in block:
                row, rev = rows[idx[j]]
                measured = measurements.get(row['id'], {})
                records.append(dict(id=row['id'], source_lane_id=row['owner'],
                                    direction='-' if rev else '+', source_station_m=stations[j],
                                    xy_m=row['location_xy_m'], mesh_rise_m=row['rise_m'],
                                    native_rise_m=measured.get('rise_m'), native_passed=measured.get('passed')))
            tags = ways[way_id]['tags']
            runs.append(dict(source_way_id=way_id, source_edge=edge, name=tags.get('name'),
                             highway=tags.get('highway'), access_tags={k:tags[k] for k in
                             ('access','vehicle','motor_vehicle','motorcar','service') if k in tags},
                             station_range_m=[stations[block[0]],stations[block[-1]]], records=records))
    return sorted(runs, key=lambda r: (r['source_way_id'],r['station_range_m'][0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('scene','geometry','native','output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--axis-distance-m', type=float, default=.15)
    p.add_argument('--station-gap-m', type=float, default=3.)
    p.add_argument('--min-span-m', type=float, default=4.)
    args = p.parse_args()
    read = lambda path: orjson.loads(path.read_bytes())
    original = read(args.scene)
    scene = dict(roads=original['roads'], fusion_map=dict(lanes=original['fusion_map']['lanes']))
    del original
    geometry = read(args.geometry)
    native = read(args.native)
    if native['revision'] != geometry['revision']:
        raise ValueError('Select geometry and native contacts from the same revision')
    runs = group_sections(scene, geometry, native, args.axis_distance_m, args.station_gap_m, args.min_span_m)
    counts = dict(ways=len({r['source_way_id'] for r in runs}), runs=len(runs),
                  original_registrations=sum(len(r['records']) for r in runs),
                  sum_of_run_lengths_m=sum(b-a for a,b in (r['station_range_m'] for r in runs)))
    report = dict(revision=native['revision'], inputs={k:str(getattr(args,k)) for k in ('scene','geometry','native')},
                  axis_distance_m=args.axis_distance_m, station_gap_m=args.station_gap_m, min_span_m=args.min_span_m,
                  counts=counts, runs=runs, scope='Candidate intervals for source, layer and traffic review.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(orjson.dumps(report, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_APPEND_NEWLINE))
    print(counts)


if __name__ == '__main__':
    main()
