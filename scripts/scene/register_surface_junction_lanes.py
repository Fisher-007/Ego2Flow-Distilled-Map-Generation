"""Restore source turn identities for an audit of merged native road meshes."""
import argparse
from collections import defaultdict
from pathlib import Path

import orjson

from map_generation.native_topology import road_lane_sections


def source_junctions(lanes, intervals, opendrive):
    source_by_road = defaultdict(list)
    for lane in lanes:
        if 'passenger' in lane.get('allowed_classes', ()):
            for span in intervals.get(lane['id'], ()):
                source_by_road[int(span['road_id'])].append((lane['id'], span))
    turns = defaultdict(set)
    for road, junction, sections in road_lane_sections(opendrive, source_by_road):
        if junction < 0:
            continue
        for key, span in source_by_road[road]:
            start, end = sorted((span['road_s_start_m'], span['road_s_end_m']))
            lane = int(span['lane_id'])
            if any(min(end, hi) > max(start, lo) and uses.get(lane) == 'driving'
                   for lo, hi, uses in sections):
                turns[key].add(junction)
    return {key: sorted(ids) for key, ids in turns.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--opendrive', required=True, type=Path)
    parser.add_argument('--source-mapping', required=True, type=Path)
    parser.add_argument('--conditions', type=Path, help='Current graph or generation conditions')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    scene = orjson.loads(args.scene.read_bytes())
    spans = orjson.loads(args.source_mapping.read_bytes())['lane_to_road_intervals']
    turns = source_junctions(scene['fusion_map']['lanes'], spans, args.opendrive)
    selected = orjson.loads(args.conditions.read_bytes()) if args.conditions else {}
    registered = selected.setdefault('junction_driving_lanes', {})
    for lane, junctions in turns.items():
        prior = registered.get(lane, [])
        previous = prior if isinstance(prior, list) else [prior]
        registered[lane] = list(dict.fromkeys([*previous, *junctions]))
    selected['junction_navigation'] = dict(opendrive=str(args.opendrive.resolve()),
        source_mapping=str(args.source_mapping.resolve()), passenger_source_lanes=len(turns))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(orjson.dumps(selected, option=orjson.OPT_INDENT_2))
    print(f'{len(turns)} passenger source lanes registered from {args.opendrive.name}')


if __name__ == '__main__':
    main()
