"""Trace a source-selected signal approach through the compiled OpenDRIVE lane links."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

def signal_on_lane(path, signal_id, lane):
    road_id, lane_id = lane
    for _, road in ET.iterparse(path, events=('end',)):
        if road.tag != 'road':
            continue
        if road.get('id') == str(road_id):
            for signal in road.findall('signals/*'):
                if signal.tag not in ('signal', 'signalReference') or signal.get('id') != str(signal_id):
                    continue
                spans = signal.findall('validity')
                if not spans or any(min(int(s.get('fromLane')), int(s.get('toLane'))) <= lane_id
                                    <= max(int(s.get('fromLane')), int(s.get('toLane'))) for s in spans):
                    return True
            return False
        road.clear()
    return False


def trace_approach(selection, mapping, edges):
    anchors = selection['approach']
    if len(anchors) < 2:
        raise ValueError('Select at least two source lanes in upstream-to-signal order')
    mode = selection['mode']
    lanes = [(int(a['road_id']), int(a['lane_id'])) for a in anchors]
    for anchor, lane in zip(anchors, lanes):
        source = anchor['source_lane_id']
        intervals = mapping['lane_to_road_intervals'].get(source, [])
        if not any((s['road_id'], s['lane_id']) == lane for s in intervals):
            raise ValueError(f'Source {source} has no compiled interval on lane {lane}')
        road = mapping['roads'][str(lane[0])]
        if road.get('kind') == 'lane' and mode not in road['allowed_classes']:
            raise ValueError(f'Source {source} on lane {lane} does not allow {mode}')

    successors = defaultdict(set)
    for origin, destination in edges:
        successors[origin].add(destination)
    legs = []
    ordered = [lanes[0]]
    for i, (upstream, downstream) in enumerate(zip(lanes, lanes[1:])):
        row = dict(upstream=upstream, downstream=downstream)
        legs.append(row)
        if downstream in successors[upstream]:
            row['status'] = 'direct'
        else:
            source_from, source_to = (a['source_lane_id'] for a in anchors[i:i + 2])
            candidates = []
            for intermediate in sorted(successors[upstream]):
                movement = mapping['roads'][str(intermediate[0])]
                if (downstream in successors[intermediate] and movement['kind'] == 'movement'
                        and movement['from_lane_id'] == source_from and movement['to_lane_id'] == source_to
                        and mode in movement['allowed_classes']):
                    candidates.append(dict(lane=intermediate, source_lane_path=movement['source_lane_path'],
                                           junction_id=movement['junction_id']))
            row['candidates'] = candidates
            if len(candidates) != 1:
                row['status'] = 'ambiguous' if candidates else 'unresolved'
                continue
            ordered.append(candidates[0]['lane'])
            row['status'] = 'source_movement'
        ordered.append(downstream)
    resolved = all(leg['status'] in ('direct', 'source_movement') for leg in legs)
    return dict(signal_id=selection['signal_id'], mode=mode, approach=anchors, legs=legs,
                ordered_lanes=ordered if resolved else [], resolved=resolved)


def main():
    from map_generation.packed_surfaces import native_successors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xodr', required=True, type=Path)
    parser.add_argument('--mapping', required=True, type=Path, help='Compiled road_lane_ids.json')
    parser.add_argument('--selection', required=True, type=Path,
                        help='JSON with signal_id, mode and source-selected approach lanes, ending at the signal')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    mapping = json.loads(args.mapping.read_text())
    report = trace_approach(selection, mapping, native_successors(args.xodr))
    end = selection['approach'][-1]
    report['signal_on_last_lane'] = signal_on_lane(args.xodr, report['signal_id'],
                                                   (int(end['road_id']), int(end['lane_id'])))
    if not report['signal_on_last_lane']:
        report.update(resolved=False, ordered_lanes=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(signal_id=report['signal_id'], resolved=report['resolved'],
                          ordered_lanes=report['ordered_lanes'])))
    if not report['resolved']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
