"""Update the fused scene to reflect withdrawn OpenDRIVE lanes."""
import argparse
import json
from pathlib import Path

from map_generation.native_topology import road_lane_sections
from map_generation.native_source_extents import interval_union
from map_generation.road_builder import fit_lane
from scripts.scene.realize_city_source_components import observed_source_ids


def lane_sections(opendrive, road_ids):
    return {road: sections for road, _, sections in road_lane_sections(opendrive, road_ids)}


def check_span(sections, source, span, *, withdrawn):
    start, end = sorted((span['road_s_start_m'], span['road_s_end_m']))
    covered = 0.
    for lo, hi, uses in sections.get(span['road_id'], []):
        overlap = min(hi, end) - max(lo, start)
        if overlap <= 1e-7:
            continue
        use = uses.get(span['lane_id'])
        if use is None or (use == 'none') != withdrawn:
            raise ValueError(f"Current OpenDRIVE disagrees with {source} at road {span['road_id']} "
                             f"lane {span['lane_id']}, s={max(lo, start):.4f}: {use}")
        covered += overlap
    if not covered or end - start - covered > .0001:
        raise ValueError(f'Incomplete OpenDRIVE interval for {source}: {span}')


def reconcile(scene, mapping, opendrive, fit_step=1.):
    retired = mapping['withdrawn_source_intervals']
    active = mapping['lane_to_road_intervals']
    fused = scene['fusion_map']
    lanes = {lane['id']: lane for lane in fused['lanes']}
    past = fused.get('reviewed_native_withdrawals', {})
    if retired.keys() & (active.keys() | observed_source_ids(scene)):
        raise ValueError('A reviewed withdrawal overlaps an active mapped lane or an AV2 observation')
    roads = {s['road_id'] for spans in retired.values() for s in spans}
    sections = lane_sections(opendrive, roads)
    source_ids = set(past.get('original_source_lane_ids', []))
    for key, spans in retired.items():
        for span in spans:
            check_span(sections, key, span, withdrawn=True)
        lane = lanes.get(key)
        if lane is None and key in past.get('retired_fused_lanes', []):
            continue
        if lane is None:
            raise ValueError(f'Cannot register withdrawn lane {key} to this source scene')
        geometry, _ = fit_lane(lane, fit_step)
        intervals = interval_union(spans)
        if len(intervals) != 1 or abs(intervals[0][0]) > .001 or abs(intervals[0][1] - geometry.length) > .001:
            raise ValueError(f'Withdrawal does not cover the current source geometry of {key}')
        if lane.get('source_lane_id') is not None:
            source_ids.add(lane['source_lane_id'])
    retained_spans = 0
    for key, spans in active.items():
        for span in spans:
            if span['road_id'] in roads:
                check_span(sections, key, span, withdrawn=False)
                retained_spans += 1
    remaining = []
    retired_branches = dict(past.get('retired_source_successors', {}))
    for key, lane in lanes.items():
        if key in retired:
            continue
        if any(lane.get(k) in retired for k in ('left_neighbor','right_neighbor')):
            raise ValueError(f'Review the current lateral connection of {key} before reconciliation')
        removed = {lanes[s]['source_lane_id'] for s in lane['successors']
                   if s in retired and s in lanes and lanes[s].get('source_lane_id') is not None}
        if removed:
            retired_branches[key] = sorted(set(retired_branches.get(key, [])) | removed, key=str)
        successors = [s for s in lane['successors'] if s not in retired]
        remaining.append(lane if successors == lane['successors'] else dict(lane, successors=successors))
    documented = set(past.get('retired_fused_lanes', [])) | retired.keys()
    report = dict(retired_fused_lanes=sorted(documented), original_source_lane_ids=sorted(source_ids,key=str),
                  retired_source_successors=retired_branches,
                  native_road_ids=sorted(roads), retained_native_intervals_checked=retained_spans)
    updated = dict(fused, lanes=remaining, reviewed_native_withdrawals=report)
    if 'source_access_review' in fused:
        access = fused['source_access_review']
        retired_rows = [r for r in access['connections'] if r['seam_id'] in retired]
        updated['source_access_review'] = dict(access,
            connections=[r for r in access['connections'] if r['seam_id'] not in retired],
            retired_connections=[*access.get('retired_connections', []), *retired_rows])
    if 'boundary_matches' in fused:
        updated['boundary_matches'] = [r for r in fused['boundary_matches'] if r['seam_id'] not in retired]
    return dict(scene, fusion_map=updated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'mapping', 'opendrive', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--fit-step', type=float, default=1., help='Source fit step used by the road compiler, in metres')
    parser.add_argument('--walkway-review', type=Path,
                        help='Physical sidewalk restoration with its reviewed polygon and protected AV2 driving footprints')
    args = parser.parse_args()
    with args.scene.open() as stream:
        scene = json.load(stream)
    with args.mapping.open() as stream:
        mapping = json.load(stream)
    updated = reconcile(scene, mapping, args.opendrive, args.fit_step)
    report = updated['fusion_map']['reviewed_native_withdrawals']
    report.update(mapping=str(args.mapping), opendrive=str(args.opendrive))
    if args.walkway_review:
        review = json.loads(args.walkway_review.read_text())
        keys = review['retired_inferred_sources']
        if not keys or not set(keys) <= set(mapping['withdrawn_source_intervals']):
            raise ValueError('The physical floor review and the reviewed navigation refer to different source lanes')
        if not (review.get('official_drivable_area_protected') and review.get('all_retained_AV2_lane_footprints_protected')):
            raise ValueError('Verify the physical sidewalk polygon against the retained AV2 driving footprints')
        report['reviewed_walkway'] = dict(owners=keys, wkt=review['physical_domain_wkt'], evidence=str(args.walkway_review))
    elif 'reviewed_walkway' in scene['fusion_map'].get('reviewed_native_withdrawals', {}):
        report['reviewed_walkway'] = scene['fusion_map']['reviewed_native_withdrawals']['reviewed_walkway']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        json.dump(updated, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
