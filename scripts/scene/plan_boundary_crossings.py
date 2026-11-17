"""Align zebra bars to a common axis derived from their AV2 boundaries."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from map_generation.crossing_markings import boundary_bar_direction


def plan(scan, report, state, inspection):
    active = {v['mesh'] for v in state['components'].values()
              if v['visible'] and not v['hidden_in_game']}
    settings = {r['source_id']: r['settings'] for r in report['records']}
    rows, previous, boxes = [], [], []
    for raw in scan['records']:
        if raw['native']['mesh'] not in active:
            continue
        spec = settings[raw['source_id']]
        if spec['pattern'] != 'zebra' or 'bar_direction_xy' in spec:
            continue
        pts = np.asarray(raw['points'], float)
        a, b = pts[:2, :2], pts[2:, :2]
        if np.linalg.norm(a[0]-b[0])+np.linalg.norm(a[1]-b[1]) > np.linalg.norm(a[0]-b[1])+np.linalg.norm(a[1]-b[0]):
            b = b[::-1]
        bars = b-a
        fan = math.degrees(math.acos(float(np.clip(np.dot(*bars)/np.prod(np.linalg.norm(bars, axis=1)), -1, 1))))
        if fan < 8.:
            continue
        direction = boundary_bar_direction([a, b])
        key = raw['native']['component'].split(':PersistentLevel.', 1)[-1]
        bounds = inspection['components'][key]['bounds_enu_m']
        offset = (bounds[0][2]+bounds[1][2])*.5-float(pts[:, 2].mean())
        native_span = bounds[1][2]-bounds[0][2]
        height_policy = 'existing_native_paint_layer'
        if native_span > float(np.ptp(pts[:, 2]))+1.:
            # Paint spanning an overpass and the road below has no meaningful
            # midpoint height. The retained source plane selects its layer;
            # native triangle projection must then establish actual support.
            height_policy = 'source_plane_fallback_for_multilevel_native_paint'
        updated = dict(spec, bar_direction_xy=direction.tolist(),
            axis_method='retained_source_boundary_normal',
            axis_provenance='Parallel display prior perpendicular to the mean retained AV2 crossing boundary. Extent and native road layer retained; stripe axis/phase are inferred, not individually observed paint.')
        rows.append(dict(source_id=raw['source_id'], source_logs=raw['source_logs'],
            previous_mesh=raw['native']['mesh'],
            mesh_id=raw['mesh_name'].removeprefix('markings_')+'_boundary_parallel',
            fan_deg=fan, native_vertical_offset_m=offset,
            native_height_policy=height_policy, native_height_span_m=native_span,
            settings=updated))
        previous.append(dict(mesh=raw['native']['mesh']))
        boxes.append([float(pts[:, 0].min()-2), float(pts[:, 1].min()-2),
                      float(pts[:, 0].max()+2), float(pts[:, 1].max()+2)])
    return dict(records=rows, skipped=[], source_extent_retained=True,
                geometry_and_navigation_modified=False, support_bounds_xy=boxes), dict(paint=previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['scan', 'source-report', 'state', 'inspection', 'output']:
        parser.add_argument('--'+key, required=True, type=Path)
    args = parser.parse_args()
    selection, previous = plan(*[json.loads(p.read_text()) for p in
                                [args.scan, args.source_report, args.state, args.inspection]])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'input_selection.json').write_text(json.dumps(selection, indent=2))
    (args.output/'previous_paint.json').write_text(json.dumps(previous, indent=2))
    print('Remaining fanned crossings:', len(selection['records']))


if __name__ == '__main__':
    main()
