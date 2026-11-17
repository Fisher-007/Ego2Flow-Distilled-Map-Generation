"""Join AV2 crossing extents, display conditions and saved native components."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely


def scan(view_config, roots, source_report, state, mesh_report=None):
    cameras = [json.loads(Path(v['camera']).read_text()) for v in view_config['views']]
    origin = np.asarray(cameras[0]['origin_city_xyz'])
    logs = sorted({log for c in cameras for log in
                   c.get('observation_context', {}).get('map_source_log_ids', [])})
    source, files = {}, []
    for log in logs:
        matches = [p for root in roots for split in ['train', 'val']
                   for p in (root/split/log/'map').glob('log_map_archive_*.json')]
        if not matches:
            continue
        file = matches[0]
        files.append(str(file))
        rows = json.loads(file.read_text()).get('pedestrian_crossings', [])
        for crossing in (rows.values() if isinstance(rows, dict) else rows):
            pts = np.asarray([[p['x'], p['y'], p['z']]
                              for p in crossing['edge1']+crossing['edge2']])-origin
            if shapely.Polygon(pts[:, :2]).convex_hull.area < .5:
                continue
            source.setdefault('av2:crossing:'+str(crossing['id']), []).append(
                dict(log=log, points=pts.tolist(), z=float(pts[:, 2].mean())))
    report = json.loads(source_report.read_text())
    original = report['records']
    if mesh_report:
        data = json.loads(mesh_report.read_text())
        original = data.get('records', data.get('meshes', []))
    active = {r['mesh'].rsplit('.', 1)[-1]: dict(component=k, **r)
              for k, r in state['components'].items()
              if r['visible'] and not r['hidden_in_game']}
    records = []
    for row in original:
        name = 'markings_'+row.get('mesh_id', row.get('id', ''))
        key = row['source_id']
        if name not in active or key not in source:
            continue
        options = source[key]
        records.append(dict(mesh_name=name, source_id=key,
                            source_logs=sorted({r['log'] for r in options}),
                            points=options[0]['points'], z=options[0]['z'], native=active[name]))
    return dict(source_report=str(source_report), source_map_files=len(files),
                source_files=files, requested_source_logs=len(logs), original_crossings=len(original),
                active_mapped_crossings=len(records), records=records,
                scope='AV2 extents linked to active saved paint; use native layer evidence for duplicate selection.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['view-config', 'source-report', 'state', 'output']:
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--av2-root', action='append', required=True, type=Path)
    p.add_argument('--mesh-report', type=Path,
                   help='Replacement mesh records when native names differ from the source condition report')
    a = p.parse_args()
    result = scan(json.loads(a.view_config.read_text()), a.av2_root,
                  a.source_report, json.loads(a.state.read_text()), a.mesh_report)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print('Mapped source crossings:', result['active_mapped_crossings'])


if __name__ == '__main__':
    main()
