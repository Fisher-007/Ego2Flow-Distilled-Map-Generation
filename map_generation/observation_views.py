"""Select inspection views along a source trajectory."""
import json
import math


def source_frame(path):
    if path.name == 'real.jpg' and (path.parent / 'camera.json').is_file():
        camera = json.loads((path.parent / 'camera.json').read_text())
        return camera['log_id'], camera['camera'], camera['timestamp_ns']
    if path.parent.parent.name == 'cameras' and path.stem.isdecimal():
        return path.parents[3].name, path.parent.name, int(path.stem)
    return None


def trajectory_anchors(rows, distance_m=20., heading_deg=15., max_gap_s=4.):
    if min(distance_m, heading_deg, max_gap_s) <= 0:
        raise ValueError('Observation spacing must be positive')
    if not rows:
        raise ValueError('No source camera poses in the requested interval')
    selected = [0]
    travelled = 0.
    for i in range(1, len(rows)):
        if rows[i]['timestamp_ns'] <= rows[i-1]['timestamp_ns']:
            raise ValueError('Source timestamps must increase')
        travelled += math.dist(rows[i-1]['position_city_xyz_m'][:2],
                               rows[i]['position_city_xyz_m'][:2])
        anchor = rows[selected[-1]]
        angle = rows[i]['heading_rad'] - anchor['heading_rad']
        turn = abs(math.degrees(math.atan2(math.sin(angle), math.cos(angle))))
        elapsed = (rows[i]['timestamp_ns'] - anchor['timestamp_ns']) / 1e9
        if travelled >= distance_m or turn >= heading_deg or elapsed >= max_gap_s:
            selected.append(i)
            travelled = 0.
    if selected[-1] != len(rows)-1:
        selected.append(len(rows)-1)
    return selected


def window_view_coverage(decision, realization):
    expected = list(dict.fromkeys(decision.get('review_views', [])))
    checks = {row['view_id']: row for row in realization.get('view_checks', [])}
    reviewed = []
    for key in expected:
        row = checks.get(key, {})
        inspected = row.get('inspected', row.get('source_native_pair_actually_viewed',
                                                isinstance(row.get('passed'), bool)))
        if inspected is True and row.get('source_image') and row.get('native_image'):
            reviewed.append(key)
    accepted = [key for key in reviewed if checks[key].get('passed') is True]
    return {'required_views': expected, 'reviewed_views': reviewed,
            'accepted_views': accepted,
            'unreviewed_views': [key for key in expected if key not in reviewed],
            'unresolved_views': [key for key in reviewed if key not in accepted],
            'inspection_complete': bool(expected) and len(reviewed) == len(expected),
            'complete': bool(expected) and len(accepted) == len(expected),
            'scope': 'Coverage of the requested views. Review intermediate frames separately.'}
