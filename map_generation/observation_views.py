"""Select inspection views along a source trajectory."""
import math


def trajectory_anchors(rows, distance_m=20., heading_deg=15., max_gap_s=4.):
    """Keep endpoints and changes in travel, heading or elapsed source time.

    Rows contain timestamp_ns, position_city_xyz_m and heading_rad.
    """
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
    """Summarize reviewed source/native image pairs."""
    expected = list(dict.fromkeys(decision.get('review_views', [])))
    checks = {row['view_id']: row for row in realization.get('view_checks', [])}
    covered = [key for key in expected if checks.get(key, {}).get('passed') is True
               and checks[key].get('source_image') and checks[key].get('native_image')]
    return {'required_views': expected, 'reviewed_views': covered,
            'unreviewed_views': [key for key in expected if key not in covered],
            'complete': bool(expected) and len(covered) == len(expected),
            'scope': 'Coverage of the declared inspection views. The external reviewer supplies visual judgments; intermediate frames are not automatically verified.'}
