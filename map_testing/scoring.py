"""Compare trajectories predicted from simulated and real images."""
import math

FRAME = 'anchor_ego_forward_left_m'


def case_index(bundle):
    rows = bundle['cases']
    indexed = {row['case_id']: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate case_id')
    return indexed


def validate_axis(bundle):
    times = bundle.get('future_times_s', [])
    if (bundle.get('coordinate_frame') != FRAME or not times
            or any(not math.isfinite(t) or t <= 0 for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError('Supply increasing positive future_times_s in anchor_ego_forward_left_m')
    return times


def trajectory(row, count):
    points = row.get('trajectory_xy_m') if row else None
    if (not isinstance(points, list) or len(points) != count
            or any(not isinstance(p, list) or len(p) != 2
                   or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in p) for p in points)):
        return None
    return points


def errors(simulated, real):
    distance = [math.hypot(s[0] - r[0], s[1] - r[1]) for s, r in zip(simulated, real)]
    cumulative = []
    total = 0.0
    for count, value in enumerate(distance, 1):
        total += value
        cumulative.append(total / count)
    return dict(ade_m=cumulative[-1], fde_m=distance[-1], error_by_time_m=distance,
                ade_by_horizon_m=cumulative)


def score(real, simulated, *, inputs=None):
    times = validate_axis(real)
    if validate_axis(simulated) != times or (inputs is not None and validate_axis(inputs) != times):
        raise ValueError('Input and prediction time grids differ')
    if not real.get('model') or real['model'] != simulated.get('model'):
        raise ValueError('Both sides must use the same recorded model, checkpoint and inference settings')
    if not all(key in real['model'] for key in ('name', 'checkpoint', 'settings')):
        raise ValueError('Model metadata needs name, checkpoint and settings')
    left, right = case_index(real), case_index(simulated)
    requested = case_index(inputs) if inputs is not None else left | right
    if not requested or left.keys() - requested.keys() or right.keys() - requested.keys():
        raise ValueError('Predictions have unknown cases, or the case list is empty')
    rows = []
    for identity in requested:
        predictions, failures = {}, {}
        for side, index in (('real', left), ('sim', right)):
            item = index.get(identity)
            points = trajectory(item, len(times))
            if item and item.get('valid') is True and points is not None:
                predictions[side] = points
            else:
                failures[side] = (item or {}).get('error') or 'Missing, invalid or non-finite trajectory'
        comparison = None if failures else errors(predictions['sim'], predictions['real'])
        rows.append(dict(case_id=identity, failures=failures, sim_vs_real=comparison))

    paired = [row['sim_vs_real'] for row in rows if row['sim_vs_real'] is not None]
    count = len(paired)
    horizons = [dict(time_s=t,
                     ade_m=sum(v['ade_by_horizon_m'][i] for v in paired) / count if count else None,
                     fde_m=sum(v['error_by_time_m'][i] for v in paired) / count if count else None)
                for i, t in enumerate(times)]
    summary = dict(valid_cases=count, ade_m=horizons[-1]['ade_m'], fde_m=horizons[-1]['fde_m'],
                   by_horizon=horizons)
    return dict(coordinate_frame=FRAME, future_times_s=times, model=real['model'],
                requested_cases=len(rows), paired_valid_cases=count, cases=rows,
                paired_cases_summary=dict(sim_vs_real=summary))
