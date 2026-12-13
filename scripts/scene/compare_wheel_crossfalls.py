"""Compare the native surface below each physical axle with surveyed ground at the same XY."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


def surveyed_axle(cloud, tree, left, right, reach):
    delta = right - left
    width = np.linalg.norm(delta)
    across = delta / width
    along = np.array([-across[1], across[0]])
    center = (left + right) / 2
    half_width = max(.65, width / 2 + .25)
    points = cloud[tree.query_ball_point(center, np.hypot(reach, half_width))]
    xy = points[:, :2] - center
    x, y = xy @ along, xy @ across
    usable = (abs(x) <= reach) & (abs(y) <= half_width)
    x, y, z = x[usable], y[usable], points[usable, 2]
    design = np.column_stack((x, y, np.ones(len(z))))
    keep = np.ones(len(z), dtype=bool)
    for iteration in range(2):
        if keep.sum() < 8:
            return None
        fit, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        if rank != 3:
            return None
        residual = z - design @ fit
        if iteration == 0:
            deviations = abs(residual - np.median(residual))
            keep = deviations <= max(.035, 3 * 1.4826 * np.median(deviations))
    hull = ConvexHull(design[keep, :2]).equations
    for bank in (-width / 2, width / 2):
        if np.any(hull[:, 1] * bank + hull[:, 2] > 1e-8):
            return None
    return dict(angle_deg=float(np.degrees(np.arctan(fit[1]))), points=int(keep.sum()),
                residual_p90_m=float(np.quantile(abs(residual[keep]), .9)))


def compare(observations, surveys, reach=2.):
    indexed = {name: (points, cKDTree(points[:, :2])) for name, points in surveys.items()}
    result = []
    for station in observations['rows']:
        hits = station['first_hits']
        for pair in station['original_wheel_crossfalls']:
            a, b = pair['wheels']
            left, right = (np.asarray(hits[i]['xy'], dtype=float) for i in (a, b))
            width = float(np.linalg.norm(right - left))
            native = [hits[i]['z_first'] for i in (a, b)]
            row = dict(trip=station['label'], frame=station['frame'], station_m=station['s_actual_m'],
                       axle=[a, b], measured_xy_m=[left.tolist(), right.tolist()], support_width_m=width,
                       first_supports=native, native_angle_deg=None, body_roll_deg=station.get('roll_deg'),
                       survey={name: None for name in surveys})
            if width > 0:
                if all(hit and hit[1] is not None for hit in native):
                    row['native_angle_deg'] = float(np.degrees(np.arctan2(native[1][1] - native[0][1], width)))
                for name, (points, tree) in indexed.items():
                    row['survey'][name] = surveyed_axle(points, tree, left, right, reach)
            result.append(row)
    return result


def trip_summary(rows, survey_names):
    trips = defaultdict(list)
    for row in rows:
        trips[row['trip']].append(row)
    result = []
    for trip, axles in trips.items():
        peak = max((r for r in axles if r['body_roll_deg'] is not None),
                   key=lambda r: abs(r['body_roll_deg']), default=None)
        roll = {k: peak[k] for k in ('frame', 'station_m', 'body_roll_deg')} if peak else None
        surveys = {}
        for name in survey_names:
            paired = [r for r in axles if r['native_angle_deg'] is not None and r['survey'][name] is not None]
            errors = [abs(r['native_angle_deg'] - r['survey'][name]['angle_deg']) for r in paired]
            surveys[name] = dict(paired_axles=len(paired),
                                 paired_at_peak_roll=sum(r['frame'] == peak['frame'] for r in paired) if peak else None,
                                 median_abs_error_deg=float(np.median(errors)) if errors else None,
                                 max_abs_error_deg=max(errors, default=None))
        result.append(dict(trip=trip, frames_with_axles=len({r['frame'] for r in axles}),
                           measured_axles=len(axles), peak_roll=roll, surveys=surveys))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheels', required=True, type=Path, help='Registered physical wheel positions with first-hit heights and axle pairs')
    parser.add_argument('--survey', action='append', required=True, nargs=3, metavar=('LABEL', 'NPZ', 'ARRAY'),
                        help='Same-surface measured points; first three columns are map-local east, north and survey height in metres')
    parser.add_argument('--along-m', type=float, default=2., help='Half-length of the local survey window perpendicular to the axle')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.along_m <= 0:
        parser.error('--along-m must be positive')
    observations = json.loads(args.wheels.read_bytes())
    surveys = {}
    for label, path, key in args.survey:
        if label in surveys:
            parser.error(f'Repeated survey label {label}')
        with np.load(path) as source:
            surveys[label] = np.asarray(source[key][:, :3], dtype=float)
    rows = compare(observations, surveys, args.along_m)
    report = dict(world=observations.get('world'), wheel_observations=str(args.wheels), surveys=args.survey,
                  along_m=args.along_m, trips=trip_summary(rows, surveys), rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'{len(rows)} measured axles; survey-supported axles ' +
          ', '.join(f"{label}: {sum(r['survey'][label] is not None for r in rows)}" for label in surveys))


if __name__ == '__main__':
    main()
