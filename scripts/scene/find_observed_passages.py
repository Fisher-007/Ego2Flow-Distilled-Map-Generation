"""Find measured AV2 tracks that crossed a source-delineated surface on its registered level."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import shape

from scripts.scene.probe_observed_vehicle_space import registered_source_boxes


def clip_track(frames, footprint, levels, max_interval_s):
    centers = np.array([row['center_enu_m'][:2] for row in frames])
    bottom = np.array([row['box_bottom_z_m'] for row in frames])
    observed = np.array([row['source_points'] > 0 for row in frames])
    same_floor = (bottom >= levels[0]) & (bottom <= levels[1])
    in_plan = shapely.covers(footprint, shapely.points(centers))
    inside = observed & same_floor & in_plan
    used = set(np.flatnonzero(inside).tolist())
    times = np.array([row['timestamp_ns'] for row in frames], dtype=np.int64)
    elapsed_ns = np.diff(times)
    dt = elapsed_ns * 1e-9
    sweep = np.array([row['sweep_index'] for row in frames])
    valid = observed & same_floor
    pairs = np.flatnonzero(valid[:-1] & valid[1:] & (np.diff(sweep) == 1)
                           & (elapsed_ns > 0) & (elapsed_ns <= round(max_interval_s * 1e9)))
    steps = []
    if len(pairs):
        lines = shapely.linestrings(np.stack((centers[pairs], centers[pairs + 1]), axis=1))
        full = shapely.length(lines)
        covered = shapely.length(shapely.intersection(lines, footprint))
        for i, length, portion in zip(pairs, full, covered):
            if portion <= 0 and not (length == 0 and inside[i]):
                continue
            used.update((int(i), int(i + 1)))
            fraction = portion / length if length else 1.
            steps.append(dict(from_ns=int(times[i]), to_ns=int(times[i+1]),
                              inside_m=float(portion), inside_s=float(dt[i] * fraction),
                              speed_mps=float(length / dt[i])))
    if not used:
        return None
    return dict(observed_centers_inside=int(inside.sum()),
                distance_inside_m=sum(step['inside_m'] for step in steps),
                time_inside_s=sum(step['inside_s'] for step in steps),
                frames=[dict(frames[i], center_inside=bool(inside[i])) for i in sorted(used)],
                steps=steps)


def find(log, camera, region, categories, max_interval_s):
    import pandas as pd
    from av2.utils.io import read_city_SE3_ego

    if camera['log_id'] != log.name:
        raise ValueError(f'Use the registered camera from AV2 log {log.name}')
    footprint = shape(region['footprint_enu'])
    levels = np.asarray(region['z_range_m'], dtype=float)
    if footprint.geom_type not in ('Polygon', 'MultiPolygon') or footprint.is_empty or not footprint.is_valid:
        raise ValueError('Supply a valid local ENU pavement polygon with any observed holes')
    if (levels.shape != (2,) or not np.isfinite(levels).all() or levels[0] > levels[1]
            or not np.isfinite(max_interval_s) or max_interval_s <= 0):
        raise ValueError('Supply an ordered measured ground height range and a positive time interval')
    table = pd.read_feather(log / 'annotations.feather')
    stamps = set(table.timestamp_ns.unique())
    stamps.update(int(path.stem) for path in (log/'sensors/lidar').glob('*.feather'))
    sweep = {int(stamp): i for i, stamp in enumerate(sorted(stamps))}
    selected = table[table.category.isin(categories)] if categories else table
    poses = read_city_SE3_ego(log)
    located = selected.timestamp_ns.isin(poses)
    groups = defaultdict(list)
    for row, center, rotation in registered_source_boxes(selected[located].sort_values('timestamp_ns'), poses, camera):
        dimensions = [row.length_m, row.width_m, row.height_m]
        bottom = center[2] - .5 * np.abs(rotation[2]) @ dimensions
        groups[str(row.track_uuid)].append(dict(
            category=row.category, timestamp_ns=int(row.timestamp_ns), sweep_index=sweep[int(row.timestamp_ns)],
            source_points=int(row.num_interior_pts), center_enu_m=center.tolist(), box_bottom_z_m=float(bottom),
            dimensions_lwh_m=dimensions, yaw_enu_degrees=float(np.degrees(np.arctan2(rotation[1,0], rotation[0,0])))))
    passages = []
    for track, frames in groups.items():
        crossing = clip_track(frames, footprint, levels, max_interval_s)
        if crossing:
            passages.append(dict(track=track, category=frames[0]['category'], **crossing))
    passages.sort(key=lambda row: (-row['distance_inside_m'], row['track']))
    return dict(log=log.name, region=region, categories=sorted(categories), source_tracks=len(groups),
                missing_pose_rows=int((~located).sum()), max_interval_s=max_interval_s, passages=passages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--camera-registration', type=Path, required=True)
    parser.add_argument('--region', type=Path, required=True, help='JSON with footprint_enu and z_range_m')
    parser.add_argument('--category', action='append', default=[])
    parser.add_argument('--max-interval-s', type=float, default=.30)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = find(args.log_dir, json.loads(args.camera_registration.read_bytes()),
                  json.loads(args.region.read_bytes()), args.category, args.max_interval_s)
    result.update(source_log=str(args.log_dir), source_camera=str(args.camera_registration))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f"{result['log']}: {len(result['passages'])} tracks in the measured area")


if __name__ == '__main__':
    main()
