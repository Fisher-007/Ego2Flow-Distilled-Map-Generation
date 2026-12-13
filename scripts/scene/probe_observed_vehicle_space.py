"""Measure native surfaces inside the annotated body of an AV2 vehicle along its observed track."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.scene.prepare_dynamic_replay import carla_pose


def interior_segments(pose, dimensions):
    center = np.asarray(pose['center_xyz_m'])
    rotation = np.asarray(pose['rotation_matrix'])
    half = np.asarray(dimensions) / 2
    for height in (-.5, 0., .5):
        for axis in (0, 1):
            for side in (-.65, 0., .65):
                ends = np.zeros((2, 3))
                ends[:, 2] = height
                ends[:, 1-axis] = side
                ends[:, axis] = [-.85, .85]
                yield (ends * half) @ rotation.T + center


def registered_source_boxes(rows, poses, camera):
    from av2.structures.cuboid import CuboidList
    from map_generation.coordinates import register_local_pose

    if rows.empty:
        return
    origin = np.asarray(camera['origin_city_xyz'])
    for row, cuboid in zip(rows.itertuples(), CuboidList.from_dataframe(rows).cuboids):
        box = cuboid.transform(poses[int(row.timestamp_ns)]).dst_SE3_object
        position, rotation = box.translation - origin, box.rotation
        if camera.get('log_registration'):
            position, rotation = register_local_pose(position, rotation, camera['log_registration'])
        yield row, position, rotation


def source_poses(log, camera, track, start_ns, end_ns):
    import pandas as pd
    from av2.utils.io import read_city_SE3_ego

    if camera['log_id'] != log.name:
        raise ValueError(f"Expected camera registration for AV2 log {log.name}")
    poses = read_city_SE3_ego(log)
    table = pd.read_feather(log/'annotations.feather')
    rows = table[(table.track_uuid == track) & (table.num_interior_pts > 0)]
    if start_ns is not None:
        rows = rows[rows.timestamp_ns >= start_ns]
    if end_ns is not None:
        rows = rows[rows.timestamp_ns <= end_ns]
    if rows.empty:
        raise ValueError(f"No measured boxes for {track} in the requested interval")
    rows = rows.sort_values('timestamp_ns')
    for row, position, rotation in registered_source_boxes(rows, poses, camera):
        yield dict(timestamp_ns=int(row.timestamp_ns), category=row.category, source_points=int(row.num_interior_pts),
                   dimensions_lwh_m=[row.length_m,row.width_m,row.height_m], pose=carla_pose(position, rotation))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log-dir', type=Path, required=True)
    p.add_argument('--camera-registration', type=Path, required=True)
    p.add_argument('--track', required=True, help='AV2 annotation track UUID')
    p.add_argument('--start-ns', type=int)
    p.add_argument('--end-ns', type=int)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=2000)
    p.add_argument('--native-map', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(60)
    world = client.get_world()
    name = world.get_map().name
    if name.rsplit('/',1)[-1] != args.native_map.rsplit('/',1)[-1]:
        raise ValueError(f"Expected {args.native_map}, loaded {name}")
    camera = json.loads(args.camera_registration.read_bytes())
    frames = []
    for frame in source_poses(args.log_dir, camera, args.track, args.start_ns, args.end_ns):
        hits = []
        for idx, ends in enumerate(interior_segments(frame['pose'], frame['dimensions_lwh_m'])):
            a, b = [carla.Location(*point.tolist()) for point in ends]
            for start, end, direction in ((a,b,1), (b,a,-1)):
                for hit in world.cast_ray(start, end):
                    loc = hit.location
                    hits.append(dict(segment=idx,direction=direction,label=str(hit.label).split('.')[-1],
                                     position_carla_m=[loc.x,loc.y,loc.z]))
        frames.append(dict(**frame, hits=hits))
    if client.get_world().id != world.id:
        raise RuntimeError('CARLA loaded another world during the measurement')
    counts = Counter(hit['label'] for frame in frames for hit in frame['hits'])
    report = dict(map=name,world=world.id,log=str(args.log_dir),registration=str(args.camera_registration),
                  track=args.track,frames=frames,source_frames=len(frames),rays_per_frame=36,
                  frames_with_label=dict(Counter(label for frame in frames for label in {h['label'] for h in frame['hits']})),
                  returns_by_label=dict(counts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(name, len(frames), dict(counts))


if __name__ == '__main__':
    main()
