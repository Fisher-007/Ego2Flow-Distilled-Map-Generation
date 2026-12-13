"""Measure native roadside components inside the observed boxes of moving AV2 vehicles."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from scripts.scene.prepare_dynamic_replay import carla_pose
from scripts.scene.probe_observed_vehicle_space import interior_segments


MOTOR_VEHICLES = {'REGULAR_VEHICLE', 'LARGE_VEHICLE', 'BOX_TRUCK', 'BUS', 'SCHOOL_BUS',
                  'ARTICULATED_BUS', 'TRUCK', 'TRUCK_CAB', 'VEHICULAR_TRAILER'}
QUATERNION = ['qx', 'qy', 'qz', 'qw']
POSITION = ['tx_m', 'ty_m', 'tz_m']
SIZE = ['length_m', 'width_m', 'height_m']
PART_DIMENSIONS = {'Poles': (1.2, .25), 'TrafficSigns': (2.5, .1), 'TrafficLight': (2.5, .1)}


def narrow_parts(world, carla, label='Poles'):
    objects = world.get_environment_objects(getattr(carla.CityObjectLabel, label))
    max_width, min_height = PART_DIMENSIONS[label]
    selected = []
    for part in objects:
        corners = part.bounding_box.get_world_vertices(carla.Transform())
        points = np.asarray([[v.x, -v.y, v.z] for v in corners])
        low, high = points.min(axis=0), points.max(axis=0)
        if max(high[:2] - low[:2]) <= max_width and high[2] - low[2] >= min_height:
            selected.append(dict(name=part.name, id=str(part.id), xy_enu=((low[:2] + high[:2]) / 2).tolist(),
                                 radius_m=float(np.linalg.norm(high[:2] - low[:2]) / 2),
                                 box_enu_m=[low.tolist(), high.tolist()]))
    return len(objects), selected


def registered_boxes(folder, pose_path, labels_path, camera, categories=MOTOR_VEHICLES):
    if camera['log_id'] != folder.name:
        raise ValueError(f"Registration {camera['log_id']} and source log {folder.name} disagree")
    ego = pd.read_feather(pose_path, columns=['timestamp_ns', *POSITION, *QUATERNION]).set_index('timestamp_ns')
    cars = pd.read_feather(labels_path, columns=['category', 'track_uuid', 'timestamp_ns', 'num_interior_pts',
                                                *POSITION, *QUATERNION, *SIZE])
    cars = cars[cars['category'].isin(categories) & (cars['num_interior_pts'] > 0)
                & cars['timestamp_ns'].isin(ego.index)]
    cars = cars.sort_values(['track_uuid', 'timestamp_ns']).reset_index(drop=True)
    if cars.empty:
        return cars, None, None
    e = ego.loc[cars['timestamp_ns']]
    ego_rotation = Rotation.from_quat(e[QUATERNION].to_numpy())
    transform = camera.get('log_registration') or {}
    rotation = Rotation.from_matrix(transform.get('rotation_matrix', np.eye(3)))
    city_xyz = ego_rotation.apply(cars[POSITION].to_numpy()) + e[POSITION].to_numpy()
    centers = rotation.apply(city_xyz - camera['origin_city_xyz']) + transform.get('translation_local_m', [0., 0., 0.])
    orientation = rotation * ego_rotation * Rotation.from_quat(cars[QUATERNION].to_numpy())
    return cars, centers, orientation


def candidate_frames(cars, centers, orientation, parts):
    groups = defaultdict(list)
    if cars.empty or not parts:
        return groups
    tree = cKDTree([p['xy_enu'] for p in parts])
    half = cars[SIZE].to_numpy() / 2
    reach = np.linalg.norm(half, axis=1) + max(p['radius_m'] for p in parts) + .1
    neighbors = tree.query_ball_point(centers[:, :2], reach)
    for track, indices in cars.groupby('track_uuid', sort=False).indices.items():
        displacement = centers[indices, :2] - centers[indices[0], :2]
        if np.linalg.norm(displacement, axis=1).max() < 1.:
            continue
        for i in indices:
            for k in neighbors[i]:
                part = parts[k]
                bottom, top = (bound[2] for bound in part['box_enu_m'])
                target = [*part['xy_enu'], np.clip(centers[i, 2], bottom, top)]
                outside = np.abs(orientation[i].inv().apply(target - centers[i])) - half[i]
                if np.linalg.norm(np.maximum(outside, 0)) <= part['radius_m'] + .1:
                    groups[track, k].append(i)
    return {key: rows for key, rows in groups.items() if len(rows) >= 2}


def body_hits(world, carla, pose, size, label='Poles'):
    target = getattr(carla.CityObjectLabel, label)
    results = []
    for ends in interior_segments(pose, size):
        a, b = [carla.Location(*v.tolist()) for v in ends]
        for start, end in ((a, b), (b, a)):
            for hit in world.cast_ray(start, end):
                if hit.label == target:
                    point = hit.location
                    results.append([point.x, -point.y, point.z])
    return results


def measure_original_vehicles(world, manifest, label='Poles'):
    import carla

    count, parts = narrow_parts(world, carla, label)
    hit_field = 'pole_hits_enu' if label == 'Poles' else 'component_hits_enu'
    observed, findings = [], []
    for item in json.loads(manifest.read_bytes()):
        folder = manifest.parent / item['log_dir']
        camera = json.loads((manifest.parent / item['camera_registration']).read_bytes())
        poses = manifest.parent / item['poses'] if 'poses' in item else folder / 'city_SE3_egovehicle.feather'
        labels = manifest.parent / item['annotations'] if 'annotations' in item else folder / 'annotations.feather'
        cars, centers, orientation = registered_boxes(folder, poses, labels, camera)
        groups = candidate_frames(cars, centers, orientation, parts)
        cache = {}
        sizes = cars[SIZE].to_numpy()
        for (track, k), rows in groups.items():
            part = parts[k]
            low, high = np.asarray(part['box_enu_m'])
            occupied = []
            for i in rows:
                if i not in cache:
                    pose = carla_pose(centers[i], orientation[i].as_matrix())
                    cache[i] = body_hits(world, carla, pose, sizes[i], label)
                hits = [p for p in cache[i] if np.all(p >= low - .015) and np.all(p <= high + .015)]
                if hits:
                    occupied.append(dict(timestamp_ns=int(cars.at[i, 'timestamp_ns']),
                                         source_points=int(cars.at[i, 'num_interior_pts']),
                                         center_enu=centers[i].tolist(), **{hit_field: hits}))
            if occupied:
                findings.append(dict(log=folder.name, track=str(track), category=cars.at[rows[0], 'category'],
                                     part=part, measured_poses=occupied))
        observed.append(dict(log=folder.name, boxes=len(cars), candidate_track_part_pairs=len(groups),
                             poses_tested=len(cache)))
    report = dict(label=label, environment_objects=count, narrow_parts=len(parts), logs=observed, findings=findings,
                  part_assignment=f'{label} ray return inside the named component bounds on the measured world')
    if label == 'Poles':
        report['environment_poles'] = count
    return report
