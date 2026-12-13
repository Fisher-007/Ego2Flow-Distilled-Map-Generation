"""Photograph registered pavement from a moving rider's saved pose on the same loaded map."""

import argparse
import json
import math
from pathlib import Path
import queue
import time

import carla
import cv2
import numpy as np

from map_generation.coordinates import local_to_carla
from map_generation.native_surface_rays import SUPPORT
from scripts.scene.audit_surface_continuity import pavement_view_openings
from scripts.scene.render_av2_view import project_carla, synchronized_camera_frame


def current_banks(world, rows):
    measured = []
    for row in rows:
        east, north, old_z = row["enu_m"]
        returns = world.cast_ray(carla.Location(east, -north, old_z + 1),
                                 carla.Location(east, -north, old_z - 1))
        hits = [(str(hit.label).rsplit(".", 1)[-1], hit.location.z) for hit in returns]
        surfaces = [z for name, z in hits if name in SUPPORT]
        current_z = max(surfaces) if surfaces else None
        measured.append(dict(row, native_returns=hits, native_surface_z_m=current_z,
                             projection_enu_m=[east, north, current_z if surfaces else old_z]))
    return measured


def moving_eye(ride, points, size, intrinsics, below_top_m):
    body = ride["body"]
    eye_height = body["offset_xyz_m"][2] + body["extent_xyz_m"][2] - below_top_m
    start_xy = np.array(ride["samples"][0]["center"][:2])
    for sample in ride["samples"]:
        distance = np.linalg.norm(np.asarray(sample["center"][:2]) - start_xy)
        if sample["speed"] < 0.5 or distance < 0.6:
            continue
        pitch, yaw, roll = sample["carla_rotation_pitch_yaw_roll_deg"]
        pose = carla.Transform(carla.Location(*local_to_carla(sample["center"])),
                               carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
        eye = carla.Transform(pose.transform(carla.Location(z=eye_height)), pose.rotation)
        uv, optical = project_carla(points, eye, intrinsics)
        if (optical[:, 2] > 0).all() and (uv >= 10).all() and (uv < size - 10).all():
            return sample, eye, eye_height
    raise ValueError("The recorded moving approach has no forward frame containing all supplied points")


def passive_frame(world, streams, warmup_frames=8):
    target = world.get_snapshot().frame + max(1, warmup_frames)
    deadline = time.monotonic() + 45
    frames = {}
    while True:
        for name, stream in streams.items():
            while name not in frames or frames[name].frame < target:
                frames[name] = stream.get(timeout=max(0, deadline - time.monotonic()))
        latest = max(image.frame for image in frames.values())
        if all(image.frame == latest for image in frames.values()):
            return frames
        target = latest


def observe(world, transform, width, height, fov, *, warmup_frames=8, rgb_motion_blur=0):
    cameras, streams = {}, {}
    try:
        for name, kind in (("rgb", "rgb"), ("depth", "depth"), ("labels", "semantic_segmentation")):
            blueprint = world.get_blueprint_library().find("sensor.camera." + kind)
            for key, value in dict(image_size_x=width, image_size_y=height, fov=fov,
                                   sensor_tick=0, lens_k=0, lens_kcube=0).items():
                blueprint.set_attribute(key, str(value))
            if name == "rgb" and rgb_motion_blur is not None:
                blueprint.set_attribute("motion_blur_intensity", str(rgb_motion_blur))
            cameras[name] = world.spawn_actor(blueprint, transform)
            streams[name] = queue.Queue()
            cameras[name].listen(streams[name].put)
        if world.get_settings().synchronous_mode:
            images, _ = synchronized_camera_frame(world, streams, warmup_frames, 45)
        else:
            images = passive_frame(world, streams, warmup_frames)
        return images, cameras["rgb"].get_transform()
    finally:
        for sensor in cameras.values():
            sensor.stop()
            sensor.destroy()


def image_layers(images):
    rgb = images["rgb"]
    planes = {name: np.frombuffer(image.raw_data, np.uint8).reshape(rgb.height, rgb.width, 4)
              for name, image in images.items()}
    packed = planes["depth"].astype(np.float32)
    depth = (packed[:, :, 2] + 256 * packed[:, :, 1] + 65536 * packed[:, :, 0]) * (1000 / 16777215)
    return planes["rgb"][:, :, :3], depth, planes["labels"][:, :, 2]


def capture(args):
    ride = json.loads(args.ride.read_text())
    targets = json.loads(args.targets.read_text())
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(60)
    world = client.get_world()
    if world.id != ride["world"] or not ride["completed"]:
        raise ValueError("This capture requires the completed ride in its original CARLA world")
    banks = current_banks(world, targets["points"])
    points = np.asarray([row["projection_enu_m"] for row in banks])
    width, height, fov = 1280, 720, 81.0
    focal = width / (2 * math.tan(math.radians(fov / 2)))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    sample, eye, eye_height = moving_eye(ride, points, np.array([width, height]), intrinsics,
                                        args.below_body_top_m)
    images, actual = observe(world, eye, width, height, fov)
    if client.get_world().id != ride["world"]:
        raise RuntimeError("The world changed during the camera capture")
    uv, optical = project_carla(points, actual, intrinsics)
    bgr, depth, labels = image_layers(images)
    names = {key: str(label).rsplit(".", 1)[-1] for key, label in carla.CityObjectLabel.values.items()}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    overlay = bgr.copy()
    rows = []
    for row, (u, v), local in zip(banks, uv, optical):
        x, y = round(u), round(v)
        ids, counts = np.unique(labels[y-2:y+3, x-2:x+3], return_counts=True)
        patch = depth[y-2:y+3, x-2:x+3]
        rows.append(dict(row, uv_px=[u, v], expected_axial_m=local[2],
                         rendered_axial_m=float(depth[y, x]),
                         surrounding_depth_min_median_max_m=np.percentile(patch, [0, 50, 100]).tolist(),
                         rendered_class=names.get(int(labels[y, x]), str(labels[y, x])),
                         surrounding_class_pixel_counts={names.get(int(k), str(k)): int(n) for k, n in zip(ids, counts)}))
        cv2.drawMarker(overlay, (x, y), (0, 225, 255), cv2.MARKER_CROSS, 8, 1)
        if row.get("reported_point"):
            cv2.putText(overlay, str(row["section"]), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 225, 255), 2)
    for filename, pixels in (("rider.png", bgr), ("registered-points.png", overlay), ("semantic-ids.png", labels)):
        if not cv2.imwrite(str(out / filename), pixels):
            raise OSError(f"Could not write {filename}")
    np.savez_compressed(out / "depth.npz", depth_m=depth)
    weather = world.get_weather()
    report = dict(world=world.id, ride=str(args.ride), case=ride["case"], vehicle=ride["vehicle"],
                  targets=str(args.targets), source=targets["source"], pose_frame=sample["frame"],
                  sample_enu_m=sample["center"], sample_speed_mps=sample["speed"],
                  pitch_yaw_roll_deg=sample["carla_rotation_pitch_yaw_roll_deg"],
                  camera_frame=images["rgb"].frame, camera_transform=actual.get_matrix(),
                  body_top_to_eye_m=args.below_body_top_m, local_eye_height_m=eye_height,
                  image_size=[width, height], horizontal_fov_deg=fov,
                  weather={k: getattr(weather, k) for k in ("sun_altitude_angle", "sun_azimuth_angle",
                          "cloudiness", "wetness", "precipitation", "fog_density")},
                  capture="Replayed measured moving pose. Camera follows recorded body pitch, yaw and roll; eye height is estimated from the rider bounding box.",
                  full_view_openings=pavement_view_openings(labels, depth, carla.CityObjectLabel),
                  points=rows)
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--ride", required=True, type=Path)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--below-body-top-m", type=float, default=.10)
    capture(parser.parse_args())
