"""Record RGB, optical depth and semantic IDs together from a measured vehicle pose."""

import argparse
import json
from pathlib import Path

import carla
import cv2
import numpy as np

from map_generation.native_camera_precision import CV_FROM_CARLA_CAMERA
from scripts.scene.audit_surface_continuity import pavement_view_openings
from scripts.scene.capture_recorded_ride_surface import image_layers, observe


def capture_vehicle_view(world, observation, output, *, eye_offset=(.40, -.35, 1.31)):
    east, north, z, yaw, pitch, roll = observation["pose"]
    body = carla.Transform(carla.Location(east, -north, z), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
    mount = carla.Transform(body.transform(carla.Location(*eye_offset)), body.rotation)
    width, height, fov = 1280, 720, 81.
    images, actual = observe(world, mount, width, height, fov, warmup_frames=13, rgb_motion_blur=None)
    _, depth, labels = image_layers(images)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    depth_path = output.with_suffix(".npz")
    labels_path = output.with_name(output.stem + "-semantic-ids.png")
    images["rgb"].save_to_disk(str(output))
    np.savez_compressed(depth_path, depth=depth)
    if not cv2.imwrite(str(labels_path), labels):
        raise OSError(f"Could not save {labels_path}")
    frames = {name: image.frame for name, image in images.items()}
    focal = (width / 2) / np.tan(np.deg2rad(fov / 2))
    camera = np.asarray(actual.get_matrix())
    to_enu = np.eye(4)
    to_enu[:3, :3] = np.diag([1, -1, 1]) @ camera[:3, :3] @ CV_FROM_CARLA_CAMERA.T
    to_enu[:3, 3] = camera[:3, 3] * [1, -1, 1]
    result = dict(world=world.id, source_measured_pose=observation, frame=frames["rgb"], sensor_frames=frames,
                  view=str(output), rgb=str(output), depth=str(depth_path), depth_key="depth", semantic_ids=str(labels_path),
                  image_size=[width,height], fov=fov,
                  intrinsics=[[focal,0,width / 2],[0,focal,height / 2],[0,0,1]],
                  eye_offset_carla_m=list(eye_offset), world_to_eye=actual.get_inverse_matrix(),
                  camera_transform=camera.tolist(), camera_to_enu=to_enu.tolist(),
                  replay_eye_xyz_carla=[actual.location.x, actual.location.y, actual.location.z],
                  full_view_openings=pavement_view_openings(labels, depth, carla.CityObjectLabel))
    output.with_suffix(".view.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--world-id", type=int, required=True)
    parser.add_argument("--pose", type=Path, required=True, help="JSON with original frame and ENU x,y,z / CARLA yaw,pitch,roll")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eye-offset", type=float, nargs=3, default=(.40, -.35, 1.31), metavar=("FORWARD","RIGHT","UP"))
    args = parser.parse_args()
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(90)
    world = client.get_world()
    if world.id != args.world_id:
        raise ValueError(f"Requested world {args.world_id}, found {world.id}")
    capture_vehicle_view(world, json.loads(args.pose.read_bytes()), args.output, eye_offset=args.eye_offset)


if __name__ == "__main__":
    main()
