"""Render calibrated source views with selected actor assets and weather."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from scripts.env.check_carla_launch import stop_server, wait_for_world
from scripts.env.native_material_log import inspect_material_log, require_compiled_materials


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


@contextmanager
def capture_world(args):
    import carla
    port = int(os.environ['MAP_RPC_PORT'])
    server = world = log = None
    lights = []
    log_path = getattr(args, 'engine_log', None)

    def check_materials():
        if log_path is not None:
            report = inspect_material_log(log_path)
            save(args.output / 'native-materials.json', report)
            require_compiled_materials(report, expect_engine_output=args.connect)

    try:
        if not args.connect:
            for checked in (port, port + 1, port + 2):
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', checked))
            root = Path(__file__).resolve().parents[2]
            command = ['bash', str(root / 'scripts/env/run_carla.sh'), args.map,
                       '-quality-level=Epic', '-stdout', '-FullStdOutLogOutput']
            save(args.output / 'launch.json', dict(command=command, port=port,
                 gpu=os.environ['MAP_GPU'], cpus=os.environ['MAP_CPUSET']))
            log_path = args.output / 'server.log'
            log = log_path.open('w')
            server = subprocess.Popen(command, cwd=root, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            wait_for_world(server, port, args.startup_timeout, log_path)
        check_materials()
        client = carla.Client('127.0.0.1', port)
        client.set_timeout(60)
        world = client.get_world()
        previous_weather = world.get_weather()
        weather = world.get_weather() if args.connect else carla.WeatherParameters.ClearNoon
        if args.weather:
            for key, value in json.loads(args.weather.read_text()).items():
                setattr(weather, key, float(value))
        world.set_weather(weather)
        for light in world.get_actors().filter('traffic.traffic_light*'):
            lights.append((light, light.get_state(), light.is_frozen()))
            light.freeze(True)
        yield world
        check_materials()
    finally:
        if args.connect and world is not None:
            world.set_weather(previous_weather)
            for light, state, frozen in lights:
                light.set_state(state)
                light.freeze(frozen)
        if server is not None:
            stop_server(server)
        if log is not None:
            log.close()


def capture_lidar_snapshot(world, transform, folder):
    import queue
    import numpy as np
    blueprint = world.get_blueprint_library().find('sensor.lidar.ray_cast_semantic')
    settings = world.get_settings()
    modified = world.get_settings()
    modified.synchronous_mode, modified.fixed_delta_seconds = True, .05
    world.apply_settings(modified)
    sensor = None
    try:
        for key, value in {'channels':'64','range':'60','points_per_second':'200000',
                           'rotation_frequency':'20','upper_fov':'30','lower_fov':'-25'}.items():
            blueprint.set_attribute(key,value)
        sensor = world.spawn_actor(blueprint, transform)
        stream = queue.Queue();sensor.listen(stream.put)
        for _ in range(3):
            frame = world.tick();measurement = stream.get(timeout=30)
            while measurement.frame < frame:
                measurement = stream.get(timeout=30)
            if measurement.frame != frame:
                raise RuntimeError('Inspection LiDAR frame mismatch')
        dtype = np.dtype([('x','f4'),('y','f4'),('z','f4'),('cos_angle','f4'),('object_id','u4'),('semantic_id','u4')])
        points = np.frombuffer(measurement.raw_data,dtype=dtype).copy()
        np.savez_compressed(folder/'inspection_lidar.npz',points=points,
                            world_SE3_sensor=np.array(sensor.get_transform().get_matrix()))
        tags, counts = np.unique(points['semantic_id'],return_counts=True)
        report = {'frame':measurement.frame,'points':len(points),
                  'class_counts':dict(zip(map(str,tags.tolist()),counts.tolist())),
                  'sensor_attributes':dict(sensor.attributes), 'file':'inspection_lidar.npz',
                  'scope':'Native asset visibility from a CARLA 64-channel semantic LiDAR at the camera pose.'}
        save(folder/'inspection_lidar.json',report)
        return report
    finally:
        if sensor is not None:
            sensor.stop();sensor.destroy()
        world.apply_settings(settings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--connect", action="store_true", help="Capture from the running simulator at MAP_RPC_PORT, retaining its weather unless --weather is supplied")
    p.add_argument("--engine-log", type=Path, help="Unreal game log of the running --connect world")
    p.add_argument("--inspect-lidar", action="store_true", help="Record native semantic LiDAR returns for asset visibility checks")
    p.add_argument("--gbuffers", action="store_true", help="Capture native material and lighting diagnostics")
    p.add_argument("--replay-objects", action="store_true", help="Render source-time cuboids with selected CARLA actor assets")
    p.add_argument("--all-replay-objects", action="store_true", help="With --replay-objects, include supported actors outside the current camera frustum for surround views and off-camera shadows")
    p.add_argument("--replay-assets", type=Path, help="Per-track rigid replay assets, using the same tracks manifest as native open-loop capture")
    p.add_argument("--weather", type=Path, help="JSON containing CARLA weather parameters")
    p.add_argument("--warmup-frames", type=int, default=40)
    p.add_argument("--startup-timeout", type=float, default=1200)
    a = p.parse_args()
    if a.engine_log and not a.connect:
        p.error("--engine-log selects the log from a running --connect world")
    if a.replay_assets and not a.replay_objects:
        p.error("--replay-assets requires --replay-objects")
    replay_assets = json.loads(a.replay_assets.read_text()) if a.replay_assets else {}
    replay_assets = replay_assets.get("tracks", replay_assets)
    from scripts.scene.render_av2_view import prepare, render
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    scene = json.loads(a.scene.read_text())
    views = json.loads(a.views.read_text())
    tasks = []
    for item in views["views"]:
        folder = a.output / item["id"]
        metadata, pose, remap, projection = prepare(scene, a.log_dir, folder,
            item["timestamp_ns"], camera_name=item["camera"])
        tasks.append((item, folder, metadata, pose, remap, projection))
    report = {"map": a.map, "scene": str(a.scene.resolve()),
        "log_dir": str(a.log_dir.resolve()), "views": [],
        "selection": views["selection"], "assets_modified": False,
        "weather": json.loads(a.weather.read_text()) if a.weather else ("current CARLA weather" if a.connect else "ClearNoon"),
        "replay_assets": str(a.replay_assets.resolve()) if a.replay_assets else None,
        "dynamic_objects_replayed": a.replay_objects, "historical_signals_aligned": False,
        "replay_object_scope": "all_supported_source_actors" if a.all_replay_objects else "current_camera_frustum",
        "scope": "Source-aligned static review with calibrated AV2 camera poses and rays."}
    if a.prepare_only:
        report["views"] = [{"id": item["id"], "geometry_checks": meta["geometry_checks"]}
                          for item, _, meta, *_ in tasks]
        save(a.output / "preparation.json", report)
        print(a.output / "preparation.json", flush=True)
        return
    port = int(os.environ["MAP_RPC_PORT"])
    started = time.monotonic()
    with capture_world(a) as world:
        for item, folder, meta, pose, remap, projection in tasks:
            actors = []
            requested_replay_asset_tracks = []
            selected_replay_assets_present = True
            if a.replay_objects:
                import numpy as np
                from scripts.scene.prepare_dynamic_replay import preceding_context, snapshot, image_box
                from scripts.scene.render_dynamic_av2_view import spawn_snapshot, placement_records
                origin = np.asarray(scene["coordinates"]["origin_city_xyz"])
                rows, times = preceding_context(a.log_dir, item["timestamp_ns"], origin)
                state = snapshot(rows, item["timestamp_ns"])
                for row in state["actors"]:
                    row["front_camera_box"] = image_box(row["position_local_xyz_m"], row["city_rotation"], row["dimensions_lwh_m"], meta, origin)
                requested_replay_asset_tracks = sorted(row["track_uuid"] for row in state["actors"]
                    if row["track_uuid"] in replay_assets
                    and (a.all_replay_objects or row.get("front_camera_box")))
                actors, object_records, skipped = spawn_snapshot(world, state,
                    front_only=not a.all_replay_objects, replay_assets=replay_assets)
                save(folder/"object_snapshot.json", state)
                meta["actor_snapshot"] = {"timestamp_ns": item["timestamp_ns"], "source_times_ns": times,
                    "scope": "Camera-time cuboids estimated from past observations. Native assets approximate the shape at "
                             "each fixed pose."}
                meta["limitations"] = [v for v in meta["limitations"] if not v.startswith("Static camera only:")]
                meta["limitations"].append("Source-time objects use approximate native assets at fixed poses; no policy or closed-loop response is evaluated.")
                save(folder/"camera.json", meta)
            try:
                result = render(meta, pose, remap, projection, folder, port,
                                a.map.rsplit("/",1)[-1], a.warmup_frames,
                                capture_semantics=True, capture_depth=True, capture_gbuffers=a.gbuffers,
                                expected_weather=report["weather"] if a.weather else None)
                if a.inspect_lidar:
                    capture_lidar_snapshot(world, pose, folder)
                if a.replay_objects:
                    placement_records(actors, object_records)
                    selected_replay_assets_present = set(requested_replay_asset_tracks) <= {
                        row["track_uuid"] for row in object_records if row.get("replay_asset")
                        and row.get("actual_mesh_path") == row["replay_asset"]["mesh_path"]}
                    save(folder/"object_replay.json", {"actors": object_records, "skipped": skipped,
                        "requested_replay_asset_tracks": requested_replay_asset_tracks,
                        "selected_replay_assets_present": selected_replay_assets_present,
                        "scope": "Fixed poses at source timestamps with approximate geometry from CARLA or custom replay assets."})
                    if not selected_replay_assets_present:
                        raise RuntimeError("Selected replay assets missing; inspect " + str(folder/"object_replay.json"))
            finally:
                for actor in reversed(actors):
                    actor.destroy()
            report["views"].append({**item, "directory": str(folder),
                "camera_checks": meta["geometry_checks"],
                "requested_replay_asset_tracks": requested_replay_asset_tracks,
                "selected_replay_assets_present": selected_replay_assets_present,
                "render_passed": result["passed"],
                "native_pose_error": result["camera_pose_matrix_max_abs_error"],
                "render_frame": result["frame"]})
            save(a.output/"report.json", report)
            print("Captured "+item["id"], flush=True)
    report["owned_server_stopped"] = not a.connect
    report["elapsed_wall_s"] = time.monotonic()-started
    save(a.output/"report.json", report)
    print(a.output/"report.json", flush=True)


if __name__ == "__main__":
    main()
