"""Walk source-selected pedestrian routes in CARLA and measure obstructions at recorded stops."""

import argparse
import json
import math
import os
import queue
from pathlib import Path
import numpy as np
from shapely.geometry import LineString, Point
import carla
from map_generation.city_workflow import write_json as save
from scripts.scene.drive_route import synchronous_rgb
from scripts.scene.probe_stopped_walk import measure as measure_stopped_walk


def restore_runtime(world, settings, actors):
    owned_ids = {actor.id for actor in actors}
    for actor in reversed(actors):
        if actor.type_id.startswith('sensor.'):
            actor.stop()
        actor.destroy()
    world.tick(60.0)
    remaining = [actor.id for actor in world.get_actors() if actor.id in owned_ids]
    world.apply_settings(settings)
    return dict(remaining_owned_actor_ids=remaining, synchronous_mode=world.get_settings().synchronous_mode)


def inspect_case(world, case, output):
    output.mkdir(parents=True, exist_ok=True)
    line = LineString(np.asarray(case['path_enu_m'])[:, :2])
    expected = np.asarray(case['path_enu_m'])
    settings = world.get_settings()
    sync = world.get_settings()
    sync.synchronous_mode = True
    sync.fixed_delta_seconds = 0.05
    sync.no_rendering_mode = False
    world.apply_settings(sync)
    actors = []
    collisions = []
    rows = []
    images = []
    report = dict(
        case=case,
        passed=False,
        controller='CARLA WalkerControl with a path lookahead',
        collisions=collisions,
        spawn_mode='Walker placed on the selected starting surface',
    )
    try:
        contacts = []
        for i, (s, xy, z) in enumerate(
            zip(case['sampled_station_m'], case['sampled_xy_m'], case['selected_surface_z_m'])
        ):
            if z is None:
                raise ValueError('Selected path lacks a retained surface at station ' + str(s))
            before = np.array(line.interpolate(max(0, s - 0.1)).coords[0])
            after = np.array(line.interpolate(min(line.length, s + 0.1)).coords[0])
            tangent = after - before
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            for side in [-0.2, 0.0, 0.2]:
                point = np.asarray(xy) + side * normal
                hit = world.project_point(
                    carla.Location(x=float(point[0]), y=float(-point[1]), z=float(z + 1.0)),
                    carla.Vector3D(z=-1),
                    2.0,
                )
                contacts.append(
                    dict(
                        station_m=s,
                        lateral_offset_m=side,
                        xy_enu_m=point.tolist(),
                        selected_center_surface_z_m=z,
                        hit=(
                            None
                            if hit is None
                            else dict(
                                xyz_enu_m=[hit.location.x, -hit.location.y, hit.location.z],
                                label=str(hit.label),
                            )
                        ),
                    )
                )
        save(
            output / 'native_support.json',
            dict(
                samples=contacts,
                scope='First vertical support at the center and sides of the selected path before spawning the walker.',
            ),
        )
        first = next(
            x
            for x in contacts
            if x['station_m'] == case['sampled_station_m'][0] and x['lateral_offset_m'] == 0.0
        )
        if first['hit'] is None:
            raise ValueError('No native support at selected start')
        blueprint = world.get_blueprint_library().find(case.get('blueprint', 'walker.pedestrian.0001'))
        blueprint.set_attribute('role_name', 'walking_interface_' + case['name'])
        if blueprint.has_attribute('is_invincible'):
            blueprint.set_attribute('is_invincible', 'true')
        p = first['hit']['xyz_enu_m']
        actor = world.spawn_actor(
            blueprint, carla.Transform(carla.Location(x=p[0], y=-p[1], z=p[2] + 1000.0))
        )
        actors.append(actor)
        actor.set_simulate_physics(False)
        actor.set_enable_gravity(False)
        box = actor.bounding_box
        direction = expected[1, :2] - expected[0, :2]
        pose = carla.Transform(
            carla.Location(x=p[0], y=-p[1], z=p[2] - box.location.z + box.extent.z + 0.03),
            carla.Rotation(yaw=math.degrees(math.atan2(-direction[1], direction[0]))),
        )
        actor.set_transform(pose)
        actor.set_enable_gravity(True)
        actor.set_simulate_physics(True)
        actor.apply_control(carla.WalkerControl(speed=0.0))
        for _ in range(20):
            world.tick(60.0)
        location = actor.get_location()
        report['initial'] = dict(
            actor_id=actor.id,
            blueprint=actor.type_id,
            position_carla_m=[location.x, location.y, location.z],
            bounds=dict(
                center=[box.location.x, box.location.y, box.location.z],
                extent=[box.extent.x, box.extent.y, box.extent.z],
            ),
        )
        library = world.get_blueprint_library()
        sensor = world.spawn_actor(library.find('sensor.other.collision'), carla.Transform(), attach_to=actor)
        actors.append(sensor)
        sensor.listen(
            lambda event: collisions.append(
                dict(
                    frame=event.frame,
                    other_actor_id=event.other_actor.id,
                    other_type=event.other_actor.type_id,
                    impulse=[event.normal_impulse.x, event.normal_impulse.y, event.normal_impulse.z],
                )
            )
        )
        cbp = library.find('sensor.camera.rgb')
        for key, value in dict(image_size_x='960', image_size_y='540', sensor_tick='0.0', fov='90').items():
            cbp.set_attribute(key, value)
        camera = world.spawn_actor(
            cbp, carla.Transform(carla.Location(x=-3.5, z=2.3), carla.Rotation(pitch=-16)), attach_to=actor
        )
        actors.append(camera)
        frames = queue.Queue()
        camera.listen(frames.put)
        reached = None
        termination = 'time_limit'
        captured = set()
        speed = float(case.get('speed_mps', 1.0))
        with (output / 'trajectory.jsonl').open('w') as stream:
            for step in range(int((line.length / speed * 2 + 10) / 0.05)):
                position = actor.get_location()
                xy = np.array([position.x, -position.y])
                station = line.project(Point(xy))
                goal = np.array(line.coords[-1])
                if reached is None and station >= line.length - 0.15 and np.linalg.norm(xy - goal) < 0.3:
                    reached = step
                target = np.array(line.interpolate(min(station + 0.4, line.length)).coords[0])
                direction = target - xy
                norm = np.linalg.norm(direction)
                unit = direction / norm if norm > 1e-6 else np.zeros(2)
                actor.apply_control(
                    carla.WalkerControl(
                        direction=carla.Vector3D(x=float(unit[0]), y=float(-unit[1]), z=0.0),
                        speed=0.0 if reached is not None else speed,
                    )
                )
                frame = world.tick(60.0)
                rgb = synchronous_rgb(frames, frame)
                position = actor.get_location()
                velocity = actor.get_velocity()
                xy = np.array([position.x, -position.y])
                station = line.project(Point(xy))
                row = dict(
                    frame=frame,
                    t=(step + 1) * 0.05,
                    position_enu_m=[position.x, -position.y, position.z],
                    velocity_enu_mps=[velocity.x, -velocity.y, velocity.z],
                    speed_mps=velocity.length(),
                    station_m=station,
                    route_offset_m=line.distance(Point(xy)),
                    phase='stop' if reached is not None else 'walk',
                )
                rows.append(row)
                stream.write(json.dumps(row) + '\n')
                label = (
                    'start'
                    if step == 0
                    else (
                        'midpoint'
                        if station >= line.length * 0.5 and reached is None
                        else 'goal' if reached is not None else None
                    )
                )
                if label and label not in captured:
                    dest = output / 'rgb' / (label + '.png')
                    dest.parent.mkdir(exist_ok=True)
                    rgb.save_to_disk(str(dest))
                    images.append(dict(label=label, path=str(dest), frame=frame, time_s=row['t']))
                    captured.add(label)
                if reached is not None and step - reached >= 40:
                    termination = 'reached_and_stopped'
                    break
                if (
                    len(rows) >= 100
                    and reached is None
                    and rows[-1]['station_m'] - rows[-100]['station_m'] < 0.1
                ):
                    termination = 'stationary_before_goal'
                    break
        if 'goal' not in captured:
            dest = output / 'rgb/final.png'
            dest.parent.mkdir(exist_ok=True)
            rgb.save_to_disk(str(dest))
            images.append(dict(label='final', path=str(dest), frame=frame, time_s=rows[-1]['t']))
        save(output / 'image_index.json', images)
        report.update(
            termination=termination,
            elapsed_seconds=len(rows) * 0.05,
            achieved_station_m=rows[-1]['station_m'],
            path_length_m=line.length,
            max_route_offset_m=max(x['route_offset_m'] for x in rows),
            final_speed_mps=rows[-1]['speed_mps'],
            minimum_actor_z_m=min(x['position_enu_m'][2] for x in rows),
            maximum_actor_z_m=max(x['position_enu_m'][2] for x in rows),
            image_index=str(output / 'image_index.json'),
            trajectory=str(output / 'trajectory.jsonl'),
            support=str(output / 'native_support.json'),
        )
        report['passed'] = (
            termination == 'reached_and_stopped'
            and report['final_speed_mps'] < 0.05
            and report['max_route_offset_m'] < 0.4
            and not collisions
        )
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error), passed=False)
        raise
    finally:
        report['cleanup'] = restore_runtime(world, settings, actors)
        report['passed'] &= not report['cleanup']['remaining_owned_actor_ids']
        save(output / 'result.json', report)
    if (
        report['termination'] == 'stationary_before_goal'
        and not report['cleanup']['remaining_owned_actor_ids']
    ):
        position = rows[-1]['position_enu_m']
        target = line.interpolate(min(line.length, rows[-1]['station_m'] + 0.4))
        direction = np.subtract(target.coords[0], position[:2])
        foot_z = position[2] + box.location.z - box.extent.z
        ground = world.project_point(
            carla.Location(x=position[0], y=-position[1], z=foot_z + 0.25), carla.Vector3D(z=-1), 0.75
        )
        if ground and np.linalg.norm(direction) > 1e-6:
            stop = dict(
                case=case['name'],
                frame=rows[-1]['frame'],
                position_enu_m=position,
                approach_xy=direction.tolist(),
                support_z_m=ground.location.z,
                support_label=str(ground.label).split('.')[-1],
                trajectory=report['trajectory'],
            )
            save(output / 'stopped_walk.json', measure_stopped_walk(world, [stop]))
            report['stopped_walk'] = str(output / 'stopped_walk.json')
            save(output / 'result.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=int(os.environ.get('MAP_RPC_PORT', '2000')))
    args = parser.parse_args()
    conditions = json.loads(args.conditions.read_text())
    if not conditions['cases']:
        raise ValueError('No explicit pedestrian interface cases were supplied')
    client = carla.Client('127.0.0.1', args.port)
    client.set_timeout(120.0)
    print('Connecting to existing native map', flush=True)
    world = client.get_world()
    native = world.get_map()
    if native.name.removeprefix('/Game/') != conditions['map'].removeprefix('/Game/'):
        raise ValueError(f'Connected map {native.name} differs from {conditions["map"]}')
    results = []
    for case in conditions['cases']:
        print('BEGIN', case['name'], flush=True)
        result = inspect_case(world, case, args.output / case['name'])
        results.append(
            dict(
                name=case['name'],
                result=str(args.output / case['name'] / 'result.json'),
                summary={
                    k: v
                    for k, v in result.items()
                    if k
                    in [
                        'passed',
                        'termination',
                        'elapsed_seconds',
                        'achieved_station_m',
                        'path_length_m',
                        'max_route_offset_m',
                        'final_speed_mps',
                        'collisions',
                        'cleanup',
                    ]
                },
            )
        )
        save(
            args.output / 'review.json',
            dict(
                map=native.name, cases=results, scope='Native walker traversals of the selected source paths.'
            ),
        )
        print(json.dumps(results[-1], indent=2), flush=True)
    if not all(x['summary']['passed'] for x in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
