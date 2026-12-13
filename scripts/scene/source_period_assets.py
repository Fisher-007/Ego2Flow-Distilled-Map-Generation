"""Place temporary source-period meshes for a replay on a running CARLA map."""
import argparse
import json
from pathlib import Path
import subprocess


def spawn_fixed_period_meshes(world, pieces):
    import carla
    actors, records = [], []
    try:
        for piece in pieces:
            blueprint = world.get_blueprint_library().find("static.prop.mesh")
            blueprint.set_attribute("mesh_path", piece["mesh_path"])
            blueprint.set_attribute("mass", "0")
            lighting_requested = piece.get("distance_field_lighting")
            lighting_supported = blueprint.has_attribute("distance_field_lighting")
            set_lighting = lighting_requested is False and lighting_supported
            if set_lighting:
                blueprint.set_attribute("distance_field_lighting", "false")
            blueprint.set_attribute("scale", str(piece.get("uniform_scale", 1.0)))
            rotation = piece["rotation_carla_deg"]
            transform = carla.Transform(carla.Location(*piece["position_carla_m"]),
                carla.Rotation(pitch=rotation[0], yaw=rotation[1], roll=rotation[2]))
            actor = world.spawn_actor(blueprint, transform)
            actors.append(actor)
            records.append(dict(source_piece=piece, actor_id=actor.id,
                blueprint=blueprint.id, mass_attribute=0,
                distance_field_lighting=dict(requested=lighting_requested,
                    blueprint_supports=lighting_supported, applied_by_client=set_lighting),
                scope="Temporary object placed at the recorded pose for the source period. Remove after use."))
        return actors, records
    except BaseException:
        for actor in reversed(actors):
            actor.destroy()
        raise


def readback_period_meshes(actors, records, snapshot=None):
    for actor, record in zip(actors, records):
        observed = actor if snapshot is None else snapshot.find(actor.id)
        if snapshot is not None:
            record['observation_frame'] = snapshot.frame
            record['pose_observed'] = observed is not None
        if observed is None:
            continue
        transform = observed.get_transform()
        box = actor.bounding_box
        record.update(actual_position_carla_m=[transform.location.x, transform.location.y, transform.location.z],
            actual_rotation_carla_deg=[transform.rotation.pitch, transform.rotation.yaw, transform.rotation.roll],
            actual_dimensions_m=[2*box.extent.x, 2*box.extent.y, 2*box.extent.z],
            semantic_tags=list(actor.semantic_tags))
    return records


def run_period(client, layer, command):
    world = client.get_world()
    current_map = world.get_map().name.rsplit('/', 1)[-1]
    expected_map = layer['map_name'].rsplit('/', 1)[-1]
    if current_map != expected_map:
        raise ValueError(f'The layer targets {expected_map}. CARLA is running {current_map}.')
    if not layer['pieces']:
        raise ValueError('The source-period layer contains no pieces.')
    episode = world.id
    actors, records = spawn_fixed_period_meshes(world, layer['pieces'])
    try:
        snapshot = (world.get_snapshot() if world.get_settings().synchronous_mode
                    else world.wait_for_tick(120.0))
        print(json.dumps(dict(event='source_period_on', map=current_map, world_id=episode,
                              actors=readback_period_meshes(actors, records, snapshot))), flush=True)
        if command:
            return subprocess.run(command).returncode
        input('Layer active. Press Enter to remove it.\n')
        return 0
    finally:
        ids = [actor.id for actor in actors]
        current = client.get_world()
        if current.id == episode:
            errors = []
            for actor in reversed(actors):
                try:
                    if not actor.destroy() and actor.is_alive:
                        errors.append(str(actor.id))
                except RuntimeError as error:
                    errors.append(f'{actor.id}: {error}')
            if errors:
                raise RuntimeError('Could not remove source-period actors: ' + ', '.join(errors))
        print(json.dumps(dict(event='source_period_off', world_id=episode, actor_ids=ids,
                              world_reloaded=current.id != episode)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer', required=True, type=Path, help='JSON with map_name and pieces')
    parser.add_argument('--port', required=True, type=int, help='RPC port of the running world')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('command', nargs=argparse.REMAINDER,
                        help='Run a client command after --, or omit to inspect interactively')
    args = parser.parse_args()
    import carla
    import signal

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    client = carla.Client(args.host, args.port)
    client.set_timeout(600.0)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    return run_period(client, json.loads(args.layer.read_text()), command)


if __name__ == '__main__':
    raise SystemExit(main())
