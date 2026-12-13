"""Trace registered body and wheel positions against the saved level's vehicle collision profile."""
import argparse
import json
from pathlib import Path


def _vehicle_pose(world, level, probe, location):
    import unreal

    angles = probe['rotation_carla_deg']
    rotation = unreal.Rotator(pitch=angles['pitch'], yaw=angles['yaw'], roll=angles['roll'])
    parking = unreal.Vector(location.x, location.y, location.z + 30000.)
    transform = unreal.Transform(location=parking, rotation=rotation, scale=unreal.Vector(1, 1, 1))
    vehicle_class = unreal.EditorAssetLibrary.load_blueprint_class(probe['vehicle_blueprint'])
    if not vehicle_class:
        raise ValueError('Unknown vehicle blueprint: ' + probe['vehicle_blueprint'])
    game = unreal.get_default_object(unreal.GameplayStatics)
    actor = game.call_method('BeginDeferredActorSpawnFromClass', (
        world, vehicle_class, transform, unreal.SpawnActorCollisionHandlingMethod.ALWAYS_SPAWN, None))
    actor = game.call_method('FinishSpawningActor', (actor, transform))
    try:
        movement = actor.get_component_by_class(unreal.MovementComponent)
        body = movement.get_editor_property('updated_component') if movement else None
        if not isinstance(body, unreal.PrimitiveComponent):
            raise ValueError('Vehicle movement has no registered collision component: ' + probe['vehicle_blueprint'])
        actor.set_actor_location_and_rotation(location, rotation, False, True)
        pose = body.get_world_transform()
        objects = [getattr(unreal.ObjectTypeQuery, 'OBJECT_TYPE_QUERY'+str(i))
                   for i in probe.get('object_query_indices', range(1, 7))]
        hits = unreal.SystemLibrary.component_overlap_components(body, pose, objects, unreal.PrimitiveComponent, [actor])
        overlaps = []
        for component in hits or []:
            owner = component.get_owner()
            to_body = component.get_collision_response_to_channel(body.get_collision_object_type())
            from_body = body.get_collision_response_to_channel(component.get_collision_object_type())
            overlaps.append(dict(actor=owner.get_path_name(), actor_label=owner.get_actor_label(),
                                 component=component.get_path_name(), profile=str(component.get_collision_profile_name()),
                                 collision_enabled=str(component.get_collision_enabled()),
                                 to_vehicle=str(to_body), from_vehicle=str(from_body),
                                 blocking_pair=to_body==from_body==unreal.CollisionResponseType.ECR_BLOCK))
        origin, angles, scale = actor.get_actor_location(), actor.get_actor_rotation(), actor.get_actor_scale3d()
        return dict(movement=movement.get_class().get_name(), component=body.get_name(),
                    component_class=body.get_class().get_name(), profile=str(body.get_collision_profile_name()),
                    collision_enabled=str(body.get_collision_enabled()),
                    actor_origin_enu_m=[.01*origin.x, -.01*origin.y, .01*origin.z],
                    actor_rotation_carla_deg=dict(pitch=angles.pitch, yaw=angles.yaw, roll=angles.roll),
                    actor_scale=[getattr(scale, a) for a in 'xyz'],
                    component_scale=[getattr(pose.scale3d, a) for a in 'xyz'],
                    queried_object_types=[str(o) for o in objects], overlaps=overlaps)
    finally:
        level.destroy_actor(actor)


def inspect(map_uri, probes_file, output):
    import unreal

    level = unreal.EditorLevelLibrary
    if not level.load_level(map_uri):
        raise RuntimeError('Could not load ' + map_uri)
    world = level.get_editor_world()
    query = unreal.SystemLibrary
    vehicle = unreal.CollisionChannel.ECC_VEHICLE
    objects = [unreal.ObjectTypeQuery.OBJECT_TYPE_QUERY1, unreal.ObjectTypeQuery.OBJECT_TYPE_QUERY2]
    debug = unreal.DrawDebugTrace.NONE

    def centimeters(p):
        return unreal.Vector(100*p[0], -100*p[1], 100*p[2])

    def describe(hit):
        values = hit.to_tuple()
        actor = next((v for v in values if isinstance(v, unreal.Actor)), None)
        comp = next((v for v in values if isinstance(v, unreal.PrimitiveComponent)), None)
        point = values[5]
        result = dict(actor=actor.get_path_name() if actor else None, component=comp.get_path_name() if comp else None,
                      impact_enu_m=[point.x*.01, -point.y*.01, point.z*.01],
                      blocking_hit=bool(values[0]), starts_penetrating=bool(values[1]))
        if comp:
            result.update(collision_profile=str(comp.get_collision_profile_name()),
                          collision_enabled=str(comp.get_collision_enabled()),
                          response_to_vehicle=str(comp.get_collision_response_to_channel(vehicle)))
        return result

    probes = json.loads(Path(probes_file).read_text())
    results = []
    for p in probes:
        if 'vehicle_blueprint' in p:
            measured = _vehicle_pose(world, level, p, centimeters(p['origin_enu_m']))
            results.append(dict(probe=p, vehicle_component=measured))
            continue
        start, end = centimeters(p['start_enu_m']), centimeters(p['end_enu_m'])
        profile = p.get('vehicle_profile', 'Vehicle')
        measurements = []
        for detailed in (False, True):
            options = (detailed, [], debug, False)
            if 'half_size_m' in p:
                half = unreal.Vector(*[100*v for v in p['half_size_m']])
                angle = unreal.Rotator(**p['rotation_carla_deg'])
                first = query.box_trace_single_for_objects(world, start, end, half, angle, objects, *options)
                hits = query.box_trace_multi_by_profile(world, start, end, half, angle, profile, *options)
            else:
                first = query.line_trace_single_for_objects(world, start, end, objects, *options)
                hits = query.line_trace_multi_by_profile(world, start, end, profile, *options)
            measurements.append(dict(complex_collision=detailed, first_object=describe(first) if first else None,
                                     vehicle_profile_hits=[describe(h) for h in hits or []]))
        results.append(dict(probe=p, measurements=measurements))
    Path(output).write_text(json.dumps(dict(map=world.get_path_name(), probes=results), indent=2)+'\n')


def main():
    from scripts.build.editor_command import run_function

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True, help='Saved level asset URI')
    parser.add_argument('--probes', type=Path, required=True, help='Registered ENU rays, body sweeps or blueprint poses as a JSON list')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_function('scripts.build.inspect_vehicle_contacts', 'inspect', [args.map, str(args.probes.resolve())], args.output)


if __name__ == '__main__':
    main()
