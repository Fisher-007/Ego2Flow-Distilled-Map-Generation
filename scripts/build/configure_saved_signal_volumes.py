"""Configure existing saved CARLA signal boxes without moving source displays."""
import json
import math
from pathlib import Path


def vector(value):
    return [float(value.x), float(value.y), float(value.z)]


def transform(value):
    return dict(location_cm=vector(value.translation),
                rotation=vector(value.rotation.euler()), scale=vector(value.scale3d))


def transform_error(before, after):
    return dict(position_m=math.sqrt(sum((a - b) ** 2 for a, b in
                                       zip(before['location_cm'], after['location_cm']))) / 100.,
                angle_deg=max(abs((a - b + 180.) % 360. - 180.)
                              for a, b in zip(before['rotation'], after['rotation'])),
                scale=max(abs(a - b) for a, b in zip(before['scale'], after['scale'])))


def configure(source_map, target_map, conditions_file, output):
    import unreal
    level = unreal.EditorLevelLibrary
    conditions = json.loads(Path(conditions_file).read_text(encoding='utf-8'))
    if unreal.EditorAssetLibrary.does_asset_exist(target_map):
        raise ValueError('Use a new target level for saved trigger configuration')
    if not level.new_level_from_template(target_map, source_map):
        raise RuntimeError('Cannot clone source level')
    actors = {}
    for actor in level.get_all_level_actors():
        if hasattr(actor, 'get_traffic_light_component'):
            component = actor.get_traffic_light_component()
            if component:
                actors[component.get_sign_id()] = actor
    records = []
    for condition in conditions['signals']:
        actor = actors[condition['signal_id']]
        boxes = actor.get_components_by_class(unreal.BoxComponent)
        if len(boxes) != 1:
            raise ValueError('Expected one existing Blueprint box: ' + actor.get_actor_label())
        box = boxes[0]
        meshes = actor.get_components_by_class(unreal.StaticMeshComponent)
        before = dict(actor=transform(actor.get_actor_transform()),
                      displays={c.get_name(): transform(c.get_world_transform()) for c in meshes},
                      box=transform(box.get_world_transform()),
                      box_extent_cm=vector(box.get_unscaled_box_extent()),
                      collision=str(box.get_collision_enabled()),
                      overlap=box.get_editor_property('generate_overlap_events'))
        box.set_world_location_and_rotation(
            unreal.Vector(*[100. * v for v in condition['center_carla_m']]),
            unreal.Rotator(pitch=0., yaw=condition['yaw_carla_deg'], roll=0.), False, True)
        # SetBoxExtent takes unscaled component-space dimensions. Source light
        # Blueprints may retain a non-unit scale on the trigger component.
        box_scale = vector(box.get_world_transform().scale3d)
        box.set_box_extent(unreal.Vector(*[100. * v / abs(scale)
            for v, scale in zip(condition['extent_m'], box_scale)]), True)
        box.set_collision_enabled(unreal.CollisionEnabled.QUERY_ONLY)
        box.set_editor_property('generate_overlap_events', True)
        # Preserve actor metadata. Editing an Actor property reruns Blueprint
        # construction and invalidates cached component objects in UE4.26.
        box = actor.get_components_by_class(unreal.BoxComponent)[0]
        meshes = actor.get_components_by_class(unreal.StaticMeshComponent)
        after = dict(actor=transform(actor.get_actor_transform()),
                     displays={c.get_name(): transform(c.get_world_transform()) for c in meshes},
                     box=transform(box.get_world_transform()),
                     box_extent_cm=vector(box.get_unscaled_box_extent()),
                     collision=str(box.get_collision_enabled()),
                     overlap=box.get_editor_property('generate_overlap_events'))
        errors = {'actor': transform_error(before['actor'], after['actor'])}
        errors.update({name: transform_error(value, after['displays'][name])
                       for name, value in before['displays'].items()})
        # Match the existing source-head installer's 2 mm positional precision;
        # UE component updates need not retain identical float representations.
        if any(e['position_m'] > .002 or e['angle_deg'] > .001 or e['scale'] > 1e-6
               for e in errors.values()):
            Path(output + '.failure.json').write_text(json.dumps(
                dict(signal_id=condition['signal_id'], before=before, after=after,
                     transform_errors=errors), indent=2))
            raise RuntimeError('Saved box edit moved the logical actor or source displays')
        records.append(dict(signal_id=condition['signal_id'], actor=actor.get_actor_label(),
                            box=box.get_name(), condition=condition, before=before, after=after,
                            preserved_transform_errors=errors))
    if not level.save_current_level():
        raise RuntimeError('Cannot save configured signal volumes')
    report = dict(source_map=source_map, map=target_map, signals=records,
                  source_displays_and_actor_anchors_unchanged=True,
                  scope='Saved Blueprint boxes only; new-process and actual control checks are separate.')
    Path(output).write_text(json.dumps(report, indent=2) + '\n')
    return report
