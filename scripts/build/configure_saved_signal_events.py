"""Persist source signal overlap callbacks in copied native Blueprints."""
import copy
import json
from pathlib import Path

from scripts.build.configure_saved_signal_volumes import transform, transform_error, vector


def material_snapshot(material):
    """Keep material values across level loads, without retaining transient UObjects."""
    import unreal
    if material is None:
        return None
    if not isinstance(material, unreal.MaterialInstanceDynamic):
        return dict(kind='asset', path=material.get_path_name())
    parent = material.get_editor_property('parent')
    result = dict(kind='dynamic', parent=parent.get_path_name())
    for kind in ('scalar', 'vector', 'texture'):
        rows = []
        for parameter in material.get_editor_property(kind + '_parameter_values'):
            info = parameter.get_editor_property('parameter_info')
            value = parameter.get_editor_property('parameter_value')
            if kind == 'vector':
                value = [value.r, value.g, value.b, value.a]
            elif kind == 'texture':
                value = value.get_path_name() if value else None
            rows.append(dict(name=str(info.name), association=str(info.association),
                             index=info.index, value=value))
        result[kind] = sorted(rows, key=lambda row: (row['name'], row['association'], row['index']))
    return result


def restore_material(component, index, saved):
    """Restore values on the new component's MID so Blueprint references stay live."""
    import unreal
    if saved is None or saved['kind'] == 'asset':
        material = unreal.load_object(None, saved['path']) if saved else None
        component.set_material(index, material)
        mode = 'persistent_asset'
    else:
        parent = unreal.load_object(None, saved['parent'])
        material = component.get_material(index)
        reuse = (isinstance(material, unreal.MaterialInstanceDynamic)
                 and material.get_editor_property('parent').get_path_name() == saved['parent'])
        if reuse:
            mode = 'existing_component_dynamic_instance'
        else:
            material = component.create_dynamic_material_instance(index, parent)
            mode = 'new_component_dynamic_instance'
        for kind in ('scalar', 'vector', 'texture'):
            for row in saved[kind]:
                if row['association'] != str(unreal.MaterialParameterAssociation.GLOBAL_PARAMETER):
                    raise ValueError('Signal material has a layered parameter: ' + row['name'])
                value = row['value']
                if kind == 'vector':
                    value = unreal.LinearColor(*value)
                elif kind == 'texture':
                    value = unreal.load_object(None, value) if value else None
                getattr(material, 'set_' + kind + '_parameter_value')(row['name'], value)
    actual = material_snapshot(component.get_material(index))
    if actual != saved:
        raise RuntimeError('Restored signal material differs: ' + json.dumps(dict(
            component=component.get_name(), slot=index, expected=saved, actual=actual)))
    return dict(component=component.get_name(), slot=index, mode=mode,
                before=saved, after=actual)


def controller_snapshot():
    """Read saved membership and phase data without changing controller state."""
    import unreal
    groups = []
    for group in unreal.EditorLevelLibrary.get_all_level_actors():
        if not isinstance(group, unreal.TrafficLightGroup):
            continue
        controllers = []
        for controller in group.get_controllers():
            members = []
            for component in controller.get_traffic_lights():
                members.append(None if component is None else dict(
                    owner=component.get_owner().get_name(), name=component.get_name(),
                    signal_id=component.get_sign_id(),
                    current_component=component == component.get_owner().get_traffic_light_component()))
            controllers.append(dict(
                name=controller.get_name(), id=controller.get_controller_id(),
                sequence=controller.get_sequence(),
                current_state=controller.get_editor_property('current_state'),
                elapsed=controller.get_elapsed_time(),
                stages=[dict(state=str(stage.state), time=stage.time)
                        for stage in controller.get_editor_property('light_states')],
                members=members))
        groups.append(dict(name=group.get_name(), junction_id=group.get_junction_id(),
                           frozen=group.is_frozen(),
                           current_controller=group.get_editor_property('current_controller'),
                           controllers=controllers))
    return sorted(groups, key=lambda group: group['name'])


def configure(source_map, target_map, signal_ids, output):
    import unreal
    level, assets = unreal.EditorLevelLibrary, unreal.EditorAssetLibrary
    if assets.does_asset_exist(target_map):
        raise ValueError('Use a new target map for native event configuration')
    if not level.load_level(source_map):
        raise RuntimeError('Cannot load source map')

    def signals():
        result = {}
        for actor in level.get_all_level_actors():
            if hasattr(actor, 'get_traffic_light_component'):
                component = actor.get_traffic_light_component()
                if component and component.get_sign_id() in signal_ids:
                    result[component.get_sign_id()] = actor
        if set(result) != set(signal_ids):
            raise ValueError('Source signal identity set differs')
        return result

    def snapshot(actor):
        box = actor.get_components_by_class(unreal.BoxComponent)[0]
        return dict(actor=transform(actor.get_actor_transform()),
                    displays={m.get_name(): transform(m.get_world_transform())
                              for m in actor.get_components_by_class(unreal.StaticMeshComponent)},
                    box=transform(box.get_world_transform()),
                    box_extent_cm=vector(box.get_unscaled_box_extent()),
                    box_world_extent_cm=vector(box.get_scaled_box_extent()))

    requested_signal_ids = list(signal_ids)
    source_actors = signals()
    # Package remapping changes every instance of a copied Blueprint class.
    # Preserve those dependent instances even when only some IDs initiated it.
    source_classes = {actor.get_class().get_path_name() for actor in source_actors.values()}
    for actor in level.get_all_level_actors():
        if actor.get_class().get_path_name() in source_classes:
            component = actor.get_traffic_light_component()
            source_actors[component.get_sign_id()] = actor
    signal_ids = list(source_actors)
    before = {sid: snapshot(actor) for sid, actor in source_actors.items()}
    source_controllers = controller_snapshot()
    # A copied Blueprint class can reconstruct SCS components from class defaults.
    # Carry the already placed source instance overrides to the copied class.
    instances = {}
    for sid, actor in source_actors.items():
        box = actor.get_components_by_class(unreal.BoxComponent)[0]
        instances[sid] = dict(
            transforms={c.get_name(): c.get_world_transform()
                        for c in actor.get_components_by_class(unreal.SceneComponent)},
            box_extent=box.get_unscaled_box_extent(),
            box_collision=box.get_collision_enabled(),
            box_overlap=box.get_editor_property('generate_overlap_events'),
            meshes={c.get_name(): dict(
                mesh=(c.get_editor_property('static_mesh').get_path_name()
                      if c.get_editor_property('static_mesh') else None),
                materials=[material_snapshot(c.get_material(i)) for i in range(c.get_num_materials())],
                visible=c.get_editor_property('visible'),
                hidden=c.get_editor_property('hidden_in_game'),
                collision=c.get_collision_profile_name())
                    for c in actor.get_components_by_class(unreal.StaticMeshComponent)})
    packages = {source_map: target_map}
    blueprints = {}
    targets_by_source = {}
    for sid, actor in source_actors.items():
        source = actor.get_class().get_path_name().split('.')[0]
        if source not in targets_by_source:
            # Keep each source class identifiable, including stock companion classes.
            target = target_map.rsplit('/', 1)[0] + '/Signals/' + sid + '/' + source.rsplit('/', 1)[-1]
            targets_by_source[source] = target
            packages[source] = target
        blueprints[sid] = targets_by_source[source]
    for source in packages:
        # The level package is already loaded; EditorAssetLibrary excludes maps.
        if source == source_map:
            continue
        if assets.load_asset(source) is None:
            raise RuntimeError('Cannot load package copy source: ' + source)
    if not unreal.MapBuilderAssetLibrary.copy_asset_packages(packages):
        raise RuntimeError('Cannot copy map with private Blueprint references')
    if not level.load_level(target_map):
        raise RuntimeError('Cannot load copied map')
    # Persist the remapped private class references before compiling those classes.
    # Compile while the target map is unloaded so placed components are not reinstanced.
    copied_before_compile = {sid: snapshot(a) for sid, a in signals().items()}
    if not level.save_current_level():
        raise RuntimeError('Cannot save copied private class references')
    if not level.load_level(source_map):
        raise RuntimeError('Cannot unload target map for Blueprint compilation')
    for path in dict.fromkeys(blueprints.values()):
        blueprint = assets.load_asset(path)
        if not unreal.MapBuilderAssetLibrary.configure_blueprint_overlap_callbacks(
                blueprint, 'BoxTrigger', 'GetTrafficLightComponent',
                'OnBeginOverlapTriggerBox', 'OnEndOverlapTriggerBox'):
            raise RuntimeError('Cannot configure existing native overlap calls: ' + path)
        if not assets.save_loaded_asset(blueprint, only_if_is_dirty=False):
            raise RuntimeError('Cannot save configured Blueprint: ' + path)
    if not level.load_level(target_map):
        raise RuntimeError('Cannot reload the map with compiled private classes')
    copied_actors = signals()
    converted_actor_owners = {}
    class_conversions = []
    for sid, actor in list(copied_actors.items()):
        expected = blueprints[sid]
        actual = actor.get_class().get_path_name().split('.')[0]
        if actual == expected:
            continue
        # Rooted stock assets can be copied without AdvancedCopy replacing their
        # placed instances. Convert only the affected copied-world actor. The
        # commandlet's empty editor selection makes ConvertActors' return empty
        # even when the actual conversion succeeds; inspect the world instead.
        name, label = actor.get_name(), actor.get_actor_label()
        actor_transform = transform(actor.get_actor_transform())
        generated_class = assets.load_blueprint_class(expected)
        level.convert_actors([actor], generated_class, '')
        candidates = [a for a in level.get_all_level_actors()
                      if a.get_class() == generated_class and a.get_actor_label() == label]
        if len(candidates) != 1:
            raise RuntimeError('Cannot identify converted source signal: ' + json.dumps(dict(
                signal_id=sid, source_actor=name, label=label, target=expected,
                candidates=[a.get_name() for a in candidates])))
        replacement = candidates[0]
        placement_error = transform_error(actor_transform, transform(replacement.get_actor_transform()))
        if (placement_error['position_m'] > .002 or placement_error['angle_deg'] > .001
                or placement_error['scale'] > 1e-6):
            raise RuntimeError('Signal class conversion changed placement: ' + json.dumps(placement_error))
        replacement.get_traffic_light_component().set_sign_id(sid)
        copied_actors[sid] = replacement
        converted_actor_owners[name] = replacement.get_name()
        class_conversions.append(dict(signal_id=sid, source_actor=name,
                                      actor=replacement.get_name(), label=label,
                                      source_blueprint=actual, blueprint=expected,
                                      preserved_transform_errors=placement_error))
    records = []
    for sid, actor in copied_actors.items():
        reconstructed = snapshot(actor)
        saved = instances[sid]
        material_records = []
        for component in actor.get_components_by_class(unreal.StaticMeshComponent):
            state = saved['meshes'][component.get_name()]
            component.set_static_mesh(unreal.load_object(None, state['mesh']) if state['mesh'] else None)
            for index, material in enumerate(state['materials']):
                material_records.append(restore_material(component, index, material))
            component.set_visibility(state['visible'], False)
            component.set_hidden_in_game(state['hidden'], False)
            component.set_collision_profile_name(state['collision'])
        def depth(component):
            value = 0
            while component.get_attach_parent():
                value += 1
                component = component.get_attach_parent()
            return value
        for component in sorted(actor.get_components_by_class(unreal.SceneComponent), key=depth):
            component.set_world_transform(saved['transforms'][component.get_name()], False, True)
        box = actor.get_components_by_class(unreal.BoxComponent)[0]
        box.set_box_extent(saved['box_extent'], True)
        box.set_collision_enabled(saved['box_collision'])
        box.set_editor_property('generate_overlap_events', saved['box_overlap'])

        actual_blueprint = actor.get_class().get_path_name().split('.')[0]
        if actual_blueprint != blueprints[sid]:
            raise RuntimeError('Copied signal Blueprint differs: ' + json.dumps(dict(
                signal_id=sid, actual=actual_blueprint, expected=blueprints[sid])))
        after = snapshot(actor)
        errors = {'actor': transform_error(before[sid]['actor'], after['actor']),
                  'box': transform_error(before[sid]['box'], after['box'])}
        errors.update({name: transform_error(t, after['displays'][name])
                       for name, t in before[sid]['displays'].items()})
        extent_error_m = max(abs(a-b) for a,b in zip(
            before[sid]['box_world_extent_cm'], after['box_world_extent_cm'])) / 100.
        if any(e['position_m'] > .002 or e['angle_deg'] > .001 or e['scale'] > 1e-6
               for e in errors.values()) or extent_error_m > .002:
            Path(output + '.failure.json').write_text(json.dumps(dict(
                signal_id=sid, before=before[sid], after=after,
                preserved_transform_errors=errors, extent_error_m=extent_error_m), indent=2))
            raise RuntimeError('Blueprint event edit changed source geometry or Box dimensions')
        box = actor.get_components_by_class(unreal.BoxComponent)[0]
        bindings = {event: str(box.get_editor_property(event)) for event in
                    ('on_component_begin_overlap', 'on_component_end_overlap')}
        records.append(dict(signal_id=sid, blueprint=blueprints[sid], before=before[sid],
                            after=after, reconstructed_before_instance_restore=reconstructed,
                            material_restore=material_records,
                            preserved_transform_errors=errors, extent_error_m=extent_error_m,
                            actual_callback_bindings=bindings))
    # Blueprint reconstruction invalidates serialized component references in
    # controllers. Reconnect the saved members through the existing native API;
    # keep each controller object and its phase data intact.
    controllers_before_reconnect = controller_snapshot()
    actors_by_name = {actor.get_name(): actor for actor in level.get_all_level_actors()}
    for group_state in source_controllers:
        group = actors_by_name[group_state['name']]
        controllers = {controller.get_name(): controller for controller in group.get_controllers()}
        for state in group_state['controllers']:
            if not any(member and member['signal_id'] in signal_ids for member in state['members']):
                continue
            controller = controllers[state['name']]
            controller.empty_traffic_lights()
            for member in state['members']:
                actor = actors_by_name[converted_actor_owners.get(member['owner'], member['owner'])]
                component = actor.get_traffic_light_component()
                if component.get_name() != member['name'] or component.get_sign_id() != member['signal_id']:
                    raise RuntimeError('Copied controller member identity differs')
                controller.add_traffic_light(component)
    target_controllers = controller_snapshot()
    expected_controllers = copy.deepcopy(source_controllers)
    for group_state in expected_controllers:
        for state in group_state['controllers']:
            for member in state['members']:
                if member:
                    member['owner'] = converted_actor_owners.get(member['owner'], member['owner'])
    if target_controllers != expected_controllers:
        raise RuntimeError('Copied controller membership or phase data differs from source')
    if not level.save_current_level():
        raise RuntimeError('Cannot save copied signal event map')
    report = dict(source_map=source_map, map=target_map, copied_packages=packages,
                  requested_signal_ids=requested_signal_ids,
                  affected_signal_ids=signal_ids,
                  class_conversions=class_conversions,
                  converted_actor_owners=converted_actor_owners,
                  source_controllers=source_controllers,
                  expected_controllers=expected_controllers,
                  controllers_before_reconnect=controllers_before_reconnect,
                  target_controllers=target_controllers,
                  signals=records, copied_before_compile=copied_before_compile, source_displays_and_actor_anchors_unchanged=True,
                  scope='Persistent private Blueprint event graph only; cold read and native lifecycle checks remain required.')
    Path(output).write_text(json.dumps(report, indent=2) + '\n')
    return report
