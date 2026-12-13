"""Read static mesh placement, visibility, materials, and collision state."""

from collections import Counter


def component_state(c):
    t=c.get_world_transform()
    return dict(mesh=c.get_editor_property('static_mesh').get_path_name(),
        transform={k:[getattr(getattr(t,k),a)for a in axes]for k,axes in [('translation','xyz'),('rotation','xyzw'),('scale3d','xyz')]},
        materials=[c.get_material(i).get_path_name() if c.get_material(i) else None for i in range(c.get_num_materials())],
        visible=c.is_visible(),hidden_in_game=c.get_editor_property('hidden_in_game'),
        collision=str(c.get_collision_profile_name()))

def static_components():
    import unreal
    return {c.get_path_name():c for a in unreal.EditorLevelLibrary.get_all_level_actors()
            for c in a.get_components_by_class(unreal.StaticMeshComponent) if c.get_editor_property('static_mesh')}


def local_identity(value):
    if isinstance(value, str) and ':PersistentLevel.' in value:
        return ':PersistentLevel.' + value.split(':PersistentLevel.', 1)[1]
    if isinstance(value, list):
        return [local_identity(x) for x in value]
    if isinstance(value, dict):
        return {local_identity(k): local_identity(v) for k, v in value.items()}
    return value


def snapshot():
    import unreal
    from scripts.build.install_observed_signal_heads import native_control_snapshot
    actors = unreal.EditorLevelLibrary.get_all_level_actors()
    components = {}
    classes = Counter()
    for actor in actors:
        classes[actor.get_class().get_path_name()] += 1
        for component in actor.get_components_by_class(unreal.StaticMeshComponent):
            if component.get_editor_property('static_mesh'):
                state = component_state(component)
                state['cast_shadow'] = component.get_editor_property('cast_shadow')
                components[component.get_path_name()] = state
    return local_identity(dict(components=components, actor_classes=dict(classes),
                               controls=native_control_snapshot(unreal)))


def difference(before, after):
    old, new = before['components'], after['components']
    return dict(missing=sorted(set(old) - set(new)), extra=sorted(set(new) - set(old)),
                changed=[key for key in old if key in new and old[key] != new[key]],
                actor_classes_equal=before['actor_classes'] == after['actor_classes'],
                controls_equal=before['controls'] == after['controls'])
