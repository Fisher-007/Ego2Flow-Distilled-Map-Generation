"""Read static mesh placement, visibility, materials, and collision state."""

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
