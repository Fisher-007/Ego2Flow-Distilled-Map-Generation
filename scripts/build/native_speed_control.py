"""Create CARLA speed limit controls for observed signs."""
def control_speed_kmh(source_value, source_unit):
    factors = {'mph': 1.609344, 'km/h': 1.0, 'm/s': 3.6}
    return float(source_value) * factors[source_unit]


def create_control_only_speed_factory(unreal, asset_path):
    lib = unreal.EditorAssetLibrary
    if lib.does_asset_exist(asset_path):
        raise ValueError('Use a new private native control asset')
    folder, name = asset_path.rsplit('/', 1)
    factory = unreal.BlueprintFactory()
    factory.set_editor_property('parent_class', unreal.TrafficSignBase)
    blueprint = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        name, folder, unreal.Blueprint, factory)
    if blueprint is None:
        raise RuntimeError('Native speed control creation failed')
    generated = lib.load_blueprint_class(asset_path)
    default = unreal.get_default_object(generated)
    default.set_traffic_sign_state(unreal.TrafficSignState.UNKNOWN)
    default.set_actor_hidden_in_game(False)
    default.set_actor_enable_collision(True)
    if default.get_components_by_class(unreal.StaticMeshComponent):
        raise RuntimeError('Control-only factory unexpectedly contains a visual')
    if not lib.save_loaded_asset(blueprint, only_if_is_dirty=False):
        raise RuntimeError('Native speed control save failed')
    return generated


def add_native_speed_factory(manager, subtype, generated):
    models = dict(manager.get_editor_property('speed_limit_models'))
    if subtype in models:
        raise ValueError('Requested speed subtype is already installed')
    before = {str(k): v.get_path_name() for k, v in models.items()}
    models[subtype] = generated
    manager.set_editor_property('speed_limit_models', models)
    after = {str(k): v.get_path_name() for k, v in
             dict(manager.get_editor_property('speed_limit_models')).items()}
    expected = dict(before)
    expected[subtype] = generated.get_path_name()
    if after != expected:
        raise RuntimeError('Native speed factory edit changed an unrelated entry')
    return {'before': before, 'after': after, 'added_subtype': subtype}
