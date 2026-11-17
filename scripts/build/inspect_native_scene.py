"""Read a native map's visible components, surface materials and lighting.

Run a read-only inspection through the configured Unreal editor.
"""
import json
from collections import Counter
from pathlib import Path


def value(v):
    import unreal
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (unreal.LinearColor, unreal.Color)):
        return [v.r, v.g, v.b, v.a]
    if isinstance(v, unreal.Vector):
        return [v.x, v.y, v.z]
    if isinstance(v, unreal.Object):
        return v.get_path_name()
    return str(v)


def properties(obj, names):
    result = {}
    for name in names:
        try:
            result[name] = value(obj.get_editor_property(name))
        except Exception:
            pass
    return result


def inspect(map_uri, output):
    import unreal
    from scripts.build.native_scene_state import component_state
    lib, level, edit = unreal.EditorAssetLibrary, unreal.EditorLevelLibrary, unreal.MaterialEditingLibrary
    if not level.load_level(map_uri):
        raise RuntimeError('Could not load ' + map_uri)
    components, lighting, counts, material_objects = {}, [], Counter(), {}
    for actor in level.get_all_level_actors():
        for c in actor.get_components_by_class(unreal.StaticMeshComponent):
            mesh = c.get_editor_property('static_mesh')
            if not mesh:
                continue
            state = component_state(c)
            state['actor_label'] = actor.get_actor_label()
            state['cast_shadow'] = c.get_editor_property('cast_shadow')
            b, t = mesh.get_bounds(), c.get_world_transform()
            corners = [t.transform_location(b.origin + unreal.Vector(b.box_extent.x*x,
                       b.box_extent.y*y, b.box_extent.z*z))
                       for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]
            xyz = [[p.x/100, -p.y/100, p.z/100] for p in corners]
            state['bounds_enu_m'] = [[min(p[i] for p in xyz) for i in range(3)],
                                     [max(p[i] for p in xyz) for i in range(3)]]
            components[c.get_path_name().split(':PersistentLevel.', 1)[-1]] = state
            if state['visible'] and not state['hidden_in_game']:
                counts.update(m for m in state['materials'] if m)
                for m in c.get_materials():
                    if m:
                        material_objects[m.get_path_name()] = m
        if any(s in (actor.get_class().get_name()+' '+actor.get_name()).lower()
               for s in ['sky', 'weather', 'directional', 'fog', 'postprocess']):
            item = dict(actor=actor.get_name(), class_name=actor.get_class().get_name(),
                        properties=properties(actor, ['bHidden', 'Weather']), components=[])
            for c in actor.get_components_by_class(unreal.ActorComponent):
                row = dict(name=c.get_name(), class_name=c.get_class().get_name())
                row['properties'] = properties(c, ['Intensity','LightColor','bVisible','bHiddenInGame',
                    'bAffectsWorld','Temperature','bUseTemperature','AtmosphereSunLightIndex',
                    'SourceType','Cubemap','bRealTimeCapture','RayleighScatteringScale',
                    'RayleighScattering','MieScatteringScale','MieScattering','SkyLuminanceFactor',
                    'FogDensity','bEnableVolumetricFog','CloudLayerBottomAltitude','Material'])
                if row['properties']:
                    item['components'].append(row)
            lighting.append(item)
    surfaces = []
    for path, count in counts.most_common():
        if not any(s in path.lower() for s in ['asphalt','road','ground','terrain','facade','sky','concrete']):
            continue
        m = material_objects[path]
        row = dict(material=path, visible_components=count, class_name=m.get_class().get_name())
        if isinstance(m, unreal.Material):
            pending = [edit.get_material_property_input_node(m, p) for p in
                       [unreal.MaterialProperty.MP_BASE_COLOR, unreal.MaterialProperty.MP_EMISSIVE_COLOR]]
            nodes, seen = [], set()
            while pending:
                n = pending.pop()
                if n is None or n.get_name() in seen:
                    continue
                seen.add(n.get_name())
                nodes.append(dict(name=n.get_name(), class_name=n.get_class().get_name(),
                    properties=properties(n, ['constant','r','const_a','const_b','texture',
                                              'parameter_name','default_value'])))
                pending.extend(edit.get_inputs_for_material_expression(m, n))
            row['color_nodes'] = nodes
        surfaces.append(row)
    report = dict(map=map_uri, components=components, lighting=lighting, surfaces=surfaces,
                  material_counts=dict(counts), saved=False)
    Path(output).write_text(json.dumps(report)+'\n')
    print('SCENE_INSPECTED', map_uri, len(components), len(surfaces), flush=True)


def main():
    import argparse
    from scripts.build.editor_command import run_function
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True, help='Native map asset URI')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_function('scripts.build.inspect_native_scene', 'inspect', [args.map], args.output)


if __name__ == '__main__':
    main()
