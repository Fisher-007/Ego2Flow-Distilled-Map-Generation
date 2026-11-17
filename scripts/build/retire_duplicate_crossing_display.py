"""Hide duplicate crossing displays using the configured Unreal editor.

Conditions identify retained and retired meshes from the source crossing export.
"""
import json
from pathlib import Path


def configure(conditions, output):
    import unreal

    spec = json.loads(Path(conditions).read_text())
    level = unreal.EditorLevelLibrary
    if not level.load_level(spec['map']):
        raise RuntimeError('Could not load candidate map')
    selections = {r['mesh_name']: (role, r) for role in ('kept', 'retired')
                  for r in spec[role]}
    found = {name: [] for name in selections}
    for actor in level.get_all_level_actors():
        for component in actor.get_components_by_class(unreal.StaticMeshComponent):
            mesh = component.get_editor_property('static_mesh')
            if (mesh and mesh.get_name() in found and component.is_visible()
                    and not component.get_editor_property('hidden_in_game')):
                found[mesh.get_name()].append(component)
    counts = {name: len(parts) for name, parts in found.items()}
    if any(n != 1 for n in counts.values()):
        raise ValueError('Expected one active display per selected mesh: ' + str(counts))
    records = []
    for name, components in found.items():
        component = components[0]
        role, source = selections[name]
        if role == 'retired':
            component.set_visibility(False)
            component.set_hidden_in_game(True)
            component.set_collision_profile_name('NoCollision')
        records.append(dict(source, role=role, component=component.get_path_name(),
                            mesh=component.get_editor_property('static_mesh').get_path_name(),
                            visible=bool(component.is_visible()),
                            hidden_in_game=bool(component.get_editor_property('hidden_in_game')),
                            collision=str(component.get_collision_profile_name())))
    if not level.save_current_level():
        raise RuntimeError('Could not save candidate map')
    Path(output).write_text(json.dumps(dict(
        map=spec['map'], conditions=conditions, records=records,
        source_log=spec['source_log'], reason=spec['reason'], passed=True,
        scope='Only selected duplicate display visibility changed. Original source annotations and road/navigation geometry retained; rendered verification follows.'
    ), indent=2) + '\n')


def main():
    import argparse
    from scripts.build.editor_command import run_function
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', type=Path, required=True,
                        help='JSON with map, source_log, reason, and kept/retired mesh_name records')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_function('scripts.build.retire_duplicate_crossing_display', 'configure',
                 [str(args.conditions.resolve())], args.output)


if __name__ == '__main__':
    main()
