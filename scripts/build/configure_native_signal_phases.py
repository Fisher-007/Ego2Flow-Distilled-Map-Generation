"""Configure signal phase groups using the configured Unreal editor.

Each group specifies ``junction_id`` and ordered ``cohorts`` with ``controller_id``,
``signal_ids``, and phase durations ``green_s``, ``yellow_s``, and ``red_s``.
"""
import json
from pathlib import Path


def signal_components():
    import unreal
    level = unreal.EditorLevelLibrary
    out = {}
    for a in level.get_all_level_actors():
        if not hasattr(a, 'get_traffic_light_component'):
            continue
        c = a.get_traffic_light_component()
        if c is not None:
            assert c.get_sign_id() not in out, c.get_sign_id()
            out[c.get_sign_id()] = (a, c)
    return out


def phase_snapshot(conditions):
    components = signal_components()
    result = []
    for spec in conditions:
        groups = {components[sid][1].get_group()
                  for row in spec['cohorts'] for sid in row['signal_ids']}
        assert len(groups) == 1
        group = next(iter(groups))
        rows = []
        for ctl in group.get_controllers():
            rows.append(dict(
                controller_id=ctl.get_controller_id(),
                signal_ids=sorted(c.get_sign_id() for c in ctl.get_traffic_lights()),
                green_s=float(ctl.get_green_time()),
                yellow_s=float(ctl.get_yellow_time()),
                red_s=float(ctl.get_red_time())))
        expected = [dict(
            controller_id=x['controller_id'], signal_ids=sorted(x['signal_ids']),
            green_s=x['green_s'], yellow_s=x['yellow_s'], red_s=x['red_s'])
            for x in spec['cohorts']]
        result.append(dict(
            junction_id=group.get_junction_id(), controllers=rows, expected=expected,
            frozen=group.is_frozen(), passed=rows == expected and not group.is_frozen()))
    return result


def configure_phase(spec):
    import unreal
    components = signal_components()
    ids = [sid for row in spec['cohorts'] for sid in row['signal_ids']]
    group = components[ids[0]][1].get_group()
    assert group.get_junction_id() == int(spec['junction_id'])
    controllers = {c.get_controller_id(): c for c in group.get_controllers()}
    assert all(components[s][1].get_group() == group for s in ids)
    existing = sorted(c.get_sign_id() for ctl in group.get_controllers()
                      for c in ctl.get_traffic_lights())
    assert existing == sorted(ids), (existing, ids)
    # State events change display materials; preserve the saved Blueprint refs.
    materials = [(c, [c.get_material(i) for i in range(c.get_num_materials())])
                 for sid in ids for c in components[sid][0].get_components_by_class(
                     unreal.StaticMeshComponent)]
    for ctl in controllers.values():
        ctl.empty_traffic_lights()
    group.set_editor_property('controllers', [])
    for sequence, row in enumerate(spec['cohorts']):
        ctl = controllers[row['controller_id']]
        ctl.set_sequence(sequence)
        group.add_controller(ctl)
        for sid in row['signal_ids']:
            ctl.add_traffic_light(components[sid][1])
        ctl.set_green_time(row['green_s'])
        ctl.set_yellow_time(row['yellow_s'])
        ctl.set_red_time(row['red_s'])
    for c, mats in materials:
        for i, m in enumerate(mats):
            c.set_material(i, m)
    # Restore saved material references before applying the new initial phase.
    # Otherwise the prior lens materials overwrite reset_group() state events.
    group.reset_group()
    group.set_frozen_group(False)
    result = phase_snapshot([spec])[0]
    assert result['passed'], result
    return result


def configure(map_uri, conditions_file, verify_only, output):
    import unreal
    level = unreal.EditorLevelLibrary
    conditions = json.loads(Path(conditions_file).read_text())['groups']
    if not level.load_level(map_uri):
        raise RuntimeError('Could not load ' + map_uri)
    if not verify_only:
        for spec in conditions:
            configure_phase(spec)
        if not level.save_current_level():
            raise RuntimeError('Could not save native signal phases')
    records = phase_snapshot(conditions)
    passed = all(row['passed'] for row in records)
    Path(output).write_text(json.dumps(dict(map=map_uri, conditions=conditions_file,
        groups=records, saved=not verify_only, passed=passed), indent=2) + '\n')
    if not passed:
        raise RuntimeError('Native signal phases differ from the supplied conditions')


def main():
    import argparse
    from scripts.build.editor_command import run_function
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True)
    parser.add_argument('--conditions', type=Path, required=True,
                        help='JSON containing groups with junction_id and ordered cohorts')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_function('scripts.build.configure_native_signal_phases', 'configure',
                 [args.map, str(args.conditions.resolve()), args.verify_only], args.output)


if __name__ == '__main__':
    main()
