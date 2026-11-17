"""Share one observed physical signal group across selected approaches.

Per-approach geometry and phase bindings come from add_observed_signal_entries.
OpenDRIVE signal references retain their separate lane validities while one
logical identity drives the measured physical heads.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from scripts.scene.add_observed_signal_entries import compile_observed


def compile_grouped(scene, metadata, navigation, conditions, output):
    import carla
    output.mkdir(parents=True, exist_ok=True)
    per_approach = output / 'per_approach'
    before = compile_observed(scene, metadata, navigation, conditions, per_approach)
    manifest = json.loads((per_approach / 'signal_bindings.json').read_text())
    root = ET.parse(per_approach / 'roads.xodr').getroot()
    bindings = {x['signal_id']: x for x in manifest['bindings']}
    members = {x['signal_id']: x for x in manifest['native_group_members']}
    assigned = set()
    grouping = []
    for group in conditions['physical_groups']:
        primary = str(group['signal_id'])
        selected = [str(x) for x in group['member_signal_ids']]
        if primary not in selected or len(selected) != len(set(selected)) or assigned.intersection(selected):
            raise ValueError('Physical groups must name distinct observed approach identities')
        rows = [bindings[sid] for sid in selected]
        identity = {(x['junction_id'], x['source_signal_id'], tuple(x['phase_states'])) for x in rows}
        if len(identity) != 1 or not group['evidence']:
            raise ValueError('Grouped observed approaches need one source junction and identical phase sequences')
        merged = deepcopy(bindings[primary])
        merged['approaches'] = [deepcopy(a) for x in rows for a in x['approaches']]
        merged['observed_head'] = group['display_head_ids']
        merged['physical_group_condition'] = deepcopy(group)
        primary_member = deepcopy(members[primary])
        primary_member['observed_head'] = group['display_head_ids']
        primary_member['controlled_source_lane_ids'] = [a['lane_id'] for a in merged['approaches']]
        removed_controllers = {bindings[sid]['controller_id'] for sid in selected if sid != primary}
        references = []
        for road in root.findall('road'):
            signals = road.find('signals')
            if signals is None:
                continue
            for element in list(signals):
                sid = element.get('id')
                if sid not in selected or sid == primary:
                    continue
                if element.tag != 'signal':
                    raise ValueError('Expected the newly compiled per-approach signal definition')
                ref = ET.Element('signalReference', id=primary, s=element.get('s'),
                                 t=element.get('t'), orientation=element.get('orientation'))
                for validity in element.findall('validity'):
                    ref.append(deepcopy(validity))
                signals.insert(list(signals).index(element), ref)
                signals.remove(element)
                references.append(dict(road_id=int(road.get('id')), attributes=dict(ref.attrib),
                                       validities=[dict(v.attrib) for v in ref.findall('validity')]))
        for parent in [root] + root.findall('junction'):
            for controller in list(parent.findall('controller')):
                if controller.get('id') in removed_controllers:
                    parent.remove(controller)
        for sid in selected:
            del bindings[sid]
            del members[sid]
        bindings[primary] = merged
        members[primary] = primary_member
        assigned.update(selected)
        grouping.append(dict(condition=group, retained_signal_id=primary,
                             retained_controller_id=merged['controller_id'], references=references,
                             source_approaches=primary_member['controlled_source_lane_ids']))
    text = ET.tostring(root, encoding='unicode') + '\n'
    native = carla.Map('grouped_observed_signals', text)
    checks = []
    for binding in bindings.values():
        actual = {(int(x.road_id), lo, hi)
                  for x in native.get_all_landmarks_from_id(binding['signal_id'])
                  for lo, hi in x.get_lane_validities()}
        expected = {(a['road_id'], a['xodr_lane_id'], a['xodr_lane_id']) for a in binding['approaches']}
        checks.append(dict(signal_id=binding['signal_id'], actual_lane_validities=sorted(actual),
                           expected_lane_validities=sorted(expected), passed=actual == expected))
    if not all(x['passed'] for x in checks):
        raise ValueError('Grouped signal references differ from selected source approaches')
    manifest.update(bindings=list(bindings.values()), native_group_members=list(members.values()),
                    signal_count=len(bindings), controller_count=len(bindings),
                    signal_reference_count=sum(len(x['references']) for x in grouping),
                    physical_grouping=grouping)
    manifest['validation'].update(carla_offline_grouped_lane_references_match=True,
                                  runtime_actor_and_stop_response_checked=False)
    manifest['assumptions'] = [
        'Grouped source approaches share the selected logical identity; per-lane source links and phase bindings are retained.'
        if item == 'Selected source entries retain separate logical control identities.' else item
        for item in manifest['assumptions']]
    report = dict(passed=True, source_navigation=str(navigation), per_approach_review=before,
                  physical_groups=grouping, native_reference_checks=checks,
                  source_road_geometry_topology_permissions_unchanged=True,
                  source_junction_connections_unchanged=True,
                  scope='Explicit source group with identical phase sequences and native signal references. Source timing provenance is retained. Physical heads, saved controller and affected-lane response require runtime validation.')
    (output / 'roads.xodr').write_text(text)
    for name, value in [('signal_bindings', manifest), ('review', report)]:
        (output / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'roads', 'conditions', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    read = lambda path: json.loads(path.read_text())
    result = compile_grouped(read(a.scene), read(a.roads / 'road_lane_ids.json'),
                             a.roads / 'roads.xodr', read(a.conditions), a.output)
    shutil.copyfile(a.roads / 'road_lane_ids.json', a.output / 'road_lane_ids.json')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
