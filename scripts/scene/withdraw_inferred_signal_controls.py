"""Remove selected inferred controls from compiled OpenDRIVE.

``withdraw_controls`` edits the supplied XML root and returns an updated copy
of the combined signal-binding manifest plus the retired source records.
Each decision names signal_id, controller_id, source_signal_id and the exact
native_approaches as [road_id, lane_id] pairs, with its source evidence/reason.
"""
import copy
import xml.etree.ElementTree as ET


def withdraw_controls(root, manifest, decisions):
    result = copy.deepcopy(manifest)
    by_id = {b['signal_id']: b for b in result['bindings']}
    ids = {d['signal_id'] for d in decisions}
    controllers = set()
    retired = []
    for d in decisions:
        b = by_id[d['signal_id']]
        assert b['source_signal_id'] == d['source_signal_id'] and b['controller_id'] == d['controller_id']
        assert sorted((a['road_id'], a['xodr_lane_id']) for a in b['approaches']) == sorted(
            tuple(x) for x in d['native_approaches'])
        retired.append(dict(condition=d, binding=b))
        controllers.add(b['controller_id'])
    removed = []
    for road in root.findall('road'):
        for parent in road.findall('signals'):
            for item in list(parent):
                if item.get('id') in ids:
                    removed.append(dict(
                        road_id=int(road.get('id')), xml=ET.tostring(item, encoding='unicode')))
                    parent.remove(item)
    assert {ET.fromstring(r['xml']).get('id') for r in removed} == ids
    result['bindings'] = [b for b in result['bindings'] if b['signal_id'] not in ids]
    still_used = {b['controller_id'] for b in result['bindings']}
    empty = controllers - still_used
    removed_controllers = []
    for parent in [root, *root.findall('junction')]:
        for controller in list(parent.findall('controller')):
            if parent is root:
                for control in list(controller.findall('control')):
                    if control.get('signalId') in ids:
                        controller.remove(control)
            if controller.get('id') in empty:
                removed_controllers.append(dict(
                    parent=parent.tag, parent_id=parent.get('id'),
                    xml=ET.tostring(controller, encoding='unicode')))
                parent.remove(controller)
    used_programs = {b['source_signal_id'] for b in result['bindings']}
    old_programs = result['source_programs']
    result['source_programs'] = [p for p in old_programs if p['id'] in used_programs]
    result.update(
        signal_count=len(result['bindings']), controller_count=len(still_used),
        signal_reference_count=sum(
            item.get('id') in by_id and item.get('id') not in ids
            for item in root.findall('road/signals/signalReference')),
        native_trigger_approach_count=sum(
            a.get('native_trigger_supported', True)
            for b in result['bindings'] for a in b['approaches']))
    report = dict(
        retired=retired, removed_signal_xml=removed,
        removed_controller_xml=removed_controllers,
        retired_execution_programs=[p for p in old_programs if p['id'] not in used_programs],
        scope='Explicit reviewed identities only. Original source evidence is retained in report; native geometry, links, permissions and unrelated XML are not rebuilt.')
    result.setdefault('reviewed_control_retirements', []).extend(retired)
    return result, report


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xodr', type=Path, required=True)
    parser.add_argument('--bindings', type=Path, required=True)
    parser.add_argument('--conditions', type=Path, required=True,
                        help='JSON containing a decisions list of reviewed control identities')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = ET.parse(args.xodr).getroot()
    bindings, report = withdraw_controls(root, json.loads(args.bindings.read_text()),
                                        json.loads(args.conditions.read_text())['decisions'])
    args.output.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(args.output / 'roads.xodr', encoding='utf-8', xml_declaration=True)
    for name, content in [('signal_bindings.json', bindings), ('withdrawal.json', report)]:
        (args.output / name).write_text(json.dumps(content, indent=2) + '\n')
    print(args.output / 'withdrawal.json')


if __name__ == '__main__':
    main()
