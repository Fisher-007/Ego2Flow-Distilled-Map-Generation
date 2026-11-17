"""Compile explicit graph control relations without replacing existing controls."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from map_generation.traffic_signals import add_signals


def compile_additions(scene, metadata, xodr, bindings, conditions, output):
    import carla

    output.mkdir(parents=True, exist_ok=True)
    reviews = {edge['target']: edge['native_signal_review']
               for edge in conditions['confirmed_control_relations']
               if edge.get('native_signal_review')}
    occupied = {a['lane_id'] for b in bindings['bindings'] for a in b['approaches']}
    if not reviews or occupied.intersection(reviews):
        raise ValueError('This addition tool requires explicit, currently unbound approaches')
    draft = add_signals(scene, metadata, xodr, output / 'compiler',
                        replace_existing=True, approach_reviews=reviews)
    draft_xml = ET.parse(output / 'compiler/roads.xodr').getroot()
    root = ET.parse(xodr).getroot()
    original = ET.tostring(root)
    roads = {int(r.get('id')): r for r in root.findall('road')}
    junctions = {int(j.get('id')): j for j in root.findall('junction')}
    next_signal = max(int(e.get('id')) for e in root.findall('road/signals/signal')) + 1
    next_controller = max(int(e.get('id')) for e in root.findall('controller')) + 1
    result = deepcopy(bindings)
    additions, inserted, new_containers = [], [], []
    for binding in draft['bindings']:
        lane_ids = {a['lane_id'] for a in binding['approaches']}
        if not lane_ids.intersection(reviews):
            continue
        if not lane_ids.issubset(reviews):
            raise ValueError('Requested addition shares a compiled head with an unrequested approach')
        old_signal, old_controller = binding['signal_id'], binding['controller_id']
        signal_id, controller_id = str(next_signal), str(next_controller)
        next_signal += 1
        next_controller += 1
        row = deepcopy(binding)
        row.update(signal_id=signal_id, controller_id=controller_id)
        for source_road in draft_xml.findall('road'):
            selected = [e for e in source_road.findall('signals/*') if e.get('id') == old_signal]
            if not selected:
                continue
            road = roads[int(source_road.get('id'))]
            container = road.find('signals')
            if container is None:
                container = ET.SubElement(road, 'signals')
                new_containers.append((road, container))
            for element in selected:
                element = deepcopy(element)
                element.set('id', signal_id)
                if element.tag == 'signal':
                    element.set('name', 'MAP_' + row['source_signal_id'] + '_' + signal_id)
                container.append(element)
                inserted.append((container, element))
        controller = deepcopy(next(e for e in draft_xml.findall('controller')
                                   if e.get('id') == old_controller))
        controller.set('id', controller_id)
        for control in list(controller):
            if control.get('signalId') != old_signal:
                controller.remove(control)
            else:
                control.set('signalId', signal_id)
        root.append(controller)
        inserted.append((root, controller))
        junction = junctions[row['junction_id']]
        reference = ET.SubElement(junction, 'controller', id=controller_id, type='0',
                                  sequence=str(len(junction.findall('controller'))))
        inserted.append((junction, reference))
        result['bindings'].append(row)
        additions.append(row)
    actual = {a['lane_id'] for b in additions for a in b['approaches']}
    if actual != set(reviews):
        raise ValueError('Compiler did not realize every requested approach')
    xml_text = ET.tostring(root, encoding='unicode') + '\n'
    native = carla.Map(scene['map_id'], xml_text)
    for binding in additions:
        actual_refs = {(int(e.road_id), lo, hi)
                       for e in native.get_all_landmarks_from_id(binding['signal_id'])
                       for lo, hi in e.get_lane_validities()}
        expected = {(a['road_id'], a['xodr_lane_id'], a['xodr_lane_id'])
                    for a in binding['approaches']}
        if actual_refs != expected:
            raise ValueError('Added native signal references do not match their source intervals')
    for parent, element in reversed(inserted):
        parent.remove(element)
    for parent, element in new_containers:
        parent.remove(element)
    if ET.tostring(root) != original:
        raise ValueError('Signal addition changed existing native content')
    result['signal_count'] = len(result['bindings'])
    result['controller_count'] += len(additions)
    result['signal_reference_count'] += sum(len(b['approaches']) - 1 for b in additions)
    result['native_trigger_approach_count'] += sum(
        a['native_trigger_supported'] for b in additions for a in b['approaches'])
    result['unbound_approaches'] = [a for a in result['unbound_approaches'] if a['lane_id'] not in reviews]
    result['reviewed_source_approaches'] = {**result.get('reviewed_source_approaches', {}), **reviews}
    result['validation'] = dict(existing_native_xml_exact=True, added_lane_references_match=True,
                                runtime_actor_and_stop_response_checked=False)
    result['control_additions'] = additions
    (output / 'roads.xodr').write_text(xml_text)
    (output / 'signal_bindings.json').write_text(json.dumps(result, indent=2) + '\n')
    receipt = dict(added_controls=additions, validation=result['validation'],
                   scope='Only graph-confirmed missing native controls; existing roads, controls and phases preserved.')
    (output / 'construction_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'road-metadata', 'xodr', 'bindings', 'conditions', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text())
    receipt = compile_additions(read(args.scene), read(args.road_metadata), args.xodr,
                                read(args.bindings), read(args.conditions), args.output)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
