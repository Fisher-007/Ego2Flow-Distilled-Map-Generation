"""Add signal entries using an observed state or a source timing program."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from map_generation.traffic_signals import _approach_interval, _lane_center_t, _phase_states
from scripts.scene.transfer_native_signals import _station


def entry_program(conditions):
    entries = conditions['entries']
    if 'source_program' in conditions:
        program = deepcopy(conditions['source_program'])
        phases = program['phases']
        if not phases or any(p['duration_s'] <= 0 for p in phases):
            raise ValueError('Source program requires positive-duration phases')
        bindings = []
        for entry in entries:
            indices = entry['source_link_indices']
            if not indices or any(i < 0 or i >= len(p['state']) for p in phases for i in indices):
                raise ValueError('Reviewed source links must occur in every source phase')
            bindings.append((list(indices), _phase_states(program, indices)))
        return program, bindings, False
    observation = conditions['observation']
    colors = {'Red': 'r', 'Yellow': 'y', 'Green': 'G'}
    states = ''.join(colors[e['observed_state']] for e in entries)
    program = dict(id=observation['id'], program_id='snapshot_hold',
        type='observed_snapshot_hold', offset_s=0., phases=[dict(duration_s=1., state=states)],
        scope='A one-second repeat holds the observed signal state for a snapshot. Phase duration is unknown.',
        observation=observation)
    return program, [([i], [e['observed_state']]) for i, e in enumerate(entries)], True


def entry_stations(metadata, lane_id, movement_ids, roads, entry):
    selected = entry.get('native_source_station')
    if selected is None:
        span = _approach_interval(metadata, lane_id,
            [(rid, metadata['roads'][str(rid)]) for rid in movement_ids], roads)
        low, high = span['road_s_start_m'], span['road_s_end_m']
        inset = min(float(entry['entry_inset_m']), (high-low)/4)
        station = high-inset if int(span['lane_id']) < 0 else low+inset
        return [(span, station)]
    if selected['source_lane_id'] != lane_id or not entry['evidence']:
        raise ValueError('Explicit source station requires its reviewed incoming lane')
    value = float(selected['source_s_m'])
    spans = [span for span in metadata['lane_to_road_intervals'][lane_id]
             if span['source_s_start_m'] <= value <= span['source_s_end_m']]
    if not spans:
        raise ValueError('Explicit source station is outside retained source intervals')
    result = []
    for span in spans:
        jid, rid = span['junction_id'], int(span['road_id'])
        if jid is not None and (int(jid) != int(entry['junction_id']) or rid not in movement_ids):
            raise ValueError('Explicit source station is outside the reviewed junction movements')
        if rid not in roads:
            raise ValueError('Explicit source station has no retained native road')
        row = dict(span, external_source_lane_id=lane_id if jid is None else None,
            interval_binding_method='explicit reviewed source station on retained native branches',
            source_station_m=value)
        result.append((row, _station(span, value, source_to_road=True)))
    return result


def compile_observed(scene, metadata, navigation, conditions, output):
    import carla
    output.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(navigation)
    root = tree.getroot()
    roads = {int(r.get('id')): r for r in root.findall('road')}
    junctions = {int(j.get('id')): j for j in root.findall('junction')}
    physical = {int(j['id']): j for j in metadata['physical_junctions']}
    lanes = {lane['id']: lane for lane in scene.get('fusion_map', {}).get('lanes', [])}
    lanes.update({lane['id']: lane for lane in scene['lanes']})
    native = carla.Map('observed_signal_entries', navigation.read_text())
    ids = {e.get('id') for e in root.findall('road/signals/signal')}
    controllers = {e.get('id') for e in root.findall('controller')}
    before_roads, before_junctions = {}, {}
    created_controllers, bindings, members = [], [], []
    observation = conditions['observation']
    selected = conditions['entries']
    program, phase_bindings, snapshot_only = entry_program(conditions)
    program_id = program['id']
    for index, entry in enumerate(selected):
        source_indices, phase_states = phase_bindings[index]
        entry_observation = entry.get('observation', observation)
        lane_id = entry['source_lane_id']
        lane = lanes[lane_id]
        jid = int(entry['junction_id'])
        junction = physical[jid]
        if lane_id not in junction['incoming_lane_ids']:
            raise ValueError('Selected lane is not an incoming source path: ' + lane_id)
        if not any(entry_observation['log_id'] in row['source']
                   for row in lane['source_observations']):
            raise ValueError('Selected approach lacks the observation log: ' + lane_id)
        sid, cid = str(entry['signal_id']), str(entry['controller_id'])
        if sid in ids or cid in controllers:
            raise ValueError('Use new explicit native control identities')
        ids.add(sid); controllers.add(cid)
        info = metadata['roads']
        movement_ids = [rid for rid in junction['movement_road_ids']
                        if info[str(rid)]['from_lane_id'] == lane_id]
        stations = entry_stations(metadata, lane_id, movement_ids, roads, entry)
        explicit = 'native_source_station' in entry
        approaches = []
        before_junctions.setdefault(jid, ET.tostring(junctions[jid]))
        for branch, (span, station) in enumerate(stations):
            rid, native_lane = int(span['road_id']), int(span['lane_id'])
            road = roads[rid]
            before_roads.setdefault(rid, ET.tostring(road))
            wp = native.get_waypoint_xodr(rid, native_lane, station)
            if wp is None or not movement_ids:
                raise ValueError('Selected source entry has no native approach')
            branch_review = None
            if explicit:
                branch_review = next((r for r in entry.get('native_branch_reviews', [])
                    if int(r['road_id']) == rid and int(r['xodr_lane_id']) == native_lane), None)
                if wp.is_junction and wp.junction_id != jid:
                    raise ValueError('Explicit source station is outside its reviewed junction')
                if wp.lane_type != carla.LaneType.Driving and not (
                    branch_review and branch_review['lane_type'] == str(wp.lane_type)
                    and branch_review['evidence']):
                    raise ValueError('Non-Driving source branch requires its explicit native lane-type review')
                if branch_review and branch_review['lane_type'] != str(wp.lane_type):
                    raise ValueError('Reviewed native branch lane type differs from the actual waypoint')
            elif wp.is_junction:
                raise ValueError('Selected source entry has no external native approach')
            p = wp.transform.location
            heading = math.radians(-wp.transform.rotation.yaw)
            approach = dict(junction_id=jid, lane_id=lane_id, road_id=rid,
                xodr_lane_id=native_lane, section_id=wp.section_id,
                external_source_lane_id=span['external_source_lane_id'],
                interval_binding_method=span['interval_binding_method'],
                s_m=station, width_m=wp.lane_width,
                reference_t_m=_lane_center_t(native, road, native_lane, station),
                position_local_xyz=[p.x, -p.y, p.z], heading_rad=heading,
                movement_road_ids=movement_ids,
                native_lane_type=str(wp.lane_type),
                native_trigger_supported=wp.lane_type == carla.LaneType.Driving,
                source_signal_id=program_id, source_link_indices=source_indices,
                phase_states=phase_states,
                stop_location_source=('Explicit reviewed source-lane station; evidence and native branch mapping retained.' if explicit else
                    'Selected AV2 incoming interval end, with explicit entry inset; exact painted stop-bar location is not measured.'),
                source_review=entry['evidence'])
            if explicit:
                approach['native_source_station'] = deepcopy(entry['native_source_station'])
                approach['source_station_mapping'] = deepcopy(span)
                if branch_review:
                    approach['native_branch_review'] = deepcopy(branch_review)
            approaches.append(approach)
            if not snapshot_only:
                approach['source_lane_id'] = entry['source_control_lane_id']
            signals = road.find('signals')
            if signals is None:
                signals = ET.SubElement(road, 'signals')
            if branch == 0:
                name = ('MAP_SourceStation_' if explicit else 'MAP_Observed_') + sid
                signal = ET.SubElement(signals, 'signal', id=sid, name=name,
                    s=str(station), t=str(approach['reference_t_m']),
                    orientation='+' if native_lane < 0 else '-', dynamic='yes',
                    zOffset='0', country='OpenDRIVE', type='1000001', subtype='-1',
                    value='-1', height='1.2', width='0.5', hOffset='0', pitch='0', roll='0')
                ET.SubElement(signal, 'positionInertial', x=str(p.x), y=str(-p.y),
                    z=str(p.z), hdg=str(heading), pitch='0', roll='0')
            else:
                signal = ET.SubElement(signals, 'signalReference', id=sid, s=str(station),
                    t=str(approach['reference_t_m']), orientation='+' if native_lane < 0 else '-')
            ET.SubElement(signal, 'validity', fromLane=str(native_lane), toLane=str(native_lane))
        controller = ET.SubElement(root, 'controller', id=cid,
            name='MAP_Observed_'+cid, sequence=str(index))
        ET.SubElement(controller, 'control', signalId=sid, type='0')
        ET.SubElement(junctions[jid], 'controller', id=cid, type='0', sequence=str(index))
        created_controllers.append(cid)
        bindings.append(dict(signal_id=sid, controller_id=cid, junction_id=jid,
            source_signal_id=program_id, phase_states=phase_states,
            observed_head=entry['head'], approaches=approaches,
            source_observation=entry_observation))
        primary = approaches[0]
        location = primary['position_local_xyz']
        heading = primary['heading_rad']
        members.append(dict(signal_id=sid, controller_id=cid, junction_id=jid,
            location_carla_m=[location[0], -location[1], location[2]],
            rotation_carla_deg=[0., 90.-math.degrees(heading), 0.],
            source_lane_id=lane_id, approach_heading_local_rad=heading,
            observed_head=entry['head']))
    for rid, original in before_roads.items():
        copy = deepcopy(roads[rid]); container = copy.find('signals')
        for element in list(container):
            if element.get('id') in {b['signal_id'] for b in bindings}:
                container.remove(element)
        if not len(container):
            copy.remove(container)
        if ET.tostring(copy) != original:
            raise ValueError('Unexpected source road XML change')
    for jid, original in before_junctions.items():
        copy = deepcopy(junctions[jid])
        for element in list(copy.findall('controller')):
            if element.get('id') in created_controllers:
                copy.remove(element)
        if ET.tostring(copy) != original:
            raise ValueError('Unexpected source junction XML change')
    text = ET.tostring(root, encoding='unicode') + '\n'
    parsed = carla.Map('observed_signal_entries_candidate', text)
    checks = []
    for binding in bindings:
        actual = {(int(r.road_id), lo, hi)
                  for r in parsed.get_all_landmarks_from_id(binding['signal_id'])
                  for lo, hi in r.get_lane_validities()}
        expected = {(a['road_id'], a['xodr_lane_id'], a['xodr_lane_id'])
                    for a in binding['approaches']}
        checks.append(dict(signal_id=binding['signal_id'],
            actual_lane_validities=sorted(actual), expected_lane_validities=sorted(expected),
            passed=actual == expected))
    if not all(c['passed'] for c in checks):
        raise ValueError('Observed signal native lane references differ')
    manifest = dict(map_id=scene['map_id'], signal_count=len(bindings),
        controller_count=len(bindings), signal_reference_count=sum(len(b['approaches'])-1 for b in bindings),
        bindings=bindings, source_programs=[program], observed_snapshot_only=snapshot_only,
        native_group_members=members,
        assumptions=[('No transition timing or unobserved approach state is inferred.' if snapshot_only else
            'Phase durations and movement states are copied from the reviewed source program; its provenance determines whether timing was observed or generated.'),
            'Selected source entries retain separate logical control identities.',
            'Native head appearance, trigger overlap, saved-state persistence and vehicle response require actual validation.'],
        validation=dict(carla_offline_signal_ids_match=True,
            carla_offline_lane_references_match=True,
            runtime_actor_and_stop_response_checked=False))
    review = dict(passed=True, source_navigation=str(navigation),
        added_signal_ids=[b['signal_id'] for b in bindings],
        added_controller_ids=created_controllers, affected_road_ids=sorted(before_roads),
        source_road_geometry_topology_permissions_unchanged=True,
        source_junction_connections_unchanged=True, native_reference_checks=checks,
        scope='Additional traffic controls from the graph. Review the complete compiled network separately.')
    (output/'roads.xodr').write_text(text)
    (output/'signal_bindings.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (output/'review.json').write_text(json.dumps(review, indent=2)+'\n')
    return review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'roads', 'conditions', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    read = lambda path: json.loads(path.read_text())
    review = compile_observed(read(a.scene), read(a.roads/'road_lane_ids.json'),
        a.roads/'roads.xodr', read(a.conditions), a.output)
    shutil.copyfile(a.roads/'road_lane_ids.json', a.output/'road_lane_ids.json')
    print(json.dumps(review, indent=2), flush=True)


if __name__ == '__main__':
    main()
