"""Compile reviewed AV2 stop relations into CARLA-native sign references.

One observed approach may have several sign heads and several legal movements.
The primary native head binds each movement so CARLA can derive both upstream
stop boxes and conflicting-traffic check boxes. Additional observed heads stay
in the realization manifest for visual placement, without duplicate controls.
"""
from collections import defaultdict
from map_generation.traffic_signals import _approach_interval
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def compile_stops(scene, metadata, graph, evidence, xodr_path, output, signal_id_start=930000):
    import carla

    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    observations = {r['source_id']: r['observation'] for r in evidence['controls']}
    controls = [n['control_approach_review'] for n in graph['nodes']
                if n.get('control_approach_review', {}).get('controlled_source_lane_ids')]
    grouped = defaultdict(list)
    for decision in controls:
        if decision['rule'] != 'stop':
            raise ValueError('This exporter handles reviewed stop controls only')
        grouped[tuple(sorted(decision['controlled_source_lane_ids']))].append(decision)
    sources = {l['id']: l for l in scene['lanes'] + scene.get('av2_context', [])}
    families = defaultdict(list)
    for lane in scene['fusion_map']['lanes']:
        families[lane.get('source_parent_lane_id', lane['id'])].append(lane)
        if lane.get('source_parent_lane_id',lane['id'])!=lane['id']:families[lane['id']].append(lane)
    movements = defaultdict(list)
    for rid, road in metadata['roads'].items():
        if road['kind'] == 'movement':
            movements[road['from_lane_id']].append((int(rid), road))
    root = ET.parse(xodr_path).getroot()
    roads = {int(r.get('id')): r for r in root.findall('road')}
    native = carla.Map(scene['map_id'], Path(xodr_path).read_text())
    # Caller-selected range permits incremental source controls while keeping
    # all existing native identities unchanged.
    existing_ids = {e.get('id') for road in roads.values() for e in road.findall('signals/*')}
    records = []
    for number, (source_ids, decisions) in enumerate(sorted(grouped.items())):
        signal_id = str(signal_id_start + number)
        if signal_id in existing_ids:
            raise ValueError('Native control identity already exists: ' + signal_id)
        selected = decisions[0]
        observed = observations[selected['source_id']]
        origin = np.asarray(observed['median_position_local_xyz_m'], dtype=float).copy()
        origin[2] -= observed['dimensions_lwh_m'][2] / 2
        rotation = np.asarray(observed['city_rotation'])
        axis = int(np.argmin(observed['dimensions_lwh_m'][:2]))
        positive = selected['front_cuboid_side']=='positive' if 'front_cuboid_side'in selected else selected['front_cuboid_positive_side']
        front = rotation[:2, axis] * (1 if positive else -1)
        # Native blueprint receives +90 degrees in TrafficLightManager.
        heading = math.atan2(front[1], front[0]) + math.pi
        references = []; approaches = []
        for source_id in source_ids:
            source = sources[source_id]
            endpoint = np.asarray(source['centerline'][-1])
            children = families[source_id]
            child = min(children, key=lambda l: np.linalg.norm(np.asarray(l['centerline'][-1]) - endpoint))
            endpoint_error = float(np.linalg.norm(np.asarray(child['centerline'][-1]) - endpoint))
            if endpoint_error > .02:
                raise ValueError('No compiler endpoint at reviewed stop approach: ' + source_id)
            # The stop applies at the observed road mouth, not every upstream
            # side access introduced while subdividing the same AV2 lane.
            links = movements[child['id']]
            if not links:
                raise ValueError('Reviewed stop has no native departure movement: ' + source_id)
            span = _approach_interval(metadata,child['id'],links,roads)
            approach = dict(source_lane_id=source_id, compiler_source_lane_id=child['id'],
                lane_type=source['lane_type'], endpoint_error_m=endpoint_error,
                road_id=span['road_id'], lane_id=span['lane_id'],
                road_s_start_m=span['road_s_start_m'], road_s_end_m=span['road_s_end_m'],
                native_trigger_supported=source['lane_type'] in ['VEHICLE', 'BUS'])
            for rid, movement in links:
                road = roads[rid]; station = min(.01, float(road.get('length')) / 4)
                lane = road.find('lanes/laneSection/right/lane[@id="-1"]')
                wp = native.get_waypoint_xodr(rid, -1, station)
                if wp is None:
                    raise ValueError('Native movement has no stop reference position: ' + str(rid))
                reference = dict(road_id=rid, lane_id=-1, s_m=station,
                    source_lane_id=source_id, junction_id=movement['junction_id'],
                    native_lane_type=lane.get('type'))
                references.append(reference)
            approaches.append(approach)
        for index, ref in enumerate(references):
            road = roads[ref['road_id']]
            container = road.find('signals')
            if container is None: container = ET.SubElement(road, 'signals')
            attributes = dict(id=signal_id, s=str(ref['s_m']), t='0', orientation='+')
            if index == 0:
                attributes.update(name='AV2_STOP_' + observed['track_uuid'][:8], dynamic='no',
                    zOffset='0', country='OpenDRIVE', type='206', subtype='-1', value='-1',
                    height='0.8', width='0.8', hOffset='0', pitch='0', roll='0')
                element = ET.SubElement(container, 'signal', attributes)
                ET.SubElement(element, 'positionInertial', x=str(origin[0]), y=str(origin[1]),
                    z=str(origin[2]), hdg=str(heading), pitch='0', roll='0')
            else:
                element = ET.SubElement(container, 'signalReference', attributes)
            ET.SubElement(element, 'validity', fromLane='-1', toLane='-1')
        records.append(dict(signal_id=signal_id, primary_source_id=selected['source_id'],
            source_sign_ids=[d['source_id'] for d in decisions],
            extra_visual_heads=[observations[d['source_id']] for d in decisions[1:]],
            source_approaches=approaches, native_references=references,
            position_enu_m=origin.tolist(), signal_heading_rad=heading,
            intersection_scope=selected['intersection_scope'],
            pending=sorted(set(p for d in decisions for p in d['pending'])),
            native_asset='CARLA BP_Stop; nominal native dimensions, source position and face orientation',
            all_way_other_approaches_realized=False if selected['intersection_scope']=='all_way' else None))
    path = output / 'roads.xodr'
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    compiled = carla.Map(scene['map_id'], path.read_text())
    checks = []
    for record in records:
        observed_refs = compiled.get_all_landmarks_from_id(record['signal_id'])
        expected = sorted((r['road_id'], r['lane_id'], r['lane_id']) for r in record['native_references'])
        actual = sorted((r.road_id, low, high)
                        for r in observed_refs for low, high in r.get_lane_validities())
        checks.append(dict(signal_id=record['signal_id'], expected_references=expected,
                           actual_references=actual, passed=actual == expected))
    report = dict(sign_count=len(records), source_observed_signs=sum(len(r['source_sign_ids']) for r in records),
        source_approaches=sum(len(r['source_approaches']) for r in records), bindings=records,
        validation=dict(carla_native_references_match=all(r['passed'] for r in checks),
            references=checks, runtime_stop_and_conflict_response_checked=False),
        scope='Agent-reviewed source approaches only. Original lane permissions retained, including Biking. CARLA stop triggers support Driving lanes; bicycle behavior and supplementary sign rules remain explicit pending tasks.')
    (output / 'stop_bindings.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
