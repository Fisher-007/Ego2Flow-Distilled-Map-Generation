"""Assess how pedestrian features affect driving and traffic interactions."""
import json
from pathlib import Path


def walking_disposition(detail):
    impacts = detail['impacts']
    if (not detail.get('source_id') or not detail.get('aspect') or
            set(impacts) != {'vehicle_path', 'driver_view', 'traffic_interaction'} or
            not set(impacts.values()) <= {'affects', 'uncertain', 'unaffected'}):
        raise ValueError('Describe the source detail, vehicle path, driver view and traffic interaction')
    if 'affects' in impacts.values():
        return 'retain_or_repair'
    if 'uncertain' in impacts.values():
        return 'seek_evidence'
    return 'simplify'


def read_walking_review(path, map_name, revision):
    path = Path(path)
    review = json.loads(path.read_bytes())
    if review['revision'] != revision or review['map'].rsplit('/', 1)[-1] != map_name.rsplit('/', 1)[-1]:
        raise ValueError('Use the walking observations from this map and revision')
    details = {}
    for detail in review['details']:
        key = detail['id']
        if key in details or not detail.get('evidence'):
            raise ValueError(f'Give {key} a unique identity and its source and driving observations')
        for item in detail['evidence']:
            file = path.parent / item['file']
            if not item.get('observation') or not file.is_file() or not file.stat().st_size:
                raise ValueError(f'{key} needs the referenced observation: {file}')
        details[key] = dict(detail, disposition=walking_disposition(detail))
    return details


def reviewed_walking_findings(details, geometry, native, failures):
    sections = geometry['curb_sections']
    measured = {r['id']: r for r in native['results'] if r['kind'] == 'curb'}
    covered = set()
    for detail in details.values():
        if detail['disposition'] != 'simplify':
            continue
        for key in detail.get('raw_findings', []):
            prefix, _, idx = key.partition('-')
            if prefix != 'curb' or idx not in measured or key not in failures or key in covered:
                raise ValueError(f'{key} cannot be disclosed as pedestrian curb detail')
            row, physical = sections[int(idx)], measured[idx]
            face = physical.get('measured_face', {})
            if (row['strip'] != detail['source_id'] or row['station_m'] != detail.get('station_m') or
                    row['edge_form'] != 'curb' or row.get('face_opening') or row.get('source_slope_profile') or
                    not row.get('source_face_interval_m') or not row.get('source_survey') or
                    row.get('passed') is not True or physical.get('height_passed') is not True or
                    face.get('height_passed') is not False or
                    len(face.get('samples', [])) != 3 or not all(s['passed'] for s in face['samples']) or
                    physical.get('front_labels') != ['Sidewalks'] * 3):
                raise ValueError(f'{key} needs the same surveyed station, supported banks, height and physical curb face')
            covered.add(key)
    return covered
