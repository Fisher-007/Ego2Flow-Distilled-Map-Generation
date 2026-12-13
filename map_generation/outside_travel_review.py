"""Check whether a reported surface defect lies outside traffic paths."""
import json
from pathlib import Path
import shutil

import numpy as np
from shapely.geometry import LineString, Point, shape


EVIDENCE_FIELDS = ('source_access', 'installed_access', 'nearby_drive', 'driver_view')


def package_disclosures(path, destination):
    from map_generation.city_workflow import write_json
    path, destination = Path(path), Path(destination)
    review = json.loads(path.read_bytes())
    (destination / 'evidence').mkdir(parents=True, exist_ok=True)
    copied = {}
    for area in review['areas']:
        for key in EVIDENCE_FIELDS:
            source = (path.parent / area[key]['file']).resolve()
            if source not in copied:
                relative = Path('evidence') / f'{len(copied) + 1:03d}-{source.name}'
                shutil.copyfile(source, destination / relative)
                copied[source] = str(relative)
            area[key]['file'] = copied[source]
    output = destination / 'index.json'
    write_json(output, review)
    return output


def disclosed_findings(path, geometry, native, failures):
    path = Path(path)
    review = json.loads(path.read_bytes())
    revision = native['revision']
    if review['revision'] != revision or review['map'].rsplit('/', 1)[-1] != native['map'].rsplit('/', 1)[-1]:
        raise ValueError('Outside-travel disclosures must refer to the current map and revision')

    groups = review['areas']
    requested = {name for area in groups for site in area['sites'] for name in site['findings']}
    historical = {}
    for kind, rows in [('contact', geometry['contacts']),
                       ('terrain_clearance', geometry.get('terrain_clearance_probes', []))]:
        for row in rows:
            name = kind + '/' + row['id']
            if name in requested and row.get('source_revision') is not None and row['source_revision'] < revision:
                if kind == 'contact':
                    current = row['points_enu_m']
                else:
                    point = row['point_enu_m']
                    current = [point, [*point[:2], row['road_z_m']]]
                historical[name] = (row.get('archived_points_enu_m', current), current)

    remaining = (requested - historical.keys()) | requested.difference(failures)
    if remaining:
        raise ValueError(f'Expected an original, unresolved historical surface finding: {min(remaining)}')
    for area in groups:
        footprint = shape(area['footprint_enu'])
        bottom, top = area['z_range_m']
        if (footprint.geom_type not in ('Polygon', 'MultiPolygon') or not footprint.is_valid
                or footprint.is_empty or not np.isfinite([bottom, top]).all() or bottom > top):
            raise ValueError('Supply the verified footprint and surveyed height range for this place')
        if (area.get('all_traffic_excluded') is not True or not area['source_access'].get('observation')
                or not area['installed_access'].get('observation') or area['nearby_drive'].get('passed') is not True
                or area['driver_view'].get('normal') is not True):
            raise ValueError('Document source and installed access for all modes, a nearby drive and its driver view')
        for key in EVIDENCE_FIELDS:
            file = path.parent / area[key]['file']
            if not file.is_file() or not file.stat().st_size:
                raise ValueError(f'Missing {key} evidence for {area["name"]}: {file}')
        for site in area['sites']:
            missing = set(site['missing_on_site'])
            if not site.get('findings') or not missing or not missing <= {'driver_view', 'wheel_trace'}:
                raise ValueError('Record the original finding IDs and the on-site evidence still missing')
            for name in site['findings']:
                original, current = historical[name]
                if site['original_enu_m'] != original:
                    raise ValueError(f'{name} needs the original registered coordinates')
                for coords in (original, current) if current != original else (original,):
                    points = np.asarray(coords, dtype=float)
                    xy = points[:, :2]
                    section = Point(xy[0]) if np.all(xy == xy[0]) else LineString(xy)
                    if (not np.isfinite(points).all() or not footprint.covers(section)
                            or points[:, 2].min() < bottom or points[:, 2].max() > top):
                        raise ValueError(f'{name} extends beyond the reviewed non-traffic area or height')
    return requested
