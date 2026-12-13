"""Match a static reviewer's driving evidence to the original measured surface contacts."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _contact_key(row):
    return (tuple(map(tuple, row['points_enu_m'])), row['surface'], row.get('receiving_surface'),
            row['expected_rise_m'], row['tolerance_m'], row.get('observed_floor_tolerance_m'),
            bool(row.get('require_exposed')), tuple(sorted(row.get('source_drivable_ids', []))))


def _gap_conditions(geometry, native, failures):
    natives = {(r['kind'], r['id']): r for r in native['results']}
    conditions, aliases = {}, defaultdict(list)
    for kind in ('ground_gap', 'road_gap', 'pavement_seam', 'road_step', 'contact'):
        for row in geometry[kind + 's']:
            name = ('contact/' if kind == 'contact' else '') + row['id']
            if name not in failures:
                continue
            live = natives[kind, row['id']]
            if kind == 'contact':
                if row['surface'] not in ('road', 'support') or row.get('receiving_surface'):
                    continue
                heights = live['heights_m']
                rise = row['expected_rise_m']
                tolerance = row['tolerance_m']
                if (live.get('observed_floor_passed') is False or
                        (row.get('require_exposed') and not live['passed']) or
                        (len(heights) == 2 and None not in heights and abs(heights[1]-heights[0]-rise) > tolerance)):
                    continue
                xyz = np.asarray(row['points_enu_m'])
                xy, floor = xyz[:, :2].mean(axis=0), float(xyz[:, 2].mean())
                key = (kind, _contact_key(row))
            else:
                if kind == 'road_step' and not live['passed']:
                    continue
                xy = np.mean(row['xy'], axis=0) if kind == 'road_step' else row['location_xy_m']
                floor = row['reference_z_m']
                key = (kind, row['id'])
            conditions[name] = (key, xy, floor)
            aliases[key].append(name)
    return conditions, aliases


def reviewed_gap_findings(path, geometry, native, failures):
    path = Path(path)
    review = json.loads(path.read_bytes())
    if (review['map'].rsplit('/', 1)[-1] != native['map'].rsplit('/', 1)[-1] or
            review['revision'] != native['revision']):
        raise ValueError('Small-gap observations must refer to the same installed map and revision')
    conditions, aliases = _gap_conditions(geometry, native, set(failures))
    checked_files, accepted = set(), set()
    for site in review['sites']:
        name = site['finding']
        if name not in conditions:
            raise ValueError(f'{name} is not an eligible small surface gap on this revision')
        key, xy, floor = conditions[name]
        view, drive, section = site['driver_view'], site['drive'], site['section']
        if (view.get('visible_gap') is not False or drive.get('crossed') is not True or
                drive.get('surface_affected_driving') is not False or not site.get('observation')):
            raise ValueError(f'{name} needs an unobstructed driver view and a successful crossing of this gap')
        for item in (view, drive, section):
            source = path.parent / item['file']
            if source not in checked_files:
                if not source.is_file() or source.stat().st_size == 0:
                    raise ValueError(f'Missing small-gap evidence for {name}: {source}')
                checked_files.add(source)
        banks = np.asarray(section['banks_enu_m'], dtype=float)
        if banks.shape != (2, 3) or not np.isfinite(banks).all():
            raise ValueError(f'{name} needs measured surfaces on both sides')
        across = banks[1, :2] - banks[0, :2]
        length2 = across @ across
        if length2 == 0:
            raise ValueError(f'{name} needs distinct banks across the finding')
        fraction = (np.asarray(xy) - banks[0, :2]) @ across / length2
        at = banks[0] + fraction * (banks[1] - banks[0])
        if (not 0 <= fraction <= 1 or
                np.linalg.norm(at[:2] - xy) > geometry['plan_tolerance_m'] or
                (floor is not None and abs(at[2] - floor) > geometry['level_tolerance_m'])):
            raise ValueError(f'{name} needs a cross-section through its registered position and floor')
        rise_error = banks[1, 2] - banks[0, 2] - float(section['expected_rise_m'])
        if not abs(rise_error) <= geometry['road_step_tolerance_m']:
            raise ValueError(f'{name} still has a measurable step across the registered surface')
        accepted.update(aliases[key])
    return accepted
