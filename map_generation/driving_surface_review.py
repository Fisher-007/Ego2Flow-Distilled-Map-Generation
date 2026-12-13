"""Reconcile pavement findings with measured swaths from an independent driving review."""
import json
from pathlib import Path

import numpy as np
import shapely

from .av2_surfaces import plane_z


def registered_points(geometry, native, wanted):
    sites = {}
    active = {(r['kind'], r['id']): r for r in native['results'] if not r['passed'] and
              ((r['kind'] == 'contact' and 'contact/'+r['id'] in wanted)
               or (r['kind'] == 'road_step' and r['id'] in wanted))}

    def add(key, points, owner=None):
        if key in wanted:
            sites[key] = (points, owner)

    for row in geometry.get('pavement_folds', []):
        add(row['id'], row['sample_centers_m'])
    for row in geometry.get('open_terrain_joints', []):
        x, y, z = row['xyz_m']
        corners = shapely.get_coordinates(shapely.box(*row['bounds_xy_m']))
        add(row['id'], [[x, y, z], *[[a, b, z] for a, b in corners]])
    for row in geometry.get('profile_probes', []):
        if None not in row['surface_z_m']:
            add('pavement_profile/'+row['id'], [[*xy, z] for xy, z in
                zip(row['profile_xy_m'], row['surface_z_m'], strict=True)])
    for field, prefix in [('terrain_intrusions', 'terrain/'), ('terrain_clearance_probes', 'terrain_clearance/')]:
        for row in geometry.get(field, []):
            add(prefix+row['id'], [row['point_enu_m'], [*row['point_enu_m'][:2], row['road_z_m']]])
    for field in ('pavement_seams', 'road_gaps', 'ground_gaps', 'road_steps'):
        for row in geometry.get(field, []):
            if row['id'] not in wanted or row.get('reference_z_m') is None:
                continue
            if field == 'road_steps' and ('road_step', row['id']) in active:
                continue
            xy = row['xy'] if field == 'road_steps' else [row['location_xy_m']]
            add(row['id'], [[*pt, row['reference_z_m']] for pt in xy], row.get('owner'))
    for row in geometry.get('contacts', []):
        key = 'contact/'+row['id']
        if key not in wanted or row['surface'] not in ('road', 'support') or row.get('receiving_surface'):
            continue
        live = active.get(('contact', row['id']))
        if live:
            h = live['heights_m']
            if (row.get('require_exposed') or live.get('observed_floor_passed') is False or
                    (len(h) == 2 and None not in h and
                     abs(h[1]-h[0]-row['expected_rise_m']) > row['tolerance_m'])):
                continue
        add(key, row['points_enu_m'], row.get('source_owner'))
    return sites


def measured_swath(record, points, step):
    grid = np.asarray(record['sections_enu_m'], float)
    frames = record['frames']
    if (grid.ndim != 3 or min(grid.shape[:2]) < 2 or grid.shape[2] != 3 or not np.isfinite(grid).all()
            or len(frames) != len(grid) or not np.all(np.diff(frames) > 0)):
        raise ValueError('Use consecutive measured cross sections with the original driving frames')
    along = np.diff(grid, axis=0)
    spacing = np.linalg.norm(along[:, :, :2], axis=2)
    width = np.linalg.norm(grid[:, -1, :2] - grid[:, 0, :2], axis=1)
    if (spacing > record['station_spacing_limit_m'] + 1e-6).any() or (spacing <= 0).any():
        raise ValueError('A missing or repeated station interrupts the measured interval')
    if (spacing.max(axis=1) > np.minimum(width[:-1],width[1:])).any():
        raise ValueError('Add measured stations between the isolated cross sections')
    if np.max(abs(along[:, :, 2])) > step or np.max(abs(np.diff(grid[:, :, 2], axis=1))) > step:
        raise ValueError('Investigate the abrupt change in the measured surface separately')
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    tri = np.stack([a,b,c,a,c,d], axis=-2).reshape(-1, 3, 3)
    faces = shapely.polygons(tri[:, :, :2])
    if not shapely.is_valid(faces).all():
        raise ValueError('A cross section has no measured width')
    i, j = shapely.STRtree(faces).query(shapely.points(points[:, :2]), predicate='intersects')
    heights = plane_z(tri[j], points[i, :2])
    distances = np.full(len(points), np.inf)
    np.minimum.at(distances, i, abs(heights-points[i, 2]))
    return distances


def reviewed_driving_sections(path, geometry, native, failures):
    path = Path(path)
    review = json.loads(path.read_bytes())
    identity = native['map'].rsplit('/', 1)[-1], native['revision']
    world = native.get('world_id')
    if world is None:
        receipt = json.loads((path.parent / review['world_receipt']).read_bytes())
        if (receipt['map'].rsplit('/', 1)[-1], receipt['revision']) != identity:
            raise ValueError('Cold-open receipt belongs to another map or revision')
        world = receipt['world_id']

    def check_world(data):
        if ((data['map'].rsplit('/', 1)[-1], data['revision']) != identity or
                str(data['world_id']) != str(world)):
            raise ValueError('Use the actual map, revision and world of the native measurements')

    check_world(review)
    if geometry['revision'] != native['revision']:
        raise ValueError('Use the compiled geometry of this revision')
    wanted = {key for item in review['segments'] for key in item['findings']}
    sites = registered_points(geometry, native, wanted)
    accepted = {}
    step = geometry['road_step_tolerance_m']
    for item in review['segments']:
        name, ids = item['name'], item['findings']
        if (not ids or len(ids) != len(set(ids)) or not item['use'] or item['level'] in (None, '')
                or not item['source_lanes']):
            raise ValueError(f'{name} needs one traffic use, level, source and distinct original findings')
        if (item['scope'] not in ('segment', 'site') or
                (item['scope'] == 'segment' and (item['junction'] is not False or item['interaction_point'] is not False)) or
                (item['scope'] == 'site' and len(ids) != 1)):
            raise ValueError(f'Check junctions and interaction points individually at {name}')
        for kind in ('source', 'surface', 'drive', 'driver_view', 'interaction'):
            field = item[kind]
            evidence = path.parent / field['file']
            if not field.get('observation') or not evidence.is_file() or not evidence.stat().st_size:
                raise ValueError(f'Missing {kind} evidence at {name}')
            if kind != 'source' and field.get('passed') is not True:
                raise ValueError(f'Unresolved {kind} effect at {name}')
        measured = json.loads((path.parent / item['surface']['file']).read_bytes())
        check_world(measured)
        if any(measured[k] != item[k] for k in ('name', 'use', 'level', 'source_lanes')):
            raise ValueError(f'Use the registered source and traffic use of {name}')
        if measured['frames'][0] < item['drive']['frames'][0] or measured['frames'][-1] > item['drive']['frames'][-1]:
            raise ValueError(f'The drive does not cover the measured interval of {name}')
        points = []
        for key in ids:
            if key not in sites or key not in failures or key in accepted:
                raise ValueError(f'{key} requires its own site or repair evidence')
            xyz, owner = sites[key]
            if owner and owner not in item['source_lanes']:
                raise ValueError(f'{key} belongs to a different source lane')
            points.extend(xyz)
        errors = measured_swath(measured, np.asarray(points, float), step)
        offset = 0
        for key in ids:
            xyz = sites[key][0]
            residual = float(max(errors[offset:offset+len(xyz)]))
            if not np.isfinite(residual) or residual > step:
                raise ValueError(f'{key} is outside the continuously measured strip or road level')
            accepted[key] = dict(segment=name, points_enu_m=xyz, maximum_surface_difference_m=residual)
            offset += len(xyz)
    return accepted
