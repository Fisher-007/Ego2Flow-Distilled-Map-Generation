"""Collect surface measurements in a stationary CARLA episode."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np


PAVED = {'Roads', 'RoadLines', 'Bridge'}
SUPPORT = PAVED | {'Sidewalks', 'Terrain', 'Ground', 'RailTrack'}


def first_horizontal_surface(world, start, end, z):
    import carla
    delta = np.subtract(end, start)
    distance = np.linalg.norm(delta)
    dx, dy = delta / distance
    hit = world.project_point(carla.Location(x=float(start[0]), y=float(-start[1]), z=float(z)),
                              carla.Vector3D(x=float(dx), y=float(-dy), z=0.), float(distance))
    if hit:
        return str(hit.label).split('.')[-1], [float(hit.location.x), float(-hit.location.y)]


def surveyed_curb_face(survey, reference_z, tolerance, allowed_labels, top, first_hit):
    from .roadside_profiles import surveyed_face_transect
    lo, hi = survey['source_face_interval_m']
    origin, outward = surveyed_face_transect(survey)
    start, end = origin + lo * outward, origin + hi * outward
    banks = [top(p, reference_z) for p in (start, end)]
    rise = None
    if all(h and h[0] in SUPPORT for h in banks):
        rise = float(banks[1][1] - banks[0][1])
    expected = survey['source_face_rise_m']
    height_passed = rise is not None and rise > 0 and abs(rise - expected) <= tolerance
    samples = []
    if rise is not None and rise > 0:
        for fraction in (.25, .5, .75):
            z = banks[0][1] + fraction * rise
            hit = first_hit(start, end, z)
            label, xy = hit if hit else (None, None)
            across = float(np.dot(np.subtract(xy, origin), outward)) if hit else None
            samples.append(dict(fraction=fraction, z_m=z, label=label, hit_xy_m=xy, across_m=across,
                                passed=bool(label in allowed_labels and lo <= across <= hi)))
    return dict(interval_m=[lo, hi], lip_xy_m=[start.tolist(), end.tolist()], lip_returns=banks,
                rise_m=rise, source_rise_m=expected, tolerance_m=tolerance, height_passed=height_passed,
                samples=samples, passed=height_passed and len(samples) == 3 and all(s['passed'] for s in samples))


def surveyed_slope(profile, reference_z, tolerance, top):
    axis = profile['axis']
    origin, outward = np.asarray(axis['origin_xy']), np.asarray(axis['outward_xy'])
    length = np.linalg.norm(outward)
    if length <= 0 or not np.isfinite(length):
        raise ValueError('Supply the outward direction of the surveyed slope')
    outward = outward / length
    source = dict(profile['samples'])
    intervals = profile['intervals_m']
    if not intervals or any(a >= b or a not in source or b not in source or
                            not any(a < x < b for x in source) for a, b in intervals):
        raise ValueError('Slope intervals need measured endpoints and interior samples')
    columns = {}
    for offset, height in source.items():
        xy = origin + offset * outward
        columns[offset] = dict(offset_m=offset, xy_m=xy.tolist(), source_z_m=height, first=top(xy, reference_z))
    checks = []
    for start, end in intervals:
        measured = None
        offsets = sorted(x for x in source if start <= x <= end)
        values = [columns[x]['first'] for x in offsets]
        local = []
        if all(value and value[0] in SUPPORT for value in values):
            measured = float(values[-1][1] - values[0][1])
            spacing = np.diff(offsets)
            original_steps = np.abs(np.diff([source[x] for x in offsets]))
            for i, step in enumerate(np.diff([v[1] for v in values])):
                limit = float(max(original_steps[np.isclose(spacing, spacing[i], rtol=0, atol=1e-8)]))
                local.append(dict(interval_m=offsets[i:i+2], rise_m=float(step), source_max_abs_rise_m=limit,
                                  passed=abs(float(step)) <= limit + tolerance))
        expected = source[end] - source[start]
        checks.append(dict(interval_m=[start, end], source_rise_m=expected, rise_m=measured, local=local,
                           passed=measured is not None and abs(measured - expected) <= tolerance
                                  and all(part['passed'] for part in local)))
    return dict(columns=list(columns.values()), intervals=checks, tolerance_m=tolerance,
                passed=all(c['passed'] for c in checks))


def exposed_support(world, high, low, direction, hits):
    first = max(hits, key=lambda h: h[1], default=None)
    if first is None or first[0] in SUPPORT:
        return first, None
    if direction is None:
        import carla
        direction = carla.Vector3D(z=-1)
    blocked = world.project_point(high, direction, high.z - low.z)
    surface = (str(blocked.label).split('.')[-1], float(blocked.location.z)) if blocked else None
    return surface, dict(overlaps=hits, blocking=surface)


def vertical_returns(world, key, level_tolerance_m=1.):
    import carla

    x, y, z = key
    start = carla.Location(x=x, y=-y, z=z + 5)
    end = carla.Location(x=x, y=-y, z=z - 5)
    def cast(a, b):
        return [(str(hit.label).split('.')[-1], float(hit.location.z)) for hit in world.cast_ray(a, b)]

    hits = cast(start, end)
    if any(height > z + level_tolerance_m for _, height in hits):
        near_top = carla.Location(x=x, y=-y, z=z + level_tolerance_m)
        near_bottom = carla.Location(x=x, y=-y, z=z - level_tolerance_m)
        for label, height in cast(near_top, near_bottom):
            if abs(height-z) <= level_tolerance_m and not any(
                    label == old and abs(height-h) < .0001 for old, h in hits):
                hits.append((label, height))
    return hits


def terrain_bank_stations(row):
    distances = row.get('bank_distances_m', ())
    if not distances:
        return []
    axis = np.asarray(row.get('section_direction_xy', row['normal'][:2]), dtype=float)
    length = np.linalg.norm(axis)
    if axis.shape != (2,) or not np.isfinite(length) or length < 1e-8:
        raise ValueError(f"Provide a horizontal section direction for terrain probe {row['id']}")
    axis = axis / length
    center = np.asarray(row['point_enu_m'][:2])
    banks = []
    for distance in sorted(set(distances)):
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError('Terrain bank distances must be finite positive metres')
        banks.append((distance, (center-distance*axis).tolist(), (center+distance*axis).tolist()))
    return banks


def exposed_terrain_section(row, first_surface):
    stations = terrain_bank_stations(row)
    if not stations:
        return None
    z = row['road_z_m']
    xy = row['point_enu_m'][:2]
    center = first_surface(xy, z, include_objects=True)
    pairs = []
    for distance, left, right in stations:
        a = first_surface(left, z, include_objects=True)
        b = first_surface(right, z, include_objects=True)
        rise = None
        if all(surface and surface[0] in SUPPORT for surface in (a, center, b)):
            rise = center[1] - (a[1] + b[1]) / 2
        pairs.append(dict(distance_m=distance, xy_m=[left, right], first_surfaces=[a, b],
                          center_above_bank_line_m=rise))
    return dict(center_xy_m=xy, first_surface=center, banks=pairs)


def registered_vertical_points(geometry):
    for kind in ('profile_probes', 'bridge_sections'):
        for row in geometry.get(kind, []):
            for xy, z in zip(row.get('profile_xy_m', ()), row.get('surface_z_m', ())):
                if z is not None:
                    yield (*xy, z)
    for kind in ('controls', 'ground_controls', 'pavement_seams', 'road_gaps', 'ground_gaps'):
        for row in geometry[kind]:
            ref = row['reference_z_m']
            if ref is None:
                continue
            yield (*row['location_xy_m'][:2], ref)
            if kind == 'road_gaps' and row.get('source_drivable_xy_m'):
                yield (*row['source_drivable_xy_m'][:2], ref)
                for section in row.get('margin_sections', {}).values():
                    if section:
                        for xy in section['xy_m']:
                            yield (*xy[:2], ref)
    for row in geometry['road_steps']:
        for xy in row['xy']:
            yield (*xy[:2], row['reference_z_m'])
    for row in geometry['curb_sections']:
        for xy in row['xy']:
            yield (*xy[:2], row['reference_z_m'])
    for row in geometry['contacts']:
        for xyz in row['points_enu_m']:
            yield tuple(xyz)
    for row in geometry.get('terrain_clearance_probes', []):
        yield (*row['point_enu_m'][:2], row['road_z_m'])
        for _, left, right in terrain_bank_stations(row):
            yield (*left, row['road_z_m'])
            yield (*right, row['road_z_m'])


def terrain_side_query(row, road_z, tolerance):
    point = tuple(row['point_enu_m'])
    normal = tuple(row['normal'][:2])
    if road_z is not None and point[2] > road_z + tolerance and np.linalg.norm(normal) > .05:
        return point, normal


def terrain_side_returns(world, query):
    import carla

    point, normal = map(np.asarray, query)
    direction = .06 * normal / np.linalg.norm(normal)
    ends = [carla.Location(x=float(x), y=float(-y), z=float(point[2]))
            for x, y in (point[:2] + direction, point[:2] - direction)]
    returns = []
    for origin, end in (ends, ends[::-1]):
        for hit in world.cast_ray(origin, end):
            xyz = [hit.location.x, -hit.location.y, hit.location.z]
            if str(hit.label).split('.')[-1] in ('Terrain', 'Ground') and np.linalg.norm(np.asarray(xyz)-point) < .015:
                returns.append(xyz)
    return returns


def read_partition(host, port, world_id, points, level_tolerance_m=1., *, lateral=False):
    import carla

    client = carla.Client(host, port, 1)
    client.set_timeout(120)
    world = client.get_world()
    if world.id != world_id:
        raise ValueError('Surface measurements started on different CARLA episodes')
    measure = terrain_side_returns if lateral else partial(vertical_returns, level_tolerance_m=level_tolerance_m)
    unit = 'terrain sides' if lateral else 'verticals'
    returns = []
    for index, point in enumerate(points, 1):
        returns.append((point, measure(world, point)))
        if index % 4096 == 0 or index == len(points):
            print(f'Measured {index}/{len(points)} registered {unit} in this partition', flush=True)
    if client.get_world().id != world_id:
        raise ValueError('CARLA reloaded the map during surface measurements')
    return returns


def parallel_returns(points, host, port, world_id, workers, *, band=1., lateral=False):
    points = list(dict.fromkeys(points))
    if not points:
        return {}
    workers = min(workers, len(points))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        parts = [pool.submit(read_partition, host, port, world_id, points[i::workers], band, lateral=lateral)
                 for i in range(workers)]
        cache = {}
        for part in parts:
            cache.update(part.result())
    return cache


def parallel_vertical_returns(geometry, host, port, world_id, workers):
    return parallel_returns(registered_vertical_points(geometry), host, port, world_id, workers,
                            band=geometry.get('level_tolerance_m', 1.))
