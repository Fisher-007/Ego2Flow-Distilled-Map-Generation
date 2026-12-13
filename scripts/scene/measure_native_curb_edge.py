"""Locate the street-facing curb in CARLA relative to a registered roadside observation."""
import argparse
import json
from pathlib import Path

import numpy as np

from map_generation.native_surface_rays import SUPPORT, exposed_support, first_horizontal_surface, surveyed_curb_face, surveyed_slope
from map_generation.roadside_profiles import curb_band_rise


def repair_edge_sections(outline):
    import shapely
    from shapely.geometry import shape

    surface = shape(outline['geometry'])
    observed = shape(outline['observed_pavement']) if 'observed_pavement' in outline else None
    step = float(outline['station_spacing_m'])
    banks = np.unique(np.asarray(outline['bank_distances_m'], dtype=float))
    if surface.geom_type not in ('Polygon', 'MultiPolygon') or step <= 0 or not len(banks) or min(banks) <= 0:
        raise ValueError('Supply a pavement outline and positive station spacing and bank distances')
    offsets = np.r_[-banks[::-1], banks]
    for part_id, part in enumerate(shapely.get_parts(surface)):
        for ring_id, ring in enumerate((part.exterior, *part.interiors)):
            length = ring.length
            outward_sign = 1. if ring.is_ccw else -1.
            if ring_id:
                outward_sign *= -1.
            for index, station in enumerate(np.arange(min(step, length)/2, length, step)):
                center = np.asarray(ring.interpolate(station).coords[0][:2])
                before = ring.interpolate(max(0., station-step/4)).coords[0][:2]
                after = ring.interpolate(min(length, station+step/4)).coords[0][:2]
                dx, dy = np.subtract(after, before)
                norm = np.hypot(dx, dy)
                if norm == 0.:
                    continue
                outward = outward_sign * np.array([dy, -dx])/norm
                xy = center + offsets[:, None]*outward
                edge = dict(outline=outline['id'], part=part_id, ring=ring_id, station_m=float(station),
                            in_repair=shapely.intersects_xy(surface, xy[:, 0], xy[:, 1]).tolist())
                if observed is not None:
                    edge['in_observed_pavement'] = shapely.intersects_xy(observed, xy[:, 0], xy[:, 1]).tolist()
                yield dict(id=f"{outline['id']}/{part_id}/{ring_id}/{index}",
                           center_enu_m=[*center, outline['reference_z_m']], outward_xy=outward.tolist(),
                           offsets_m=offsets.tolist(), repair_edge=edge, source=outline['source'])


def measure_source_bands(survey, reference_z, top):
    bands = survey['source_bands']
    offsets = [b['across_m'] for b in bands]
    source = curb_band_rise(offsets, [b['source_z'] for b in bands])
    hits = [top(np.asarray(b['xy']), reference_z) for b in bands]
    first = curb_band_rise(offsets, [h[1] if h else None for h in hits])
    support = first if all(h and h[0] in SUPPORT for h in hits) else None
    return dict(source=survey.get('source'), source_bands=bands, first_returns=hits,
                source_rise_m=source, first_return_rise_m=first, support_rise_m=support,
                support_minus_source_m=support - source if None not in (support, source) else None)


def measure_section(site, reach, spacing, minimum_rise, top, first_hit):
    origin = np.asarray(site['center_enu_m'], dtype=float)
    normal = np.asarray(site['outward_xy'], dtype=float)
    length = np.linalg.norm(normal)
    if origin.shape != (3,) or normal.shape != (2,) or not length > 0.:
        raise ValueError(f"{site['id']} needs an ENU position and an outward direction")
    normal = normal / length
    offsets = site.get('offsets_m')
    if offsets is None:
        count = int(np.ceil(reach / spacing))
        offsets = np.linspace(-reach, reach, 2 * count + 1)
    columns = []
    for offset in offsets:
        xy = origin[:2] + offset * normal
        columns.append(dict(offset_m=float(offset), first=top(xy, origin[2])))
    faces = []
    for left, right in zip(columns, columns[1:]):
        a, b = left['first'], right['first']
        if not a or not b or a[0] not in SUPPORT or b[0] not in SUPPORT:
            continue
        rise = b[1] - a[1]
        if abs(rise) < minimum_rise:
            continue
        low, high = (left, right) if rise > 0 else (right, left)
        start_xy = origin[:2] + normal * low['offset_m']
        end_xy = origin[:2] + normal * high['offset_m']
        samples = []
        for fraction in (.25, .5, .75):
            z = low['first'][1] + abs(rise) * fraction
            hit = first_hit(start_xy, end_xy, z)
            if hit:
                label, xy = hit
                samples.append(dict(fraction=fraction, label=label,
                                    offset_m=float((np.asarray(xy) - origin[:2]) @ normal)))
        faces.append(dict(bank_offsets_m=[left['offset_m'], right['offset_m']], rise_m=rise,
                          banks=[a, b], horizontal_hits=samples))
    result = dict(id=site['id'], center_enu_m=origin.tolist(), outward_xy=normal.tolist(),
                  source=site.get('source'), columns=columns, edges=faces)
    if 'repair_edge' in site:
        result['repair_edge'] = site['repair_edge']
    surveys = site.get('surveys', [])
    if 'source_bands' in site:
        surveys = [site, *surveys]
    if surveys:
        result['source_band_profiles'] = [measure_source_bands(s, origin[2], top) for s in surveys]
        for survey, profile in zip(surveys, result['source_band_profiles']):
            if 'source_slope_profile' in survey:
                profile['measured_slope'] = surveyed_slope(survey['source_slope_profile'], origin[2],
                                                           site.get('tolerance_m', .03), top)
            if 'source_face_interval_m' in survey:
                labels = {site['expected_face_label']} if site.get('expected_face_label') else {'Sidewalks','Terrain','Ground'}
                profile['measured_face'] = surveyed_curb_face(survey, origin[2], site.get('tolerance_m', .03),
                                                             labels, top, first_hit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sections', type=Path, required=True,
                        help='JSON with map and source sections or installed repair_outlines')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--reach-m', type=float, default=1.)
    parser.add_argument('--spacing-m', type=float, default=.05)
    parser.add_argument('--minimum-rise-m', type=float, default=.025,
                        help='Smallest height change between adjacent columns to trace horizontally')
    parser.add_argument('--level-band-m', type=float, default=1.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.reach_m, args.spacing_m, args.minimum_rise_m, args.level_band_m) <= 0:
        parser.error('Distances must be positive')
    import carla

    request = json.loads(args.sections.read_bytes())
    client = carla.Client(args.host, args.port, 1)
    client.set_timeout(60.)
    world = client.get_world()
    if 'world_id' in request and world.id != int(request['world_id']):
        raise ValueError(f"Expected CARLA world {request['world_id']}, found {world.id}")
    name = world.get_map().name
    if name.removeprefix('/Game/') != request['map'].removeprefix('/Game/'):
        raise ValueError(f"Expected {request['map']}, found {name}")

    def location(xy, z):
        return carla.Location(float(xy[0]), float(-xy[1]), float(z))

    down = carla.Vector3D(z=-1.)

    def top(xy, z):
        high = location(xy, z + args.level_band_m)
        low = location(xy, z - args.level_band_m)
        hits = [(str(h.label).split('.')[-1], float(h.location.z)) for h in world.cast_ray(high, low)]
        return exposed_support(world, high, low, down, hits)[0]

    def first_hit(start, end, z):
        return first_horizontal_surface(world, start, end, z)

    sites = list(request.get('sections', []))
    for outline in request.get('repair_outlines', []):
        sites.extend(repair_edge_sections(outline))
    if 'sections' not in request and 'repair_outlines' not in request:
        parser.error('Supply sections or repair_outlines for the requested map')
    rows = [measure_section(site, args.reach_m, args.spacing_m, args.minimum_rise_m, top, first_hit)
            for site in sites]
    if client.get_world().id != world.id:
        raise RuntimeError('Map reloaded during the roadside measurements')
    result = dict(map=name, world=world.id, input=str(args.sections), level_band_m=args.level_band_m,
                  minimum_rise_m=args.minimum_rise_m, sections=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
