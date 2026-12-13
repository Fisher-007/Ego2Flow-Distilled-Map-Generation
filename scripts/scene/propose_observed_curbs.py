"""Propose curb profiles from AV2 drivable-area boundaries and registered LiDAR."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import substring

from map_generation.roadside_profiles import curb_band_rise


def local_points(city_xyz, origin, registration):
    points = np.asarray(city_xyz, dtype=float) - origin
    if registration:
        points = points @ np.asarray(registration['rotation_matrix']).T + registration['translation_local_m']
    return points


def source_areas(areas, origin, registration, bounds):
    polygons, unmeasured = [], {}
    for key, row in areas.items():
        xyz = np.array([[p['x'], p['y'], p['z']] for p in row['area_boundary']], dtype=float)
        known = np.isfinite(xyz[:, 2])
        if not np.isfinite(xyz[:, :2]).all() or not known.any():
            continue
        missing = None
        if not known.all():
            if not np.array_equal(xyz[0, :2], xyz[-1, :2]):
                xyz = np.vstack((xyz, xyz[:1]))
                known = np.r_[known, known[0]]
            length = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
            measured_edges = known[:-1] & known[1:]
            if not np.any(measured_edges & (length > 0)):
                continue
            station = np.r_[0., np.cumsum(length)]
            xyz[~known, 2] = np.interp(station[~known], station[known], xyz[known, 2], period=station[-1])
            local = local_points(xyz, origin, registration)
            segments = np.stack((local[:-1, :2], local[1:, :2]), axis=1)
            unknown = ~measured_edges & (length > 0)
            if unknown.any():
                missing = shapely.multilinestrings(segments[unknown])
        else:
            local = local_points(xyz, origin, registration)
        for i, part in enumerate(shapely.get_parts(shapely.make_valid(shapely.Polygon(local)))):
            if part.geom_type == 'Polygon' and part.intersects(bounds):
                name = f'{key}-{i}'
                polygons.append((name, part))
                if missing is not None:
                    unmeasured[name] = missing
    return polygons, unmeasured


def observe_section(points, xy, tangent, outward, reference_z):
    relative = points[:, :2] - xy
    along, across = relative @ tangent, relative @ outward
    near = (abs(along) < .63) & (abs(points[:, 2] - reference_z) < 1.)
    bands = []
    for lo, hi in ((-.92, -.40), (-.49, -.12), (.17, .69)):
        mask = near & (across >= lo) & (across < hi)
        if mask.sum() < 6:
            return None
        low, z, upper = np.percentile(points[mask, 2], [10, 28, 45])
        if upper - low >= .12:
            return None
        offset = float(np.median(across[mask]))
        bands.append(dict(window=[lo, hi], count=int(mask.sum()), across_m=offset,
                          xy=(xy + offset * outward).tolist(), source_z=float(z),
                          source_z10=float(low), source_z45=float(upper)))
    rise = curb_band_rise([b['across_m'] for b in bands], [b['source_z'] for b in bands])
    if rise is not None:
        return dict(rise_m=rise, source_bands=bands)


def rise_at(points, xy, tangent, outward, reference_z):
    measured = observe_section(points, xy, tangent, outward, reference_z)
    return measured['rise_m'] if measured else None


def propose(boundaries, cloud, bounds, openings, *, step=1., minimum_length=3., width=1.6,
            rise_range=(.062, .28), unmeasured_edges=None):
    tree = cKDTree(cloud[:, :2]) if len(cloud) else None
    strips, sites = [], []
    polygons = [poly for _, poly in boundaries]
    area_tree = shapely.STRtree(polygons)
    unmeasured_edges = unmeasured_edges or {}
    for area_index, (name, poly) in enumerate(boundaries):
        poly = shapely.orient_polygons(poly)
        for number, ring in enumerate([poly.exterior, *poly.interiors]):
            line = shapely.LineString(ring)
            station = np.arange(step / 2, line.length - step / 4, step)
            if not len(station):
                continue
            centers = shapely.line_interpolate_point(line, station)
            xyz = shapely.get_coordinates(centers, include_z=True)
            a = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(station - .18, 0.)))
            b = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(station + .18, line.length)))
            tangent = b - a
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
            outward = np.column_stack((tangent[:, 1], -tangent[:, 0]))
            active = shapely.covers(bounds, centers) & ~shapely.covers(openings, centers) & np.isfinite(xyz[:, 2])
            if name in unmeasured_edges:
                active &= shapely.distance(centers, unmeasured_edges[name]) > step / 2
            outside = shapely.points(xyz[:, :2] + outward * .2)
            for i, j in zip(*area_tree.query(outside, predicate='covered_by')):
                if j != area_index:
                    other = polygons[j].exterior
                    neighbor = other.interpolate(other.project(outside[i]))
                    missing = unmeasured_edges.get(boundaries[j][0])
                    if (missing is not None and missing.distance(neighbor) <= step / 2) or abs(neighbor.z - xyz[i, 2]) < 1.:
                        active[i] = False
            rises = np.full(len(xyz), np.nan)
            for i in np.flatnonzero(active):
                neighbors = cloud[tree.query_ball_point(xyz[i, :2], 1.12)] if tree is not None else cloud
                measured = observe_section(neighbors, xyz[i, :2], tangent[i], outward[i], xyz[i, 2])
                if measured:
                    rises[i] = measured['rise_m']
                    sites.append(dict(area=name, ring=number, station_m=float(station[i]),
                                      xy=xyz[i, :2].tolist(), center_enu_m=xyz[i].tolist(),
                                      outward_xy=outward[i].tolist(), **measured))
            eligible = np.flatnonzero((rises >= rise_range[0]) & (rises <= rise_range[1]))
            breaks = np.diff(eligible) > 1
            if not openings.is_empty:
                for j in np.flatnonzero(~breaks):
                    start, end = station[eligible[j:j+2]]
                    breaks[j] = substring(line, start, end).intersects(openings)
            for group in np.split(eligible, np.flatnonzero(breaks) + 1):
                if len(group) < 2:
                    continue
                lo, hi = station[group[0]], station[group[-1]]
                if hi - lo < minimum_length:
                    continue
                strips.append(profile(name, number, substring(line, lo, hi), lo, hi, rises[group], width))
    return strips, sites


def profile(name, ring, line, start, end, rises, width):
    edge = line.simplify(.05)
    offsets = np.linspace(0., line.length, len(rises))
    stations = shapely.line_locate_point(edge, shapely.line_interpolate_point(line, offsets))
    if np.any(np.diff(stations) <= 0):
        edge, stations = line, offsets
    return dict(id=f'curb-{name}-{ring}-{start:.1f}', side='right', width_m=width,
                polyline_local_xyz_m=list(edge.coords), curb_height_m=float(np.median(rises)),
                curb_height_profile_m=np.column_stack((stations, rises)).tolist(),
                ramps=[], evidence=dict(area_id=name, ring=ring, station_m=[float(start), float(end)],
                                        measured_samples=len(rises)), width_source='inferred', fit_road_edge=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--openings', type=Path, help='GeoJSON polygons for additional entrances in map ENU')
    parser.add_argument('--sweep-stride', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.sweep_stride < 1:
        parser.error('--sweep-stride must be positive')
    import pandas as pd
    from av2.utils.io import read_city_SE3_ego
    from map_generation.coordinates import source_log_registration

    scene = json.loads(args.scene.read_text())
    origin = np.asarray(scene['coordinates']['origin_city_xyz'])
    registration = source_log_registration(scene, args.log_dir.name)
    bounds = shapely.box(*np.asarray(scene['map_region_bbox_local_xy']).reshape(4))
    archive = next((args.log_dir / 'map').glob('log_map_archive_*.json'))
    areas = json.loads(archive.read_text())['drivable_areas']
    polygons, unmeasured = source_areas(areas, origin, registration, bounds)
    crossings = [shapely.Polygon(np.vstack((asset['edge1'], asset['edge2'][::-1]))[:, :2]).buffer(.3)
                 for asset in scene.get('assets', []) if asset['kind'] == 'pedestrian_crossing']
    if args.openings:
        crossings.append(shapely.from_geojson(args.openings.read_text()))
    openings = shapely.union_all(crossings)
    poses = read_city_SE3_ego(args.log_dir)
    files = sorted((args.log_dir / 'sensors/lidar').glob('*.feather'))[::args.sweep_stride]
    if not files:
        parser.error('Supply a sensor log with LiDAR sweeps')
    cloud = []
    xmin, ymin, xmax, ymax = bounds.bounds
    for path in files:
        xyz = pd.read_feather(path, columns=['x', 'y', 'z']).to_numpy()
        nearby = xyz[(np.linalg.norm(xyz[:, :2], axis=1) < 48.) & (xyz[:, 2] < 1.2)]
        local = local_points(poses[int(path.stem)].transform_point_cloud(nearby), origin, registration)
        x, y = local[:, 0], local[:, 1]
        cloud.append(local[(x >= xmin-2) & (x <= xmax+2) & (y >= ymin-2) & (y <= ymax+2)])
    strips, sites = propose(polygons, np.vstack(cloud), bounds, openings, unmeasured_edges=unmeasured)
    for strip in strips:
        strip['id'] = f'{args.log_dir.name}/{strip["id"]}'
        strip['evidence']['log_id'] = args.log_dir.name
    args.output.mkdir(parents=True, exist_ok=True)
    result = dict(strips=strips, log=str(args.log_dir), source_map=str(archive), source_sweeps=[p.name for p in files],
                  openings=str(args.openings) if args.openings else None, sites=sites,
                  partially_elevated_areas=sorted(unmeasured))
    (args.output / 'candidates.json').write_text(json.dumps(result, allow_nan=False) + '\n')
    print(json.dumps(dict(source_sweeps=len(files), candidate_strips=len(strips), measured_stations=len(sites))))


if __name__ == '__main__':
    main()
