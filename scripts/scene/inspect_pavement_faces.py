"""Locate upright pavement faces in driver views of surveyed AV2 lanes and drivable areas."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import shapely

from map_generation.av2_surfaces import surveyed_boundary_mesh
from map_generation.surface_audit import TopSurface
from scripts.scene.audit_surface_continuity import calibrated_pixel_rays


def motor_lanes(archive, origin):
    interiors, rings, lane_ids = [], [], []
    for lane in archive['lane_segments'].values():
        if lane['lane_type'] not in ('VEHICLE', 'BUS'):
            continue
        sides = [np.array([[p['x'], p['y'], p['z']] for p in lane[key]], dtype=float)
                 for key in ('left_lane_boundary', 'right_lane_boundary')]
        if min(map(len, sides)) < 2:
            continue
        ring = np.vstack([sides[0], sides[1][::-1]]) - origin
        if not np.isfinite(ring).all():
            continue
        interior = shapely.make_valid(shapely.Polygon(ring[:, :2])).buffer(-.5)
        if not interior.is_empty:
            interiors.append(interior)
            rings.append(ring)
            lane_ids.append(lane['id'])
    return shapely.STRtree(interiors), rings, lane_ids


def drivable_ground(archive, map_directory):
    areas = archive.get('drivable_areas', {})
    if (not areas or not any(map_directory.glob('*ground_height_surface*.npy'))
            or not any(map_directory.glob('*img_Sim2_city.json'))):
        return None
    from av2.map.map_api import GroundHeightLayer

    polygons = [shapely.make_valid(shapely.Polygon(
        [(vertex['x'], vertex['y']) for vertex in area['area_boundary']])) for area in areas.values()]
    return shapely.STRtree(polygons), list(areas), GroundHeightLayer.from_file(map_directory)


def match_drivable_ground(city_xyz, ground):
    tree, identifiers, elevations = ground
    points = shapely.points(city_xyz[:, :2])
    dz = city_xyz[:, 2] - elevations.get_ground_height_at_xy(city_xyz[:, :2])
    matched = {}
    for j, i in zip(*tree.query(points, predicate='within')):
        inset = tree.geometries[i].boundary.distance(points[j])
        if inset >= .5 and abs(dz[j]) <= .35:
            matched.setdefault(j, []).append(dict(drivable_area=identifiers[i],
                                                  inset_m=float(inset), signed_ground_z_m=float(dz[j])))
    return matched


def visible_faces(capture, camera, source_image, lanes, floors, ground=None):
    with Image.open(capture / 'sim.png') as image:
        rgb = np.asarray(image.convert('RGB'))
    with Image.open(capture / 'semantic_ids.png') as image:
        labels = np.array(image)
    with np.load(capture / 'depth.npz') as arrays:
        depth = arrays['depth_m']
    if labels.ndim != 2 or rgb.shape[:2] != labels.shape or depth.shape != labels.shape:
        raise ValueError(f'RGB, semantic IDs and optical depth must share a pixel grid: {capture}')

    height, width = labels.shape
    ys = np.arange(max(2, int(.46 * height)), min(height - 2, int(.96 * height)), 2)
    xs = np.arange(max(2, int(.04 * width)), min(width - 2, int(.96 * width)), 2)
    grid = np.ix_(ys, xs)
    pavement = np.isin(labels[grid], (1, 2, 10, 24))
    iy, ix = np.nonzero(pavement & (rgb[grid].mean(axis=2) < 65)
                        & (depth[grid] > 1.5) & (depth[grid] < 25))
    if not len(ix):
        return 0, []
    x, y = xs[ix], ys[iy]
    scale = np.array(camera['target_width_height']) / [width, height]

    def camera_points(u, v):
        pixels = (np.column_stack([u, v]) + .5) * scale - .5
        rays = calibrated_pixel_rays(pixels, camera, camera['K_av2'], {})
        return rays * depth[v, u, None]

    center = camera_points(x, y)
    dx = camera_points(x + 1, y) - camera_points(x - 1, y)
    dy = camera_points(x, y + 1) - camera_points(x, y - 1)
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=1)
    pose = np.asarray(camera['carla_world_SE3_camera_fru'])
    cv_to_enu = np.asarray(camera['cv_from_carla_camera']) @ pose[:3, :3].T * [1., -1., 1.]
    normals_enu = (normal / np.maximum(length, 1e-10)[:, None]) @ cv_to_enu
    span = np.maximum(.035, depth[y, x] * .016)
    upright = ((length > 1e-8) & (abs(normals_enu[:, 2]) < .42)
               & (np.linalg.norm(dx, axis=1) < span) & (np.linalg.norm(dy, axis=1) < span))
    mask = np.zeros((len(ys), len(xs)), dtype=np.uint8)
    mask[iy[upright], ix[upright]] = 1
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    groups = np.flatnonzero((stats[1:, 4] >= 10) & (stats[1:, 2:4].max(axis=1) >= 7)) + 1
    membership = components[iy, ix]

    tree, rings, lane_ids = lanes
    source_ego = camera.get('source_city_SE3_ego')
    if source_ego is None:
        if camera.get('log_registration'):
            raise ValueError(f'The registered view needs its original AV2 pose: {capture}')
        source_ego = camera['city_SE3_ego']
    source_pose = np.asarray(source_ego) @ camera['ego_SE3_camera_cv']
    origin = np.asarray(camera['origin_city_xyz'])
    found = []
    for group in groups:
        members = np.flatnonzero(membership == group)
        along = x if stats[group, 2] > stats[group, 3] else y
        ordered = members[np.argsort(along[members])]
        samples = ordered[(np.array([.2, .5, .8]) * (len(ordered) - 1)).astype(int)]
        source = center[samples] @ source_pose[:3, :3].T + source_pose[:3, 3] - origin
        world = center[samples] @ cv_to_enu + pose[:3, 3] * [1., -1., 1.]
        points, indices = tree.query(shapely.points(source[:, :2]), predicate='within')
        matched = {}
        for j, i in zip(points, indices):
            if i not in floors:
                floors[i] = TopSurface([surveyed_boundary_mesh(dict(boundary=rings[i]))])
            z = floors[i].heights(source[j:j+1, :2], source[j, 2], .35)[0]
            if np.isfinite(z):
                matched.setdefault(j, []).append(dict(lane=lane_ids[i], signed_z_m=float(source[j, 2] - z)))
        scope = 'surveyed_lane'
        if len(matched) < 2 and ground is not None:
            matched = match_drivable_ground(source + origin, ground)
            scope = 'surveyed_drivable_area'
        if len(matched) >= 2:
            left, top, w, h = stats[group, :4].astype(int)
            found.append(dict(image_bounds=[int(xs[left]), int(ys[top]), int(2*w), int(2*h)],
                              sampled_pixels=len(members), source_scope=scope, samples=[
                                  dict(uv=[int(x[samples[j]]), int(y[samples[j]])], source=rows,
                                       native_semantic=int(labels[y[samples[j]], x[samples[j]]]),
                                       native_enu_m=world[j].tolist(), visible_normal=normals_enu[samples[j]].tolist())
                                  for j, rows in sorted(matched.items())]))
    if found:
        with Image.open(source_image) as image:
            real = np.asarray(image.convert('RGB'))
        source_scale = np.array([real.shape[1] / width, real.shape[0] / height])
        for region in found:
            for sample in region['samples']:
                u, v = sample['uv']
                source_uv = np.floor((np.asarray([u, v]) + .5) * source_scale).astype(int)
                sample.update(source_uv=source_uv.tolist(), native_rgb=rgb[v, u].tolist(),
                              source_rgb=real[source_uv[1], source_uv[0]].tolist())
    return len(groups), found


def review_captures(log, captures):
    archive_path, = (log / 'map').glob('log_map_archive_*.json')
    archive = json.loads(archive_path.read_bytes())
    ground = drivable_ground(archive, archive_path.parent)
    models, views = {}, []
    for capture in captures:
        camera = json.loads((capture / 'camera.json').read_bytes())
        if camera['log_id'] != log.name:
            raise ValueError(f"{capture} needs source log {camera['log_id']}")
        key = tuple(camera['origin_city_xyz'])
        if key not in models:
            models[key] = motor_lanes(archive, np.asarray(key)), {}
        source = capture / 'real.jpg'
        if not source.is_file():
            source = log / 'sensors' / 'cameras' / camera['camera'] / f"{camera['timestamp_ns']}.jpg"
        count, regions = visible_faces(capture, camera, source, *models[key], ground=ground)
        views.append(dict(capture=str(capture), camera=camera['camera'], timestamp_ns=camera['timestamp_ns'],
                          source=str(source), native=str(capture / 'sim.png'),
                          upright_regions=count,
                          inside_source_lanes=[r for r in regions if r['source_scope'] == 'surveyed_lane'],
                          inside_source_drivable_areas=[r for r in regions if r['source_scope'] == 'surveyed_drivable_area']))
    return dict(log=log.name, source_map=str(archive_path), drivable_ground_available=(ground is not None), views=views)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True, help='Original AV2 sensor log containing map/')
    parser.add_argument('--capture', type=Path, nargs='+', required=True, help='Calibrated capture directories for this log')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = review_captures(args.log, args.capture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
