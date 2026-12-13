"""Measure static AV2 LiDAR and saved CARLA depth at the same calibrated image pixels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def image_points(city_xyz, camera_pose, intrinsics, image_size):
    camera = (city_xyz - camera_pose[:3, 3]) @ camera_pose[:3, :3]
    indices = np.flatnonzero(camera[:, 2] > 1.)
    homogeneous = camera[indices] @ intrinsics.T
    uv = homogeneous[:, :2] / homogeneous[:, 2:] / image_size
    inside = ((uv >= 0) & (uv < 1)).all(axis=1)
    return uv[inside], camera[indices[inside], 2], indices[inside]


def nearest_in_cells(uv, depth, native_shape, cell_size=8):
    height, width = native_shape
    pixels = (uv * [width, height]).astype(int)
    col, row = (pixels // cell_size).T
    cell = row * ((width + cell_size - 1) // cell_size) + col
    order = np.lexsort((depth, cell))
    _, first = np.unique(cell[order], return_index=True)
    return order[first], pixels[order[first]]


def fit_frontage(xyz, sweep_ids, camera_xy):
    if len(xyz) < 15:
        return None
    _, ix = np.unique(np.floor(xyz / .07).astype(int), axis=0, return_index=True)
    xy = xyz[ix, :2]
    rng = np.random.default_rng(13)
    if len(xy) > 4000:
        xy = xy[rng.choice(len(xy), 4000, replace=False)]
    pairs = rng.integers(len(xy), size=(320, 2))
    anchor, other = xy[pairs[:, 0]], xy[pairs[:, 1]]
    tangent = other - anchor
    length = np.linalg.norm(tangent, axis=1)
    usable = length > 1.
    if not np.any(usable):
        return None
    normals = tangent[usable][:, [1, 0]] * [-1, 1] / length[usable, None]
    offsets = (normals * anchor[usable]).sum(axis=1)
    distance = np.abs(xy @ normals.T - offsets)
    best = np.argmax((distance < .16).sum(axis=0))
    inliers = xy[distance[:, best] < .16]
    if len(inliers) < 3:
        return None
    origin = inliers.mean(axis=0)
    _, _, axes = np.linalg.svd(inliers - origin, full_matrices=False)
    direction = axes[0]
    normal = np.array([-direction[1], direction[0]])
    if (camera_xy - origin) @ normal < 0:
        normal = -normal
    residual = np.abs((xyz[:, :2] - origin) @ normal)
    supported = residual < .16
    if supported.sum() < 3:
        return None
    along = (xyz[supported, :2] - origin) @ direction
    lo, hi = np.quantile(along, [.02, .98])
    return dict(start_xy_m=(origin + lo * direction).tolist(), end_xy_m=(origin + hi * direction).tolist(),
                outward_xy=normal.tolist(), z_range_m=np.quantile(xyz[supported, 2], [.02, .98]).tolist(),
                supporting_returns=int(supported.sum()), span_m=float(hi - lo),
                inlier_residual_median_m=float(np.median(residual[supported])),
                independent_sweeps=dict(Counter(map(str, sweep_ids[supported].astype(int)))))


def region_mask(uv, bounds):
    left, top, right, bottom = bounds
    return (uv[:, 0] >= left) & (uv[:, 0] <= right) & (uv[:, 1] >= top) & (uv[:, 1] <= bottom)


def summarize(uv, z, native, semantic, regions):
    selected, pixels = nearest_in_cells(uv, z, native.shape)
    x, y = pixels.T
    sim = native[y, x]
    real = z[selected]
    stats = {}
    for name, bounds in regions.items():
        mask = region_mask(uv[selected], bounds) & np.isfinite(sim)
        result = dict(occupied_cells=int(mask.sum()), normalized_rectangle=bounds)
        if mask.any():
            delta = sim[mask] - real[mask]
            quantiles = [.1, .5, .9]
            result.update(source_depth_m=np.quantile(real[mask], quantiles).tolist(),
                          native_depth_m=np.quantile(sim[mask], quantiles).tolist(),
                          native_minus_source_m=np.quantile(delta, quantiles).tolist(),
                          farther_over_5m=int((delta > 5).sum()), nearer_over_5m=int((delta < -5).sum()),
                          native_semantic_ids=dict(Counter(map(str, semantic[y[mask], x[mask]]))))
        stats[name] = result
    return stats


def compare(capture, log_dirs, regions, fit_regions=(), max_sweeps=4):
    import pandas as pd
    from av2.structures.cuboid import CuboidList
    from av2.utils.io import read_city_SE3_ego

    camera = json.loads((capture / 'camera.json').read_bytes())
    log_id = camera['log_id']
    ts = camera['timestamp_ns']
    if any(p.name != log_id for p in log_dirs):
        raise ValueError(f'Use AV2 log {log_id} for this calibrated capture')
    report = dict(view=capture.name, log=log_id, timestamp_ns=ts, registration=camera.get('log_registration'),
                  source=str(capture / 'real.jpg'), native_range=str(capture / 'depth.npz'))
    files = {int(f.stem): f for folder in reversed(log_dirs)
             for f in (folder / 'sensors/lidar').glob('*.feather')}
    pose_file = next((p for p in log_dirs if (p / 'city_SE3_egovehicle.feather').is_file()), None)
    labels_file = next((p / 'annotations.feather' for p in log_dirs if (p / 'annotations.feather').is_file()), None)
    if not files or pose_file is None or labels_file is None:
        return dict(report, status='unavailable', reason='This capture needs same-log poses, annotated boxes and a LiDAR sweep.')
    poses = read_city_SE3_ego(pose_file)
    image_pose = poses[ts].transform_matrix @ np.asarray(camera['ego_SE3_camera_cv'])
    intrinsics = np.asarray(camera['K_av2'])
    size = camera['target_width_height']
    labels = pd.read_feather(labels_file)
    samples, sweeps = [], []
    for stamp in sorted(sorted(files, key=lambda t: abs(t - ts))[:max_sweeps]):
        xyz = pd.read_feather(files[stamp], columns=['x', 'y', 'z']).to_numpy(dtype=float)
        keep = np.ones(len(xyz), dtype=bool)
        for box in CuboidList.from_dataframe(labels[labels.timestamp_ns == stamp]).cuboids:
            keep &= ~box.compute_interior_points(xyz)[1]
        city = poses[stamp].transform_point_cloud(xyz[keep])
        uv, depth, indices = image_points(city, image_pose, intrinsics, size)
        local = city[indices] - camera['origin_city_xyz']
        registration = camera.get('log_registration')
        if registration:
            local = local @ np.asarray(registration['rotation_matrix']).T + registration['translation_local_m']
        samples.append(np.column_stack((uv, depth, local, np.full(len(uv), len(sweeps)))))
        sweeps.append(dict(timestamp_ns=stamp, offset_s=(stamp - ts) / 1e9, file=str(files[stamp]),
                           projected=len(uv), removed_actor_points=int((~keep).sum())))
    samples = np.concatenate(samples)
    with np.load(capture / 'depth.npz') as depth_file:
        native = depth_file['depth_m']
    with Image.open(capture / 'semantic_ids.png') as img:
        semantic = np.array(img)
    if native.shape != (size[1], size[0]) or semantic.shape != native.shape:
        raise ValueError('Use the metric depth and semantic IDs remapped to the original AV2 camera')
    camera_xy = np.asarray(camera['city_SE3_camera_cv'])[:2, 3] - np.asarray(camera['origin_city_xyz'])[:2]
    planes = {}
    for name in fit_regions:
        patch = samples[region_mask(samples[:, :2], regions[name]) & (samples[:, 2] < 70)]
        plane = fit_frontage(patch[:, 3:6], patch[:, 6], camera_xy)
        if plane:
            planes[name] = plane
    return dict(report, status='measured', regions=summarize(samples[:, :2], samples[:, 2], native, semantic, regions),
                measured_vertical_planes=planes, lidar_sweeps=sweeps, depth_quantiles=[.1, .5, .9],
                cell_size_px=8, scope='Static LiDAR projected into the AV2 camera. Check occlusion, timing, and surface '
                                      'type in the source image.')


def paired_image(capture, regions, target):
    panels = []
    for name in ('real.jpg', 'sim.png'):
        with Image.open(capture / name) as source:
            panel = source.convert('RGB')
        w, h = panel.size
        for bounds in regions.values():
            ImageDraw.Draw(panel).rectangle([a * b for a, b in zip(bounds, (w, h, w, h))],
                                            outline='#e74627', width=max(2, w // 250))
        panel.thumbnail((520, 430))
        panels.append(panel)
    real, native = panels
    picture = Image.new('RGB', (real.width + native.width, max(real.height, native.height)), 'white')
    picture.paste(real, (0, 0))
    picture.paste(native, (real.width, 0))
    picture.save(target, quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--log', type=Path, action='append', required=True, help='Same AV2 log, repeat for local scan subsets')
    parser.add_argument('--regions', type=Path, help='Named normalized image rectangles [left, top, right, bottom]')
    parser.add_argument('--fit-region', action='append', default=[])
    parser.add_argument('--max-sweeps', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True, help='JSON report path, with an adjacent image')
    args = parser.parse_args()
    regions = json.loads(args.regions.read_bytes()) if args.regions else {'frame': [0, 0, 1, 1]}
    if args.max_sweeps < 1:
        parser.error('Request at least one LiDAR sweep')
    report = compare(args.capture, args.log, regions, args.fit_region, args.max_sweeps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    if report['status'] == 'measured':
        paired_image(args.capture, regions, args.output.with_suffix('.jpg'))


if __name__ == '__main__':
    main()
