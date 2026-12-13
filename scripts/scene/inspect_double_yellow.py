"""Compare the strokes on photographed AV2 solid yellow lines with a registered CARLA view."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def at_camera(points, pose):
    return (points - pose[:3, 3]) @ pose[:3, :3]


def project(points, intrinsics):
    homogeneous = points @ intrinsics.T
    return homogeneous[:, :2] / homogeneous[:, 2:]


def actor_hulls(annotations, stamp, poses, camera, intrinsics):
    times = annotations.timestamp_ns.unique()
    if not len(times):
        return []
    from av2.structures.cuboid import CuboidList

    box_time = int(times[np.argmin(abs(times - stamp))])
    boxes = CuboidList.from_dataframe(annotations[annotations.timestamp_ns == box_time]).cuboids
    hulls = []
    for box in boxes:
        points = at_camera(poses[box_time].transform_point_cloud(box.vertices_m), camera)
        if np.all(points[:, 2] > 0.4):
            pixels = project(points, intrinsics).astype("f4")
            hulls.append((points[:, 2].min(), cv2.convexHull(pixels)))
    return hulls


OFFSETS_M = np.arange(-45, 46) * 0.02


def read(path):
    return json.loads(path.read_bytes())


def boundary_stations(vector, source_mark="DOUBLE_SOLID_YELLOW"):
    seen, lines = set(), []
    for lane in vector["lane_segments"].values():
        if lane["lane_type"] not in ("VEHICLE", "BUS"):
            continue
        for side in ("left", "right"):
            if lane[side + "_lane_mark_type"] != source_mark:
                continue
            xyz = np.array([[p[k] for k in ("x", "y", "z")] for p in lane[side + "_lane_boundary"]])
            if len(xyz) < 2 or not np.isfinite(xyz).all():
                continue
            key = min(tuple(map(tuple, xyz)), tuple(map(tuple, xyz[::-1])))
            if key in seen:
                continue
            seen.add(key)
            delta = np.diff(xyz, axis=0)
            lengths = np.linalg.norm(delta[:, :2], axis=1)
            ends = np.r_[0.0, np.cumsum(lengths)]
            s = np.arange(0.15, ends[-1], 0.30)
            i = np.searchsorted(ends[1:], s, side="right")
            vec = delta[i] / lengths[i, None]
            mid = xyz[i] + (s - ends[i])[:, None] * vec
            normal = np.column_stack([-vec[:, 1], vec[:, 0], np.zeros(len(vec))])
            lines.append((int(lane["id"]), side, s, mid, normal))
    return lines


def paint_bands(mask):
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    centers = []
    for left, right in runs.reshape(-1, 2):
        if left and right < len(mask) and 2 <= right - left <= 12:
            centers.append(((left + right - 1) * 0.5, left, right))
    return centers


def double_centers(mask):
    centers = paint_bands(mask)
    return [(a[0] + b[0]) * 0.5 for a, b in zip(centers, centers[1:])
            if 0.11 <= (b[0] - a[0]) * 0.02 <= 0.46 and b[1] - a[2] >= 2]


def double_band(mask):
    return bool(double_centers(mask))


def measured_paint_centers(source_pair, native_pair, ground, normal, pose, intrinsics, depth, boxes):
    source_offset, native_offset = np.interp([source_pair, native_pair], np.arange(len(OFFSETS_M)), OFFSETS_M)
    optical = at_camera(ground + np.outer([source_offset, native_offset], normal), pose)
    source_uv, native_uv = project(optical, intrinsics)
    if any(optical[0, 2] > near and cv2.pointPolygonTest(poly, tuple(source_uv), False) >= 0 for near, poly in boxes):
        return None
    px, py = np.rint(native_uv).astype(int)
    observed = float(depth[py, px])
    if not np.isfinite(observed) or abs(observed-optical[1, 2]) > max(1., optical[1, 2]*.075):
        return None
    world = pose[:3, 3] + pose[:3, :3] @ (optical[1] * (observed / optical[1, 2]))
    native_lateral = float((world-ground) @ normal)
    return dict(source_offset_m=float(source_offset), native_offset_m=native_lateral,
                lateral_difference_m=native_lateral-float(source_offset),
                source_uv=source_uv.tolist(), native_uv=native_uv.tolist(),
                native_optical_depth_m=observed)


def yellow_pixels(rgb):
    rgb = rgb.astype(np.float32)
    chroma = 0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]
    pavement = np.median(np.column_stack((chroma[:, :9], chroma[:, -9:])), axis=1)
    diff = chroma - pavement[:, None]
    threshold = np.maximum(10.0, 0.36 * np.quantile(diff, 0.95, axis=1))
    return diff > threshold[:, None]


def inspect_capture(folder, lines, labels, poses, source_mark="DOUBLE_SOLID_YELLOW"):
    camera = read(folder / "camera.json")
    k = np.array(camera["K_av2"])
    stamp = camera["timestamp_ns"]
    pose = poses[stamp].transform_matrix @ camera["ego_SE3_camera_cv"]
    boxes = actor_hulls(labels, stamp, poses, pose, k)
    src = np.asarray(Image.open(folder / "real.jpg").convert("RGB"))
    native = np.asarray(Image.open(folder / "sim.png").convert("RGB"))
    sem = np.asarray(Image.open(folder / "semantic_ids.png"))
    with np.load(folder / "depth.npz") as f:
        depth = f["depth_m"]
    h, w = sem.shape
    if src.shape != native.shape or src.shape[:2] != (h, w) or depth.shape != sem.shape:
        raise ValueError(f"Image registration mismatch in {folder}")
    counts, intervals, paint_positions = Counter(), [], []
    for lane, side, s, mid, normal in lines:
        centers = at_camera(mid, pose)
        choose = (centers[:, 2] > 5) & (centers[:, 2] < 31)
        if not choose.any():
            continue
        indices = np.flatnonzero(choose)
        xyz = mid[indices, None, :] + normal[indices, None, :] * OFFSETS_M[None, :, None]
        local = at_camera(xyz.reshape(-1, 3), pose).reshape(xyz.shape)
        uv = project(local.reshape(-1, 3), k).reshape(len(indices), len(OFFSETS_M), 2)
        interior = (
            (uv[:, :, 0] > 1)
            & (uv[:, :, 0] < w - 2)
            & (uv[:, :, 1] > h * 0.45)
            & (uv[:, :, 1] < h * 0.94)
        ).all(axis=1)
        interior &= (np.linalg.norm(uv[:, 0] - uv[:, -1], axis=1) / 1.8) >= 20
        indices, uv = indices[interior], uv[interior]
        if not len(indices):
            continue
        mid_px = uv[:, len(OFFSETS_M) // 2, :]
        unblocked = np.array(
            [
                not any(
                    centers[row, 2] > near and cv2.pointPolygonTest(poly, tuple(p), False) >= 0
                    for near, poly in boxes
                )
                for row, p in zip(indices, mid_px)
            ]
        )
        indices, uv = indices[unblocked], uv[unblocked].astype("f4")
        if not len(indices):
            continue
        x, y = uv[:, :, 0].copy(), uv[:, :, 1].copy()
        rgb_samples = [cv2.remap(i, x, y, cv2.INTER_LINEAR) for i in (src, native)]
        source_yellow, native_yellow = (yellow_pixels(image) for image in rgb_samples)
        ij = np.rint(uv).astype(int)
        ids = sem[ij[:, :, 1], ij[:, :, 0]]
        observed = depth[ij[:, :, 1], ij[:, :, 0]]
        clear = ((ids == 1) | (ids == 24)) & (observed > centers[indices, 2, None] * 0.90)
        differences = []
        for i, row in enumerate(indices):
            if clear[i].mean() < 0.85:
                continue
            counts["visible_source_boundary_stations"] += 1
            if source_mark == "SOLID_YELLOW":
                bands = paint_bands(source_yellow[i])
                if len(bands) != 1 or abs(bands[0][0] - len(OFFSETS_M)//2) * .02 > .30:
                    continue
                counts["one_yellow_stroke_in_AV2"] += 1
                if not (double_band(ids[i] == 24) and double_band(native_yellow[i])):
                    continue
                counts["two_native_strokes_at_photographed_single"] += 1
            else:
                source_pairs = double_centers(source_yellow[i])
                if not source_pairs:
                    continue
                counts["two_yellow_strokes_in_AV2"] += 1
                expected_depth = centers[row, 2] + OFFSETS_M * (normal[row] @ pose[:3, 2])
                same_layer = clear[i] & (abs(observed[i]-expected_depth) < np.maximum(1., .075*expected_depth))
                native_pairs = double_centers(native_yellow[i] & same_layer)
                if len(source_pairs) == len(native_pairs) == 1:
                    position = measured_paint_centers(source_pairs[0], native_pairs[0], mid[row], normal[row],
                                                      pose, k, depth, boxes)
                    if position is not None:
                        paint_positions.append(dict(lane=lane, side=side, station_m=float(s[row]), **position))
                if double_band(ids[i] == 24) or double_band(native_yellow[i]):
                    counts["two_strokes_in_both"] += 1
                    continue
            differences.append((s[row], ij[i, len(OFFSETS_M) // 2].tolist(), mid[row].tolist()))
        if not differences:
            continue
        splits = np.flatnonzero(np.diff([r[0] for r in differences]) > 0.61) + 1
        for group in np.split(np.arange(len(differences)), splits):
            first, last = differences[group[0]], differences[group[-1]]
            if len(group) < 6 or last[0] - first[0] < 1.49:
                continue
            middle = differences[group[len(group) // 2]]
            intervals.append(
                dict(
                    lane=lane,
                    side=side,
                    stations_m=[round(first[0], 2), round(last[0], 2)],
                    samples=len(group),
                    pixel=middle[1],
                    source_city_xyz=middle[2],
                )
            )
    return dict(
        source_mark=source_mark,
        folder=str(folder),
        log=camera["log_id"],
        timestamp_ns=stamp,
        camera=camera["camera"],
        counts=dict(counts),
        intervals=intervals,
        paired_stroke_positions=paint_positions,
    )


def main():
    from av2.utils.io import read_city_SE3_ego

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="Original AV2 sensor log directory")
    parser.add_argument(
        "--capture",
        type=Path,
        required=True,
        action="append",
        help="Aligned CARLA/AV2 view directory from render_av2_view; repeat for the same log",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-mark", choices=("DOUBLE_SOLID_YELLOW","SOLID_YELLOW"),
                        default="DOUBLE_SOLID_YELLOW", help="Inspect a missing member of a double line or an extra stroke at a single line")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    lines = boundary_stations(read(next((args.log / "map").glob("log_map_archive_*.json"))), args.source_mark)
    poses = read_city_SE3_ego(args.log)
    annotations = pd.read_feather(args.log / "annotations.feather")
    captures = []
    for folder in args.capture:
        if read(folder / "camera.json")["log_id"] != args.log.name:
            raise ValueError(f"The camera in {folder} belongs to another AV2 log")
        captures.append(inspect_capture(folder, lines, annotations, poses, args.source_mark))
    report = dict(
        log=args.log.name,
        source_mark=args.source_mark,
        captures=captures,
        scope="Inspect reported intervals in the original and native RGB. The detection uses local "
        "paint colour, native marking labels, cuboids and visible road depth.",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
