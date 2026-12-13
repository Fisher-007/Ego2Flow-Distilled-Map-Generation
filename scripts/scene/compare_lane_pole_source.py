"""Compare native lane-obstructing pole components with one calibrated AV2 log."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.transform import Rotation
from shapely import LineString, Point, Polygon, make_valid


def read(path):
    return json.loads(path.read_bytes())


def center_volume(component):
    center = np.array(component["center_carla_m"]) * [1.0, -1.0, 1.0]
    extent = np.array(component["extents_m"])
    radius = min(0.15, 0.60 * min(extent[:2]))
    return center, radius, 0.60 * extent[2]


def beam_count(points, origins, center, radius, half_height):
    delta_z = abs(points[:, 2] - center[2])
    ends = (np.linalg.norm(points[:, :2] - center[:2], axis=1) < radius) & (delta_z < half_height)
    possible = np.arange(len(points))
    for origin in origins:
        delta = points[possible] - origin
        lengths = np.linalg.norm(delta[:, :2], axis=1)
        fraction = (delta[:, :2] @ (center[:2] - origin[:2])) / np.maximum(lengths**2, 1.0e-8)
        closest = origin + fraction[:, None] * delta
        keep = (fraction > 0) & ((1.0 - fraction) * lengths > 0.5)
        keep &= np.linalg.norm(closest[:, :2] - center[:2], axis=1) < radius
        keep &= abs(closest[:, 2] - center[2]) < half_height
        possible = possible[keep]
        if not len(possible):
            break
    return dict(behind=len(possible), ends_inside=int(ends.sum()))


def original_lanes(map_path, raw_road):
    xy = Point(raw_road[:2])
    lanes = []
    for lane in json.loads(map_path.read_bytes())["lane_segments"].values():
        sides = [
            np.array([[p["x"], p["y"], p["z"]] for p in lane[side + "_lane_boundary"]])
            for side in ("left", "right")
        ]
        area = make_valid(Polygon(np.vstack((sides[0], sides[1][::-1]))[:, :2]))
        if area.distance(xy) > 3.0:
            continue
        height_delta = None
        if all(np.isfinite(side).all() for side in sides):
            edges = [LineString(side) for side in sides]
            a, b = [edge.interpolate(edge.project(xy)) for edge in edges]
            da, db = a.distance(xy), b.distance(xy)
            height = (a.z * db + b.z * da) / (da + db) if da + db else (a.z + b.z) / 2
            height_delta = float(height - raw_road[2])
        lanes.append(
            dict(
                lane=lane["id"],
                type=lane["lane_type"],
                inside=bool(area.covers(xy)),
                distance_to_edge_m=area.boundary.distance(xy),
                source_minus_native_road_m=height_delta,
            )
        )
    return lanes


def source_occupancy(log, poses, raw_base):
    labels = pd.read_feather(log / "annotations.feather")
    near = []
    for stamp, group in labels.groupby("timestamp_ns"):
        if stamp not in poses:
            continue
        target = poses[stamp].inverse().transform_point_cloud(raw_base[None, :])[0]
        centers = group[["tx_m", "ty_m", "tz_m"]].to_numpy()
        rotations = Rotation.from_quat(group[["qx", "qy", "qz", "qw"]].to_numpy())
        local = rotations.inv().apply(target - centers)
        margins = group[["length_m", "width_m", "height_m"]].to_numpy() / 2.0 - abs(local)
        distance = np.linalg.norm(np.minimum(margins, 0.0), axis=1)
        for i in np.flatnonzero(distance < 3.0):
            row = group.iloc[i]
            near.append(
                dict(
                    track=str(row.track_uuid),
                    category=row.category,
                    timestamp_ns=int(stamp),
                    distance_to_box_m=float(distance[i]),
                    center_inside=bool((margins[i] >= 0.0).all()),
                    horizontal_inset_m=float(min(margins[i, :2])),
                    vertical_inset_m=float(margins[i, 2]),
                    source_points=int(row.num_interior_pts),
                )
            )
    tracks = []
    for track in sorted({r["track"] for r in near}):
        rows = [r for r in near if r["track"] == track]
        inside = [r for r in rows if r["center_inside"]]
        best = (
            max(inside, key=lambda r: r["horizontal_inset_m"])
            if inside
            else min(rows, key=lambda r: r["distance_to_box_m"])
        )
        tracks.append(
            dict(
                track=track,
                category=best["category"],
                within_3m=len(rows),
                inside_frames=len(inside),
                inside_with_source_points=sum(r["source_points"] > 0 for r in inside),
                best=best,
                observed_interval_ns=[rows[0]["timestamp_ns"], rows[-1]["timestamp_ns"]],
                inside_interval_ns=[inside[0]["timestamp_ns"], inside[-1]["timestamp_ns"]]
                if inside
                else [],
            )
        )
    return tracks


def show_source(log, poses, raw_line, out):
    from av2.datasets.sensor.av2_sensor_dataloader import AV2SensorDataLoader

    loader = AV2SensorDataLoader(log.parent, log.parent)
    choices = []
    for folder in sorted((log / "sensors/cameras").glob("ring_*")):
        model = loader.get_log_pinhole_camera(log.name, folder.name)
        for path in sorted(folder.glob("*.jpg")):
            stamp = int(path.stem)
            if stamp not in poses:
                continue
            pose = poses[stamp]
            if np.linalg.norm(raw_line[0, :2] - pose.translation[:2]) > 60.0:
                continue
            uv, camera_xyz, inside = model.project_ego_to_img(
                pose.inverse().transform_point_cloud(raw_line)
            )
            if not inside.all() or np.min(camera_xyz[:, 2]) < 2.0:
                continue
            if not ((uv >= 12).all() and (uv < [model.width_px - 12, model.height_px - 12]).all()):
                continue
            choices.append((float(np.linalg.norm(uv[1] - uv[0])), path, uv, pose.translation))
    selected = []
    for length, path, uv, origin in sorted(choices, key=lambda c: -c[0]):
        if all(np.linalg.norm(origin[:2] - p["eye"][:2]) >= 3.0 for p in selected):
            selected.append(dict(image=str(path), eye=origin, projection=uv, pole_pixels=length))
        if len(selected) == 3:
            break
    if selected:
        card = Image.new("RGB", (900, 290 * len(selected)), "white")
        for i, item in enumerate(selected):
            original = Image.open(item["image"]).convert("RGB")
            uv = item["projection"]
            cx, cy = uv.mean(axis=0)
            half = max(64.0, 0.83 * item["pole_pixels"])
            width = min(original.width, round(2.8 * half))
            height = min(original.height, round(2 * half))
            x = round(np.clip(cx - width / 2, 0, original.width - width))
            y = round(np.clip(cy - height / 2, 0, original.height - height))
            box = [x, y, x + width, y + height]
            marked = original.copy()
            ImageDraw.Draw(marked).line(list(map(tuple, uv)), fill="#ff3098", width=3)
            for j, image in enumerate((original, marked)):
                tile = ImageOps.contain(image.crop(box), (444, 255))
                card.paste(tile, (450 * j + (444 - tile.width) // 2, i * 290))
            path = Path(item["image"])
            ImageDraw.Draw(card).text(
                (18, 258 + i * 290),
                f"{path.parent.name}  {path.stem}     AV2  |  native mast projection",
                fill="black",
            )
        card.save(out / "source-camera.jpg", quality=93)
    return [{**p, "eye": p["eye"].tolist(), "projection": p["projection"].tolist()} for p in selected]


def main(args):
    from av2.utils.io import read_city_SE3_ego

    log, anchor, out = args.log_dir, args.camera_registration, args.output
    out.mkdir(parents=True, exist_ok=True)
    sweep = read(args.native)
    found = {p["name"]: p for p in sweep["findings"]}
    parts = [found[args.base], found[args.mast]]
    cam = read(anchor)
    if cam["log_id"] != log.name:
        raise ValueError(
            f"Camera registration belongs to {cam['log_id']}, supplied AV2 log is {log.name}"
        )
    reg = cam.get("log_registration") or {}
    rotation = np.asarray(reg.get("rotation_matrix", np.eye(3)))
    shift = np.asarray(reg.get("translation_local_m", [0.0, 0.0, 0.0]))
    origin = np.asarray(cam["origin_city_xyz"])
    poses = read_city_SE3_ego(log)
    stamps = np.array(sorted(poses))
    ext = pd.read_feather(log / "calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name")
    pair = ext.loc[["up_lidar", "down_lidar"], ["tx_m", "ty_m", "tz_m"]].to_numpy()
    volumes = [center_volume(p) for p in parts]
    target = volumes[0][0]
    near = []
    files = {}
    for folder in [log / "sensors/lidar", *args.lidar_dir]:
        for path in folder.glob("*.feather"):
            files.setdefault(int(path.stem), path)
    for stamp, path in sorted(files.items()):
        if stamp in poses:
            loc = (poses[stamp].translation - origin) @ rotation.T + shift
            if np.linalg.norm(loc[:2] - target[:2]) <= 55.0:
                near.append(path)
    if not near:
        raise ValueError(f"No measured LiDAR sweep within 55 m of {args.base}")
    chosen = np.unique(np.linspace(0, len(near) - 1, min(12, len(near)), dtype=int))
    scans = []
    for index in chosen:
        path = near[index]
        ts = int(path.stem)
        cloud = pd.read_feather(path, columns=["x", "y", "z"]).to_numpy(dtype=float)
        points = (poses[ts].transform_point_cloud(cloud) - origin) @ rotation.T + shift
        clocks = stamps[(stamps >= ts - 100000000) & (stamps <= ts + 100000000)]
        origins = np.vstack(
            [(poses[s].transform_point_cloud(pair) - origin) @ rotation.T + shift for s in clocks]
        )
        counts = {p["name"]: beam_count(points, origins, *v) for p, v in zip(parts, volumes)}
        scans.append(
            dict(
                file=str(path),
                timestamp_ns=ts,
                registered_ego_m=((poses[ts].translation - origin) @ rotation.T + shift).tolist(),
                possible_emitter_positions=len(origins),
                components=counts,
            )
        )
    base_xyz = volumes[0][0] - [0.0, 0.0, parts[0]["extents_m"][2]]
    mast_xyz = volumes[1][0] + [0.0, 0.0, parts[1]["extents_m"][2]]
    line = np.stack((base_xyz, mast_xyz))
    raw_line = (line - shift) @ rotation + origin
    photos = show_source(log, poses, raw_line, out)
    map_path = next((log / "map").glob("log_map_archive_*.json"))
    raw_base = (target - shift) @ rotation + origin
    road = np.array([*target[:2], parts[0]["lane_axis_carla_m"][2]])
    raw_road = (road - shift) @ rotation + origin
    annotations = log / "annotations.feather"
    report = dict(
        world=sweep["world"],
        native=str(args.native),
        log=log.name,
        source_registration=str(anchor),
        original_vector_map=str(map_path),
        source_lanes=original_lanes(map_path, raw_road),
        source_annotations=str(annotations) if annotations.is_file() else None,
        actual_source_objects_at_base=source_occupancy(log, poses, raw_base)
        if annotations.is_file()
        else None,
        tested=[
            dict(name=p["name"], center_local_enu=c.tolist(), radius_m=r, half_height_m=h)
            for p, (c, r, h) in zip(parts, volumes)
        ],
        available_sweeps_within_55m=len(near),
        scans=scans,
        photos=photos,
        scope="A return counts as behind a pole when every candidate ray crosses the central cylinder and continues at "
              "least 0.5 m beyond it.",
    )
    (out / "source.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        len(scans),
        "sweeps",
        len(photos),
        "camera poses",
        [
            (
                p["name"],
                sum(s["components"][p["name"]]["behind"] for s in scans),
                sum(s["components"][p["name"]]["ends_inside"] for s in scans),
            )
            for p in parts
        ],
        report["source_lanes"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", type=Path, required=True, help="JSON produced by measure_lane_pole_clearance"
    )
    parser.add_argument("--log-dir", type=Path, required=True, help="Original AV2 sensor log directory")
    parser.add_argument(
        "--lidar-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional directory of sweeps from this log, for separately staged AV2 data",
    )
    parser.add_argument(
        "--camera-registration",
        type=Path,
        required=True,
        help="Paired capture camera.json for this log",
    )
    parser.add_argument("--base", required=True, help="Exact native name of the upright base")
    parser.add_argument(
        "--mast", required=True, help="Exact native name of the upright mast on that base"
    )
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
