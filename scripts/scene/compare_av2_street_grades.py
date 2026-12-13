"""Compare road heights in two registered AV2 logs along a selected street."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from av2.map.map_api import GroundHeightLayer

from map_generation.av2_surfaces import surveyed_boundary_mesh
from map_generation.surface_audit import TopSurface


def source_heights(source, folder, xyz, tangent, height_band):
    camera = json.loads((folder / source["camera_json"]).read_bytes())
    vector = folder / source["map"]
    lanes = json.loads(vector.read_bytes())["lane_segments"].values()
    origin = np.asarray(camera["origin_city_xyz"])
    registration = camera.get("log_registration") or {}
    rotation = np.asarray(registration.get("rotation_matrix", np.eye(3)))
    shift = np.asarray(registration.get("translation_local_m", [0., 0., 0.]))
    points = shapely.points(xyz[:, :2])
    floor = np.full(len(xyz), np.nan)
    owners = np.full(len(xyz), -1)
    conflicting = np.zeros(len(xyz), dtype=bool)
    for lane in lanes:
        if lane["lane_type"] != "VEHICLE":
            continue
        edges = []
        for name in ("left_lane_boundary", "right_lane_boundary"):
            raw = np.asarray([[p["x"], p["y"], p["z"]] for p in lane[name]], dtype=float)
            edges.append((raw - origin) @ rotation.T + shift)
        left, right = edges
        ring = np.vstack((left, right[::-1]))
        if not np.isfinite(ring).all():
            continue
        direction = (left[-1] + right[-1] - left[0] - right[0])[:2]
        length = np.linalg.norm(direction)
        if length < .05 or abs(direction @ tangent) < .94 * length:
            continue
        footprint = shapely.make_valid(shapely.Polygon(ring[:, :2]))
        indices = np.flatnonzero(shapely.covers(footprint.buffer(-.20), points))
        if not len(indices):
            continue
        surface = TopSurface([surveyed_boundary_mesh({"boundary": ring})])
        grade = surface.heights(xyz[indices, :2], xyz[indices, 2], height_band)
        old = floor[indices]
        conflicting[indices] |= np.abs(grade - old) > .05
        new = ~np.isfinite(old) & np.isfinite(grade)
        floor[indices[new]] = grade[new]
        owners[indices[new]] = lane["id"]
    floor[conflicting] = np.nan
    owners[conflicting] = -1

    ground = np.full(len(xyz), np.nan)
    if any(vector.parent.glob("*ground_height_surface*.npy")):
        layer = GroundHeightLayer.from_file(vector.parent)
        raw = (xyz - shift) @ rotation + origin
        for _ in range(3):
            raw[:, 2] = layer.get_ground_height_at_xy(raw[:, :2])
            registered = (raw - origin) @ rotation.T + shift
            valid = np.isfinite(registered).all(axis=1)
            ground[:] = np.where(valid, registered[:, 2], np.nan)
            raw[valid, :2] -= (registered[valid, :2] - xyz[valid, :2]) @ rotation[:2, :2]
    return floor, ground, owners


def distribution(values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {"n": 0}
    p10, median, p90 = np.quantile(valid, [.1, .5, .9])
    return {"n": len(valid), "p10_m": p10, "median_m": median, "p90_m": p90}


def compare(section, folder):
    first, second = section["sources"]
    tangent = np.asarray(section["tangent_xy"], dtype=float)
    direction_length = np.linalg.norm(tangent)
    if not direction_length > 0:
        raise ValueError("The street needs a nonzero tangent")
    tangent /= direction_length
    normal = np.array([-tangent[1], tangent[0]])
    half_length, half_width = section.get("half_grid", [60, 8])
    spacing = section.get("spacing_m", 1.)
    if min(half_length, half_width) < 0 or spacing <= 0:
        raise ValueError("Grid extents must be nonnegative and spacing positive")
    along, across = np.meshgrid(np.arange(-half_length, half_length + 1) * spacing,
                                np.arange(-half_width, half_width + 1) * spacing)
    along, across = along.ravel(), across.ravel()
    xyz = np.tile(np.asarray(section["center_enu_m"], dtype=float), (len(along), 1))
    xyz[:, :2] += along[:, None] * tangent + across[:, None] * normal
    band = section.get("height_band_m", 1.5)
    a, b = [source_heights(src, folder, xyz, tangent, band) for src in (first, second)]
    common = np.isfinite(a[0]) & np.isfinite(b[0])
    observed = np.isfinite(a[0]) | np.isfinite(b[0])
    summaries = {}
    for name, subset in (("all", np.ones(len(xyz), dtype=bool)), ("near_site", abs(along) <= 10),
                         ("before_site", along < 0), ("after_site", along >= 0)):
        inside = subset & common
        summaries[name] = {
            "both_lane_interiors": distribution((b[0] - a[0])[inside]),
            "both_ground_rasters_inside_both_lanes": distribution((b[1] - a[1])[inside]),
            "both_ground_rasters_inside_at_least_one_lane": distribution((b[1] - a[1])[subset & observed]),
        }
    cells = []
    for i in np.flatnonzero(observed):
        heights = [a[0][i], b[0][i], a[1][i], b[1][i]]
        cells.append({"along_m": float(along[i]), "lateral_m": float(across[i]), "xy_m": xyz[i, :2].tolist(),
                      "lane_ids": [int(source[2][i]) if source[2][i] >= 0 else None for source in (a, b)],
                      "source_z_m": [float(z) if np.isfinite(z) else None for z in heights]})
    return {"section": section, "comparisons": summaries, "cells": cells,
            "height_order": ["first_vector", "second_vector", "first_ground_raster", "second_ground_raster"],
            "difference": "Second source minus first in the existing map frame, in metres."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(json.loads(args.section.read_bytes()), args.section.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["comparisons"]["near_site"]))


if __name__ == "__main__":
    main()
