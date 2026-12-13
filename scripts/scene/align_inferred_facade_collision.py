"""Build a collision mesh for source-registered walls with inferred facade trim."""

import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon


def align_panels(native, selection):
    polygon = Polygon(selection["footprint_enu_xy"])
    ring = np.asarray(polygon.exterior.coords)
    edges = []
    for index in selection["wall_edge_indices"]:
        start, end = ring[index:index + 2]
        length = np.linalg.norm(end - start)
        tangent = (end - start) / length
        outward = np.array([tangent[1], -tangent[0]])
        if not polygon.exterior.is_ccw:
            outward = -outward
        edges.append((index, start, tangent, outward, length))

    margin = selection.get("edge_end_tolerance_m", 0.)
    tolerance = selection["offset_tolerance_m"]
    profiles = selection["inferred_panel_offsets_m"]
    changed, sections = [], []
    for section in native["sections"]:
        vertices = np.asarray(section["vertices_enu_m"], dtype=float)
        indices = np.asarray(section["indices"], dtype=int).reshape(-1, 3)
        triangles = vertices[indices].copy()
        offsets = np.asarray(profiles.get(section["material"], []))
        if len(offsets):
            if np.min(offsets) <= tolerance:
                raise ValueError("An inferred panel depth must be distinguishable from the source wall")
            available = np.min(triangles[:, :, 2], axis=1) < selection["top_z_enu_m"]
            for index, start, tangent, outward, length in edges:
                xy = triangles[:, :, :2] - start
                along, depth = xy @ tangent, xy @ outward
                on_edge = (along.min(axis=1) >= -margin) & (along.max(axis=1) <= length + margin)
                on_panel = np.any(np.max(np.abs(depth[:, :, None] - offsets), axis=1) <= tolerance, axis=1)
                selected = np.flatnonzero(available & on_edge & on_panel)
                for face in selected:
                    changed.append(dict(section=section["section"], triangle=int(face), edge=index,
                                        out_m=float(np.median(depth[face]))))
                triangles[selected, :, :2] -= depth[selected, :, None] * outward
                available[selected] = False
        points = triangles.reshape(-1, 3).tolist()
        sections.append(dict(section=section["section"], material=section["material"],
                             vertices_enu_m=points, indices=list(range(len(points)))))
    return dict(sections=sections), changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "selection", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_bytes())
    native = json.loads(args.geometry.read_bytes())
    shell, changes = align_panels(native, selection)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "collision_geometry.json").write_text(json.dumps(shell, separators=(",", ":")) + "\n")
    report = dict(source=selection["source"], building=selection["building"],
                  selection=str(args.selection), native_geometry=str(args.geometry), changed=changes)
    (args.output / "facade_collision.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f'{len(changes)} inferred panel triangles projected to the registered wall')


if __name__ == "__main__":
    main()
