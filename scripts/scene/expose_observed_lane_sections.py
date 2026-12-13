"""Split observed lane sections at access boundaries."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from map_generation.access_fusion import restore_partition_boundaries, source_edge_sections
from map_generation.road_builder import fit_lane, arc_station_to_chord
from scripts.scene.apply_access_corridor import slice_geometry


def expose(scene, ports=None, conditions=None):
    scene = restore_partition_boundaries(scene)
    lanes = {lane["id"]: lane for lane in scene["fusion_map"]["lanes"]}
    selected = {row["lane_id"]: row for row in conditions["partitions"]} if conditions else {}
    affected = set(selected) if conditions else {
        key for group in ports["physical_junctions"]
        for key in group["absorbed_unmarked_lane_ids"]
        if lanes[key]["source"] == "av2" and not lanes[key].get("is_intersection")
    }
    records, splits, tails = [], [], {}
    for key, lane in lanes.items():
        if key not in affected:
            records.append(lane)
            continue
        if lane["source"] != "av2" or lane.get("is_intersection"):
            raise ValueError("Reviewed external partition must use observed non-intersection geometry: " + key)
        geometry = fit_lane(lane, 1.)[0]
        middle = float(selected[key]["station_m"]) if conditions else geometry.length / 2
        if not 0 < middle < geometry.length:
            raise ValueError("Source cut must lie inside the retained curve: " + key)
        tail = key + ":external_part:1"
        if tail in lanes:
            raise ValueError("Source lane already has this native partition: " + key)
        tails[key] = tail
        reason = selected[key]["reason"] if conditions else (
            "AV2 explicitly marks this source lane as non-intersection; separate native ends retain that observed role."
        )
        for name, start, end, next_ids in (
            (key, 0., middle, [tail]),
            (tail, middle, geometry.length, lane["successors"]),
        ):
            coefficients, points = slice_geometry(geometry, start, end)
            lo, hi = (arc_station_to_chord(lane, geometry, value) for value in (start, end))
            offset = lane.get("source_parent_interval_m", [0.])[0]
            record = deepcopy(lane)
            record.update(source_edge_sections(lane, lo, hi))
            record.update(
                id=name, centerline=points.tolist(), parametric_xy_segments=coefficients,
                parametric_elevation_rows=[list(value) for value in geometry.elevation_rows(start, end, 0.)],
                end_widths_m=[float(geometry.width(start)), float(geometry.width(end))],
                successors=list(next_ids), source_parent_lane_id=lane.get("source_parent_lane_id", key),
                source_parent_interval_m=[offset + lo, offset + hi],
                native_source_interval=dict(source_lane_id=key, start_m=start, end_m=end),
                junction_partition=dict(
                    original_compiler_interval=lane.get("native_source_interval"),
                    reason=reason, condition=selected.get(key),
                ),
            )
            record.pop("boundary_shape", None)
            records.append(record)
        splits.append(dict(
            source_lane=key, part_ids=[key, tail], split_s_m=middle,
            original_successors=lane["successors"], source_is_intersection=False,
            condition=selected.get(key),
        ))
    output = dict(scene)
    output["fusion_map"] = dict(scene["fusion_map"], lanes=records)
    compilation = deepcopy(scene.get("native_compilation", {}))
    for binding in compilation.get("junction_port_groups", []):
        binding["ports"] = [
            [tails.get(key, key) if end == "end" else key, end] for key, end in binding["ports"]
        ]
    compilation.setdefault("observed_external_partitions", []).extend(splits)
    output["native_compilation"] = compilation
    report = dict(
        source_lanes=len(lanes), compiler_lanes=len(records),
        partitioned_observed_lanes=len(splits), splits=splits,
        source_observations_unchanged=output["lanes"] == scene["lanes"],
        method="Exact source subdivision at reviewed stations or default midpoints; all source curves, permissions and longitudinal continuations retained.",
    )
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--ports", type=Path)
    selection.add_argument("--conditions", type=Path, help="Agent-selected non-intersection lane_id, station_m, reason and source evidence")
    args = parser.parse_args()
    scene, report = expose(
        json.loads(args.scene.read_text()),
        json.loads(args.ports.read_text()) if args.ports else None,
        json.loads(args.conditions.read_text()) if args.conditions else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("scene.json", scene), ("review.json", report)):
        (args.output / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")
    print({key: value for key, value in report.items() if key != "splits"}, flush=True)


if __name__ == "__main__":
    main()
