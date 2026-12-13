"""Inspect the physical space in front of a recorded pedestrian stop in CARLA."""
import argparse
import json
from pathlib import Path

import numpy as np


def sample_stop(stop, cast):
    xy = np.asarray(stop["position_enu_m"][:2], dtype=float)
    forward = np.asarray(stop["approach_xy"], dtype=float)
    length = np.linalg.norm(forward)
    if forward.shape != (2,) or not np.isfinite(length) or length == 0:
        raise ValueError("The stopped walker needs a nonzero ENU approach direction")
    forward = forward / length
    left = np.array([-forward[1], forward[0]])
    rays = []
    for offset in (-.50, -.25, 0., .25, .50):
        axis = xy + offset * left
        for height in (.12, .45, .90, 1.35, 1.65):
            z = stop["support_z_m"] + height
            start, end = np.r_[axis - .42 * forward, z], np.r_[axis + 2 * forward, z]
            hits = []
            for label, position in cast(start, end):
                distance = float(np.dot(np.subtract(position[:2], xy), forward))
                hits.append(dict(label=label, enu_m=position, forward_m=distance))
            hits.sort(key=lambda h: h["forward_m"])
            rays.append(dict(offset_left_m=offset, height_above_support_m=height,
                             start_enu_m=start.tolist(), end_enu_m=end.tolist(), hits=hits))
    return dict(stop=stop, rays=rays)


def measure(world, stops, *, expected_map=None):
    import carla
    map_name = world.get_map().name
    if expected_map is not None and map_name.removeprefix("/Game/") != expected_map.removeprefix("/Game/"):
        raise ValueError("Use the map selected for this repeat measurement")

    def location(p):
        return carla.Location(x=float(p[0]), y=float(-p[1]), z=float(p[2]))

    def cast(start, end):
        for hit in world.cast_ray(location(start), location(end)):
            p = hit.location
            yield str(hit.label).split(".")[-1], [p.x, -p.y, p.z]

    frame = world.get_snapshot().frame
    results = [sample_stop(stop, cast) for stop in stops]
    return dict(map=map_name, world_id=world.id, first_frame=frame,
                last_frame=world.get_snapshot().frame, results=results)


def main():
    import carla

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.conditions.read_bytes())
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(60.)
    world = client.get_world()
    if world.id != source["world_id"]:
        raise ValueError("Use the world selected for this repeat measurement")
    result = measure(world, source["stops"], expected_map=source["map"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
