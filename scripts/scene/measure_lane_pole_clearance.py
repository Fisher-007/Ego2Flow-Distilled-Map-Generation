"""Measure where native pole meshes enter a vehicle's path on a driving lane."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from map_generation.native_surface_rays import vertical_returns


def xyz(location):
    return np.array([location.x, location.y, location.z], dtype=float)


def measure(world, road_map, half_width, body_heights):
    import carla

    poles = world.get_environment_objects(carla.CityObjectLabel.Poles)
    counts, findings = Counter(), []
    for obj in poles:
        box = obj.bounding_box
        center = xyz(box.location)
        bounds = np.asarray([xyz(v) for v in box.get_world_vertices(carla.Transform())])
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        rotation = np.asarray(carla.Transform(box.location, box.rotation).get_matrix())[:3, :3]
        extent = xyz(box.extent)
        location = carla.Location(x=float(center[0]), y=float(center[1]), z=float(low[2] + .30))
        wp = road_map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        axis = xyz(wp.transform.location)
        forward = xyz(wp.transform.get_forward_vector())
        forward /= np.linalg.norm(forward[:2])
        side = np.array([-forward[1], forward[0], 0.])
        axis += forward * float((center[:2] - axis[:2]) @ forward[:2])
        lateral = float((center - axis) @ side)
        projected = np.sum(np.abs(rotation.T @ side) * extent)
        if abs(lateral) > half_width + projected or low[2] > axis[2] + max(body_heights) + 1.:
            continue
        support = [z for label, z in vertical_returns(world, (axis[0], -axis[1], axis[2]))
                   if label == 'Roads' and abs(z - axis[2]) <= 1.]
        if not support:
            counts['unresolved_road_floor'] += 1
            continue
        axis[2] = min(support, key=lambda z: abs(z - axis[2]))
        cast_heights = [h for h in body_heights if low[2] - .02 <= axis[2] + h <= high[2] + .02]
        if not cast_heights:
            continue
        counts['parts_tested_at_vehicle_height'] += 1
        offsets = [0., -half_width, half_width]
        mast_offset = float(np.clip(lateral, -half_width, half_width))
        if all(abs(mast_offset - offset) > .001 for offset in offsets):
            offsets.append(mast_offset)
        hits = []
        for offset in offsets:
            for height in cast_heights:
                middle = axis + offset * side + [0., 0., height]
                ends = [carla.Location(*point) for point in (middle - 1.4 * forward, middle + 1.4 * forward)]
                for hit in world.cast_ray(*ends):
                    if str(hit.label).split('.')[-1] != 'Poles':
                        continue
                    point = xyz(hit.location)
                    if (np.abs((point - center) @ rotation) <= extent + .012).all():
                        hits.append(dict(xyz_carla_m=point.tolist(), lateral_m=offset, body_height_m=height))
        if hits:
            findings.append(dict(name=obj.name, environment_id=str(obj.id), center_carla_m=center.tolist(),
                                 extents_m=extent.tolist(), road_id=wp.road_id, lane_id=wp.lane_id, s_m=wp.s,
                                 lane_width_m=wp.lane_width, lane_axis_carla_m=axis.tolist(),
                                 direction_carla=forward.tolist(), lateral_m=lateral, hits=hits))
    return dict(environment_poles=len(poles), counts=counts, findings=findings)


def main():
    import carla

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--map', required=True)
    parser.add_argument('--vehicle-half-width-m', type=float)
    parser.add_argument('--body-heights-m', nargs='+', type=float)
    parser.add_argument('--observed-traffic', type=Path, help='Manifest of AV2 sensor logs and camera registrations')
    parser.add_argument('--observed-label', choices=('Poles', 'TrafficSigns', 'TrafficLight'), default='Poles',
                        help='Native component class to measure inside original AV2 vehicles')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    lane_scan = args.vehicle_half_width_m is not None or args.body_heights_m is not None
    if args.observed_label != 'Poles' and not args.observed_traffic:
        parser.error('--observed-label selects components in an --observed-traffic manifest')
    if not lane_scan and not args.observed_traffic:
        parser.error('Supply vehicle half-width and heights for the lane scan, or an AV2 observed-traffic manifest')
    if lane_scan and (args.vehicle_half_width_m is None or args.vehicle_half_width_m <= 0
                      or not args.body_heights_m or min(args.body_heights_m) <= 0):
        parser.error('Vehicle half-width and measurement heights must be positive, in metres')
    client = carla.Client(args.host, args.port, 1)
    client.set_timeout(90)
    world = client.get_world()
    road_map = world.get_map()
    if road_map.name.removeprefix('/Game/') != args.map.removeprefix('/Game/'):
        raise ValueError((road_map.name, args.map))
    output = dict(world=world.id, map=road_map.name)
    if lane_scan:
        row = measure(world, road_map, args.vehicle_half_width_m, args.body_heights_m)
        output.update(vehicle_half_width_m=args.vehicle_half_width_m, body_heights_m=args.body_heights_m, **row)
        print(road_map.name, dict(row['counts']), len(row['findings']), flush=True)
    if args.observed_traffic:
        from scripts.scene.observed_pole_clearance import measure_original_vehicles
        observed = measure_original_vehicles(world, args.observed_traffic, args.observed_label)
        output['observed_traffic'] = observed
        print(road_map.name, sum(r['poses_tested'] for r in observed['logs']),
              'observed vehicle poses;', len(observed['findings']), 'track and component matches', flush=True)
    if client.get_world().id != world.id:
        raise RuntimeError('The city reloaded during the pole measurements')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
