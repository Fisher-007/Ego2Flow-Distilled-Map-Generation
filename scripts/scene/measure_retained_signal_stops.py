"""Read CARLA's driver-facing stop locations before and after a signal display repair."""
import argparse
import json
import math
from pathlib import Path


def stop_rows(light):
    rows = []
    for waypoint in light.get_stop_waypoints():
        pos = waypoint.transform.location
        rows.append(dict(road=waypoint.road_id, lane=waypoint.lane_id, s_m=waypoint.s,
                         position_carla_m=[pos.x, pos.y, pos.z]))
    return sorted(rows, key=lambda row: (row['road'], row['lane']))


def compare_stops(before, after, tolerance):
    original = {(r['road'], r['lane']): r for r in before}
    current = {(r['road'], r['lane']): r for r in after}
    moved = []
    for road, lane in sorted(original.keys() & current.keys()):
        old, new = original[road, lane], current[road, lane]
        along = new['s_m'] - old['s_m']
        xy = math.dist(old['position_carla_m'][:2], new['position_carla_m'][:2])
        if abs(along) > tolerance or xy > tolerance:
            moved.append(dict(road=road, lane=lane, previous_s_m=old['s_m'],
                              current_s_m=new['s_m'], station_change_m=along, planar_change_m=xy))
    missing = sorted(original.keys() - current.keys())
    added = sorted(current.keys() - original.keys())
    return dict(missing_lanes=missing, added_lanes=added, moved=moved,
                passed=bool(original) and not (missing or added or moved))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--map', required=True, help='Loaded map name or its full game path')
    cli.add_argument('--port', type=int, required=True)
    cli.add_argument('--world-id', type=int, help='Expected running CARLA episode')
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument('--signal-ids', nargs='+', help='OpenDRIVE IDs whose controls are being retained')
    selection.add_argument('--reference', type=Path, help='Before-repair output from this command')
    cli.add_argument('--tolerance-m', type=float, default=.10,
                     help='Allowed planar or longitudinal change to the same stop')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.tolerance_m < 0 or not math.isfinite(args.tolerance_m):
        cli.error('The stop tolerance must be finite and nonnegative')
    baseline = json.loads(args.reference.read_text()) if args.reference else None
    ids = sorted(baseline['signals']) if baseline else args.signal_ids

    import carla
    client = carla.Client('127.0.0.1', args.port, 1)
    client.set_timeout(120)
    world = client.get_world()
    map_name = world.get_map().name
    requested_map = args.map.removeprefix('/Game/')
    if requested_map not in (map_name.removeprefix('/Game/'), map_name.rsplit('/', 1)[-1]):
        raise ValueError(f'Expected {args.map}, connected to {map_name}')
    if args.world_id is not None and args.world_id != world.id:
        raise ValueError(f'Expected world {args.world_id}, connected to {world.id}')
    selected = {}
    for light in world.get_actors().filter('traffic.traffic_light*'):
        signal_id = light.get_opendrive_id()
        if signal_id in ids:
            selected.setdefault(signal_id, []).append(light)
    signals = {}
    for signal_id in ids:
        actors = selected.get(signal_id, [])
        stops = stop_rows(actors[0]) if len(actors) == 1 else []
        row = dict(actor_ids=[actor.id for actor in actors], stops=stops, passed=bool(stops))
        if baseline:
            row['comparison'] = compare_stops(baseline['signals'][signal_id]['stops'], stops, args.tolerance_m)
            row['passed'] = row['passed'] and row['comparison']['passed']
        signals[signal_id] = row
    if client.get_world().id != world.id:
        raise RuntimeError('The active world changed during measurement')
    report = dict(map=map_name, world=world.id, signals=signals,
                  passed=all(row['passed'] for row in signals.values()))
    if baseline:
        report.update(reference=str(args.reference), reference_map=baseline['map'],
                      reference_world=baseline['world'], tolerance_m=args.tolerance_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(world=world.id, measured=len(signals), passed=report['passed'])))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
