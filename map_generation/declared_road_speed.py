"""Read lane speed limits from OpenDRIVE."""
from xml.etree import ElementTree as ET


class DeclaredRoadSpeed:
    def __init__(self, opendrive):
        self.roads = {r.get('id'): r for r in ET.fromstring(opendrive).findall('road')}

    def at_waypoint(self, waypoint):
        road = self.roads[str(waypoint.road_id)]
        station = float(waypoint.s)
        active = [t for t in road.findall('type') if float(t.get('s')) <= station]
        road_type = max(active, key=lambda t: float(t.get('s'))) if active else None
        speed = None if road_type is None else road_type.find('speed')
        origin = dict(kind='road_type', start_s_m=None if road_type is None else float(road_type.get('s')))
        sections = [s for s in road.findall('lanes/laneSection') if float(s.get('s')) <= station]
        if sections:
            section = max(sections, key=lambda s: float(s.get('s')))
            lane = section.find("./*/lane[@id='%s']" % waypoint.lane_id)
            if lane is not None:
                offsets = [r for r in lane.findall('speed') if float(section.get('s')) + float(r.get('sOffset')) <= station]
                if offsets:
                    speed = max(offsets, key=lambda r: float(r.get('sOffset')))
                    origin = dict(kind='lane_speed', section_s_m=float(section.get('s')), start_s_m=float(section.get('s')) + float(speed.get('sOffset')))
        if speed is None:
            raise ValueError('No declared numeric speed at road/lane/station %s/%s/%s' % (waypoint.road_id, waypoint.lane_id, station))
        value = float(speed.get('max'))
        unit = speed.get('unit', 'm/s')
        kmh = value * {'m/s': 3.6, 'mph': 1.609344, 'km/h': 1.0}[unit]
        return dict(road=waypoint.road_id, lane=waypoint.lane_id, s=station,
                    declared_value=value, declared_unit=unit, speed_kmh=kmh,
                    selected_profile=origin, authority='current_declared_OpenDRIVE_profile',
                    posted_source_sign_verified_by_this_read=False)

class SpawnSpeedInitialization:
    def __init__(self, profile, vehicle, native_map, native_speed_values_kmh=(),
                 native_spawn_default_kmh=30.0):
        self.profile = profile.at_waypoint(native_map.get_waypoint(vehicle.get_location()))
        self.initial_raw = float(vehicle.get_speed_limit())
        self.native_values = tuple(float(v) for v in native_speed_values_kmh)
        self.native_handoff = (
            abs(self.initial_raw - native_spawn_default_kmh) > 1e-4
            or any(abs(self.initial_raw - v) < 1e-4 for v in self.native_values)
        )

    def update_basic_agent(self, agent, vehicle):
        raw = float(vehicle.get_speed_limit())
        if abs(raw-self.initial_raw) > 1e-4 or any(abs(raw-v) < 1e-4 for v in self.native_values):
            self.native_handoff = True
        target = raw if self.native_handoff else self.profile['speed_kmh']
        agent.follow_speed_limits(self.native_handoff)
        agent.set_target_speed(target)
        return dict(spawn_profile=self.profile, initial_raw_vehicle_api_kmh=self.initial_raw,
                    raw_vehicle_api_kmh=raw, requested_agent_target_kmh=target,
                    authority='native_speed_event' if self.native_handoff else 'declared_spawn_profile',
                    native_speed_following=self.native_handoff, native_api_modified=False)
