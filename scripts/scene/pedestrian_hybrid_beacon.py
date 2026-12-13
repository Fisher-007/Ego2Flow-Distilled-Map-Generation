"""Request a pedestrian crossing and handle beacon signals in BasicAgent."""
import argparse
import json
from pathlib import Path


def find_signal(world, signal_id):
    found = [a for a in world.get_actors().filter('traffic.traffic_light')
             if a.get_opendrive_id() == str(signal_id)]
    if len(found) != 1:
        raise RuntimeError(f'Expected one installed PHB request signal {signal_id}, got {len(found)}')
    return found[0]


def request(world, configuration):
    import carla
    if world.get_map().name.rsplit('/', 1)[-1] != configuration['map_name']:
        raise RuntimeError('The current world is not the configured PHB map.')
    light = find_signal(world, configuration['request_signal_id'])
    if light.is_frozen():
        raise RuntimeError('PHB clock is frozen; resume the scenario clock before requesting.')
    state, elapsed = light.get_state(), light.get_elapsed_time()
    if state != carla.TrafficLightState.Off or elapsed > .001:
        raise RuntimeError('PHB is already active; requests are not queued into a second cycle.')
    frame_before = world.get_snapshot().frame
    light.set_state(carla.TrafficLightState.Unknown)
    return dict(signal_id=light.get_opendrive_id(), actor_id=light.id,
                frame_before=frame_before, state_before=str(state),
                native_cycle_elapsed_before=elapsed,
                request_call='set_state(Unknown), intercepted by the configured native facility',
                confirmation='Observe a subsequent actual frame; this call does not drive the world clock.')


def basic_agent_class():
    import carla
    from agents.navigation.basic_agent import BasicAgent, TrafficLightDetectionResult

    class PHBBasicAgent(BasicAgent):
        def __init__(self, vehicle, configuration, *args, **kwargs):
            super().__init__(vehicle, *args, **kwargs)
            self._phb_approaches = {
                str(s): a for a in configuration['approaches'] for s in a['signal_ids']}

        def _affected_by_traffic_light(self, lights_list=None, max_distance=None):
            light = self._vehicle.get_traffic_light()
            if light is None or light.get_opendrive_id() not in self._phb_approaches:
                return super()._affected_by_traffic_light(lights_list, max_distance)
            self._last_traffic_light = None
            if self._ignore_traffic_lights or self._vehicle.get_traffic_light_state() != carla.TrafficLightState.Red:
                return TrafficLightDetectionResult(False, None)
            a = self._phb_approaches[light.get_opendrive_id()]
            transform = self._vehicle.get_transform()
            bbox = self._vehicle.bounding_box
            direction = a['direction']
            front = max((p.x-a['stop_point_cm'][0]/100)*direction[0]
                        +(p.y-a['stop_point_cm'][1]/100)*direction[1]
                        for p in bbox.get_world_vertices(transform))
            limit = max_distance if max_distance is not None else self._base_tlight_threshold
            return TrafficLightDetectionResult(-limit <= front <= .2, light)

    return PHBBasicAgent


def main():
    import carla
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuration', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.configuration.read_bytes())
    client = carla.Client(args.host, args.port)
    client.set_timeout(30)
    world = client.get_world()
    print(json.dumps(request(world, config), indent=2))


if __name__ == '__main__':
    main()
