"""Apply a saved CARLA weather profile to a running map."""
import argparse
import json
import math
import time
from pathlib import Path


def apply(world, profiles, profile_id):
    import carla
    profile = profiles['profiles'][profile_id]
    weather = carla.WeatherParameters()
    for key, value in profile['weather'].items():
        setattr(weather, key, float(value))
    world.set_weather(weather)
    return dict(profile=profile_id, map=world.get_map().name,
                weather=profile['weather'], scope=profile['scope'])


def weather_readback(weather, requested):
    actual = {key: float(getattr(weather, key)) for key in requested}
    matches = all(math.isclose(actual[key], float(wanted), rel_tol=1e-6, abs_tol=1e-6)
                  for key, wanted in requested.items())
    return dict(requested=dict(requested), actual=actual, matched=matches)


def settle_capture_weather(world, requested, timeout_s):
    weather = world.get_weather()
    result = weather_readback(weather, requested)
    if result['matched']:
        return
    for key, value in requested.items():
        setattr(weather, key, float(value))
    world.set_weather(weather)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        world.tick()
        result = weather_readback(world.get_weather(), requested)
        if result['matched']:
            return
    raise RuntimeError(f'CARLA weather did not reach the source-view settings before exposure: {result}')


def main():
    import carla
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profiles', type=Path,
                   required=True)
    p.add_argument('--profile', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--map', required=True, help='Expected native map name or URI')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    client = carla.Client(a.host, a.port)
    client.set_timeout(60.)
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != a.map.rsplit('/', 1)[-1]:
        raise ValueError('Reference lighting requested for a different world')
    result = apply(world, json.loads(a.profiles.read_text()), a.profile)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
