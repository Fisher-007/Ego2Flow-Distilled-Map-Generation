"""Check local road-surface traversability along short CARLA routes.

Use BasicAgent at low speed with traffic signals ignored for the geometry probe.
"""
import argparse
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys


def run(world, native, case, output, ffmpeg='ffmpeg'):
    import carla
    from agents.navigation.basic_agent import BasicAgent
    from agents.navigation.local_planner import RoadOption
    from map_generation.native_route_planner import NativeRoutePlanner
    from shapely.geometry import LineString, Point

    output.mkdir(parents=True, exist_ok=True)
    start = native.get_waypoint_xodr(case['road_id'], case.get('lane_id', -1), case['s_m'])
    route, length = [start], 0.
    while length < case['length_m']:
        previous = route[-1]
        candidates = [w for w in previous.next(1.) if w.lane_type == carla.LaneType.Driving]
        if not candidates:
            break
        def angle(w):
            return abs((w.transform.rotation.yaw-previous.transform.rotation.yaw+180)%360-180)
        wp = min(candidates, key=angle)
        length += wp.transform.location.distance(previous.transform.location)
        route.append(wp)
    if length < case['length_m']*.9:
        raise ValueError('Native route ends before the requested repair traversal')
    line = LineString([(w.transform.location.x, w.transform.location.y) for w in route])
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode = True, .05, False
    world.apply_settings(settings)
    owned, collisions, samples = [], [], []
    images = queue.Queue()
    report = dict(case=case, route_length_m=line.length, controller='CARLA BasicAgent',
                  conditions='10 km/h; no background actors; signal detection disabled for ground passage only', passed=False)
    try:
        bp = world.get_blueprint_library()
        pose = start.transform
        pose.location.z += .4
        vehicle = world.spawn_actor(bp.find('vehicle.tesla.model3'), pose)
        owned.append(vehicle)
        vehicle.apply_control(carla.VehicleControl(brake=1))
        for _ in range(25):
            world.tick(60.)
        collision = world.spawn_actor(bp.find('sensor.other.collision'), carla.Transform(), attach_to=vehicle)
        owned.append(collision)
        collision.listen(lambda e: collisions.append(dict(frame=e.frame, other=e.other_actor.type_id,
                                                          impulse_magnitude=e.normal_impulse.length())))
        camera_bp = bp.find('sensor.camera.rgb')
        for key, value in dict(image_size_x=800,image_size_y=450,fov=90,motion_blur_intensity=0).items():
            camera_bp.set_attribute(key,str(value))
        camera = world.spawn_actor(camera_bp,carla.Transform(carla.Location(x=1.2,z=1.6)),attach_to=vehicle)
        owned.append(camera)
        camera.listen(images.put)
        planner = NativeRoutePlanner(native, 1.)
        agent = BasicAgent(vehicle,target_speed=10,map_inst=native,grp_inst=planner,
                           opt_dict=dict(dt=.05,ignore_traffic_lights=True,ignore_stop_signs=True,
                                         sampling_resolution=1.,base_min_distance=.8,distance_ratio=.1))
        agent.set_global_plan([(w,RoadOption.LANEFOLLOW) for w in route],stop_waypoint_creation=True,clean_queue=True)
        (output/'frames').mkdir(exist_ok=True)
        count = 0
        for step in range(1800):
            vehicle.apply_control(agent.run_step())
            tick = world.tick(60.)
            frame = images.get(timeout=90)
            while frame.frame < tick:
                frame = images.get(timeout=90)
            transform = vehicle.get_transform()
            p = transform.location
            progress = line.project(Point(p.x,p.y))
            samples.append(dict(time_s=step*.05,xyz_carla_m=[p.x,p.y,p.z],
                pitch_deg=transform.rotation.pitch,roll_deg=transform.rotation.roll,
                speed_mps=vehicle.get_velocity().length(),vertical_speed_mps=vehicle.get_velocity().z,
                route_offset_m=line.distance(Point(p.x,p.y)),progress_m=progress))
            if step%4==0:
                frame.save_to_disk(str(output/'frames'/('%05d.png'%count)))
                count += 1
            if progress >= line.length-3. or collisions:
                break
        report.update(completed=progress>=line.length-3.,progress_m=progress,collisions=collisions,
            max_route_offset_m=max(r['route_offset_m']for r in samples),
            max_abs_pitch_deg=max(abs(r['pitch_deg'])for r in samples),
            max_abs_roll_deg=max(abs(r['roll_deg'])for r in samples),
            max_abs_vertical_speed_mps=max(abs(r['vertical_speed_mps'])for r in samples))
        report['passed'] = report['completed'] and not collisions and report['max_route_offset_m'] < 1.5
        (output/'trajectory.json').write_text(json.dumps(samples))
        subprocess.run([ffmpeg,'-y','-loglevel','error','-threads','2','-framerate','5','-i',str(output/'frames/%05d.png'),
                        '-c:v','libx264','-threads','2','-crf','20','-pix_fmt','yuv420p',str(output/'front.mp4')],check=True)
    finally:
        for actor in reversed(owned):
            if actor.type_id.startswith('sensor.'):
                actor.stop()
            actor.destroy()
        world.apply_settings(original)
        (output/'result.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--conditions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--carla-root',type=Path,required=True)
    p.add_argument('--ffmpeg',default=os.environ.get('MAP_FFMPEG','ffmpeg'))
    a=p.parse_args()
    sys.path.insert(0,str(a.carla_root/'PythonAPI/carla'))
    import carla
    client=carla.Client('127.0.0.1',a.port);client.set_timeout(120)
    world=client.get_world();native=world.get_map()
    conditions=json.loads(a.conditions.read_text())
    if native.name.rsplit('/',1)[-1] != conditions['map'].rsplit('/',1)[-1]:
        raise ValueError('Probe requested for a different map')
    results=[run(world,native,case,a.output/case['id'],a.ffmpeg)for case in conditions['cases']]
    (a.output/'result.json').write_text(json.dumps(dict(map=native.name,cases=results,
        passed=all(r['passed']for r in results),scope=__doc__),indent=2))
    print([(r['case']['id'],r['passed'],r['progress_m'])for r in results])


if __name__=='__main__':
    main()
