"""Select calibrated AV2 views for spatial and temporal source coverage.
"""
import argparse
import bisect
import json
import math
from pathlib import Path

from map_generation.observation_views import trajectory_anchors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cameras', nargs='+', default=['ring_front_center', 'ring_front_left', 'ring_front_right'])
    p.add_argument('--reference-camera', default='ring_front_center')
    p.add_argument('--start-ns', type=int)
    p.add_argument('--end-ns', type=int)
    p.add_argument('--distance-m', type=float, default=20.)
    p.add_argument('--heading-deg', type=float, default=15.)
    p.add_argument('--max-gap-s', type=float, default=4.)
    p.add_argument('--max-camera-offset-s', type=float, default=.1)
    a = p.parse_args()
    from av2.datasets.sensor.av2_sensor_dataloader import AV2SensorDataLoader
    log = a.log_dir.resolve()
    loader = AV2SensorDataLoader(log.parent, log.parent)
    files = {}
    for camera in set(a.cameras + [a.reference_camera]):
        files[camera] = {int(path.stem): path for path in (log/'sensors/cameras'/camera).glob('*.jpg')}
    times = sorted(t for t in files[a.reference_camera]
                   if (a.start_ns is None or t >= a.start_ns) and (a.end_ns is None or t <= a.end_ns))
    rows = []
    for timestamp in times:
        pose = loader.get_city_SE3_ego(log.name, timestamp)
        rows.append({'timestamp_ns': timestamp, 'position_city_xyz_m': pose.translation.tolist(),
                     'heading_rad': math.atan2(pose.rotation[1, 0], pose.rotation[0, 0])})
    chosen = trajectory_anchors(rows, a.distance_m, a.heading_deg, a.max_gap_s)
    views, missing = [], []
    camera_times = {camera: sorted(stamps) for camera, stamps in files.items()}
    for number, index in enumerate(chosen):
        row = rows[index]
        for camera in a.cameras:
            stamps = camera_times[camera]
            k = bisect.bisect_left(stamps, row['timestamp_ns'])
            options = stamps[max(0, k-1):k+1]
            timestamp = min(options, key=lambda t: abs(t-row['timestamp_ns'])) if options else None
            item = {'id': f'anchor{number:03d}_{camera}', 'camera': camera,
                    'anchor_timestamp_ns': row['timestamp_ns']}
            if timestamp is None or abs(timestamp-row['timestamp_ns']) > a.max_camera_offset_s*1e9:
                missing.append(item)
                continue
            views.append({**item, 'timestamp_ns': timestamp, 'image': str(files[camera][timestamp]),
                          'camera_offset_s': (timestamp-row['timestamp_ns'])/1e9})
    report = {'log_dir': str(log), 'views': views, 'missing_views': missing,
              'selection': {'method': 'source trajectory distance, heading and time; endpoints included',
                            'source_interval_ns': [times[0], times[-1]],
                            'requested_interval_ns': [a.start_ns, a.end_ns],
                            'reference_images_available': len(times),
                            'distance_m': a.distance_m, 'heading_deg': a.heading_deg, 'max_gap_s': a.max_gap_s,
                            'anchors': [rows[i] for i in chosen],
                            'scope': 'Available local source images only. Inspect temporal gaps and retrieve missing evidence before claiming complete source coverage.'},
              'review_status': 'source evidence prepared; native appearance not reviewed'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'anchors': len(chosen), 'views': len(views), 'missing': len(missing), 'output': str(a.output)}))


if __name__ == '__main__':
    main()
