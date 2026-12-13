"""Download AV2 camera frames along an ego trajectory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
from urllib.request import urlopen

from map_generation.observation_views import trajectory_anchors
from scripts.data.av2_source import S3, listing, write_json

CAMERAS = ('ring_front_center', 'ring_front_left', 'ring_front_right')


def select_objects(objects, pose_rows, cameras=CAMERAS, retained_timestamps=(),
                   distance_m=20., heading_deg=15., max_gap_s=4., camera_offset_s=.1):
    indices = trajectory_anchors(pose_rows, distance_m, heading_deg, max_gap_s)
    anchors = sorted({pose_rows[i]['timestamp_ns'] for i in indices}
                     | set(retained_timestamps))
    streams = {camera: [o for o in objects
               if '/sensors/cameras/' + camera + '/' in o['key']
               and o['key'].endswith('.jpg')] for camera in cameras}
    selected, views, missing = {}, [], []
    for i, anchor in enumerate(anchors):
        for camera in cameras:
            candidates = streams[camera]
            obj = min(candidates, key=lambda o: abs(int(Path(o['key']).stem)-anchor)) if candidates else None
            timestamp = int(Path(obj['key']).stem) if obj else None
            row = dict(id=f'anchor{i:03d}_{camera}', camera=camera,
                       anchor_timestamp_ns=anchor)
            if obj is None or abs(timestamp-anchor) > camera_offset_s*1e9:
                missing.append(dict(row, reason='No source image within camera time tolerance'))
                continue
            selected[obj['key']] = obj
            views.append(dict(row, timestamp_ns=timestamp, object_key=obj['key'],
                              camera_offset_s=(timestamp-anchor)/1e9))
    return list(selected.values()), views, missing, anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--cameras', nargs='+', default=list(CAMERAS))
    parser.add_argument('--distance-m', type=float, default=20.)
    parser.add_argument('--heading-deg', type=float, default=15.)
    parser.add_argument('--max-gap-s', type=float, default=4.)
    parser.add_argument('--max-camera-offset-s', type=float, default=.1)
    args = parser.parse_args()
    from av2.datasets.sensor.av2_sensor_dataloader import AV2SensorDataLoader

    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for area in json.loads(args.manifest.read_text())['areas']:
        identity, split = area['area_id'], area['split']
        source = Path(area['source_log_dir']).resolve()
        log = args.output/'data/av2/sensor'/split/source.name
        log.mkdir(parents=True, exist_ok=True)
        if log.resolve() == source:
            raise ValueError('Use a separate evidence output directory')
        for name in ['map', 'calibration', 'annotations.feather', 'city_SE3_egovehicle.feather']:
            target = log/name
            if not target.exists() and (source/name).exists():
                target.symlink_to(source/name, target_is_directory=(source/name).is_dir())
        prefix = f'datasets/av2/sensor/{split}/{source.name}/'
        cache = Path(area['objects_file']) if area.get('objects_file') else args.output/'listings'/(source.name+'.json')
        if cache.exists():
            objects = json.loads(cache.read_text())
        else:
            objects, _ = listing(prefix)
            cache = args.output/'listings'/(source.name+'.json')
            cache.parent.mkdir(parents=True, exist_ok=True)
            write_json(cache, objects)
        center = sorted(int(Path(o['key']).stem) for o in objects
                        if '/sensors/cameras/ring_front_center/' in o['key']
                        and o['key'].endswith('.jpg'))
        loader = AV2SensorDataLoader(source.parent, source.parent)
        rows = []
        for timestamp in center:
            pose = loader.get_city_SE3_ego(source.name, timestamp)
            rows.append(dict(timestamp_ns=timestamp, position_city_xyz_m=pose.translation.tolist(),
                             heading_rad=math.atan2(pose.rotation[1, 0], pose.rotation[0, 0])))
        retained = area.get('retained_timestamps_ns', [])
        if area.get('retained_timestamp_ns') is not None:
            retained = [*retained, area['retained_timestamp_ns']]
        selected, views, missing, anchors = select_objects(
            objects, rows, args.cameras, retained, args.distance_m, args.heading_deg,
            args.max_gap_s, args.max_camera_offset_s)

        def fetch(obj):
            relative = obj['key'].removeprefix(prefix)
            destination, original = log/relative, source/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_file() and destination.stat().st_size == obj['size']:
                return 'cached'
            if original.is_file() and original.stat().st_size == obj['size']:
                if destination.is_symlink() or destination.exists():
                    destination.unlink()
                destination.symlink_to(original)
                return 'source_reused'
            with urlopen(S3+obj['key'], timeout=90) as response:
                payload = response.read()
            if len(payload) != obj['size']:
                raise IOError('Incomplete source object: '+obj['key'])
            temporary = destination.with_suffix('.jpg.partial')
            temporary.write_bytes(payload)
            temporary.replace(destination)
            return 'downloaded'

        counts, failures = dict(cached=0, source_reused=0, downloaded=0), []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(fetch, obj): obj for obj in selected}
            for future in as_completed(futures):
                try:
                    counts[future.result()] += 1
                except Exception as error:
                    failures.append(dict(key=futures[future]['key'], error=str(error)))
        for view in views:
            view['image'] = str(log/view['object_key'].removeprefix(prefix))
        report = dict(area_id=identity, log_id=source.name, split=split, log_dir=str(log),
                      source_log_dir=str(source), objects_file=str(cache),
                      source_interval_ns=[center[0], center[-1]], reference_images_available=len(center),
                      anchors=anchors, views=views, missing_views=missing, download_failures=failures,
                      counts=counts, selected_images=len(selected),
                      selection=dict(method='Complete official timeline and source ego poses',
                                     distance_m=args.distance_m, heading_deg=args.heading_deg,
                                     max_gap_s=args.max_gap_s, retained_timestamps_ns=retained),
                      review_status='Source prepared; native comparison and information review pending',
                      scope='Selected inspection frames across the source interval.')
        (args.output/identity).mkdir(parents=True, exist_ok=True)
        write_json(args.output/identity/'trajectory_views.json', report)
        reports.append({k: v for k, v in report.items() if k != 'views'})
        write_json(args.output/'coverage.json', dict(areas=reports))
        print(json.dumps(dict(area=identity, views=len(views), missing=len(missing),
                              failures=len(failures), **counts)), flush=True)
    if any(row['missing_views'] or row['download_failures'] for row in reports):
        raise SystemExit('Some source views remain unavailable; see coverage.json')


if __name__ == '__main__':
    main()
