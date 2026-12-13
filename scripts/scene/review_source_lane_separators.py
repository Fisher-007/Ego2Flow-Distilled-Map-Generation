"""Project AV2 roadside separators into the matching source photograph and saved CARLA view."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.scene.compare_visible_surfaces import image_points
from scripts.scene.observed_pole_clearance import SIZE, registered_boxes


def shaft_samples(center, up, height, camera, depth):
    fractions = np.array([-.42, -.22, 0., .22, .42])
    points = center + camera['origin_city_xyz'] + fractions[:, None] * height * up
    size = np.asarray(camera['target_width_height'])
    uv, distances, indices = image_points(points, np.asarray(camera['city_SE3_camera_cv']),
                                         np.asarray(camera['K_av2']), size)
    samples = []
    for pixel, expected, index in zip(uv * size, distances, indices):
        x, y = np.floor(pixel).astype(int)
        patch = depth[max(0, y-2):y+3, max(0, x-2):x+3]
        valid = patch[np.isfinite(patch) & (patch > 0.)]
        measured = float(np.median(valid)) if len(valid) else None
        samples.append(dict(height_fraction=float(fractions[index]+.5), pixel=pixel.tolist(),
                            source_optical_depth_m=float(expected), native_median_depth_m=measured,
                            native_minus_source_m=None if measured is None else float(measured-expected)))
    return samples


def review(view, folder, pose_path, labels_path, output, tracks=(), max_skew_ms=60.):
    camera = json.loads((view/'camera.json').read_bytes())
    render = json.loads((view/'render_result.json').read_bytes())
    stamp = int(camera['timestamp_ns'])
    if not render['passed'] or int(render['source_timestamp_ns']) != stamp:
        raise ValueError('Use the calibrated native render of the selected source shutter')
    boxes, centers, rotations = registered_boxes(folder, pose_path, labels_path, camera, {'BOLLARD'})
    with np.load(view/'depth.npz') as saved:
        depth = saved['depth_m']
    if list(depth.shape[::-1]) != camera['target_width_height']:
        raise ValueError('Native optical depth and source camera need the same pixel grid')
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with Image.open(view/'real.jpg') as original, Image.open(view/'sim.png') as simulated:
        if original.size != simulated.size or original.size != tuple(camera['target_width_height']):
            raise ValueError('Use the source and native RGB on the same calibrated image grid')
        for track, rows in boxes.groupby('track_uuid', sort=False).indices.items():
            if tracks and str(track) not in tracks:
                continue
            times = boxes.iloc[rows]['timestamp_ns'].to_numpy()
            index = rows[np.argmin(np.abs(times-stamp))]
            row = boxes.iloc[index]
            skew = (int(row.timestamp_ns)-stamp)/1e6
            if abs(skew) > max_skew_ms:
                continue
            size = row[SIZE].to_numpy(dtype=float)
            up = rotations[index].apply([0., 0., 1.])
            samples = shaft_samples(centers[index], up, size[2], camera, depth)
            if not samples:
                continue
            pixels = np.array([s['pixel'] for s in samples])
            lower = pixels.min(axis=0)
            upper = pixels.max(axis=0)
            pad = max(24, .5 * np.linalg.norm(upper-lower))
            region = tuple(np.r_[np.maximum(0, np.floor(lower-pad)),
                                 np.minimum(original.size, np.ceil(upper+pad))].astype(int))
            left = original.crop(region).convert('RGB')
            pair = Image.new('RGB', (2*left.width, left.height))
            pair.paste(left, (0, 0))
            pair.paste(simulated.crop(region).convert('RGB'), (left.width, 0))
            image = f'{track}.jpg'
            pair.save(output/image, quality=94)
            results.append(dict(track=str(track), source_lidar_points=int(row.num_interior_pts),
                                timestamp_ns=int(row.timestamp_ns), camera_skew_ms=skew,
                                source_center_enu_m=centers[index].tolist(), size_m=size.tolist(),
                                source_frames=len(rows), samples=samples, crop_xyxy=list(map(int, region)),
                                source_and_native_rgb=image))
    report = dict(log=folder.name, view=str(view), camera=camera['camera'], shutter_ns=stamp,
                  map=render['map'], native_frame=render['frame'], tracks=results)
    (output/'observations.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', type=Path, required=True)
    parser.add_argument('--log-dir', type=Path, required=True)
    parser.add_argument('--poses', type=Path)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--track', action='append', default=[])
    parser.add_argument('--max-skew-ms', type=float, default=60.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = review(args.view, args.log_dir, args.poses or args.log_dir/'city_SE3_egovehicle.feather',
                    args.annotations or args.log_dir/'annotations.feather', args.output,
                    set(args.track), args.max_skew_ms)
    print(json.dumps(dict(log=report['log'], map=report['map'], observed_tracks=len(report['tracks']),
                          output=str(args.output))))


if __name__ == '__main__':
    main()
