"""Locate nominal OSM curb sections in the original registered AV2 road footprints."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import shapely


def read(path):
    return json.loads(Path(path).read_bytes())


def source_footprints(logs, camera_records):
    polygons, owners, sources = [], [], []
    registered = defaultdict(dict)
    for row in read(camera_records):
        camera = read(camera_records.parent / row['calibration'])
        transform = camera.get('log_registration') or {}
        frame = (tuple(camera['origin_city_xyz']), tuple(np.ravel(transform.get('rotation_matrix', np.eye(3)))),
                 tuple(transform.get('translation_local_m', [0, 0, 0])))
        registered[row['log']][frame] = row['calibration']
    for log, directory in {r['log_id']:r['log_dir'] for r in read(logs)['registered_logs']}.items():
        archive, = (logs.parent / directory / 'map').glob('log_map_archive_*.json')
        if not registered[log]:
            raise ValueError(f'Identify the installed-map registration for AV2 log {log}')
        data = read(archive)
        for (origin, rotation, shift), calibration in registered[log].items():
            frame_id = len(sources)
            sources.append(dict(log=log, archive=str(archive), calibration=calibration,
                                origin=origin, rotation=np.reshape(rotation,(3,3)).tolist(), shift=shift))

            def add(kind, identifier, corners):
                xy = [[q['x'], q['y']] for q in corners]
                area = shapely.make_valid(shapely.Polygon(xy))
                if area.area > 0:
                    owners.append(dict(log=log, frame=frame_id, kind=kind, source_id=str(identifier)))
                    polygons.append(area)

            for row in data['drivable_areas'].values():
                add('drivable_area', row['id'], row['area_boundary'])
            for row in data['lane_segments'].values():
                add(row['lane_type'], row['id'], row['left_lane_boundary'] + row['right_lane_boundary'][::-1])
    return polygons, owners, sources


def match_sections(geometry, polygons, owners, frames):
    strips = {s['id'] for s in geometry['strips'] if
              s.get('height_source') == 'inferred from OSM roadside class' and
              str(s.get('evidence', '')).startswith('sidewalk=')}
    sections = [(i,r) for i,r in enumerate(geometry['curb_sections']) if r['strip'] in strips]
    matches = defaultdict(list)
    contained = set()
    if sections:
        xy = np.asarray([r['xy'] for _,r in sections])
        z = np.broadcast_to([[r['reference_z_m']] for _,r in sections], xy.shape[:2])
        local = np.dstack((xy, z))
        for frame_idx, frame in enumerate(frames):
            original = (local - frame['shift']) @ np.asarray(frame['rotation']) + frame['origin']
            lines = shapely.linestrings(original[:,:,:2])
            indices = [i for i,o in enumerate(owners) if o['frame']==frame_idx]
            tree = shapely.STRtree([polygons[i] for i in indices])
            for i, j in zip(*tree.query(lines, predicate='intersects')):
                idx = indices[j]
                matches[i].append(idx)
                if i not in contained and polygons[idx].covers(lines[i]):
                    contained.add(i)
    counts = Counter()
    rows = []
    for i, (index, row) in enumerate(sections):
        hits = matches[i]
        scope = 'outside_registered_xy'
        if hits:
            scope = 'inside_registered_xy' if i in contained else 'intersects_registered_xy'
        counts[scope] += 1
        rows.append(dict(finding=f'curb-{index}', strip=row['strip'], station_m=row['station_m'],
                         section_xy_m=row['xy'], reference_z_m=row['reference_z_m'],
                         expected_rise_m=row['expected_rise_m'], scope=scope, source_indices=sorted(map(int, hits))))
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True, help='Registered AV2 log IDs and log directories')
    parser.add_argument('--camera-records', type=Path, required=True, help='Source camera records with log and calibration paths')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    geometry = read(args.geometry)
    polygons, owners, frames = source_footprints(args.logs, args.camera_records)
    rows, counts = match_sections(geometry, polygons, owners, frames)
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output/'original-sections.jsonl.gz', 'wt') as f:
        for row in rows:
            f.write(json.dumps(row, separators=(',',':'))+'\n')
    report = dict(revision=geometry['revision'], geometry=str(args.geometry.resolve()), coverage=dict(counts),
                  original_sections=len(rows), registered_frames=frames, polygon_count=len(owners),
                  scope='A section is inside AV2 coverage when one original polygon covers its entire XY projection. Check '
                        'elevation, access, curb height, and traffic per segment.')
    (args.output/'av2-source-polygons.json').write_text(json.dumps(owners))
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
