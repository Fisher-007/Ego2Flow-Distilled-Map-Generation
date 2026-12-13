"""Locate measured roadside banks in co-timed driver RGB, semantic and optical-depth images."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from scripts.scene.audit_surface_continuity import semantic_depth


def project_ground(xyz, view, labels, depth, tolerance_m):
    pose = np.asarray(view['camera_to_enu'])
    k = np.asarray(view['intrinsics'])
    cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
    idx = np.flatnonzero(cam[:, 2] > 0)
    image = cam[idx] @ k.T
    uv = np.rint(image[:, :2] / image[:, 2:]).astype(int)
    height, width = labels.shape
    good = ((uv >= 0) & (uv < [width,height])).all(axis=1)
    idx, uv = idx[good], uv[good]
    rays = np.linalg.solve(k, np.c_[uv, np.ones(len(uv))].T).T
    seen_z = depth[uv[:,1],uv[:,0]].astype(float)
    semantic = labels[uv[:,1],uv[:,0]]
    error = np.linalg.norm(rays * seen_z[:,None] - cam[idx], axis=1)
    ground = np.isin(semantic, view['full_view_openings']['ground_ids'])
    samples = {}
    for i, pixel, actual, label, delta, paved in zip(idx, uv, seen_z, semantic, error, ground):
        predicted = float(cam[i,2])
        if not np.isfinite(actual) or actual <= 0:
            status = 'no_depth'
        elif actual < predicted - tolerance_m:
            status = 'occluded'
        elif not paved:
            status = 'other_visible_surface'
        elif delta > tolerance_m:
            status = 'different_ground_point'
        else:
            status = 'visible'
        samples[int(i)] = dict(pixel=pixel.tolist(), expected_depth_m=predicted,
                               visible_depth_m=float(actual) if np.isfinite(actual) else None,
                               semantic=int(label), position_error_m=float(delta) if np.isfinite(delta) else None,
                               status=status)
    return samples


def coverage(sections, views, world, max_distance_m, tolerance_m, max_station_gap_m):
    points, owners = [], []
    for j, row in enumerate(sections):
        for i, xyz in enumerate(row['points_enu_m']):
            if xyz is not None:
                points.append(xyz)
                owners.append((j,i))
    points = np.asarray(points, dtype=float).reshape(-1,3)
    index = cKDTree(points)
    seen = [defaultdict(set) for _ in sections]
    frames = []
    for name, view, labels, depth in views:
        if view['world'] != world or set(view['sensor_frames'].values()) != {view['frame']}:
            raise ValueError('Use synchronized images and registered ground from one CARLA world')
        if depth.shape != labels.shape or list(labels.shape[::-1]) != view['image_size']:
            raise ValueError('Use the original driver camera grid for both semantic and depth')
        center = np.asarray(view['camera_to_enu'])[:3,3]
        local = np.array(index.query_ball_point(center,max_distance_m),dtype=int)
        hits = project_ground(points[local], view, labels, depth, tolerance_m)
        rows = defaultdict(dict)
        for i, hit in hits.items():
            j, bank = owners[local[i]]
            rows[j][bank] = hit
        observations = {}
        for j, hits in rows.items():
            resolved = []
            for bank, hit in hits.items():
                if hit['status'] == 'visible':
                    resolved.append(bank)
                    seen[j][('inner','axis','outer')[bank]].add(name)
            separate = (0 in resolved and 2 in resolved and hits[0]['pixel'] != hits[2]['pixel'])
            if separate:
                bank_xyz = np.array(sections[j]['points_enu_m'][::2])
                width = np.linalg.norm(bank_xyz[1] - bank_xyz[0])
                separate = max(hits[0]['position_error_m'], hits[2]['position_error_m']) < width/2
            if separate:
                seen[j]['both_banks'].add(name)
            observations[sections[j]['id']] = dict(samples=hits, banks_resolved=bool(separate))
        frames.append(dict(view=name, frame=view['frame'], rgb=view['rgb'], depth=view.get('depth'),
                           semantic_ids=view.get('semantic_ids'), observations=observations))
    by_strip = defaultdict(list)
    for j, row in enumerate(sections):
        by_strip[row['strip']].append(j)
    intervals = {}
    for strip, ids in by_strip.items():
        ids.sort(key=lambda j:sections[j]['station_m'])
        intervals[strip] = {}
        for role in ('inner','axis','outer','both_banks'):
            runs = []
            previous = None
            for j in ids:
                station = sections[j]['station_m']
                if not seen[j][role]:
                    previous = None
                    continue
                if previous is None or station-previous > max_station_gap_m:
                    runs.append(dict(stations_m=[station,station], findings=[], views=set()))
                runs[-1]['findings'].append(sections[j]['id'])
                runs[-1]['views'].update(seen[j][role])
                runs[-1]['stations_m'][1] = station
                previous = station
            for r in runs:
                r['views'] = sorted(r['views'])
            intervals[strip][role] = runs
    return dict(world=world, measured_sections=sections, views=frames, observed_station_ranges=intervals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sections',type=Path,required=True,help='World and ordered actual inner/axis/outer ENU ground XYZ; null for missing')
    p.add_argument('--views',type=Path,nargs='+',required=True,help='One or more capture_recorded_driver_view sidecars')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-distance-m',type=float,default=50.)
    p.add_argument('--support-tolerance-m',type=float,default=.15)
    p.add_argument('--max-station-gap-m',type=float,default=2.5)
    args=p.parse_args()
    bundle=json.loads(args.sections.read_bytes())
    def captures():
        for path in args.views:
            v=json.loads(path.read_bytes())
            v.update({k:str(path.parent/v[k]) for k in ('rgb','depth','semantic_ids')})
            yield str(path),v,*semantic_depth(str(path),v,{})
    result=coverage(bundle['sections'],captures(),bundle['world'],args.max_distance_m,
                    args.support_tolerance_m,args.max_station_gap_m)
    result.update(section_source=str(args.sections),max_distance_m=args.max_distance_m,
                  support_tolerance_m=args.support_tolerance_m,max_station_gap_m=args.max_station_gap_m)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(dict(world=result['world'],sections=len(bundle['sections']),views=len(result['views'])))


if __name__ == '__main__':
    main()
