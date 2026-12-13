"""Project a candidate surface into the original pixels of a source-confirmed road opening."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import trimesh

from scripts.scene.audit_surface_continuity import calibrated_pixel_rays, image_regions


def opening_mask(window, labels, depth, sky_label):
    region = np.zeros(labels.shape, dtype=np.uint8)
    cv2.fillPoly(region, [np.int32(window['polygon_px'])], 1)
    missing = (region != 0) & ((labels == sky_label) | ~np.isfinite(depth) |
                               (depth <= 0) | (depth > window['max_depth_m']))
    if 'connected_pixel' in window:
        _, components = cv2.connectedComponents(missing.astype(np.uint8), connectivity=8)
        u, v = window['connected_pixel']
        group = components[v, u]
        if group == 0:
            raise ValueError('The selected pixel does not fall in an opening on this capture')
        missing = components == group
    return missing


def coverage(camera, actual_camera, mask, meshes, max_depth):
    v, u = np.nonzero(mask)
    rays = calibrated_pixel_rays(np.c_[u,v], {}, camera['K_av2'], camera)
    pose = np.asarray(actual_camera)
    origin = pose[:3,3] * [1,-1,1]
    rays = rays @ np.asarray(camera['cv_from_carla_camera']) @ pose[:3,:3].T * [1,-1,1]
    triangles = np.concatenate([np.asarray(m['vertices'])[np.asarray(m['faces'],int)] for m in meshes])
    surface = trimesh.Trimesh(vertices=triangles.reshape(-1,3),
                              faces=np.arange(triangles.size//3).reshape(-1,3), process=False)
    covered = np.zeros(len(u), dtype=bool)
    front = np.zeros_like(covered)
    for lo in range(0, len(rays), 4096):
        directions = rays[lo:lo+4096]
        origins = np.broadcast_to(origin, directions.shape)
        faces, ids = surface.ray.intersects_id(origins, directions, multiple_hits=True)
        if len(ids):
            direction = directions[ids]
            normal = surface.face_normals[faces]
            normal_dot_ray = np.sum(normal*direction,axis=1)
            optical_depth = np.sum(normal*(triangles[faces,0]-origin),axis=1) / normal_dot_ray
            keep = (optical_depth > 0) & (optical_depth <= max_depth)
            covered[lo+ids[keep]] = True
            front[lo+ids[keep & (normal_dot_ray < 0)]] = True
    remaining = mask.copy()
    remaining[v[covered],u[covered]] = False
    return dict(original_open_pixels=len(u), candidate_intersects=int(covered.sum()),
                front_face_intersects=int(front.sum()), remaining_pixels=int(remaining.sum()),
                remaining_regions=image_regions(remaining), triangles=len(triangles))


def main():
    import carla
    import orjson

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture','window','meshes','output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--mesh-id', action='append', required=True)
    args = parser.parse_args()
    folder = args.capture
    camera = json.loads((folder/'camera.json').read_bytes())
    render = json.loads((folder/'render_result.json').read_bytes())
    window = json.loads(args.window.read_bytes())
    if not window.get('evidence') or not render['passed'] or camera['timestamp_ns'] != render['source_timestamp_ns']:
        raise ValueError('Supply a source-confirmed opening and its calibrated native capture')
    if any(render[k]['frame'] != render['frame'] for k in ('semantics','depth')):
        raise ValueError('The semantic and depth images must share the recorded RGB frame')
    labels = np.asarray(Image.open(folder/'semantic_ids.png'))
    with np.load(folder/render['depth']['file']) as data:
        mask = opening_mask(window,labels,data['depth_m'],int(carla.CityObjectLabel.Sky))
    wanted = set(args.mesh_id)
    meshes = [m for m in orjson.loads(args.meshes.read_bytes())['meshes'] if m['id'] in wanted]
    if {m['id'] for m in meshes} != wanted:
        raise ValueError('Some selected meshes are missing from '+str(args.meshes))
    result = coverage(camera,render['actual_carla_world_SE3_camera_fru'],mask,meshes,window['max_depth_m'])
    result.update(window=window,frame=render['frame'],source_timestamp_ns=camera['timestamp_ns'],
                  captured_map=render['map'],capture=str(folder),candidate=str(args.meshes),mesh_ids=sorted(wanted))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(result['candidate_intersects'], 'of', result['original_open_pixels'], 'source-confirmed opening rays covered')


if __name__ == '__main__':
    main()
