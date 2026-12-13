"""Measure road coverage, same-level joins and roadside profiles in a fused map."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import shapely

from map_generation.roadside_profiles import curb_profile_line, measure_section
from map_generation.surface_audit import audit, contact_points, observed_floor_result, road_controls, TopSurface
from map_generation.pavement_contacts import exterior_section, nearby_pavement
from map_generation.native_surface_rays import (SUPPORT, exposed_support, exposed_terrain_section, first_horizontal_surface,
                                                parallel_returns, parallel_vertical_returns, surveyed_curb_face, surveyed_slope,
                                                terrain_side_query, terrain_side_returns, vertical_returns)


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def save(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')


def controls(scene, geometry):
    if 'controls' in geometry:
        return geometry['controls']
    return road_controls(scene['fusion_map']['lanes'], shapely.box(*geometry['bounds_xy_m']))


def previous_contacts(previous):
    fields = ('id','surface','receiving_surface','points_enu_m','expected_rise_m','tolerance_m','evidence','source_revision',
              'require_exposed','source_drivable_ids','source_owner','walkway_review','archived_points_enu_m',
              'surveyed_source_lane','surveyed_source_area','observed_floor_tolerance_m')
    contacts = [{k:r[k] for k in fields if k in r}
                for r in previous['contacts'] if 'source_revision' in r or r.get('require_exposed') or
                'observed_floor_tolerance_m' in r]
    for c in previous.get('roadside_context',{}).get('ground_contacts',{}).get('controls',[]):
        if not any(r['id']==c['id'] for r in contacts):
            contacts.append(dict(c,source_revision=previous['revision']))
    turns = previous.get('junction_driving', {})
    for i,row in enumerate(turns.get('steps',[])):
        contacts.append(dict(id=f"r{previous['revision']}/turn-step/{i}",surface='road',
            points_enu_m=[[*xy,z] for xy,z in zip(row['section_xy_m'],row['heights_m'])],
            expected_rise_m=0.,tolerance_m=turns['tolerance_m'],require_exposed=True,
            evidence='Abrupt pavement step on the passenger turn '+row['lane'],source_revision=previous['revision']))
    for key in ('road_gaps','ground_gaps','pavement_seams','road_steps'):
        for row in previous[key]:
            for name, section in row.get('margin_sections', {}).items():
                if section and 'expected_rise_m' in section:
                    contacts.append(dict(id=f"r{previous['revision']}/{row['id']}/{name}",
                        surface='road_margin',points_enu_m=[[*p,row['reference_z_m']] for p in section['xy_m']],
                        expected_rise_m=section['expected_rise_m'],tolerance_m=section['tolerance_m'],
                        evidence=section['basis'],source_revision=previous['revision']))
            if key=='road_gaps' and row['inferred_boundary'] and not (row['between_road_faces'] or row['centerline_intersection_m']>.02):
                continue
            z = row['reference_z_m']
            if z is None:
                continue
            xy = row['xy'] if key=='road_steps' else [row['location_xy_m']]
            contacts.append(dict(id=f"r{previous['revision']}/{row['id']}",
                surface='support' if key=='ground_gaps' else 'road',
                points_enu_m=[[p[0],p[1],z] for p in xy],expected_rise_m=0.,
                tolerance_m=previous['road_step_tolerance_m'],evidence=row['id'],source_owner=row.get('owner'),
                source_revision=previous['revision']))
    return contacts


def previous_clearance_probes(previous, current):
    registered = {r['id']:r for r in current if 'graph_probe_id' in r}
    return [r if 'source_revision' in r else dict(r,id=f"r{previous['revision']}/{r['id']}",
            source_revision=previous['revision']) for r in previous.get('terrain_clearance_probes',[])
            if r != registered.get(r['id'])]


def reviewed_walkway_contacts(contacts, previous, review):
    if not review:
        return contacts
    polygon = shapely.from_wkt(review['wkt'])
    retired = set(review['owners'])
    looking = {}
    for row in contacts:
        if (row['surface'] == 'road' and len(row['points_enu_m']) == 1
                and 'source_revision' in row and isinstance(row.get('evidence'), str) and row['evidence'].startswith('road_gap-')
                and polygon.covers(shapely.Point(row['points_enu_m'][0][:2]))):
            looking.setdefault(row['source_revision'], []).append(row)
    source = previous
    while looking and source:
        registered = {r['id']: r for r in source['road_gaps']}
        for row in looking.pop(source['revision'], []):
            original = registered.get(row['evidence'])
            if (original and original['owner'] in retired and original['reference_z_m'] is not None and
                    np.allclose(row['points_enu_m'][0], [*original['location_xy_m'], original['reference_z_m']],
                                atol=.0001, rtol=0)):
                row.update(surface='walkway', source_owner=original['owner'], walkway_review=review['evidence'])
        older = source.get('previous')
        source = read(older) if looking and older and Path(older).is_file() else None
    return contacts


def calibrated_pixel_ray(row, intrinsics, view):
    return calibrated_pixel_rays([row['pixel']],row,intrinsics,view)[0]


def calibrated_pixel_rays(pixels, row, intrinsics, view):
    settings = view if isinstance(view,dict) else {}
    transform = row.get('target_to_render_pixel_homography',settings.get('target_to_render_pixel_homography'))
    pixels = np.asarray(pixels,dtype=float).reshape(-1,2)
    if transform is not None:
        mapped = np.c_[pixels,np.ones(len(pixels))] @ np.asarray(transform).T
        pixels = np.rint((mapped[:,:2]/mapped[:,2:]).astype(np.float32))
        intrinsics = row.get('K_render',settings.get('K_render'))
    offset = row.get('pixel_center_offset_px',settings.get('pixel_center_offset_px',.5 if transform is not None else 0.))
    if intrinsics is None:
        raise ValueError('Provide the intrinsics of the native image used for the pixel ray')
    return np.linalg.solve(intrinsics,np.c_[pixels+offset,np.ones(len(pixels))].T).T


def view_ray(row, view=None):
    if 'camera_to_enu' in row:
        pose = np.asarray(row['camera_to_enu'],dtype=float)
        origin = pose[:3,3]
        intrinsics = row.get('intrinsics',view.get('intrinsics') if isinstance(view,dict) else None)
        ray = pose[:3,:3] @ calibrated_pixel_ray(row,intrinsics,view)
    else:
        origin = np.asarray(row['origin_enu_m'],dtype=float)
        ray = np.asarray(row['direction_enu'],dtype=float)
    if not row.get('evidence') or not row.get('expected_labels') or np.linalg.norm(ray)==0:
        raise ValueError('A selected view ray needs source evidence, direction and expected native surface labels')
    return origin,origin+ray/np.linalg.norm(ray)*float(row.get('range_m',100.))


def previous_curb_views(previous):
    for probe in previous.get('curb_front_probes', []):
        nose = np.asarray(probe['nose_enu_m'])
        normal = np.asarray(probe['normal_enu'])
        point = '/'.join(f'{v:.6f}' for v in nose)
        yield dict(id=f"curb-front/{probe['strip']}/{point}", origin_enu_m=(nose-.075*normal).tolist(),
                   direction_enu=normal.tolist(), range_m=.080, surface_target_enu_m=nose.tolist(),
                   expected_labels=['Sidewalks'], evidence=f"Measured street-facing curb at {probe['id']}")


def semantic_sample(row, views, images, labels):
    from PIL import Image
    name = row['semantic_view']
    view = views[name]
    path = view['semantic_ids'] if isinstance(view,dict) else view
    if name not in images:
        with Image.open(path) as image:
            ids = np.array(image)
        if ids.ndim != 2:
            raise ValueError('Supply the single-channel native semantic IDs image for '+name)
        images[name] = ids
    u,v = map(int,row['pixel'])
    ids = images[name]
    if not (0<=u<ids.shape[1] and 0<=v<ids.shape[0]):
        raise ValueError('Registered pixel outside the native semantic view: '+name)
    actual = int(ids[v,u])
    expected = [int(getattr(labels,k)) for k in row['expected_labels']]
    result = dict(view=name,image=str(path),pixel=[u,v],observed_id=actual,expected_ids=expected,passed=actual in expected)
    if isinstance(view,dict) and view.get('depth'):
        key = (name,'depth')
        if key not in images:
            with np.load(view['depth']) as data:
                images[key] = data['depth_m']
        depth = float(images[key][v,u])
        if view.get('depth_convention','optical') == 'range':
            distance = depth
        else:
            intrinsics = row.get('intrinsics',view.get('intrinsics'))
            ray = calibrated_pixel_ray(row,intrinsics,view)
            distance = depth*np.linalg.norm(ray)/ray[2]
        result.update(depth_image=str(view['depth']),depth_m=depth,distance_m=float(distance))
    return result


def semantic_depth(name, view, images):
    from PIL import Image
    if name not in images:
        with Image.open(view['semantic_ids']) as src:
            images[name] = np.array(src)
    if (name,'depth') not in images:
        with np.load(view['depth']) as data:
            images[name,'depth'] = data[view.get('depth_key','depth_m')]
    return images[name],images[name,'depth']

def semantic_views(path, captured):
    views = {}
    for name,view in captured['views'].items():
        if isinstance(view,str):
            views[name] = path.parent/view
            continue
        entry = dict(view,**{f:path.parent/view[f] for f in ('semantic_ids','depth','rgb','source_rgb') if view.get(f)})
        if view.get('camera_json'):
            camera = read(path.parent/view['camera_json'])
            for field in ('K_render','target_to_render_pixel_homography','carla_world_SE3_camera_fru',
                          'camera_to_enu','raw_world_from_camera','camera','log_id','timestamp_ns'):
                if field in camera:
                    entry.setdefault(field,camera[field])
            if 'K_av2' in camera:
                entry.setdefault('intrinsics',camera['K_av2'])
        views[name] = entry
    return views


def same_camera(current, previous):
    pose = next((f for f in ('camera_to_enu','carla_world_SE3_camera_fru','raw_world_from_camera')
                 if f in current and f in previous),None)
    if not pose or any(current.get(f)!=previous.get(f) for f in ('camera','log_id','timestamp_ns')):
        return False
    fields = [pose,'intrinsics']+[f for f in ('K_render','target_to_render_pixel_homography')
                                  if f in current or f in previous]
    return all(f in current and f in previous and np.shape(current[f])==np.shape(previous[f])
               and np.allclose(current[f],previous[f],rtol=0,atol=2e-5) for f in fields)


def lost_ground_pixels(current_ids, current_depth, old_ids, old_depth, ground_ids, sky_label, max_depth_m=80.):
    solid = np.isin(old_ids,ground_ids) & np.isfinite(old_depth) & (old_depth>0) & (old_depth<=max_depth_m)
    return solid & (current_ids==sky_label) & (current_depth>max_depth_m)


def image_regions(mask):
    from scipy import ndimage
    components,_ = ndimage.label(mask,structure=np.ones((3,3),dtype=int))
    groups = []
    for i,(ys,xs) in enumerate(ndimage.find_objects(components),1):
        y,x = np.nonzero(components[ys,xs]==i)
        mid = len(x)//2
        groups.append(dict(pixels=len(x),bounds_xyxy=[xs.start,ys.start,xs.stop-1,ys.stop-1],
                           example_pixel=[int(x[mid])+xs.start,int(y[mid])+ys.start]))
    return groups


def near_ground_sky(labels, depth, ground_ids, sky_label, max_depth_m=80.):
    sky = labels==sky_label
    solid = np.isin(labels,ground_ids) & np.isfinite(depth) & (depth>0) & (depth<=max_depth_m)
    found = np.zeros(sky.shape,dtype=bool)
    for sky_rows,ground,z,output in ((sky,solid,depth,found),(sky.T,solid.T,depth.T,found.T)):
        size = len(sky_rows)
        y = np.arange(size,dtype=np.int32)[:,None]
        before = np.maximum.accumulate(np.where(sky_rows,-1,y),axis=0)
        after = np.minimum.accumulate(np.where(sky_rows,size,y)[::-1],axis=0)[::-1]
        row,col = np.nonzero(sky_rows & (before>=0) & (after<size) & (after-before<size*.12))
        a,b = before[row,col],after[row,col]
        close = abs(z[a,col]-z[b,col])<=np.maximum(1.,.2*np.minimum(z[a,col],z[b,col]))
        supported = ground[a,col] & ground[b,col] & close
        output[row[supported],col[supported]] = True
    return found


def pavement_view_openings(ids, depth, classes):
    ground_ids = [int(classes.Roads), int(classes.RoadLines), int(classes.Sidewalks), int(classes.Terrain)]
    mask = near_ground_sky(ids, depth, ground_ids, int(classes.Sky))
    return dict(ground_ids=ground_ids, candidate_pixels=int(mask.sum()), regions=image_regions(mask))


def pavement_contrast(path, pixels, offset):
    from PIL import Image
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    samples = np.stack((pixels-offset,pixels,pixels+offset))
    if np.any(samples<0) or np.any(samples>=np.array([rgb.shape[1],rgb.shape[0]])):
        raise ValueError('The pavement line and its two flanks must lie in the original image')
    y = rgb[samples[:,:,1],samples[:,:,0]] @ np.array([.2126,.7152,.0722])
    change = y[1]-.5*(y[0]+y[2])
    return dict(samples=len(pixels),median_contrast=float(np.median(abs(change))),
                median_signed_contrast=float(np.median(change)))


def paired_pavement_sample(profile, view, paired, pixels, offset, max_depth, images, shape, sky_label):
    if not paired or not paired.get('removed_actor') or not paired.get('control_evidence'):
        raise ValueError('Provide the paired pavement capture, removed actor and single-actor comparison')
    if not same_camera(view,paired):
        raise ValueError('The pavement pair needs the same camera pose, calibration and source time')
    name = profile['paired_pavement_view']
    labels, depth = semantic_depth(name,paired,images)
    if labels.shape!=shape or depth.shape!=shape:
        raise ValueError('The pavement pair must have matching semantic and depth image sizes')
    x,y = pixels.T
    ids = labels[y,x]
    z = depth[y,x]
    visible = np.isfinite(z) & (z>0) & (z<=max_depth)
    measured = {}
    if 'expected_samples' in profile:
        samples = {tuple(row['pixel']):row for row in profile['expected_samples']}
        if set(samples)!=set(map(tuple,pixels)) or len(samples)!=len(profile['expected_samples']):
            raise ValueError('Register one source label and camera depth per pavement pixel')
        rows = [samples[tuple(p)] for p in pixels]
        target = np.array([r['label'] for r in rows])
        ref = np.array([r['depth_m'] for r in rows],dtype=float)
        tol = np.array([r['tolerance_m'] for r in rows],dtype=float)
        if sky_label in target or not (np.isfinite(ref) & (ref>0) & np.isfinite(tol) & (tol>=0)).all():
            raise ValueError('Use source ground labels, positive camera depths and finite depth tolerances')
        visible &= (ids==target) & (abs(z-ref)<=tol)
        failures = [dict(pixel=pixels[i].tolist(),label=int(ids[i]),depth_m=float(z[i]) if np.isfinite(z[i]) else None,
                         expected_label=int(target[i]),expected_depth_m=float(ref[i]),tolerance_m=float(tol[i]))
                    for i in np.flatnonzero(~visible)]
        measured = dict(source_samples=len(rows),source_sample_failures=failures)
    else:
        expected = profile.get('expected_ground_ids',[])
        if not expected or sky_label in expected:
            raise ValueError('Register the ground classes expected in the paired view')
        visible &= np.isin(ids,expected)
    contrast = pavement_contrast(paired['rgb'],pixels,offset)
    return dict(view=name,removed_actor=paired['removed_actor'],control_evidence=str(paired['control_evidence']),
                semantic_counts=dict(Counter(map(int,ids))),ground_samples=int(visible.sum()),**measured,**contrast,
                passed=bool(visible.all() and contrast['median_contrast']<=profile['max_contrast']))


def inspect_surface_window(row, view, images, sky_label, views=None):
    import cv2
    name = row['semantic_view']
    if not row.get('evidence') or not isinstance(view,dict) or not view.get('depth'):
        raise ValueError('A surface window needs source evidence, native semantic IDs and depth')
    labels,depth = semantic_depth(name,view,images)
    mask = np.zeros(labels.shape,dtype=np.uint8)
    cv2.fillPoly(mask,[np.int32(row['polygon_px'])],1)
    region = mask.astype(bool)
    if not region.any():
        raise ValueError('The selected surface must lie in the registered image')
    missing = region & ((labels==sky_label) | ~np.isfinite(depth) | (depth<=0) | (depth>row['max_depth_m']))
    groups = image_regions(missing)
    result = dict(semantic_view=name,pixels=int(region.sum()),missing_pixels=int(missing.sum()),
                  max_depth_m=row['max_depth_m'],components=groups,passed=not groups)
    if profile := row.get('appearance_profile'):
        pixels = np.asarray(profile['pixels'],dtype=int)
        offset = np.asarray(profile['flank_offset_px'],dtype=int)
        limit = float(profile['max_contrast'])
        if pixels.ndim!=2 or pixels.shape[1]!=2 or not len(pixels) or not offset.any() or limit<0 or not view.get('rgb'):
            raise ValueError('Register the native RGB image, pavement samples, flank offset and contrast tolerance')
        actual = pavement_contrast(view['rgb'],pixels,offset)
        result['appearance'] = dict(native=actual,max_contrast=limit,passed=actual['median_contrast']<=limit)
        if view.get('source_rgb'):
            result['appearance']['source'] = pavement_contrast(view['source_rgb'],pixels,offset)
        if paired_name := profile.get('paired_pavement_view'):
            control = paired_pavement_sample(profile,view,(views or {}).get(paired_name),pixels,offset,
                                             row['max_depth_m'],images,labels.shape,sky_label)
            result['appearance'].update(scene_within_limit=result['appearance']['passed'],
                                        paired_pavement=control,passed=control['passed'])
        result['passed'] = result['passed'] and result['appearance']['passed']
    return result


def inlet_hits(world,location,xy,base,opening,tolerance):
    edge = (xy[1]+xy[2])/2
    normal = (xy[2]-xy[1])/np.linalg.norm(xy[2]-xy[1])
    end = edge+normal*(opening['recess_m']+tolerance)
    probes = []
    for fraction in (.25,.5,.75):
        z = base+opening['base_clearance_m']+fraction*opening['opening_height_m']
        a,b = [location(x=float(p[0]),y=float(-p[1]),z=float(z)) for p in (xy[0],end)]
        hits = [(float((np.array([h.location.x,-h.location.y])-edge) @ normal),str(h.label).split('.')[-1])
                for h in world.cast_ray(a,b)]
        distance,label = min(hits) if hits else (None,None)
        passed = label=='Sidewalks' and abs(distance-opening['recess_m'])<=tolerance
        probes.append(dict(fraction=fraction,first_label=label,setback_m=distance,passed=passed))
    return probes


def surveyed_navigation_results(registrations, native_map, tolerance):
    for row in registrations:
        for path in row['native_paths']:
            road, lane = int(path['road']), int(path['lane'])
            differences = []
            for station, expected in zip(path['stations_m'], path['samples_enu_m']):
                wp = native_map.get_waypoint_xodr(road, lane, station)
                error = width = None
                if wp is not None and (wp.road_id, wp.lane_id) == (road, lane):
                    pos = wp.transform.location
                    error = float(np.linalg.norm(np.array([pos.x,-pos.y,pos.z])-expected))
                    width = float(wp.lane_width)
                station_result = dict(station_m=station, position_error_m=error, lane_width_m=width,
                                      passed=error is not None and error<=tolerance and width+tolerance>=path['width_m'])
                if 'lane_type' in path:
                    actual_type = str(wp.lane_type) if wp is not None else None
                    station_result.update(lane_type=actual_type, passed=station_result['passed'] and actual_type==path['lane_type'])
                differences.append(station_result)
            source_field = 'source_drivable_id' if 'source_drivable_id' in row else 'source_lane'
            yield dict(kind='surveyed_navigation', id=f"{row['owner']}/{road}/{lane}/{path['stations_m'][0]}",
                       **{source_field:row[source_field]}, measured_area_m2=row['measured_area_m2'], stations=differences,
                       passed=all(s['passed'] for s in differences))


def mapped_road_control(row, native_map, surface_at, plan_tolerance):
    binding = row['inferred_navigation']
    road, lane = binding['road_id'], binding['lane_id']
    wp = native_map.get_waypoint_xodr(road, lane, binding['native_station_m'])
    result = dict(passed=False, z_m=None, inferred_navigation=binding, samples=[])
    if wp is None:
        return result
    pose = wp.transform
    center = np.asarray(row['location_xy_m'])
    error = np.linalg.norm(center - [pose.location.x, -pose.location.y])
    offset = binding['wheel_offset_m']
    result.update(xy_error_m=float(error), native_lane_type=str(wp.lane_type),
                  native_lane_width_m=wp.lane_width, native_grade_m=pose.location.z)
    if ((wp.road_id, wp.lane_id, str(wp.lane_type)) != (road, lane, binding['lane_type'])
            or error > plan_tolerance or offset + error > wp.lane_width / 2):
        return result
    forward = pose.get_forward_vector()
    normal = np.asarray([forward.y, forward.x], dtype=float)
    normal /= np.linalg.norm(normal)
    for lateral in (-offset, 0., offset):
        xy = (center + lateral * normal).tolist()
        surface = surface_at(xy, pose.location.z)
        passed = bool(surface and surface[0] in ('Roads', 'RoadLines', 'Bridge') and
                      abs(surface[1] - pose.location.z) <= binding['support_tolerance_m'])
        result['samples'].append(dict(offset_m=lateral, xy_enu_m=xy, first_surface=surface, passed=passed))
        if lateral == 0 and surface:
            result['z_m'] = surface[1]
    result['passed'] = all(sample['passed'] for sample in result['samples'])
    return result


def bridge_waypoint(native_map, intervals, probe, index):
    from scripts.scene.transfer_native_signals import _station
    source = probe['source_stations_m'][index]
    x, y = probe['profile_xy_m'][index]
    candidates = []
    for span in intervals.get(probe['source_lane_id'], ()):
        start, end = sorted((span['source_s_start_m'], span['source_s_end_m']))
        if not start <= source <= end:
            continue
        station = _station(span, source, source_to_road=True)
        road, lane = int(span['road_id']), int(span['lane_id'])
        wp = native_map.get_waypoint_xodr(road, lane, station)
        if (wp is None or (wp.road_id, wp.lane_id) != (road, lane)
                or wp.section_id != span.get('section_id', wp.section_id)
                or str(wp.lane_type) != probe['navigation_lane_type']):
            continue
        pos = wp.transform.location
        distance = float(np.hypot(pos.x-x, pos.y+y))
        candidates.append(dict(road_id=road, lane_id=lane, section_id=wp.section_id, lane_type=str(wp.lane_type),
                               source_station_m=source, native_station_m=station, xy_error_m=distance,
                               z_m=pos.z, on_lane=distance <= min(wp.lane_width / 2, probe['tolerance_m'])))
    return min(candidates, key=lambda row: row['xy_error_m'], default=None)


def native_checks(measurements, world, expected_map, semantic_views=None, *, ray_workers=1,
                  host='127.0.0.1', port=2000, lane_intervals=None):
    import carla
    native_map = world.get_map()
    map_name = native_map.name
    connected = map_name.removeprefix('/Game/')
    requested = expected_map.removeprefix('/Game/')
    if connected != requested and ('/' in expected_map or connected.rsplit('/',1)[-1] != requested):
        raise ValueError(f'Connected map is {map_name}, requested {expected_map}')
    for probe in measurements.get('bridge_sections', []):
        if lane_intervals is None and probe.get('navigation_lane_type') == 'Restricted':
            raise ValueError('Supply --source-mapping from the installed map for restricted bridge lanes')
        if lane_intervals is not None and probe.get('driving') and 'source_stations_m' not in probe:
            raise ValueError('Repeat the geometry audit to register the original bridge stations')
    cache = (parallel_vertical_returns(measurements, host, port, world.id, ray_workers)
             if ray_workers > 1 else {})
    band = measurements['level_tolerance_m']

    def hit(xy, reference, labels):
        key = (xy[0], xy[1], reference)
        if key not in cache:
            cache[key] = vertical_returns(world, key, band)
        zs = [z for label,z in cache[key] if label in labels and abs(z-reference) <= band]
        return max(zs) if zs else None

    blocking_checks = {}

    def first_surface(xy, z, include_objects=False):
        key = (xy[0],xy[1],z)
        check_key = (*key, include_objects)
        if check_key in blocking_checks:
            return blocking_checks[check_key]['blocking']
        physical = {'Roads','RoadLines','Bridge','Ground','Terrain','Sidewalks','NONE'}
        hit(xy,z,physical)
        hits = [(label,h) for label,h in cache[key] if abs(h-z)<=band and (include_objects or label in physical)]
        top = max(hits, key=lambda h: h[1], default=None)
        if top is None or top[0] in SUPPORT:
            return top
        high = carla.Location(x=xy[0],y=-xy[1],z=z+band)
        low = carla.Location(x=xy[0],y=-xy[1],z=z-band)
        surface, check = exposed_support(world, high, low, None, hits)
        if check:
            blocking_checks[check_key] = dict(xyz_enu_m=key, **check)
        return surface

    results = list(surveyed_navigation_results(measurements.get('surveyed_transition_floors', ()),
                                               native_map, measurements.get('plan_tolerance_m',.02)))
    semantic_images = {}
    def add(kind, identity, passed, **details):
        results.append(dict(kind=kind, id=identity, passed=bool(passed), **details))

    for probe in measurements.get('bridge_sections', []):
        if 'profile_xy_m' not in probe:
            continue
        samples = []
        for index, (xy, z) in enumerate(zip(probe['profile_xy_m'], probe['surface_z_m'])):
            surface = first_surface(xy, z)
            passed = (surface and surface[0] in ('Roads', 'Bridge', 'RoadLines')
                      and abs(surface[1]-z) <= probe['tolerance_m'])
            nav_z = None
            navigation = {}
            if probe['driving']:
                wp = native_map.get_waypoint(carla.Location(x=xy[0], y=-xy[1], z=z), project_to_road=False)
                nav_z = wp.transform.location.z if wp else None
                if lane_intervals is not None:
                    matched = bridge_waypoint(native_map, lane_intervals, probe, index)
                    navigation = dict(source_lane_id=probe['source_lane_id'], mapped_waypoint=matched,
                                      driving_query=dict(road_id=wp.road_id, lane_id=wp.lane_id, z_m=nav_z) if wp else None)
                    nav_z = matched['z_m'] if matched and matched['on_lane'] else None
                passed = passed and nav_z is not None and abs(nav_z-z) <= probe['tolerance_m']
            samples.append(dict(xy_m=xy, expected_z_m=z, first_surface=surface, navigation_z_m=nav_z,
                                passed=bool(passed), **navigation))
        add('bridge_section', probe['id'], all(s['passed'] for s in samples), samples=samples)

    for probe in measurements.get('profile_probes',[]):
        xy = probe['profile_xy_m']
        reference = probe['surface_z_m']
        allowed = {'Roads','RoadLines','Bridge'} if probe['kind']=='pavement_fold' else SUPPORT
        measured = [hit(p,z,allowed) if z is not None else None for p,z in zip(xy,reference)]
        agrees = all(h is not None and z is not None and abs(h-z)<=.035 for h,z in zip(measured,reference))
        wall = []
        if agrees and probe['kind']=='open_terrain_joint' and abs(measured[0]-measured[1])>.035:
            low,high = np.argsort(measured)
            for ratio in (.25,.5,.75):
                z = measured[low]+ratio*(measured[high]-measured[low])
                sample = first_horizontal_surface(world,xy[low],xy[high],z)
                wall.append(sample[0] if sample else None)
        add('pavement_profile',probe['id'],agrees and all(label in SUPPORT for label in wall),
            surface_z_m=measured,wall_labels=wall)

    for row in measurements.get('surface_windows',[]):
        sample = inspect_surface_window(row,(semantic_views or {}).get(row['semantic_view']),semantic_images,
                                        int(carla.CityObjectLabel.Sky),semantic_views)
        results.append(dict(kind='surface_window',id=row['id'],**sample))

    for row in measurements.get('curb_front_probes', []):
        nose = np.asarray(row['nose_enu_m'])
        normal = np.asarray(row['normal_enu'])
        a, b = [carla.Location(x=float(p[0]), y=float(-p[1]), z=float(p[2]))
                for p in (nose - .075 * normal, nose + .005 * normal)]
        returns = []
        for h in world.cast_ray(a, b):
            label = str(h.label).split('.')[-1]
            if label in ('Roads', 'Ground', 'Terrain', 'Sidewalks'):
                pt = np.array([h.location.x, -h.location.y, h.location.z])
                returns.append((float((pt - nose) @ normal), label))
        returns.sort()
        first = returns[0] if returns else None
        add('curb_front', row['id'], first is not None and first[1] == 'Sidewalks' and abs(first[0]) <= .005,
            nose_enu_m=nose.tolist(), first_label=first[1] if first else None,
            first_offset_m=first[0] if first else None)

    for row in measurements.get('view_rays',[]):
        origin,end = view_ray(row,(semantic_views or {}).get(row.get('semantic_view')))
        a,b = [carla.Location(x=float(p[0]),y=float(-p[1]),z=float(p[2])) for p in (origin,end)]
        hits = []
        for h in world.cast_ray(a,b):
            pos = [h.location.x,-h.location.y,h.location.z]
            hits.append(dict(label=str(h.label).split('.')[-1],xyz_enu_m=pos,
                             distance_m=float(np.linalg.norm(np.asarray(pos)-origin))))
        hits.sort(key=lambda h:h['distance_m'])
        visible = [h['label'] for h in hits if h['distance_m'] <= hits[0]['distance_m']+.003]
        first = bool(hits and hits[0]['label'] in row['expected_labels'])
        sample = None
        if row.get('semantic_view'):
            if row['semantic_view'] not in (semantic_views or {}):
                raise ValueError('Capture and supply the registered semantic view: '+row['semantic_view'])
            sample = semantic_sample(row,semantic_views,semantic_images,carla.CityObjectLabel)
            if 'distance_m' in sample:
                distance = sample['distance_m']
                tolerance = row.get('depth_tolerance_m',max(.04,.005*distance))
                visible = [h['label'] for h in hits if abs(h['distance_m']-distance) <= tolerance]
                first = any(label in row['expected_labels'] for label in visible)
                sample['depth_tolerance_m'] = tolerance
        target_error = None
        if 'surface_target_enu_m' in row:
            surface = next((h for h in hits if h['label'] in ('Roads','Ground','Terrain','Sidewalks')), None)
            if surface:
                target_error = float(np.linalg.norm(np.asarray(surface['xyz_enu_m'])-row['surface_target_enu_m']))
            matched = bool(surface and surface['label'] in row['expected_labels'] and target_error <= .005)
            first = matched and (sample is None or first)
            if sample is None:
                visible = [surface['label']] if surface else []
        add('view_ray',row['id'],first and (sample is None or sample['passed']),
            origin_enu_m=origin.tolist(),visible_labels=visible,hits=hits,semantic=sample,
            **({'surface_target_error_m':target_error} if 'surface_target_enu_m' in row else {}))

    pavement = None
    terrain_observations = {}
    probes = measurements.get('terrain_clearance_probes', [])
    side_returns = {}
    if ray_workers > 1 and probes:
        queries = (terrain_side_query(row, hit(row['point_enu_m'][:2], row['road_z_m'], {'Roads'}),
                                      measurements['terrain_protrusion_tolerance_m']) for row in probes)
        side_returns = parallel_returns((q for q in queries if q is not None), host, port, world.id,
                                        ray_workers, lateral=True)
    for row in probes:
        condition = (tuple(row['point_enu_m']), tuple(row['normal'][:2]), row['road_z_m'],
                     bool(row.get('covering_road')))
        section = exposed_terrain_section(row, first_surface)
        local = {'exposed_terrain_section': section} if section is not None else {}
        if condition in terrain_observations:
            add('terrain_clearance',row['id'],**deepcopy(terrain_observations[condition]),**local)
            continue
        point = np.asarray(row['point_enu_m'])
        z = hit(point[:2],row['road_z_m'],{'Roads'})
        ground = hit(point[:2],row['road_z_m'],{'Terrain','Ground'})
        blocked = False
        sideways = []
        exterior = []
        bank_sections = []
        tolerance = measurements['terrain_protrusion_tolerance_m']
        query = terrain_side_query(row, z, tolerance)
        if query is not None:
            sideways = side_returns[query] if ray_workers > 1 else terrain_side_returns(world, query)
            if sideways:
                if pavement is None:
                    pavement = TopSurface(read(measurements['inputs']['roads'])['meshes'])
                _,_,_,domain = nearby_pavement(pavement,[*point[:2],z],.15,measurements['road_step_tolerance_m'])
                for p in sideways:
                    section = exterior_section(domain,p,measurements['shared_edge_precision_m'])
                    if section:
                        a,b = section
                        inner = hit(a,z,{'Roads'})
                        outer = hit(b,z,{'Roads'})
                        bank = hit(b,z,{'Ground','Terrain','Sidewalks'})
                        bank_sections.append(dict(xy_m=[a,b],inside_road_z_m=inner,outside_road_z_m=outer,bank_z_m=bank))
                        if inner is not None and outer is None and bank is not None:
                            exterior.append(p)
                sideways = [p for p in sideways if p not in exterior]
            blocked = bool(sideways)
        clear = z is not None and (ground is None or ground <= z+tolerance) and not blocked
        if row.get('covering_road'):
            clear = clear and abs(z-row['road_z_m']) <= tolerance
        first = first_surface(point[:2], row['road_z_m'], include_objects=True)
        unclassified_rise = first[1]-z if first and first[0]=='NONE' and z is not None else None
        observation = dict(passed=clear and (unclassified_rise is None or unclassified_rise<=tolerance),
            terrain_only_clear=clear, first_collision_surface=first, unclassified_rise_m=unclassified_rise,
            point_enu_m=point.tolist(),road_z_m=z,
            ground_z_m=ground,oblique_ground_hits=sideways,exterior_ground_hits=exterior,bank_sections=bank_sections,
            **({'expected_covering_road_z_m':row['road_z_m']} if row.get('covering_road') else {}))
        terrain_observations[condition] = observation
        add('terrain_clearance',row['id'],**observation,**local)

    def road_control_surface(xy, reference):
        origin = carla.Location(x=xy[0], y=-xy[1], z=reference+band)
        first = world.project_point(origin, carla.Vector3D(z=-1), 2*band)
        return (str(first.label).split('.')[-1], float(first.location.z)) if first else None

    for row in measurements['controls']:
        z = hit(row['location_xy_m'],row['reference_z_m'],{'Roads'})
        if 'inferred_navigation' in row:
            measured = mapped_road_control(row, native_map, road_control_surface, measurements['plan_tolerance_m'])
            add('road_control', row['owner'], **measured, location_xy_m=row['location_xy_m'],
                original_reference_z_m=row['reference_z_m'], original_return_z_m=z)
        else:
            add('road_control',row['owner'],z is not None,z_m=z,location_xy_m=row['location_xy_m'])
    for row in measurements['ground_controls']:
        z = hit(row['location_xy_m'],row['reference_z_m'],{'Terrain','Ground','Sidewalks'})
        add('ground_control',row['owner'],z is not None,z_m=z,location_xy_m=row['location_xy_m'])
    for row in measurements['pavement_seams']:
        z = hit(row['location_xy_m'],row['reference_z_m'],{'Roads'})
        add('pavement_seam',row['id'],z is not None,z_m=z,location_xy_m=row['location_xy_m'])
    for row in measurements['road_gaps']:
        z = hit(row['location_xy_m'],row['reference_z_m'],{'Roads'})
        details = {}
        if row.get('source_drivable_xy_m'):
            xy = row['source_drivable_xy_m']
            ref = row['reference_z_m']
            details['registered_source_hit'] = dict(xy_m=xy,road_z_m=hit(xy,ref,{'Roads'}),
                ground_z_m=hit(xy,ref,{'Terrain','Ground'}),sidewalk_z_m=hit(xy,ref,{'Sidewalks'}))
            sections = {}
            for key, section in row.get('margin_sections', {}).items():
                if section:
                    a,b = section['xy_m']
                    outer_labels = {'Ground','Terrain'}
                    if 'expected_rise_m' in section:
                        outer_labels.add('Roads')
                    if section.get('basis') not in (None,'registered drivable surface'):
                        outer_labels.add('Sidewalks')
                    inner,outer = hit(a,ref,{'Roads'}),hit(b,ref,outer_labels)
                    sections[key] = dict(xy_m=[a,b],road_and_ground_heights_m=[inner,outer],
                                         rise_m=outer-inner if None not in (inner,outer) else None)
            details['margin_sections'] = sections
        add('road_gap',row['id'],z is not None,z_m=z,location_xy_m=row['location_xy_m'],**details)
    for row in measurements['ground_gaps']:
        ref = row['reference_z_m']
        z = hit(row['location_xy_m'],ref,{'Terrain','Ground','Sidewalks','Roads'}) if ref is not None else None
        add('ground_gap',row['id'],z is not None,z_m=z,location_xy_m=row['location_xy_m'],
            ray_measured=ref is not None,reference_z_m=ref,height_error_m=z-ref if z is not None else None)
    for row in measurements['road_steps']:
        heights = [hit(xy,row['reference_z_m'],{'Roads'}) for xy in row['xy']]
        rise = heights[-1]-heights[0] if None not in heights else None
        add('road_step',row['id'],rise is not None and abs(rise)<=row['tolerance_m'],
            rise_m=rise, heights_m=heights, xy=row['xy'])
    for i,row in enumerate(measurements['curb_sections']):
        labels = {'Sidewalks','Terrain','Ground'}
        terrain_curb = row.get('outer_surface')=='existing_terrain_curb'
        if row['expected_rise_m'] <= row['tolerance_m'] and not terrain_curb:
            labels.add('Roads')
        inner = {'Roads','Terrain','Ground'} if row['inside_surface'] in ('parking','paved_margin') else {'Roads'}
        surveyed = 'source_bands' in row
        allowed = (inner, inner, labels)
        if surveyed:
            bearing = [first_surface(xy,row['reference_z_m'],include_objects=True) for xy in row['xy']]
            heights = [h[1] if h and h[0] in expected else None for h,expected in zip(bearing,allowed)]
        else:
            heights = [hit(xy,row['reference_z_m'],expected) for xy,expected in zip(row['xy'],allowed)]
        measured = measure_section(row,heights)
        if terrain_curb and not surveyed:
            bearing = [first_surface(xy,row['reference_z_m']) for xy in row['xy']]
            measured['passed'] &= all(value is not None and value[0] in expected
                                     for value,expected in zip(bearing,allowed))
        face = None
        setback = None
        inlet = []
        front_labels = []
        lip_heights = []
        source_face = {}
        if measured['passed'] and row.get('nominal_edge_form',row['edge_form'])=='curb' and (
                terrain_curb or row['expected_rise_m'] > 2*row['tolerance_m'] or 'source_face_interval_m' in row):
            xy = np.asarray(row['xy'])
            opening = row.get('face_opening')
            if surveyed and (opening or row.get('native_face_label')):
                xy = np.asarray(row['nominal_probe_xy'])
            if opening:
                inner_z = [hit(p,row['reference_z_m'],inner) for p in xy[:2]] if surveyed else heights[:2]
                if None in inner_z:
                    face = False
                else:
                    inlet = inlet_hits(world,carla.Location,xy,2*inner_z[1]-inner_z[0],opening,row['tolerance_m'])
                    face = all(r['passed'] for r in inlet)
                    setback = inlet[1]['setback_m']
            else:
                low, high = heights[1:]
                if row.get('native_face_label'):
                    edge = (xy[1] + xy[2]) / 2
                    delta = xy[2] - xy[1]
                    offset = delta * min(.001 / np.linalg.norm(delta), .25)
                    low = hit(edge - offset, row['reference_z_m'], inner)
                    high = hit(edge + offset, row['reference_z_m'], {row['native_face_label']})
                    lip_heights = [low, high]
                for fraction in ((.25,.5,.75) if terrain_curb or row.get('native_face_label') else (.5,)):
                    if low is None or high is None or high <= low:
                        front_labels.append(None)
                        continue
                    z = low + fraction * (high - low)
                    a,b = [carla.Location(x=float(p[0]),y=float(-p[1]),z=z) for p in (xy[0],xy[2])]
                    hits = sorted(world.cast_ray(a,b),key=lambda h:np.hypot(h.location.x-a.x,h.location.y-a.y))
                    front_labels.append(str(hits[0].label).split('.')[-1] if hits else None)
                face = (all(label==row['native_face_label'] for label in front_labels)
                        if row.get('native_face_label') else all(label in labels for label in front_labels))
                if 'source_face_interval_m' in row:
                    allowed_face = {row['native_face_label']} if row.get('native_face_label') else labels
                    observation = surveyed_curb_face(row, row['reference_z_m'], row['tolerance_m'], allowed_face,
                        lambda p, z: first_surface(p, z, include_objects=True),
                        lambda a, b, z: first_horizontal_surface(world, a, b, z))
                    source_face = dict(nominal_face_hit=face, nominal_front_labels=front_labels,
                                       nominal_lip_heights_m=lip_heights, measured_face=observation)
                    face = observation['passed']
                    front_labels = [s['label'] for s in observation['samples']]
                    lip_heights = []
        profile_ok = face is not False
        if 'source_slope_profile' in row:
            slope = surveyed_slope(row['source_slope_profile'], row['reference_z_m'], row['tolerance_m'],
                                   lambda p, z: first_surface(p, z, include_objects=True))
            source_face = dict(nominal_face_hit=face, nominal_front_labels=front_labels,
                               nominal_lip_heights_m=lip_heights, measured_slope=slope)
            face, front_labels, lip_heights = None, [], []
            profile_ok = slope['passed']
        add('curb',str(i),measured['passed'] and profile_ok,rise_m=measured['rise_m'],
            heights_m=heights,xy=row['xy'],face_hit=face,face_setback_m=setback,expected_rise_m=row['expected_rise_m'],
            **({'inlet_hits':inlet} if inlet else {}),**({'front_labels':front_labels} if front_labels else {}),
            **({'bearing':bearing} if terrain_curb or surveyed else {}),
            **({'source_survey':row['source_survey'],'height_passed':measured['passed'],
                'nominal_probe_xy':row['nominal_probe_xy']} if surveyed else {}),
            **({'lip_heights_m':lip_heights} if lip_heights else {}), **source_face)
    for row in measurements['contacts']:
        labels = {'Roads'} if row['surface']=='road' else {'Terrain','Ground','Sidewalks'}
        if row['surface']=='support':
            labels.add('Roads')
        labels_at = ([{'Roads'},{'Roads','Sidewalks','Terrain','Ground'}] if row['surface']=='road_margin'
                     else [labels]*len(row['points_enu_m']))
        if row.get('receiving_surface')=='terrain':
            receiver = {'Terrain','Ground'}
            if row.get('source_revision') is not None:
                receiver.update({'Roads','Sidewalks'})
            labels_at = [{'Roads'} if row['surface']=='road_margin' else {'Sidewalks'},receiver]
        if row['surface']=='walkway' and row.get('receiving_surface')=='paved_access':
            labels_at[1] = labels | {'Roads'}
        heights = [hit(p[:2],p[2],allowed) for p,allowed in zip(row['points_enu_m'],labels_at)]
        original = list(heights)
        witnesses = {}
        for key, proof in row.get('boundary_witnesses', {}).items():
            index = int(key)
            if heights[index] is not None:
                continue
            zs = [hit(xy, row['points_enu_m'][index][2], labels_at[index]) for xy in proof['xy_m']]
            witnesses[key] = dict(xy_m=proof['xy_m'], heights_m=zs)
            if None not in zs and abs(zs[1] - zs[0]) <= row['tolerance_m']:
                heights[index] = float(np.mean(zs))
        passed = None not in heights
        if passed and len(heights)==2:
            passed = abs(heights[1]-heights[0]-row['expected_rise_m']) <= row['tolerance_m']
        first_surfaces = []
        boundary_pairs = {}
        if row.get('require_exposed'):
            for i,(x,y,z) in enumerate(row['points_enu_m']):
                surface = first_surface((x,y),z)
                first_surfaces.append(surface)
                pair = row.get('native_boundary_pairs',{}).get(str(i))
                if pair:
                    result = [first_surface(xy,z) for xy in pair['input_xy_m']]
                    valid = (surface==result[1] and all(s and s[0] in labels and abs(s[1]-h)<=row['tolerance_m']
                             for s,labels,h in zip(result,pair['expected_labels'],pair['expected_z_m'])))
                    boundary_pairs[str(i)] = dict(pair,first_surfaces=result,passed=bool(valid))
                else:
                    valid = surface and surface[0]=='Roads'
                passed = passed and valid
        floor = observed_floor_result(row, heights)
        add('contact',row['id'],passed and floor.get('observed_floor_passed',True),**floor,
            heights_m=heights,original_heights_m=original,
            boundary_witnesses=witnesses,points_enu_m=row['points_enu_m'],
            **({'native_boundary_pairs':boundary_pairs} if boundary_pairs else {}),
            **({'first_surfaces':first_surfaces} if first_surfaces else {}))
    overhead = sum(any(h > point[2] + band for _, h in hits) for point, hits in cache.items())
    control_casts = sum(len(row['samples']) for row in results if 'inferred_navigation' in row)
    return dict(map=map_name, revision=measurements['revision'], vertical_rays=len(cache),
                vertical_casts=len(cache) + overhead + len(blocking_checks) + control_casts, recast_below_overhead=overhead,
                **({'blocking_checks':list(blocking_checks.values())} if blocking_checks else {}), results=results)


def margin_failures(geometry, native_rows=None):
    failures = []
    for row in geometry['road_gaps']:
        for key, section in row.get('margin_sections', {}).items():
            if not section or 'expected_rise_m' not in section:
                continue
            rises = [section['rise_m']]
            if native_rows is not None:
                measured = native_rows['road_gap',row['id']].get('margin_sections', {})
                rises.append(measured.get(key,{}).get('rise_m'))
            if any(r is None or abs(r-section['expected_rise_m'])>section['tolerance_m'] for r in rises):
                failures.append(row['id']+'/'+key)
    return failures


def decisions(geometry, native):
    native_rows = {(p['kind'],p['id']):p for p in native['results']}
    failures, review = margin_failures(geometry,native_rows), []
    failures.extend(r['id'] for key in ('pavement_folds','open_terrain_joints') for r in geometry.get(key,[]))
    failures.extend(r['id'] for r in geometry.get('bridge_sections', []) if not r['passed'])
    context = geometry.get('roadside_context',{})
    if context.get('reference_status') == 'needs_observed_profile':
        failures.append('outer streets/AV2 roadside reference')
    failures.extend('street curb/'+r['id'] for r in context.get('missing_intervals',[]))
    failures.extend('roadside ground/'+r['surface'] for r in context.get('ground_contacts',{}).get('failures',[]))
    failures.extend('curb inside pavement/'+r['strip'] for r in context.get('encroachments',[]))
    failures.extend('terrain/'+r['id'] for r in geometry.get('terrain_intrusions',[]))
    failures.extend('pavement clearance/'+r['region']['id'] for r in geometry.get('pavement_clearances',[]) if r['faces'])
    for row in geometry['ground_gaps']:
        failures.append(row['id'])
    for row in geometry['road_gaps']:
        confirmed = row['between_road_faces'] or row['centerline_intersection_m'] > .02 or not row['inferred_boundary']
        if confirmed:
            failures.append(row['id'])
        else:
            review.append(row['id'])
    for row in geometry['road_steps']:
        failures.append(row['id'])
    failures.extend(row['id'] for row in geometry['pavement_seams'])
    failures.extend('opposing pavement/'+'/'.join(sorted(r['meshes'])) for r in geometry.get('opposing_road_openings',[]))
    failures.extend('turn pavement/'+k for k in sorted({r['lane'] for r in geometry.get('junction_driving',{}).get('steps',[])}))
    failures.extend('driving edge/'+r['condition']['id'] for r in geometry.get('driving_edge_checks',[]) if not r['passed'])
    for i,row in enumerate(geometry['curb_sections']):
        if not row['passed'] or not native_rows['curb',str(i)]['passed']:
            failures.append('curb-%d' % i)
    for row in geometry['contacts']:
        if not row['passed'] or not native_rows['contact',row['id']]['passed']:
            failures.append('contact/' + row['id'])
    failures.extend(r['kind']+'/'+r['id'] for r in native['results']
                    if r['kind'] in ('road_control','ground_control','terrain_clearance','view_ray','curb_front','surface_window',
                                     'surveyed_navigation','pavement_profile','bridge_section') and not r['passed'])
    return failures, review


def validate_geometry(raw, revision):
    required = ('terrain_intrusions', 'pavement_folds', 'open_terrain_joints', 'profile_probes', 'bridge_sections')
    if (raw.get('revision') != revision or not raw.get('controls') or
            raw.get('ground_tiles',0) <= 0 or raw.get('road_lanes',0) <= 0 or not all(k in raw for k in required)):
        raise ValueError('Supply current surface measurements for the declared road network and ground extent')


def reviewed_outer_joints(path, geometry, native):
    review = read(path)
    if (review['map'].rsplit('/',1)[-1] != native['map'].rsplit('/',1)[-1] or
            review['revision'] != native['revision']):
        raise ValueError('Use driving evidence from the current native revision')
    sites = {r['id']:r for r in geometry['open_terrain_joints']}
    covered = set()
    for region in review['regions']:
        if not region.get('driving_impact') or not region.get('source') or not region.get('driving_view'):
            raise ValueError('Describe travel access, visibility and interactions, with source and driving-view evidence')
        for key in ('source','driving_view'):
            if not (Path(path).parent/region[key]).is_file():
                raise ValueError(f'Missing outer-joint evidence: {region[key]}')
        polygon = shapely.Polygon(region['polygon_xy_m'])
        for identity in region['sites']:
            site = sites[identity]
            x0,y0,x1,y1 = site['bounds_xy_m']
            extent = shapely.MultiPoint([(x0,y0),(x1,y1)]).envelope
            if site['in_travel'] or not polygon.covers(extent):
                raise ValueError('Only a surveyed region outside the travel domain can disclose an outer joint')
            covered.update((identity,'pavement_profile/'+identity))
    return covered


def validate_surface_review(path, map_name, revision, compiled=None, gap_review=None, outside_travel=None,
                            roadside_use=None, walking_impact=None, outer_joint_review=None, driving_surfaces=None):
    report = read(path)
    site_evidence = gap_review or outside_travel or roadside_use or walking_impact or outer_joint_review or driving_surfaces
    if report.get('revision') != revision or (not report.get('passed') and not site_evidence):
        raise ValueError('Repair the surface findings and repeat the current native audit before static acceptance')
    base = Path(path).parent
    raw = read(base/report['geometry'])
    native = read(base/report['native'])
    validate_geometry(raw, revision)
    if compiled and Path(compiled).resolve() != (base/report['geometry']).resolve():
        original = read(compiled)
        if ([r for r in original['controls'] if 'inferred_navigation' in r] !=
                [r for r in raw['controls'] if 'inferred_navigation' in r]):
            raise ValueError('Repeat the compiled OSM road controls with the same source-bound lane stations')
        if original.get('surveyed_transition_floors',[]) != raw.get('surveyed_transition_floors',[]):
            raise ValueError('Repeat the compiled AV2 transition floors and their installed lane stations')
        if original.get('roadside_context') != raw.get('roadside_context'):
            raise ValueError('Repeat the compiled street-side coverage and representative sections')
        if any(raw[k]!=original[k] for k in ('inputs','sidewalk_meshes','bounds_xy_m','strips','contacts')):
            raise ValueError('Native review must measure the compiled surfaces and their registered conditions')
        if site_evidence and any(raw[k] != original[k] for k in ('road_gaps', 'ground_gaps', 'pavement_seams', 'road_steps')):
            raise ValueError('Use the original compiled openings and steps for the driving-based gap review')
        if driving_surfaces and any(raw[k] != original[k] for k in (
                'terrain_intrusions', 'terrain_clearance_probes', 'pavement_folds', 'open_terrain_joints',
                'profile_probes', 'road_step_tolerance_m')):
            raise ValueError('Use the original compiled driving surface locations and tolerance')
        if (roadside_use or walking_impact) and raw['curb_sections'] != original['curb_sections']:
            raise ValueError('Use the original compiled curb sections and their source measurements')
        reviewed_ground = {r['id']:r for r in raw['ground_gaps'] if r.get('registered_ground_references')}
        for row in original['ground_gaps']:
            if row.get('registered_ground_references') and reviewed_ground.get(row['id']) != row:
                raise ValueError('Repeat the compiled ground gap at its registered source elevation')
        if [r['region'] for r in raw.get('pavement_clearances',[])] != [r['region'] for r in original.get('pavement_clearances',[])]:
            raise ValueError('Repeat the compiled road and terrain clearance regions')
        reviewed_edges = {r['condition']['id']:r['condition'] for r in raw.get('driving_edge_checks',[])}
        if any(reviewed_edges.get(r['condition']['id']) != r['condition'] for r in original.get('driving_edge_checks',[])):
            raise ValueError('Repeat the registered carriageway intervals from compilation')
        compiled_turns = original.get('junction_driving',{}).get('checked_lanes',{})
        reviewed_turns = raw.get('junction_driving',{}).get('checked_lanes',{})
        if not compiled_turns.keys() <= reviewed_turns.keys():
            raise ValueError('Repeat the passenger turns registered at compilation')
        for key in ('view_rays','terrain_clearance_probes','curb_front_probes','surface_windows','profile_probes',
                    'pavement_folds','open_terrain_joints','bridge_sections'):
            reviewed = {r['id']:r for r in raw.get(key,[])}
            if any(reviewed.get(r['id']) != r for r in original.get(key,[])):
                raise ValueError('Repeat the registered camera and surface probes from compilation')
    if native['revision'] != revision or native['map'].rsplit('/',1)[-1] != map_name.rsplit('/',1)[-1]:
        raise ValueError('Surface measurements must cover the current map, road network and declared ground')
    if any(row['kind'] == 'unknown' for row in raw['roadside_inventory']) and not raw.get('roadside_evidence'):
        raise ValueError('Review the unclassified roadsides against source context and record the evidence')
    expected = Counter(road_control=len(raw['controls']),ground_control=len(raw['ground_controls']),
                       pavement_seam=len(raw['pavement_seams']),road_gap=len(raw['road_gaps']),
                       ground_gap=len(raw['ground_gaps']),road_step=len(raw['road_steps']),
                       curb=len(raw['curb_sections']),contact=len(raw['contacts']))
    expected['terrain_clearance'] = len(raw.get('terrain_clearance_probes',[]))
    expected['view_ray'] = len(raw.get('view_rays',[]))
    expected['curb_front'] = len(raw.get('curb_front_probes',[]))
    expected['pavement_profile'] = len(raw.get('profile_probes',[]))
    expected['bridge_section'] = sum('profile_xy_m' in r for r in raw.get('bridge_sections', []))
    expected['surface_window'] = len(raw.get('surface_windows',[]))
    expected['surveyed_navigation'] = sum(len(r['native_paths']) for r in raw.get('surveyed_transition_floors',[]))
    actual = Counter(row['kind'] for row in native['results'])
    samples = {r['id']:r.get('semantic') for r in native['results'] if r['kind']=='view_ray'}
    if any(not (samples.get(r['id']) or {}).get('passed') for r in raw.get('view_rays',[]) if r.get('semantic_view')):
        raise ValueError('Inspect the registered native semantic pixels before accepting the roads')
    if expected != actual or native['vertical_rays'] <= 0:
        raise ValueError('Native surface measurements are incomplete or contain unresolved findings')
    failures = set(decisions(raw,native)[0])
    if site_evidence:
        if set(report.get('unresolved', [])) != failures or report['passed'] != (not failures):
            raise ValueError('Preserve the original unresolved findings in the native surface report')
    if gap_review is not None:
        from map_generation.surface_gap_review import reviewed_gap_findings
        failures -= reviewed_gap_findings(gap_review, raw, native, failures)
    if outside_travel is not None:
        from map_generation.outside_travel_review import disclosed_findings
        failures -= disclosed_findings(outside_travel, raw, native, failures)
    if roadside_use is not None:
        from map_generation.roadside_use_review import reviewed_roadside_sections
        failures.difference_update(reviewed_roadside_sections(roadside_use, raw, native, failures))
    if walking_impact is not None:
        from map_generation.walking_impact import read_walking_review, reviewed_walking_findings
        details = read_walking_review(walking_impact, map_name, revision)
        pending = [key for key, row in details.items() if row['disposition'] != 'simplify']
        if pending:
            raise ValueError(f'Open driving impact in walking review: {", ".join(pending)}')
        failures.difference_update(reviewed_walking_findings(details, raw, native, failures))
    if outer_joint_review:
        failures.difference_update(reviewed_outer_joints(outer_joint_review,raw,native))
    if driving_surfaces:
        from map_generation.driving_surface_review import reviewed_driving_sections
        failures.difference_update(reviewed_driving_sections(driving_surfaces, raw, native, failures))
    if failures:
        raise ValueError(f'{len(failures)} unresolved surface findings, including {min(failures)}')


def graph_conditions(data):
    keys = ('strips','contacts','open_ground','retained_measured_landings','pavement_regions','roadside_evidence','view_rays',
            'pavement_clearance_regions','terrain_clearance_probes','surface_windows','driving_edges','surveyed_transition_floors',
            'ground_gap_references','inferred_road_controls','profile_probes','measured_pavement_grades')
    result = {k:list(data.get(k,[])) for k in keys}
    if 'bridge_decks' in data.get('road', {}):
        result['bridge_decks'] = data['road']['bridge_decks']
    for key in ('sampling','inferred_curb_height_m','junction_driving_lanes','junction_source_lanes','roadside_style'):
        if key in data:
            result[key] = data[key]
    for obj in data.get('native_objects', []):
        rule = obj.get('native_construction') or {}
        if rule.get('kind')=='surface_continuity' and obj['choice'] in ('retain','enhance'):
            for key in keys:
                result[key].extend(rule.get(key,[]))
            if 'roadside_style' in rule:
                result['roadside_style'] = rule['roadside_style']
            for name in ('junction_driving_lanes','junction_source_lanes'):
                if rule.get(name):
                    result.setdefault(name,{}).update(rule[name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--roads',type=Path)
    parser.add_argument('--terrain',type=Path)
    parser.add_argument('--conditions',type=Path,help='Source-selected strips and intentional ground openings')
    parser.add_argument('--sidewalks',type=Path,action='append',default=[],help='Physical sidewalk meshes in scene ENU')
    parser.add_argument('--geometry',type=Path,help='Reuse geometry.json from the same revision and inputs')
    parser.add_argument('--previous',type=Path,help='Retest measured defects from an earlier revision of the same map')
    parser.add_argument('--native-map',help='Read the already loaded CARLA map and measure vertical returns')
    parser.add_argument('--source-mapping', type=Path, help='Installed road_lane_ids.json for bridge and approach stations')
    parser.add_argument('--ray-workers', type=int, default=int(os.environ.get('MAP_SURFACE_RAY_WORKERS', '1')),
                        help='Independent clients reading registered vertical and terrain-side rays on a stationary native map')
    assigned = min(4,len(os.sched_getaffinity(0))) if os.environ.get('MAP_CPUSET') and hasattr(os,'sched_getaffinity') else 1
    parser.add_argument('--geometry-workers',type=int,default=int(os.environ.get('MAP_SURFACE_GEOMETRY_WORKERS',assigned)),
                        help='CPU workers for measured terrain faces and ground tiles within the assigned city CPU set')
    parser.add_argument('--semantic-views',type=Path,help='Current revision, map, and views mapping IDs to native semantic_ids.png files')
    parser.add_argument('--previous-semantic-views',type=Path,help='Earlier native images at the same camera poses')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=int(os.environ.get('MAP_RPC_PORT','2000')))
    parser.add_argument('--revision',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if min(args.ray_workers,args.geometry_workers) < 1:
        parser.error('Worker counts must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.geometry:
        if args.previous:
            parser.error('Use --previous when generating the geometry, before passing --geometry for native review')
        geometry = read(args.geometry)
        if geometry['revision'] != args.revision:
            parser.error('The supplied geometry belongs to a different revision')
        source = args.geometry.resolve()
    else:
        if not all((args.scene,args.roads,args.terrain)):
            parser.error('Supply --scene, --roads and --terrain, or reuse --geometry')
        selected = graph_conditions(read(args.conditions)) if args.conditions else {}
        for row in selected.get('inferred_road_controls', []):
            row['road_mapping'] = str((args.conditions.parent / row['road_mapping']).resolve())
        for contact in selected.get('contacts', []):
            contact_points(contact)
        for strip in selected.get('strips', []):
            if strip.get('kind') != 'inferred_street_curb':
                curb_profile_line(strip)
        scene = read(args.scene)
        view_rays = {}
        windows = {}
        if args.previous:
            previous = read(args.previous)
            if previous['revision'] >= args.revision or not np.allclose(previous['bounds_xy_m'],np.asarray(scene['map_region_bbox_local_xy']).reshape(4)):
                parser.error('--previous must refer to an earlier revision of the same map region')
            references = selected.setdefault('ground_gap_references', [])
            registered_xy = {tuple(r['point_enu_m'][:2]) for r in references}
            for gap in previous['ground_gaps']:
                if gap.get('registered_ground_references') and tuple(gap['location_xy_m']) not in registered_xy:
                    references.extend(gap['registered_ground_references'])
            registered = {c['id'] for c in selected.get('contacts',[])}
            withdrawals = scene['fusion_map'].get('reviewed_native_withdrawals', {})
            retired = set(withdrawals.get('retired_fused_lanes', []))
            inferred = selected.setdefault('inferred_road_controls', [])
            current = {(r['owner'], tuple(r['location_xy_m'])) for r in inferred}
            for control in previous.get('controls', []):
                r = control.get('inferred_navigation')
                if r and r['owner'] not in retired and (r['owner'], tuple(r['location_xy_m'])) not in current:
                    inferred.append({k:v for k,v in r.items() if k not in ('source_station_m','native_station_m','source_height')})
            for name, old_name in (('junction_source_lanes','source_lanes'),('junction_driving_lanes','registered_lanes')):
                old = previous.get('junction_driving',{}).get(old_name,{})
                selected.setdefault(name,{}).update({k:v for k,v in old.items() if k not in retired})
            contacts = reviewed_walkway_contacts(previous_contacts(previous), previous, withdrawals.get('reviewed_walkway'))
            selected.setdefault('contacts',[]).extend(c for c in contacts if c['id'] not in registered)
            registered_edges = {r['id'] for r in selected.get('driving_edges',[])}
            selected.setdefault('driving_edges',[]).extend(r['condition'] for r in previous.get('driving_edge_checks',[])
                                                          if r['condition']['id'] not in registered_edges)
            stations = {}
            for section in previous['curb_sections']:
                stations.setdefault(section['strip'],[]).append(section['station_m'])
            selected.setdefault('profile_probes',[]).extend(previous.get('profile_probes',[]))
            selected['previous_curb_stations'] = stations
            for r in (*previous.get('view_rays',[]), *previous_curb_views(previous)):
                view_rays.setdefault(r['id'],r)
            windows.update((r['id'],r) for r in previous.get('surface_windows',[]))
        sidewalks = [m for file in args.sidewalks for m in read(file)['meshes']]
        geometry = audit(scene,read(args.roads),read(args.terrain),selected,sidewalks,workers=args.geometry_workers)
        if args.previous:
            geometry['terrain_clearance_probes'].extend(previous_clearance_probes(previous,geometry['terrain_clearance_probes']))
        view_rays.update((r['id'],r) for r in selected.get('view_rays',[]))
        geometry['view_rays'] = list(view_rays.values())
        windows.update((r['id'],r) for r in selected.get('surface_windows',[]))
        geometry['surface_windows'] = list(windows.values())
        geometry.update(revision=args.revision, controls=controls(scene,geometry),
                        roadside_evidence=selected.get('roadside_evidence',[]),
                        inputs={k:str(getattr(args,k).resolve()) for k in ('scene','roads','terrain')},
                        conditions=str(args.conditions.resolve()) if args.conditions else None,
                        previous=str(args.previous.resolve()) if args.previous else None,
                        sidewalk_meshes=[str(f.resolve()) for f in args.sidewalks])
        for key in ('road_gaps','ground_gaps','road_steps','pavement_seams'):
            for i,f in enumerate(geometry[key]):
                f['id'] = '%s-%d' % (f['kind'],i)
        source = (args.output/'geometry.json').resolve()
        save(source,geometry)
        save(args.output/'curb_profiles.json',dict(strips=geometry['strips'],asset_name='Sidewalk_Curbs',prepared_terrain=True,
             scope='Selected roadside surfaces in the declared map region.'))
    connections = geometry.get('connection_end_grades',{})
    summary = dict(revision=args.revision, geometry=str(source), road_lanes=geometry['road_lanes'],
                   ground_tiles=geometry['ground_tiles'], bounds_xy_m=geometry['bounds_xy_m'],
                   road_sources=geometry['road_sources'], same_level_sections=geometry['same_level_sections'],
                   driving_edge_grade_changes=len(geometry.get('driving_edge_grade_changes',[])),
                   opposing_road_openings=len(geometry.get('opposing_road_openings',[])),
                   junction_sightlines=len(geometry.get('junction_sightlines',[])),
                   junction_driving_lanes=len(geometry.get('junction_driving',{}).get('checked_lanes',{})),
                   junction_driving_steps=len(geometry.get('junction_driving',{}).get('steps',[])),
                   failed_driving_edges=[r['condition']['id'] for r in geometry.get('driving_edge_checks',[]) if not r['passed']],
                   roadside_classes=dict(Counter(r['kind'] for r in geometry['roadside_inventory'])),
                   outer_streets={k:geometry['roadside_context'][k] for k in ('reference_status','expected_m','raised_m','missing_m')}
                       if 'roadside_context' in geometry else None,
                   same_lane_connector_candidates=len(connections['candidates']) if 'candidates' in connections else None,
                   same_lane_grade_changes=len(connections['grade_changes']) if 'grade_changes' in connections else None,
                   curb_sections=len(geometry['curb_sections']), failed_curb_sections=sum(not r['passed'] for r in geometry['curb_sections']),
                   curb_front_samples=sum(r['samples'] for r in geometry.get('curb_front_coverage',[])),
                   obstructed_curb_faces=len(geometry.get('curb_front_probes',[])),
                   road_gaps=len(geometry['road_gaps']), ground_gaps=len(geometry['ground_gaps']),
                   road_steps=len(geometry['road_steps']), pavement_seams=len(geometry['pavement_seams']),
                   pavement_fold_sites=len(geometry['pavement_folds']), open_terrain_joints=len(geometry['open_terrain_joints']),
                   bridge_deviations=sum(not r['passed'] for r in geometry['bridge_sections']),
                   terrain_intrusions=len(geometry.get('terrain_intrusions',[])),
                   pavement_clearances={r['region']['id']:len(r['faces']) for r in geometry.get('pavement_clearances',[])},
                   source_drivable_width_differences=[r['id'] for r in geometry['road_gaps']
                                                     if r.get('source_drivable_overlap_m2')],
                   failed_source_margin_sections=margin_failures(geometry),
                   native=None, passed=False)
    if args.native_map:
        import carla
        client = carla.Client(args.host,args.port)
        client.set_timeout(30.)
        semantic = {}
        previous_views = {}
        if args.semantic_views:
            captured = read(args.semantic_views)
            if captured['revision']!=args.revision or captured['map'].rsplit('/',1)[-1]!=args.native_map.rsplit('/',1)[-1]:
                parser.error('Supply the semantic views captured on the current native revision')
            semantic = semantic_views(args.semantic_views,captured)
        if args.previous_semantic_views:
            earlier = read(args.previous_semantic_views)
            if not semantic or earlier['map'].rsplit('/',1)[-1]!=args.native_map.rsplit('/',1)[-1] or earlier['revision']>=args.revision:
                parser.error('Pair the current native views with an earlier capture of this map')
            previous_views = semantic_views(args.previous_semantic_views,earlier)
        world = client.get_world()
        mapping = read(args.source_mapping)['lane_to_road_intervals'] if args.source_mapping else None
        result = native_checks(geometry, world, args.native_map, semantic, ray_workers=args.ray_workers,
                               host=args.host, port=args.port, lane_intervals=mapping)
        if args.source_mapping:
            result['source_mapping'] = str(args.source_mapping.resolve())
        result['world_id'] = world.id
        if args.ray_workers > 1 and client.get_world().id != world.id:
            raise ValueError('CARLA reloaded the map before this surface review finished')
        scans = []
        labels = carla.CityObjectLabel
        for name,view in semantic.items():
            if isinstance(view,dict) and view.get('depth'):
                ids,depth = semantic_depth(name,view,{})
                scan = dict(view=name, **pavement_view_openings(ids, depth, labels))
                prior = previous_views.get(name)
                if isinstance(prior,dict) and prior.get('depth') and same_camera(view,prior):
                    old_ids,old_depth = semantic_depth(name,prior,{})
                    if old_ids.shape==ids.shape and old_depth.shape==depth.shape:
                        lost = lost_ground_pixels(ids,depth,old_ids,old_depth,scan['ground_ids'],int(labels.Sky))
                        scan['previous_ground_to_sky'] = dict(reference_revision=earlier['revision'],
                            pixels=int(lost.sum()),regions=image_regions(lost))
                scans.append(scan)
        if scans:
            suggestions = args.output/'near_ground_sky.json'
            save(suggestions,dict(map=result['map'],revision=args.revision,views=scans))
            summary['near_ground_sky_candidates'] = str(suggestions.resolve())
        native_path = (args.output/'native.json').resolve()
        save(native_path,result)
        failures, widths = decisions(geometry,result)
        summary.update(map=result['map'], native=str(native_path), unresolved=failures, inferred_width_differences=widths,
                       native_boundary_pairs=sum(len(row.get('native_boundary_pairs',{})) for row in result['results']),
                       surface_window_open_pixels={r['id']:r['missing_pixels'] for r in result['results'] if r['kind']=='surface_window'},
                       passed=not failures)
    save(args.output/'surface_continuity.json',summary)
    if 'native' in summary:
        from map_generation.review_tasks import register_surface_report
        register_surface_report(args.output/'surface_continuity.json')
    print(json.dumps({k:v for k,v in summary.items() if k not in
                     ('unresolved','inferred_width_differences','source_drivable_width_differences')},
                     indent=2))


if __name__ == '__main__':
    main()
