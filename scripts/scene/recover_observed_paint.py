"""Recover graph-selected pavement symbols from calibrated source imagery.

The agent supplies a reviewed image polygon and its existing road-surface IDs.
OpenCV separates visible light paint inside that polygon. Trimesh intersects
the calibrated image rays with the selected road triangles; the existing paint
builder drapes the recovered contours, including stencil holes, onto those roads.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import orjson
import shapely
import trimesh

from map_generation.road_markings import RoadSurface


def recover(camera, image, spec, meshes):
    region = np.asarray(spec['image_polygon_uv'], dtype=np.int32)
    roi = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(roi, [region], 255)
    for excluded in spec.get('excluded_image_polygons_uv', []):
        cv2.fillPoly(roi, [np.asarray(excluded, dtype=np.int32)], 0)
    mode = spec.get('segmentation', 'light_paint')
    if mode == 'reviewed_solid_polygon':
        threshold = None
        mask = roi.copy()
        segmentation = 'Agent-reviewed finite source polygon; no intensity threshold'
    elif mode == 'local_light_paint':
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        background = cv2.GaussianBlur(gray, (0, 0), spec['background_sigma_px'])
        threshold = float(spec['minimum_local_contrast_gray'])
        mask = np.where((roi > 0) & (gray-background > threshold), 255, 0).astype(np.uint8)
        segmentation = 'Observed local bright-paint contrast against an OpenCV Gaussian background within the reviewed polygon'
    elif mode == 'hsv_range':
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = np.asarray(spec['hsv_lower'], dtype=np.uint8)
        upper = np.asarray(spec['hsv_upper'], dtype=np.uint8)
        mask = cv2.bitwise_and(cv2.inRange(hsv, lower, upper), roi)
        threshold = None
        segmentation = 'Agent-reviewed OpenCV HSV range inside the finite source polygon; H 0-179, S/V 0-255'
    elif mode == 'light_paint':
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        threshold, _ = cv2.threshold(gray[roi > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for _ in range(1, spec.get('bright_class_passes', 1)):
            threshold, _ = cv2.threshold(gray[(roi > 0) & (gray > threshold)], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = np.where((roi > 0) & (gray > threshold), 255, 0).astype(np.uint8)
        segmentation = 'OpenCV Otsu light-paint threshold inside the agent-reviewed source polygon'
    else:
        raise ValueError('Unknown source paint segmentation: ' + mode)
    triangles = np.concatenate([np.asarray(m['vertices'])[m['faces']] for m in meshes])
    mesh = trimesh.Trimesh(vertices=triangles.reshape(-1,3), faces=np.arange(triangles.size//3).reshape(-1,3), process=False)
    transform = np.asarray(camera['city_SE3_camera_cv'])
    origin = transform[:3,3]-np.asarray(camera['origin_city_xyz'])
    intrinsics = np.asarray(camera['K_av2'])
    support_clip = None
    if spec.get('clip_to_selected_visible_support'):
        # Retain source pixels whose rays reach the selected paintable surfaces.
        vv, uu = np.nonzero(mask)
        uv = np.c_[uu, vv]
        rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(intrinsics).T @ transform[:3,:3].T
        supported = np.zeros(len(uv), dtype=bool)
        # A positive camera ray meets a triangle iff its pixel lies in the
        # continuous projection of that triangle. Clip the camera near plane,
        # then index the exact projected polygons; final contour hits remain 3D.
        camera_triangles = (triangles-origin) @ transform[:3,:3]
        projected_polygons = []
        for triangle in camera_triangles:
            polygon = list(triangle)
            clipped = []
            for a,b in zip(polygon,polygon[1:]+polygon[:1]):
                a_in,b_in = a[2]>1e-6,b[2]>1e-6
                if a_in:clipped.append(a)
                if a_in != b_in:
                    clipped.append(a+(b-a)*((1e-6-a[2])/(b[2]-a[2])))
            if len(clipped)<3:continue
            q = np.asarray(clipped) @ intrinsics.T
            projected_polygons.append(shapely.Polygon(q[:,:2]/q[:,2:]))
        if projected_polygons:
            pairs = shapely.STRtree(projected_polygons).query(
                shapely.points(uv),predicate='covered_by')
            supported[np.unique(pairs[0])] = True
        mask[vv[~supported], uu[~supported]] = 0
        support_clip = dict(method='Exact positive-ray projected triangle union with near-plane clipping; strict 3D contour verification follows',selected_source_pixels=len(uv),
            supported_source_pixels=int(supported.sum()),
            unsupported_source_pixels=int((~supported).sum()),
            unsupported_source_uv=uv[~supported].tolist(),
            reason=spec['support_clip_reason'])
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours = [cv2.approxPolyDP(c, spec.get('contour_tolerance_px', .7), True)[:, 0] for c in contours]
    hierarchy = hierarchy[0]
    selected = [i for i,c in enumerate(contours) if hierarchy[i,3] < 0
                and abs(cv2.contourArea(c)) >= spec.get('minimum_component_pixels', 8)]
    requested = set(selected)
    for i in selected:
        child = hierarchy[i,2]
        while child >= 0:
            if len(contours[child]) >= 3:requested.add(int(child))
            child = hierarchy[child,0]
    projected = {}; pixel_error = []; ray_counts = []
    for i in sorted(requested):
        uv = contours[i]
        rays = np.c_[uv,np.ones(len(uv))]@np.linalg.inv(intrinsics).T@transform[:3,:3].T
        points, ray_ids, _ = mesh.ray.intersects_location(np.tile(origin,(len(rays),1)),rays,multiple_hits=True)
        xyz = np.full((len(uv),3),np.nan)
        for j in range(len(uv)):
            hits = points[ray_ids==j]
            if len(hits):xyz[j] = hits[np.argmin(np.linalg.norm(hits-origin,axis=1))]
        if not np.isfinite(xyz).all():
            raise ValueError('Reviewed paint contour leaves selected support: '+str(dict(id=spec['id'], contour=i, missing_vertices=uv[~np.isfinite(xyz).all(axis=1)].tolist())))
        camera_xyz=(xyz-origin)@transform[:3,:3]
        rendered=camera_xyz@intrinsics.T;rendered=rendered[:,:2]/rendered[:,2:3]
        pixel_error.extend(np.linalg.norm(rendered-uv,axis=1));ray_counts.append(len(uv))
        projected[i]=xyz[:,:2]
    polygons=[]
    for i in selected:
        holes=[];child=hierarchy[i,2]
        while child>=0:
            if child in projected:holes.append(projected[child])
            child=hierarchy[child,0]
        polygons.append(shapely.make_valid(shapely.Polygon(projected[i],holes)))
    paint=shapely.union_all(polygons)
    surface=RoadSurface({'meshes':meshes},region=paint)
    unclipped_source_area=float(paint.area)
    metric_support_clip=None
    if spec.get('clip_metric_to_existing_surface'):
        missing=shapely.difference(paint,surface.footprint)
        metric_support_clip=dict(unpainted_area_m2=float(missing.area),unpainted_geometry=shapely.to_geojson(missing),
            reason='Observed source paint has no existing physical road support; preserve the road mesh and leave this finite portion unrealized.')
        paint=shapely.intersection(paint,surface.footprint)
    triangles,projection=surface.cut_and_drape(paint,spec.get('surface_offset_m',.002))
    draped_area=float(np.abs(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,2]).sum()/2)
    if spec.get('clip_metric_to_existing_surface'):
        realized=shapely.union_all(shapely.polygons(triangles[:,:,:2]))
        unrealized=shapely.difference(paint,realized)
        excess=shapely.difference(realized,paint)
        metric_support_clip.update(triangulation_unpainted_area_m2=float(unrealized.area),
            triangulation_unpainted_geometry=shapely.to_geojson(unrealized),
            realized_area_m2=float(realized.area),realized_excess_area_m2=float(excess.area),
            realized_excess_geometry=shapely.to_geojson(excess),
            triangulation_overlap_area_m2=float(draped_area-realized.area),
            requested_supported_geometry=shapely.to_geojson(paint),
            scope='Explicit partial recovery records actual source and realization differences; original source pixels and physical triangles are retained.')
        paint=realized
    elif abs(draped_area-paint.area)>max(1e-6,paint.area*1e-5):
        raise ValueError('Source pavement symbol lost area during road projection: '+str(dict(source_area_m2=paint.area,draped_area_m2=draped_area)))
    row=dict(id=spec['id'],color=spec.get('color','white'),vertices=triangles.reshape(-1,3).tolist(),
             faces=np.arange(triangles.size//3).reshape(-1,3).tolist())
    if 'material_rgba' in spec:row['material_rgba']=spec['material_rgba']
    if spec.get('center_native_origin'):
        bounds=triangles.reshape(-1,3)[:,:2]
        row['asset_origin_enu_m']=[*np.round((bounds.min(0)+bounds.max(0))/2).tolist(),0.]
    report=dict(id=spec['id'],semantic=spec['semantic'],source_image_polygon=region.tolist(),
        segmentation=segmentation,excluded_image_polygons_uv=spec.get('excluded_image_polygons_uv', []),
        hsv_lower=spec.get('hsv_lower'),hsv_upper=spec.get('hsv_upper'),
        local_background_sigma_px=spec.get('background_sigma_px'),
        minimum_local_contrast_gray=spec.get('minimum_local_contrast_gray'),
        support_clip=support_clip,
        threshold_gray=None if threshold is None else float(threshold),bright_class_passes=spec.get('bright_class_passes',1),source_contours=len(selected),projected_contour_vertices=sum(ray_counts),
        source_ray_max_reprojection_error_px=float(max(pixel_error)),unclipped_source_area_m2=unclipped_source_area,metric_support_clip=metric_support_clip,paint_area_m2=float(paint.area),draped_area_m2=draped_area,
        surface_ids=[m['id'] for m in meshes],triangles=len(triangles),projection=projection,
        scope='Recovered source paint geometry on existing surfaces. Exact photometry and occluded paint are unresolved; native visibility follows. Navigation and traffic-control rules are unchanged.')
    overlay=image.copy();cv2.polylines(overlay,[region],True,(0,180,255),2)
    overlay[mask>0]=(0,80,255)
    return row,report,mask,overlay


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('conditions','roads','output'):ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    conditions=json.loads(a.conditions.read_text())
    objects=[r for r in conditions['native_objects'] if r['choice'] in ('retain','enhance')
             and r.get('native_construction',{}).get('kind')=='observed_road_paint']
    roads=orjson.loads(a.roads.read_bytes());index={m['id']:m for m in roads['meshes']}
    rows=[];reports=[]
    for obj in objects:
        spec=obj['native_construction']['settings']
        camera=json.loads(Path(spec['camera']).read_text());image=cv2.imread(spec['source_image'])
        meshes=[index[k] for k in spec['surface_ids']]
        row,report,mask,overlay=recover(camera,image,spec,meshes)
        report['graph_source_id']=obj['source_id'];report['conditions']=str(a.conditions)
        rows.append(row);reports.append(report)
        cv2.imwrite(str(a.output/(spec['id']+'_source_mask.png')),mask)
        cv2.imwrite(str(a.output/(spec['id']+'_review.jpg')),overlay)
    (a.output/'markings.json').write_bytes(orjson.dumps(dict(meshes=rows,reports=reports)))
    (a.output/'review.json').write_text(json.dumps(dict(conditions=str(a.conditions),roads=str(a.roads),objects=reports,native_status='pending'),indent=2)+'\n')
    print(dict(objects=len(rows),triangles=sum(len(r['faces'])for r in rows)),flush=True)


if __name__=='__main__':main()
