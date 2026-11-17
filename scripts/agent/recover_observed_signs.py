"""Recover reviewed sign faces from calibrated AV2 views into graph conditions."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely
from av2.datasets.sensor.av2_sensor_dataloader import AV2SensorDataLoader

from map_generation.coordinates import register_local_pose, source_log_registration
from map_generation.information_graph import add_node, add_edge, compile_conditions
from scripts.assets.prepare_observed_access import triangulate


def fit_vertical_rectangle(corners, poses, intrinsics, observations,
                           aspect_ratio=None, reference_face=None, depth_support=None):
    """Fit a reviewed upright planar face jointly to calibrated image corners.

    Optional aspect-ratio and shared-plane constraints come from source observations.
    """
    from scipy.optimize import least_squares
    raw=np.asarray(corners,float)
    target=np.asarray([o['corners_uv'] for o in observations],float)
    center=raw.mean(0)
    height=float(raw[:2,2].mean()-raw[2:,2].mean())
    normal=np.mean([p[0] for p in poses],axis=0)-center
    normal=normal[:2]/np.linalg.norm(normal[:2])
    facing_yaw=float(np.arctan2(normal[0],-normal[1]))
    image_aspect=np.mean([np.linalg.norm(u[1]-u[0])/np.linalg.norm(u[3]-u[0]) for u in target])
    sizes=[np.log(height)] if aspect_ratio is not None else [np.log(max(height*image_aspect,.01)),np.log(height)]
    if reference_face is not None:
        anchor=np.asarray(reference_face['center_local_xyz_m'])
        fixed_right=np.asarray(reference_face['tangent_xyz'])
        start=np.r_[(center-anchor)@fixed_right,center[2]-anchor[2],sizes]
        lower=np.full(len(start),-np.inf);upper=np.full(len(start),np.inf)
        scales=np.r_[10.,10.,np.ones(len(sizes))]
    else:
        start=np.r_[center,facing_yaw,sizes]
        lower=np.r_[[-np.inf]*3,facing_yaw-np.pi/2,[-np.inf]*len(sizes)]
        upper=np.r_[[np.inf]*3,facing_yaw+np.pi/2,[np.inf]*len(sizes)]
        scales=np.r_[10.,10.,10.,1.,np.ones(len(sizes))]
    depth_review=None
    if depth_support is not None:
        frame=next(i for i,o in enumerate(observations)if o['timestamp_ns']==depth_support['camera_timestamp_ns'])
        depth_position,depth_rotation=poses[frame]
        source_points=np.asarray(depth_support['local_points_m'],float)
        depths=((source_points-depth_position)@depth_rotation)[:,2]
        target_depth=float(np.median(depths))
        depth_sigma=float(depth_support['depth_uncertainty_m'])
        depth_review=dict(source_evidence=depth_support['source_evidence'],point_count=len(depths),
            camera_timestamp_ns=depth_support['camera_timestamp_ns'],
            camera_depth_quantiles_05_50_95_m=np.quantile(depths,[.05,.5,.95]).tolist(),
            fitting_uncertainty_m=depth_sigma)
    signs=np.array([[-1,1],[1,1],[1,-1],[-1,-1]],float)
    def points(parameters):
        if reference_face is None:
            c=parameters[:3];yaw=parameters[3];size=parameters[4:]
            right=np.array([np.cos(yaw),np.sin(yaw),0.])
        else:
            right=fixed_right;c=anchor+right*parameters[0]+np.array([0,0,parameters[1]])
            size=parameters[2:]
        if aspect_ratio is None:w,h=np.exp(size)
        else:h=float(np.exp(size[0]));w=h*aspect_ratio
        return c+signs[:,0,None]*right*w/2+signs[:,1,None]*np.array([0,0,1.])*h/2
    def residual(parameters):
        xyz=points(parameters);errors=[]
        for (position,rotation),uv in zip(poses,target):
            projected=(xyz-position)@rotation@intrinsics.T
            errors.extend((projected[:,:2]/projected[:,2:]-uv).ravel())
        if depth_support is not None:
            fitted_depth=float(((xyz.mean(0)-depth_position)@depth_rotation)[2])
            errors.append((fitted_depth-target_depth)/depth_sigma)
        return np.asarray(errors)
    fitted=least_squares(residual,start,bounds=(lower,upper),
                         x_scale=scales,max_nfev=1500)
    if not fitted.success:raise ValueError('Source rectangle fit did not converge: '+fitted.message)
    xyz=points(fitted.x);errors=[]
    if depth_review is not None:
        fitted_depth=float(((xyz.mean(0)-depth_position)@depth_rotation)[2])
        depth_review.update(fitted_center_camera_depth_m=fitted_depth,
            fitted_minus_source_median_depth_m=fitted_depth-target_depth)
    for (position,rotation),uv in zip(poses,target):
        rays=(rotation@np.linalg.solve(intrinsics,np.c_[uv,np.ones(4)].T)).T
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        delta=xyz-position;errors.extend(np.linalg.norm(delta-rays*np.sum(delta*rays,axis=1)[:,None],axis=1).tolist())
    return xyz,errors,dict(model='upright_planar_rectangle',optimizer='scipy.optimize.least_squares',
        successful=bool(fitted.success),evaluations=int(fitted.nfev),squared_pixel_error=float(np.sum(residual(fitted.x)[:len(poses)*8]**2)),
        joint_weighted_squared_residual=float(2*fitted.cost),
        width_height_ratio=aspect_ratio,shared_plane_sign_id=reference_face['id'] if reference_face else None,
        depth_support_review=depth_review,raw_independent_corner_xyz_m=raw.tolist(),raw_independent_width_m=float(np.linalg.norm(
            ((raw[1]+raw[2]-raw[0]-raw[3])/2)[:2])),
        note='Explicit observed flat upright face, optional shape ratio and co-planar installation assumptions. Physical dimensions remain fitted to actual source pixels.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('scene','graph','review','data-root','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();scene,graph,review=[json.loads(f.read_text()) for f in (a.scene,a.graph,a.review)]
    root=a.data_root/review['split'];loader=AV2SensorDataLoader(root,root)
    log=review['log_id'];camera=loader.get_log_pinhole_camera(log,review['camera'])
    origin=np.asarray(scene['coordinates']['origin_city_xyz']);registration=source_log_registration(scene,log)
    boundaries=[shapely.LineString(lane[side]) for lane in scene['lanes']+scene.get('av2_context',[])
                for side in ('left_boundary','right_boundary')]
    boundary_tree=shapely.STRtree(boundaries)
    recovered=[];task='task:observed_sign_visibility'
    add_node(graph,dict(id=task,kind='simulation_task'))
    for sign in review['signs']:
        poses=[];corners=[];errors=[]
        for observation in sign['observations']:
            pose=loader.get_city_SE3_ego(log,observation['timestamp_ns']).compose(camera.ego_SE3_cam)
            local=(pose.translation-origin,pose.rotation)
            poses.append(register_local_pose(*local,registration) if registration else local)
        if review.get('geometry_model')=='lidar_planar_rectangle':
            from map_generation.observed_sign_planes import fit_lidar_rectangle
            reference=next((r for r in recovered if r['id']==sign.get('shared_plane_sign_id')),None)
            corners,errors,model_review=fit_lidar_rectangle(
                poses,camera.intrinsics.K,sign['observations'],sign['depth_support'],reference)
        else:
            for i in range(4):
                rays=[]
                for (center,rotation),observation in zip(poses,sign['observations']):
                    direction=rotation@np.linalg.solve(camera.intrinsics.K,[*observation['corners_uv'][i],1.])
                    rays.append((center,direction/np.linalg.norm(direction)))
                point,residual=triangulate(rays);corners.append(point);errors.extend(residual)
            corners=np.asarray(corners);model_review=None
            if review.get('geometry_model')=='vertical_rectangle':
                reference=next((r for r in recovered if r['id']==sign.get('shared_plane_sign_id')),None)
                if sign.get('shared_plane_sign_id') and reference is None:
                    raise ValueError('Reviewed shared face must precede this face: '+sign['shared_plane_sign_id'])
                corners,errors,model_review=fit_vertical_rectangle(corners,poses,camera.intrinsics.K,
                    sign['observations'],sign.get('width_height_ratio'),reference,sign.get('depth_support'))
        center=corners.mean(0)
        right=(corners[1]+corners[2]-corners[0]-corners[3])/2
        if review.get('geometry_model')=='lidar_planar_rectangle':
            width=float(np.linalg.norm(right));right=right/width
            up=(corners[0]+corners[1]-corners[2]-corners[3])/2
            height=float(np.linalg.norm(up));up=up/height;normal=np.cross(right,up)
        else:
            width=float(np.linalg.norm(right[:2]));right=np.r_[right[:2]/width,0.]
            normal=np.cross(right,[0,0,1.]);height=float((corners[:2,2].mean()-corners[2:,2].mean()))
        if normal@(poses[-1][0]-center)<0:raise ValueError('Reviewed corner order faces away from source camera')
        projection=[]
        for (position,rotation),observation in zip(poses,sign['observations']):
            uv=(corners-position)@rotation@camera.intrinsics.K.T
            projection.append(np.linalg.norm(uv[:,:2]/uv[:,2:]-observation['corners_uv'],axis=1).tolist())
        result=dict(sign,center_local_xyz_m=center.tolist(),tangent_xyz=right.tolist(),front_normal_xyz=normal.tolist(),
            width_m=width,height_m=height,corner_xyz_m=corners.tolist(),
            max_ray_residual_m=max(errors),reprojection_errors_px=projection,
            camera_baseline_m=float(np.linalg.norm(poses[0][0]-poses[-1][0])))
        if model_review is not None:result['geometry_model_review']=model_review
        if review.get('geometry_model')=='lidar_planar_rectangle':result['up_xyz']=up.tolist()
        point=shapely.Point(center[:2]);line=boundaries[int(boundary_tree.nearest(point))]
        support=line.interpolate(line.project(point))
        result.update(ground_z_m=float(support.z)+.12,
            pole_support=dict(source='nearest retained AV2 boundary plus 0.12 m sidewalk display assumption',
                              boundary_xyz_m=list(support.coords[0]),distance_xy_m=point.distance(line)))
        recovered.append(result);key=sign['id'];evidence='evidence:'+key
        add_node(graph,dict(id=evidence,kind='source_evidence',source=str(a.review),content=result))
        add_node(graph,dict(id=key,kind='observed_control',content=result,
            native_construction=dict(kind='source_sign_face',settings=result),
            task_status={task:dict(missing=['native_realization','native_view_review'])}))
        add_edge(graph,task,'depends_on',key);add_edge(graph,key,'supported_by',evidence)
        graph['decisions'].append(dict(source_id=key,task=task,choice='retain',agent=review['agent'],
            reason=review['reason'],required_properties=review['required_properties'],evidence_ids=[evidence]))
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('measurements.json',dict(review=review,signs=recovered)),('graph.json',graph),
                      ('conditions.json',compile_conditions(graph,scene,task))]:
        (a.output/name).write_text(json.dumps(data,separators=(',',':'))+'\n')
    print([{k:r[k] for k in ('id','width_m','height_m','max_ray_residual_m','reprojection_errors_px','camera_baseline_m')} for r in recovered],flush=True)


if __name__=='__main__':main()
