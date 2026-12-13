"""Reconstruct selected ground surfaces from source observations."""
import argparse, copy, json
from pathlib import Path
import numpy as np
import orjson
import shapely
from scipy.ndimage import map_coordinates, distance_transform_edt
from map_generation.coordinates import source_log_registration
from scripts.scene.build_assets import surface_heights
from map_generation.av2_surfaces import plane_z
from scripts.scene.rebase_physical_road_heights import closure_parent_delta

def selected_ids(vertices, polygon):
    b=polygon.bounds
    ids=np.flatnonzero((vertices[:,0]>=b[0])&(vertices[:,0]<=b[2])&
        (vertices[:,1]>=b[1])&(vertices[:,1]<=b[3]))
    return ids[shapely.covered_by(shapely.points(vertices[ids,:2]),polygon)]

def fixed_contact_geometry(meshes, keys, polygon):
    parts=[];triangles=[]
    for key in keys:
        mesh=meshes[key];tri=np.asarray(mesh['vertices'],float)[np.asarray(mesh['faces'],int)]
        b=polygon.bounds
        keep=(tri[:,:,0].max(1)>=b[0])&(tri[:,:,0].min(1)<=b[2])&(
            tri[:,:,1].max(1)>=b[1])&(tri[:,:,1].min(1)<=b[3])
        polys=shapely.polygons(tri[keep,:,:2])
        valid=shapely.area(polys)>1e-12
        parts.extend(polys[valid]);triangles.extend(tri[keep][valid])
    return dict(geometry=shapely.union_all(parts),triangles=np.asarray(triangles)) if parts else None

def registered_ground_sample(ground, xy, initial_z, origin, registration=None):
    if registration is None:
        uv=ground.array_Sim2_city.transform_point_cloud(xy+origin[:2])
        z=map_coordinates(ground.array.astype(float),[uv[:,1],uv[:,0]],order=1,
            mode='constant',cval=np.nan,prefilter=False)-origin[2]
        return z,uv,0.
    basis=np.asarray(registration['rotation_matrix'],float)
    translation=np.asarray(registration['translation_local_m'],float)
    z=np.asarray(initial_z,float).copy();valid=np.ones(len(xy),dtype=bool)
    residual=np.zeros(len(xy))
    for _ in range(8):
        source=(np.c_[xy,z]-translation)@basis
        uv=ground.array_Sim2_city.transform_point_cloud(source[:,:2]+origin[:2])
        height=map_coordinates(ground.array.astype(float),[uv[:,1],uv[:,0]],order=1,
            mode='constant',cval=np.nan,prefilter=False)-origin[2]
        finite=np.isfinite(height);valid &= finite
        source[finite,2]=height[finite]
        mapped=source@basis.T+translation
        z[finite]=mapped[finite,2]
        residual[finite]=np.linalg.norm(mapped[finite,:2]-xy[finite],axis=1)
    z[~valid]=np.nan
    maximum=float(residual[valid].max(initial=0.))
    if maximum>.001:raise ValueError('Registered source-height query did not converge at fixed map XY')
    return z,uv,maximum

def apply_field(vertices, polygon, ground, origin, spec, fixed):
    old=np.asarray(vertices,float);new=old.copy();ids=selected_ids(old,polygon)
    if not len(ids):return new,dict(selected_vertices=0,changed_vertices=0,maximum_delta_m=0.)
    registration=spec.get('source_registration')
    target,uv,query_residual=registered_ground_sample(ground,old[ids,:2],old[ids,2],origin,registration)
    observed_support=np.isfinite(target)
    transition=float(spec.get('unsupported_transition_m',0.))
    transition_weight=np.ones(len(ids))
    if transition and registration is not None:
        raise ValueError('Registered unsupported continuation needs its own explicitly reviewed source field')
    if transition:
        valid=np.isfinite(ground.array)
        outside,nearest=distance_transform_edt(~valid,return_indices=True)
        filled=ground.array.copy();filled[~valid]=ground.array[tuple(nearest[:,~valid])]
        target=map_coordinates(filled,[uv[:,1],uv[:,0]],order=1,mode='constant',
            cval=np.nan,prefilter=False)-origin[2]
        missing_distance=map_coordinates(outside,[uv[:,1],uv[:,0]],order=1,
            mode='constant',cval=np.inf,prefilter=False)/ground.array_Sim2_city.s
        transition_weight=np.clip(1.-missing_distance/transition,0,1)
    point=shapely.points(old[ids,:2]);width=float(spec.get('boundary_blend_m',0.))
    weight=np.clip(shapely.distance(point,polygon.boundary)/width,0,1) if width else np.ones(len(ids))
    contact_width=float(spec.get('fixed_contact_blend_m',0.))
    contact_count=0
    if fixed is not None:
        distance=shapely.distance(point,fixed['geometry'])
        contact_weight=np.clip(distance/contact_width,0,1) if contact_width else (distance>1e-8)
        if spec.get('fixed_contact_mode','retain_previous')=='target_surface':
            contact=np.flatnonzero(contact_weight<1.)
            if len(contact):
                tri=fixed['triangles'];polys=shapely.polygons(tri[:,:,:2]);tree=shapely.STRtree(polys)
                nearest=tree.nearest(point[contact])
                xy=shapely.get_coordinates(shapely.get_point(shapely.shortest_line(point[contact],polys[nearest]),-1))
                floor=plane_z(tri[nearest],xy)
                limit=float(spec['fixed_contact_max_height_difference_m'])
                same_layer=np.isfinite(target[contact]) & (abs(floor-target[contact])<=limit)
                take=contact[same_layer];mix=contact_weight[take]
                target[take]=target[take]*mix+floor[same_layer]*(1-mix)
                contact_count=len(take)
        else:
            weight*=contact_weight
    support_width=float(spec.get('source_support_blend_m',0.))
    if support_width:
        valid=np.isfinite(ground.array)
        coverage=distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
        clearance=map_coordinates(coverage,[uv[:,1],uv[:,0]],order=1,
            mode='constant',cval=0.,prefilter=False)
        weight*=np.clip((clearance-1.)/(ground.array_Sim2_city.s*support_width),0,1)
    weight*=transition_weight
    supported=np.isfinite(target)
    delta=np.zeros(len(ids));delta[supported]=(target[supported]-old[ids[supported],2])*weight[supported]
    new[ids,2]+=delta
    return new,dict(selected_vertices=len(ids),supported_vertices=int(supported.sum()),
        changed_vertices=int(np.count_nonzero(delta)),maximum_delta_m=float(abs(delta).max(initial=0.)),
        fixed_contact_vertices=int(np.count_nonzero(weight==0)),boundary_blend_m=width,
        fixed_contact_blend_m=contact_width,source_support_blend_m=support_width,
        fixed_surface_target_vertices=contact_count,fixed_contact_mode=spec.get('fixed_contact_mode','retain_previous'),
        observed_raster_supported_vertices=int(observed_support.sum()),
        inferred_transition_vertices=int(np.count_nonzero(supported & ~observed_support & (weight>0))),
        unsupported_transition_m=transition,registered_query_max_xy_residual_m=query_residual)

def surface_delta(old_vertices,new_vertices,faces):
    changed=np.flatnonzero(old_vertices[:,2]!=new_vertices[:,2])
    ids=np.flatnonzero(np.isin(faces,changed).any(1))
    return old_vertices[faces[ids]],new_vertices[faces[ids]],ids

def transfer_skirt(terrain, old_terrain, new_terrain, changed_roads):
    seams=np.asarray(terrain['seam_vertices'],float);before=seams.copy()
    assert len(seams)%4==0,'Expected existing four-vertex road-to-terrain skirts'
    rows=np.arange(len(seams));counts={}
    old_tri,new_tri,_=surface_delta(old_terrain,new_terrain,np.asarray(terrain['faces'],int))
    if len(old_tri):
        tree=shapely.STRtree(shapely.polygons(old_tri[:,:,:2]))
        candidates=rows[rows%4>=2]
        pairs=tree.query(shapely.points(seams[candidates,:2]),predicate='dwithin',distance=2e-5)
        ids=candidates[np.unique(pairs[0])]
        old_z=surface_heights(old_tri,tree,seams[ids,:2],'old terrain skirt',coverage_tolerance_m=2e-5)
        new_z=surface_heights(new_tri,tree,seams[ids,:2],'new terrain skirt',coverage_tolerance_m=2e-5)
        seams[ids,2]+=new_z-old_z
    candidates=rows[rows%4<2];best=np.full(len(seams),np.inf);delta=np.zeros(len(seams));owner={}
    for key,old,new in changed_roads:
        old_tri,new_tri,_=surface_delta(np.asarray(old['vertices'],float),
            np.asarray(new['vertices'],float),np.asarray(old['faces'],int))
        if not len(old_tri):continue
        polys=shapely.polygons(old_tri[:,:,:2]);tree=shapely.STRtree(polys)
        pairs=tree.query(shapely.points(before[candidates,:2]),predicate='dwithin',distance=2e-5)
        ids=candidates[np.unique(pairs[0])]
        if not len(ids):continue
        old_z=surface_heights(old_tri,tree,before[ids,:2],key+' old skirt',coverage_tolerance_m=2e-5)
        new_z=surface_heights(new_tri,tree,before[ids,:2],key+' new skirt',coverage_tolerance_m=2e-5)
        error=abs(old_z-before[ids,2]);keep=(error<=2e-4)&(error<best[ids])
        best[ids[keep]]=error[keep];delta[ids[keep]]=new_z[keep]-old_z[keep]
        owner[key]=dict(xy_candidates=len(ids),old_height_matched=int((error<=2e-4).sum()))
    seams[candidates,2]+=delta[candidates]
    assert np.array_equal(seams[:,:2],before[:,:2])
    counts.update(terrain_side_changed=int(np.count_nonzero(seams[rows%4>=2,2]!=before[rows%4>=2,2])),
        road_side_changed=int(np.count_nonzero(seams[candidates,2]!=before[candidates,2])),
        road_ownership=owner,maximum_delta_m=float(abs(seams[:,2]-before[:,2]).max(initial=0.)))
    terrain['seam_vertices']=seams.tolist()
    return counts

def reconstruct(scene,roads,terrain,conditions,data_root):
    original={m['id']:m for m in roads['meshes']};updated=dict(original)
    old_terrain=np.asarray(terrain['vertices'],float);new_terrain=old_terrain.copy()
    origin=np.asarray(scene['coordinates']['origin_city_xyz'],float)
    reports=[];primary=set();closures=set()
    for spec in conditions['regions']:
        registration=spec.get('source_registration',source_log_registration(scene,spec['log_id']))
        spec=dict(spec,source_registration=registration)
        polygon=shapely.from_geojson(json.dumps(spec['geometry']))
        from av2.map.map_api import GroundHeightLayer
        ground=GroundHeightLayer.from_file(Path(data_root)/spec['map_directory'])
        fixed=fixed_contact_geometry(original,spec['fixed_mesh_ids'],polygon)
        record=dict(id=spec['id'],source_log_id=spec['log_id'],source_map=spec['map_directory'],
            raw_source_unchanged=True,registered_source=registration,meshes=[])
        for key in spec['mutable_mesh_ids']:
            old=original[key]
            if old.get('kind')=='av2_boundary_surface' or key.startswith('av2_boundary_surface_'):
                raise ValueError('Observed AV2 lane boundary surfaces are fixed: '+key)
            assert key not in primary,'Overlapping mesh conditions require one explicit combined field'
            primary.add(key);new=copy.deepcopy(old)
            vertices,detail=apply_field(old['vertices'],polygon,ground,origin,spec,fixed)
            new['vertices']=vertices.tolist()
            new['source_ground_reconstruction']=dict(condition_id=spec['id'],source_log_id=spec['log_id'],
                boundary_metadata_retained_as_source_geometry=True)
            updated[key]=new;record['meshes'].append(dict(mesh_id=key,**detail))
        new_terrain,record['terrain']=apply_field(new_terrain,polygon,ground,origin,spec,fixed)
        closures.update(spec.get('dependent_closure_mesh_ids',[]));reports.append(record)
    closure_reports=[]
    for key in sorted(closures):
        old=original[key];new=copy.deepcopy(old)
        delta,detail=closure_parent_delta(old,original,updated)
        vertices=np.asarray(old['vertices'],float);vertices[:,2]+=delta
        new['vertices']=vertices.tolist();updated[key]=new
        closure_reports.append(dict(mesh_id=key,changed_vertices=int(np.count_nonzero(delta)),
            maximum_delta_m=float(abs(delta).max(initial=0.)),**detail))
    changed=[]
    for key in sorted(primary|closures):
        old=original[key];new=updated[key]
        a=np.asarray(old['vertices'],float);b=np.asarray(new['vertices'],float)
        assert np.array_equal(a[:,:2],b[:,:2]) and old['faces']==new['faces']
        if np.any(a[:,2]!=b[:,2]):changed.append((key,old,new))
    seams=transfer_skirt(terrain,old_terrain,new_terrain,changed)
    old_tri,new_tri,faces=surface_delta(old_terrain,new_terrain,np.asarray(terrain['faces'],int))
    terrain['vertices']=new_terrain.tolist()
    roads['meshes']=[updated[m['id']] for m in roads['meshes']]
    assert np.array_equal(old_terrain[:,:2],new_terrain[:,:2])
    for key in set(original)-primary-closures:assert updated[key] is original[key]
    report=dict(regions=reports,closures=closure_reports,changed_mesh_ids=[v[0] for v in changed],
        unchanged_meshes=len(original)-len(changed),terrain_changed_vertices=int(np.count_nonzero(
            new_terrain[:,2]!=old_terrain[:,2])),terrain_affected_faces=len(faces),skirts=seams,
        raw_AV2_lane_surfaces_unchanged=True,XY_faces_topology_permissions_unchanged=True,
        boundary_metadata_retained_as_source_geometry=True,native_height_propagation_pending=True,
        scope='Ground estimated by bilinear interpolation within the selected area, with fixed boundary contacts. Verify in CARLA.')
    terrain.setdefault('report',{})['selected_source_ground_reconstruction']=report
    roads['selected_source_ground_reconstruction']=report
    return roads,terrain,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['scene','roads','terrain','conditions','data-root','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();read=lambda f:orjson.loads(f.read_bytes())
    roads,terrain,report=reconstruct(read(a.scene),read(a.roads),read(a.terrain),read(a.conditions),a.data_root)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,value in [('road_meshes.json',roads),('terrain_mesh.json',terrain)]:
        (a.output/name).write_bytes(orjson.dumps(value))
    report.update(input_scene=str(a.scene),input_roads=str(a.roads),input_terrain=str(a.terrain),
        conditions=str(a.conditions))
    (a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
