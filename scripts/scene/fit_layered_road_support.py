"""Fit local inferred road heights to source-supported crossing-level relations.

Use OSQP to adjust inferred heights with source coordinates fixed. Clearance
values are construction constraints; source layer tags specify road ordering.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import networkx as nx
import numpy as np
import osqp
from scipy.sparse import coo_matrix
from shapely.geometry import LineString,Point


def invalidate_height_encoding(lane):
    """Remove derived height profiles after source knots have changed.

    Native compilation prioritizes these polynomials over centerline heights.
    """
    removed = []
    for key in ('parametric_elevation_rows', 'native_height_projection'):
        if key in lane:
            lane.pop(key)
            removed.append(key)
    return removed


def fit(scene, crossings, settings):
    lanes={l['id']:l for l in scene['fusion_map']['lanes']}
    xyz={k:np.asarray(l['centerline'],float) for k,l in lanes.items()}
    stations={k:np.r_[0.,np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1).cumsum()] for k,v in xyz.items()}
    length={k:s[-1] for k,s in stations.items()}
    graph=nx.Graph();graph.add_nodes_from(lanes)
    for k,l in lanes.items():
        graph.add_weighted_edges_from((k,t,(length[k]+length[t])/2) for t in l['successors'] if t in lanes)
    carriageways=settings.get('same_carriageway_source_pairs',[])
    for row in carriageways:
        graph.add_edge(row['a'],row['b'],weight=0.)
    fixed_heights=settings.get('fixed_height_constraints',[])
    seeds=set(settings.get('editable_source_seeds')or
              ({r[side] for r in crossings for side in ('a','b')} |
               {r['source_lane_id'] for r in fixed_heights}))
    active=set(nx.multi_source_dijkstra_path_length(graph,seeds,cutoff=settings['propagation_distance_m']))
    # Adjacent lanes share the same physical carriageway, even when no legal
    # lane-change edge is available in a particular short native section.
    edges=defaultdict(list)
    for k,l in lanes.items():
        if l.get('edge_id'):edges[l['edge_id']].append(k)
    active.update(k for members in edges.values() if active.intersection(members) for k in members)
    editable={k for k in active if lanes[k]['source']!='av2'
              and not (settings.get('preserve_passenger_profiles',False) and 'passenger'in lanes[k]['allowed_classes'])}
    editable -= set(settings.get('fixed_source_lane_ids', []))
    keys=sorted(editable);offset={};size=0
    for k in keys:offset[k]=size;size+=len(xyz[k])
    rr=[];cc=[];vv=[];target=[];ar=[];ac=[];av=[];lower=[];upper=[]
    def objective(pairs,value,weight):
        row=len(target);scale=np.sqrt(weight)
        for c,v in pairs:rr.append(row);cc.append(c);vv.append(v*scale)
        target.append(value*scale)
    def constrain(pairs,lo,hi):
        row=len(lower)
        for c,v in pairs:ar.append(row);ac.append(c);av.append(v)
        lower.append(lo);upper.append(hi)
    def coeff(k,s):
        if k not in editable:return []
        ss=stations[k];j=int(np.clip(np.searchsorted(ss,s,side='right')-1,0,len(ss)-2))
        u=float(np.clip((s-ss[j])/max(ss[j+1]-ss[j],1e-9),0,1))
        return [(offset[k]+j,1-u),(offset[k]+j+1,u)]
    for k in keys:
        v=xyz[k];ss=stations[k];n=len(v);start=offset[k]
        prior_weight = settings.get('source_prior_weights', {}).get(k, 1.)
        for j in range(n):objective([(start+j,1)],0,max(length[k]/n,.1)*prior_weight)
        for j,ds in enumerate(np.diff(ss)):
            dz=v[j+1,2]-v[j,2];limit=max(settings['maximum_grade']*ds,abs(dz))
            constrain([(start+j,-1),(start+j+1,1)],-limit-dz,limit-dz)
            if ds>1e-6:objective([(start+j,-1),(start+j+1,1)],0,settings['slope_change_weight']/ds)
        # Native interval boundaries can repeat a source station. The zero-length
        # equality above retains both records; smooth across distinct stations.
        distinct=np.r_[0,np.flatnonzero(np.diff(ss)>1e-6)+1]
        for left,j,right in zip(distinct[:-2],distinct[1:-1],distinct[2:]):
            a,b=ss[j]-ss[left],ss[right]-ss[j]
            pairs=[(start+left,1/a),(start+j,-1/a-1/b),(start+right,1/b)]
            previous=(v[right,2]-v[j,2])/b-(v[j,2]-v[left,2])/a
            objective(pairs,-previous,settings.get('final_grade_change_weight',2000.))
            if settings.get('correction_grade_change_weight',0.):
                objective(pairs,0.,settings['correction_grade_change_weight'])
    for k,l in lanes.items():
        for t in l['successors']:
            if t not in lanes or not ({k,t}&editable):continue
            if np.linalg.norm(xyz[k][-1,:2]-xyz[t][0,:2])>.02:continue
            pairs=coeff(k,length[k])+[(i,-v)for i,v in coeff(t,0)]
            if pairs:constrain(pairs,0,0)
            a=stations[k][-1]-stations[k][-2];b=stations[t][1]
            if min(a,b)>1e-6:
                # Smooth longitudinal grade across source pieces and short connectors.
                slope=[]
                if k in editable:slope.extend([(offset[k]+len(xyz[k])-2,1/a),(offset[k]+len(xyz[k])-1,-1/a)])
                if t in editable:slope.extend([(offset[t],-1/b),(offset[t]+1,1/b)])
                previous=(xyz[t][1,2]-xyz[t][0,2])/b-(xyz[k][-1,2]-xyz[k][-2,2])/a
                if slope:
                    objective(slope,-previous,settings.get('final_grade_change_weight',2000.))
                    if settings.get('correction_grade_change_weight',0.):
                        objective(slope,0.,settings['correction_grade_change_weight'])
    for members in edges.values():
        members=[k for k in members if k in editable]
        if len(members)<2:continue
        reference=members[0]
        for k in members[1:]:
            for u in np.linspace(0,1,5):
                pairs=coeff(k,u*length[k])+[(i,-v)for i,v in coeff(reference,u*length[reference])]
                objective(pairs,0,20.)
                weight=settings.get('final_transverse_weight',0.)
                if weight:
                    difference=np.interp(u*length[k],stations[k],xyz[k][:,2])-np.interp(u*length[reference],stations[reference],xyz[reference][:,2])
                    objective(pairs,-difference,weight)
    unchanged_crossings=[]
    transverse=[]
    for row in carriageways:
        a,b=row['a'],row['b'];line=LineString(xyz[b][:,:2])
        start,end=row.get('a_station_interval_m',[0.,length[a]])
        sample_stations=np.unique(np.r_[stations[a],np.arange(start,end,2.),start,end])
        for sa in sample_stations:
            if sa<start or sa>end:continue
            point=np.array([np.interp(sa,stations[a],xyz[a][:,axis])for axis in (0,1)])
            sb=line.project(Point(point));other=np.asarray(line.interpolate(sb).coords[0])
            distance=float(np.linalg.norm(point-other))
            if distance>row['maximum_pair_distance_m']:continue
            difference=float(np.interp(sa,stations[a],xyz[a][:,2])-np.interp(sb,stations[b],xyz[b][:,2]))
            pairs=coeff(a,sa)+[(i,-v)for i,v in coeff(b,sb)]
            limit=row['maximum_crossfall']*distance
            if pairs:constrain(pairs,-limit-difference,limit-difference)
            transverse.append(dict(a=a,b=b,a_station_m=float(sa),b_station_m=float(sb),limit_m=limit))
    for row in crossings:
        sa=LineString(xyz[row['a']][:,:2]).project(Point(row['xy']));sb=LineString(xyz[row['b']][:,:2]).project(Point(row['xy']))
        order=row['level_order']
        pairs=[(i,v*order)for i,v in coeff(row['a'],sa)]+[(i,-v*order)for i,v in coeff(row['b'],sb)]
        if not pairs:
            deficit=row.get('minimum_separation_m',settings['road_surface_separation_m'])-row['ordered_clearance_m']
            # OSQP can leave residuals of tens of micrometres on fixed rows;
            # zero-coefficient constraints cannot adjust them.
            if deficit>1e-4:raise ValueError('Uneditable layer constraint needs review: '+str((row['a'],row['b'],deficit)))
            unchanged_crossings.append(dict(a=row['a'],b=row['b'],residual_m=max(0.,deficit)))
            continue
        constrain(pairs,row.get('minimum_separation_m',settings['road_surface_separation_m'])-row['ordered_clearance_m'],np.inf)
    fixed_height_review=[]
    for row in fixed_heights:
        k=row['source_lane_id']
        station=float(LineString(xyz[k][:,:2]).project(Point(row['xy'])))
        before=float(np.interp(station,stations[k],xyz[k][:,2]))
        minimum=float(row.get('minimum_z_m',-np.inf));maximum=float(row.get('maximum_z_m',np.inf))
        pairs=coeff(k,station)
        if pairs:
            constrain(pairs,minimum-before,maximum-before)
        elif max(minimum-before,before-maximum)>1e-4:
            raise ValueError('Uneditable fixed-height constraint needs review: '+str((k,station,before,minimum,maximum)))
        fixed_height_review.append(dict(row,station_m=station,before_z_m=before,editable=bool(pairs)))
    A=coo_matrix((vv,(rr,cc)),shape=(len(target),size)).tocsc()
    C=coo_matrix((av,(ar,ac)),shape=(len(lower),size)).tocsc()
    # Native interval records can repeat the same source station hundreds of
    # times. Share the correction variable at coincident stations, retaining
    # every original point and every objective/constraint row.
    tolerance = settings.get('coincident_station_tolerance_m', 0.)
    labels = []
    variables = 0
    for k in keys:
        last_station = None
        for station in stations[k]:
            if last_station is None or station - last_station > tolerance:
                variables += 1
                last_station = station
            labels.append(variables - 1)
    projection = coo_matrix((np.ones(size), (np.arange(size), labels)),
                            shape=(size, variables)).tocsc()
    A = (A @ projection).tocsc()
    C = (C @ projection).tocsc()
    solver=osqp.OSQP();solver.setup(P=(A.T@A).tocsc(),q=-A.T@np.asarray(target),A=C,l=np.array(lower),u=np.array(upper),
        eps_abs=1e-5,eps_rel=1e-5,max_iter=settings.get('solver_max_iterations',50000),polishing=True,verbose=False)
    solved=solver.solve()
    diagnostics = dict(status=solved.info.status, iterations=solved.info.iter,
                       primal_residual=solved.info.prim_res, dual_residual=solved.info.dual_res,
                       source_variables=size, solved_variables=variables,
                       coincident_station_tolerance_m=tolerance)
    print('LAYER_SOLVER', json.dumps(diagnostics), flush=True)
    if solved.info.status_val!=1:
        raise RuntimeError('Layer support fit: '+json.dumps(diagnostics))
    full_delta = projection @ solved.x
    changed=[]
    for k in keys:
        delta=full_delta[offset[k]:offset[k]+len(xyz[k])]
        if abs(delta).max()<1e-7:continue
        p=xyz[k].copy();p[:,2]+=delta
        line=LineString(p[:,:2])
        for side in ('left_boundary','right_boundary'):
            if side in lanes[k]:
                boundary=np.asarray(lanes[k][side],float)
                at=np.array([line.project(Point(v)) for v in boundary[:,:2]])
                boundary[:,2]+=np.interp(at,stations[k],delta);lanes[k][side]=boundary.tolist()
        lanes[k]['centerline']=p.tolist()
        lanes[k]['height_source']='Inferred source-layer clearance with local graph-continuous approaches; AV2 and outside heights retained'
        removed = invalidate_height_encoding(lanes[k])
        changed.append(dict(source_lane_id=k,maximum_height_change_m=float(abs(delta).max()),
                            invalidated_derived_height_fields=removed))
    measured=[]
    for row in crossings:
        heights=[]
        for side in ('a','b'):
            k=row[side];s=LineString(xyz[k][:,:2]).project(Point(row['xy']))
            heights.append(row.get('fixed_'+side+'_z_m',float(np.interp(s,stations[k],np.array(lanes[k]['centerline'])[:,2]))
                           +row.get('surface_offset_'+side+'_z_m',0.)))
        measured.append(dict(row,after_ordered_clearance_m=(heights[0]-heights[1])*row['level_order']))
    for row in transverse:
        values=[float(np.interp(row[side+'_station_m'],stations[row[side]],np.array(lanes[row[side]]['centerline'])[:,2]))for side in ('a','b')]
        row['after_height_difference_m']=abs(values[0]-values[1])
    for row in fixed_height_review:
        k=row['source_lane_id']
        after=float(np.interp(row['station_m'],stations[k],np.asarray(lanes[k]['centerline'])[:,2]))
        row.update(after_z_m=after,residual_m=max(0.,row.get('minimum_z_m',-np.inf)-after,
                   after-row.get('maximum_z_m',np.inf)))
    grades = []
    for k in keys:
        points = np.asarray(lanes[k]['centerline'])
        ds = np.linalg.norm(np.diff(points[:,:2], axis=0), axis=1)
        valid = ds > 1e-6
        grades.append(dict(source_lane_id=k, maximum_final_grade=float((abs(np.diff(points[:,2]))[valid]/ds[valid]).max(initial=0.))))
    report=dict(solver=solved.info.status,solver_diagnostics=diagnostics,settings=settings,variables=size,editable_sources=len(editable),changed_sources=changed,
        actual_profile_grades=grades,maximum_actual_grade=max(r['maximum_final_grade'] for r in grades),
        final_grade_bound_interpretation='Existing larger per-segment source grades are retained as feasible bounds; maximum_grade alone is not a verified final-grade claim.',
        same_carriageway_cross_sections=transverse,
        unchanged_crossings=unchanged_crossings,
        fixed_height_constraints=fixed_height_review,
        crossings=measured,minimum_after_separation_m=min((r['after_ordered_clearance_m'] for r in measured),default=None),
        maximum_height_change_m=max((r['maximum_height_change_m']for r in changed),default=0.),
        original_AV2_XYZ_and_all_XY_preserved=True,
        scope='Inferred source profile candidate. Native geometry, physical clearance, terrain openings, paint and actual driving must be updated and checked before use.')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('scene','crossings','conditions','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();read=lambda path:json.loads(path.read_text())
    scene,crossings,conditions=read(a.scene),read(a.crossings),read(a.conditions)
    selected=next(r for r in conditions['native_objects'] if r.get('native_construction',{}).get('kind')=='layered_road_support' and r['choice']=='enhance')
    report=fit(scene,crossings['crossings'],selected['native_construction']['settings'])
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'profile_review.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'scene.json').write_text(json.dumps(scene,separators=(',',':'))+'\n')
    print({k:v for k,v in report.items() if k not in ('crossings','changed_sources','same_carriageway_cross_sections','actual_profile_grades','settings','unchanged_crossings','fixed_height_constraints')},flush=True)


if __name__=='__main__':main()
