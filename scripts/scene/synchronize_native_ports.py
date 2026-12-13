"""Align neighboring lane boundaries at junctions."""
import argparse,json
from collections import defaultdict,deque
from copy import deepcopy
from pathlib import Path
import numpy as np
import networkx as nx
from shapely.geometry import LineString,Point
from map_generation.access_fusion import restore_partition_boundaries, source_edge_sections
from map_generation.road_builder import fit_lane,chord_station_to_arc,arc_station_to_chord
from scripts.scene.apply_access_corridor import slice_geometry


def synchronize(scene,mapping,junction_ids=None):
    scene = restore_partition_boundaries(scene)
    lanes={l['id']:l for l in scene['fusion_map']['lanes']}
    eligible={k:l for k,l in lanes.items() if l['source']=='av2' and not l.get('is_intersection') and l.get('lane_type')=='VEHICLE'}
    children=defaultdict(list)
    for key,lane in eligible.items():children[lane.get('source_parent_lane_id',key)].append(key)
    predecessors=defaultdict(list)
    for key,lane in lanes.items():
        for target in lane['successors']:predecessors[target].append(key)
    continuity=nx.Graph();continuity.add_nodes_from(eligible)
    for values in children.values():continuity.add_edges_from(zip(values,values[1:]))
    for key,lane in eligible.items():
        if len(lane['successors'])!=1:continue
        target=lane['successors'][0]
        if target in eligible and predecessors[target]==[key] and np.linalg.norm(np.asarray(lane['centerline'][-1])-eligible[target]['centerline'][0])<.02:
            continuity.add_edge(key,target)
    families={};continuations={}
    for component in nx.connected_components(continuity):
        parents={eligible[key].get('source_parent_lane_id',key)for key in component}
        for key in component:families[key]=parents
        for parent in parents:continuations[parent]=sorted(component)
    lines={k:LineString(np.asarray(l['centerline'])[:,:2]) for k,l in eligible.items()}
    cuts=defaultdict(list);relations=[];unresolved=[];geometries={}
    def geometry(key):
        if key not in geometries:geometries[key]=fit_lane(lanes[key],1.)[0]
        return geometries[key]
    groups=list(mapping['physical_junctions'])
    if junction_ids is None:
        owned={(key,end) for group in groups for name,end in [('incoming_lane_ids','end'),('outgoing_lane_ids','start')] for key in group[name]}
        def neighbor_component(value):
            return frozenset(continuations.get(value,[])) if value is not None else frozenset()
        for key,lane in lanes.items():
            if lane['source']!='av2' or len(lane['successors'])!=1:continue
            target=lane['successors'][0]
            if target not in lanes or lanes[target]['source']!='av2' or predecessors[target]!=[key]:continue
            if (key,'end') in owned or (target,'start') in owned:continue
            other=lanes[target]
            changed=lane.get('lane_type')!=other.get('lane_type') or any(
                neighbor_component(lane.get(side+'_neighbor'))!=neighbor_component(other.get(side+'_neighbor')) for side in ['left','right'])
            if changed and (key in eligible or target in eligible):
                groups.append(dict(id='source_section_event:'+key+'->'+target,incoming_lane_ids=[key],outgoing_lane_ids=[target]))
                owned.update([(key,'end'),(target,'start')])
        for key,lane in eligible.items():
            for endpoint,neighbors in [('start',predecessors[key]),('end',lane['successors'])]:
                if (key,endpoint) in owned or len(neighbors)!=1 or not neighbors[0].startswith('seam:'):continue
                other=neighbors[0]
                groups.append(dict(id='source_handoff:'+key+':'+endpoint,
                    incoming_lane_ids=[other] if endpoint=='start' else [key],
                    outgoing_lane_ids=[key] if endpoint=='start' else [other]))
    for group in groups:
        if junction_ids is not None and group['id'] not in junction_ids:continue
        original_ports=[(key,end) for name,end in [('incoming_lane_ids','end'),('outgoing_lane_ids','start')] for key in group[name] if key in eligible]
        own={key for key,_ in original_ports};seen=set()
        for anchor,endpoint in original_ports:
            xyz=np.asarray(lanes[anchor]['centerline'],dtype=float);origin=xyz[-1 if endpoint=='end' else 0,:2]
            direction=xyz[-1,:2]-xyz[-2,:2] if endpoint=='end' else xyz[1,:2]-xyz[0,:2]
            direction/=np.linalg.norm(direction);normal=np.array([-direction[1],direction[0]])
            plane=LineString([origin-30*normal,origin+30*normal]);queue=deque([anchor])
            while queue:
                key=queue.popleft();lane=lanes[key]
                for side,opposite in [('left','right'),('right','left')]:
                    parent=lane.get(side+'_neighbor')
                    if not parent:continue
                    candidates=[target for target in continuations.get(parent,[]) if lanes[target].get(opposite+'_neighbor') in families[key]]
                    if not candidates:continue
                    if any(target in own for target in candidates):continue
                    hits=[]
                    for target in candidates:
                        hit=lines[target].intersection(plane)
                        if hit.is_empty:continue
                        parts=[hit] if hit.geom_type=='Point' else [p for p in hit.geoms if p.geom_type=='Point']
                        for point in parts:
                            station=lines[target].project(point)
                            before=np.asarray(lines[target].interpolate(max(0,station-1)).coords[0]);after=np.asarray(lines[target].interpolate(min(lines[target].length,station+1)).coords[0]);tangent=after-before
                            if tangent @ direction/np.linalg.norm(tangent)>.98:hits.append((point.distance(Point(origin)),target,station))
                    cap_match=None
                    if not hits and key==anchor:
                        cap=np.asarray(lane[side+'_boundary'][-1 if endpoint=='end' else 0])
                        matches=[target for target in candidates if np.linalg.norm(cap-np.asarray(lanes[target][opposite+'_boundary'][-1 if endpoint=='end' else 0]))<.02]
                        if len(matches)==1:cap_match=matches[0]
                    if not hits and cap_match is None:
                        unresolved.append(dict(junction_id=group['id'],anchor=anchor,endpoint=endpoint,source_lane=key,side=side,source_neighbor=parent,reason='No shared normal crossing inside supplied reciprocal neighbor pieces'))
                        continue
                    if cap_match is not None:
                        target=cap_match;station=0. if endpoint=='start' else lines[target].length
                    else:_,target,station=min(hits)
                    visit=(target,round(station,4))
                    if visit in seen:continue
                    seen.add(visit);queue.append(target)
                    if target in own:continue
                    length=lines[target].length
                    if station<.05:binding=dict(source_lane=target,endpoint='start')
                    elif length-station<.05:binding=dict(source_lane=target,endpoint='end')
                    else:
                        arc=chord_station_to_arc(lanes[target],geometry(target),station)
                        near=next((s for s in cuts[target] if abs(s-arc)<.01),None)
                        if near is None:cuts[target].append(arc)
                        else:arc=near
                        binding=dict(source_lane=target,cut_s_m=arc)
                    if 'endpoint' in binding:
                        connected=predecessors[target] if binding['endpoint']=='start' else lanes[target]['successors']
                        if not connected:
                            unresolved.append(dict(junction_id=group['id'],anchor=anchor,endpoint=endpoint,
                                source_lane=key,side=side,source_neighbor=target,
                                reason='Observed open lane endpoint has no longitudinal source edge; requires an open lane section'))
                            continue
                    relations.append(dict(source_junction_id=group['id'],anchor=dict(source_lane=anchor,endpoint=endpoint),neighbor=binding,
                        evidence=dict(from_source_lane=key,side=side,to_source_lane=target,normal_origin_xy_m=origin.tolist(),normal_direction_xy=normal.tolist(),
                            endpoint_evidence='Coincident observed shared-boundary caps' if cap_match is not None else 'Shared reference normal',
                            neighbor_continuation_used=target not in children.get(parent,[]),
                            native_transition_only=isinstance(group['id'],str))))
    output=dict(scene);output['fusion_map']=dict(scene['fusion_map']);parts={};records=[]
    for key,lane in lanes.items():
        if key not in cuts:records.append(lane);parts[key]=[key];continue
        g=geometry(key);stations=[0.,*sorted(cuts[key]),g.length];ids=[key]+[key+':native_part:'+str(i) for i in range(1,len(stations)-1)]
        parts[key]=ids
        for i,(start,end) in enumerate(zip(stations,stations[1:])):
            coefficients,points=slice_geometry(g,start,end);item=deepcopy(lane)
            lo,hi=(arc_station_to_chord(lane,g,s) for s in (start,end))
            offset=lane.get('source_parent_interval_m',[0])[0]
            item.update(source_edge_sections(lane,lo,hi))
            item.update(id=ids[i],centerline=points.tolist(),parametric_xy_segments=coefficients,
                parametric_elevation_rows=[list(v)for v in g.elevation_rows(start,end,0.)],
                end_widths_m=[float(g.width(start)),float(g.width(end))],
                source_parent_lane_id=lane.get('source_parent_lane_id',key),
                source_parent_interval_m=[offset+lo,offset+hi],
                native_source_interval=dict(source_lane_id=key,start_m=start,end_m=end),
                successors=[ids[i+1]] if i+1<len(ids) else list(lane['successors']))
            item.pop('boundary_shape',None);records.append(item)
    output['fusion_map']['lanes']=records
    def port(value):
        key=value['source_lane'];ids=parts[key]
        if 'cut_s_m' in value:
            index=sorted(cuts[key]).index(value['cut_s_m']);return [ids[index],'end']
        return [ids[0 if value['endpoint']=='start' else -1],value['endpoint']]
    bindings=[]
    for relation in relations:
        bindings.append(dict(ports=[port(relation['anchor']),port(relation['neighbor'])],
            source_junction_id=relation['source_junction_id'],evidence=relation['evidence']))
    output['native_compilation']=dict(deepcopy(scene.get('native_compilation',{})),source_map_id=scene['map_id'],junction_port_groups=bindings,
        source_intervals=[dict(source_lane_id=k,part_ids=parts[k],cut_stations_m=sorted(v)) for k,v in sorted(cuts.items())],
        source_av2_records_unchanged=output['lanes']==scene['lanes'],
        method='Source reciprocal adjacency propagates real junction cuts across parallel lanes. Exact fitted source subcurves retain all longitudinal successors; no cross-lane turn is added.')
    report=dict(source_lanes=len(lanes),compiler_lanes=len(records),split_source_lanes=len(cuts),split_count=sum(len(v) for v in cuts.values()),
        coupled_port_pairs=len(bindings),unresolved=unresolved,source_intervals=output['native_compilation']['source_intervals'],
        source_av2_records_unchanged=output['native_compilation']['source_av2_records_unchanged'])
    return output,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['scene','roads','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--junction',type=int,action='append')
    a=p.parse_args();scene,report=synchronize(json.loads(a.scene.read_text()),json.loads((a.roads/'road_lane_ids.json').read_text()),a.junction)
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'scene.json').write_text(json.dumps(scene,separators=(',',':'))+'\n');(a.output/'review.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='source_intervals'},flush=True)


if __name__=='__main__':main()
