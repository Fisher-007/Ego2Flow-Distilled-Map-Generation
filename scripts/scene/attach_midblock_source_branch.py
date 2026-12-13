"""Connect a driveway to a road between junctions."""
import argparse
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET
import orjson,numpy as np
from scenariogeneration import xodr
from map_generation.access_fusion import restore_partition_boundaries, source_edge_sections
from map_generation.fusion import station_xyz,tangent,seam_geometry
from map_generation.road_builder import arc_station_to_chord,fit_lane,make_road
from map_generation.native_road_partition import expose_native_entry
from scripts.scene.apply_access_corridor import slice_geometry


def split_source(scene,mapping,key,station):
    normalized = restore_partition_boundaries(scene)['fusion_map']['lanes']
    lanes={l['id']:l for l in normalized};original=lanes[key];child=key+':branch_part:1'
    if child in lanes:raise ValueError('Review the next source partition separately')
    geometry=fit_lane(original,1.)[0];length=geometry.length;parts=[]
    for name,a,b in [(key,0.,station),(child,station,length)]:
        coefficients,points=slice_geometry(geometry,a,b)
        lo,hi=(arc_station_to_chord(original,geometry,s) for s in (a,b))
        offset=original.get('source_parent_interval_m',[0])[0]
        lane=deepcopy(original);lane.update(id=name,centerline=points.tolist(),parametric_xy_segments=coefficients,
            end_widths_m=[geometry.width(a),geometry.width(b)],source_parent_lane_id=original.get('source_parent_lane_id',key),
            source_parent_interval_m=[offset+lo,offset+hi],native_source_interval=dict(source_lane_id=key,start_m=a,end_m=b))
        lane.pop('boundary_shape',None)
        lane.update(source_edge_sections(original,lo,hi))
        parts.append(lane)
    parts[0]['successors']=[child]
    scene['fusion_map']['lanes']=[part for lane in normalized for part in (parts if lane['id']==key else [lane])]
    kept=[];shifted=[]
    for span in mapping['lane_to_road_intervals'][key]:
        if span['source_s_end_m']<=station+1e-7:kept.append(span);continue
        if span['source_s_start_m']<station-1e-7:raise ValueError('Native partition must expose the source cut first')
        moved=dict(span,source_s_start_m=span['source_s_start_m']-station,source_s_end_m=span['source_s_end_m']-station)
        if 'source_stations_m'in span:moved['source_stations_m']=[s-station for s in span['source_stations_m']]
        shifted.append(moved)
    mapping['lane_to_road_intervals'][key]=kept;mapping['lane_to_road_intervals'][child]=shifted
    def rename(value):
        if isinstance(value,str):return child if value==key else value
        if isinstance(value,list):return [rename(v)for v in value]
        if isinstance(value,dict):return {k:rename(v)for k,v in value.items()}
        return value
    for rid in {s['road_id']for s in shifted}:
        meta=mapping['roads'][str(rid)];revised=rename(meta)
        if 'source_intervals'in meta:revised['source_intervals']=[(child,a-station,b-station)if source==key else(source,a,b)for source,a,b in meta['source_intervals']]
        mapping['roads'][str(rid)]=revised
    mapping.setdefault('source_station_partitions',[]).append(dict(source_lane_id=key,new_lane_id=child,cut_source_s_m=station))
    return child


def attach(scene,root,mapping,candidate,partition_review):
    if not partition_review['passed']:raise ValueError('Review native partition geometry first')
    lanes={l['id']:l for l in scene['fusion_map']['lanes']};a=lanes[candidate['coarse_lane_id']];fine=lanes[candidate['fine_lane_id']]
    first=max((s for s in mapping['lane_to_road_intervals'][a['id']]if s['junction_id']is None),key=lambda s:s['source_s_end_m'])
    elements={int(r.get('id')):r for r in root.findall('road')};link=elements[first['road_id']].find('link/successor')
    if link.get('elementType')!='junction':raise ValueError('Expected the existing source driveway junction')
    junction_id=int(link.get('elementId'));split=expose_native_entry(root,mapping,partition_review['source_road_id'],partition_review['cuts_native_m'],junction_id)
    station=partition_review['source_split_s_m'];target=station_xyz(fine['centerline'],station);direction=station_xyz(fine['centerline'],station+.1)-station_xyz(fine['centerline'],station-.1);direction/=np.linalg.norm(direction[:2])
    points=seam_geometry(np.asarray(a['centerline'][-1]),target,tangent(a['centerline'],True),direction)
    child=split_source(scene,mapping,fine['id'],station);key=candidate['seam_id']
    seam=dict(id=key,source='source_path_access_transition',internal=False,centerline=points,width_m=min(a['width_m'],fine['width_m']),end_widths_m=[a['width_m'],fine['width_m']],speed_mps=min(a['speed_mps'],fine['speed_mps']),allowed_classes=candidate['permissions'],successors=[child])
    a['successors'].append(key);scene['fusion_map']['lanes'].append(seam)
    geometries={a['id']:fit_lane(a,1.)[0],key:fit_lane(seam,1.)[0]};pieces=[(a['id'],first['source_s_end_m'],geometries[a['id']].length),(key,0.,geometries[key].length)]
    rid=max(int(r.get('id'))for r in root.findall('road'))+1;tail=split['parts'][-1]['road_id'];target_lane=partition_review['target_lane'];road=make_road(rid,pieces,geometries,seam['allowed_classes'],seam['speed_mps'],junction_id)
    road.add_predecessor(xodr.ElementType.road,first['road_id'],xodr.ContactPoint.end);road.add_successor(xodr.ElementType.road,tail,xodr.ContactPoint.start)
    road.lanes.lanesections[0].rightlanes[0].add_link('predecessor',first['lane_id']).add_link('successor',target_lane)
    root.insert(next(i for i,e in enumerate(root)if e.tag=='junction'),road.get_element());junction=next(j for j in root.findall('junction')if int(j.get('id'))==junction_id)
    connection=ET.SubElement(junction,'connection',id=str(len(junction.findall('connection'))),incomingRoad=str(first['road_id']),connectingRoad=str(rid),contactPoint='start');ET.SubElement(connection,'laneLink',**{'from':str(first['lane_id']),'to':'-1'})
    mapping['lane_to_road_intervals'][key]=[];cursor=0.
    for source,low,high in pieces:
        mapping['lane_to_road_intervals'][source].append(dict(road_id=rid,lane_id=-1,section_id=0,road_s_start_m=cursor,road_s_end_m=cursor+high-low,source_s_start_m=low,source_s_end_m=high,junction_id=junction_id));cursor+=high-low
    mapping['roads'][str(rid)]=dict(kind='movement',from_lane_id=a['id'],to_lane_id=child,source_lane_path=[a['id'],key,child],source_intervals=pieces,allowed_classes=seam['allowed_classes'],speed_mps=seam['speed_mps'],junction_id=junction_id)
    mapping['key_to_road_id'].update({key:rid,child:tail})
    group=next(g for g in mapping['physical_junctions']if g['id']==junction_id);group['movement_road_ids'].append(rid);group['source_lane_ids'].append(key);group['outgoing_lane_ids'].append(child)
    review=dict(candidate=candidate,partition=split,source_fine_partition=dict(original=fine['id'],child=child,station_m=station),added_movement=dict(road_id=rid,from_road=first['road_id'],to_road=tail,target_lane=target_lane,length_m=cursor),seam=seam,status='Native candidate; topology, physical support and driving review pending')
    scene['fusion_map'].setdefault('source_branch_reviews',[]).append(dict(review=dict(port=candidate,reason=candidate['reason']),native_review=review))
    return review


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['scene','navigation','candidate','partition-review','output']:parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();read=lambda f:orjson.loads(f.read_bytes());scene=read(args.scene);mapping=read(args.navigation/'road_lane_ids.json');tree=ET.parse(args.navigation/'roads.xodr')
    review=attach(scene,tree.getroot(),mapping,read(args.candidate),read(args.partition_review));args.output.mkdir(exist_ok=True)
    tree.write(args.output/'roads.xodr',encoding='utf-8',xml_declaration=True)
    for name,data in [('scene.json',scene),('road_lane_ids.json',mapping),('review.json',review)]:(args.output/name).write_bytes(orjson.dumps(data,option=orjson.OPT_SERIALIZE_NUMPY))
    print({k:v for k,v in review.items()if k!='seam'},flush=True)


if __name__=='__main__':main()
