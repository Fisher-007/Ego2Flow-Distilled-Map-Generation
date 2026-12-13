"""Split a native road at an observed access point."""
from copy import deepcopy
import numpy as np
import xml.etree.ElementTree as ET


def restrict_records(parent, tag, low, high, station='s', polynomial=False):
    records=sorted(parent.findall(tag),key=lambda x:float(x.get(station)))
    if not records:return
    active=max(float(r.get(station))for r in records if float(r.get(station))<=low+1e-9)
    for record in records:
        parent.remove(record)
        s=float(record.get(station))
        if s<active-1e-9 or s>=high-1e-9:continue
        origin=max(low,s);delta=origin-s;new=deepcopy(record)
        new.set(station,format(origin-low,'.17g'))
        if polynomial:
            a,b,c,d=(float(record.get(k,'0'))for k in ('a','b','c','d'))
            values=(a+delta*(b+delta*(c+delta*d)),b+delta*(2*c+3*delta*d),c+3*delta*d,d)
            for key,value in zip(('a','b','c','d'),values):new.set(key,format(value,'.17g'))
        parent.append(new)


def slice_native_road(road, low, high, road_id):
    geometries=road.findall('planView/geometry');length=float(road.get('length'))
    boundaries=[float(g.get('s'))for g in geometries]+[length]
    if any(min(abs(value-boundary)for boundary in boundaries)>1e-7 for value in (low,high)):
        raise ValueError('Native partition must use existing geometry boundaries')
    if not 0<=low<high<=length+1e-7:raise ValueError('Invalid native partition interval')
    result=deepcopy(road);result.set('id',str(road_id));result.set('length',format(high-low,'.17g'))
    view=result.find('planView')
    for geometry in list(view):
        s=float(geometry.get('s'))
        if s<low-1e-7 or s>=high-1e-7:view.remove(geometry)
        else:geometry.set('s',format(s-low,'.17g'))
    restrict_records(result,'type',low,high)
    for container,tag in [('elevationProfile','elevation'),('lateralProfile','superelevation')]:
        parent=result.find(container)
        if parent is not None:restrict_records(parent,tag,low,high,polynomial=True)
    lanes=result.find('lanes');sections=lanes.findall('laneSection')
    if len(sections)!=1 or float(sections[0].get('s'))!=0.:
        raise ValueError('Use one continuous native lane section for this access partition')
    restrict_records(lanes,'laneOffset',low,high,polynomial=True)
    for lane in sections[0].findall('./*/lane'):
        for tag in ['width','border']:restrict_records(lane,tag,low,high,'sOffset',True)
        for tag in ['roadMark','speed','access','height','rule','material']:restrict_records(lane,tag,low,high,'sOffset')
    signals=result.find('signals')
    if signals is not None:
        for signal in list(signals):
            s=float(signal.get('s'))
            if s<low or (s>=high and high<length):signals.remove(signal)
            else:signal.set('s',format(s-low,'.17g'))
    return result


def expose_native_entry(root, mapping, road_id, cuts, junction_id):
    roads={int(r.get('id')):r for r in root.findall('road')};road=roads[road_id]
    length=float(road.get('length'));middle=max(roads)+1;tail=middle+1
    intervals=[(road_id,0.,cuts[0]),(middle,cuts[0],cuts[1]),(tail,cuts[1],length)]
    parts=[slice_native_road(road,a,b,rid)for rid,a,b in intervals]
    lane_ids=[int(l.get('id'))for l in road.findall('lanes/laneSection/right/lane')]
    def road_link(part,side,kind,ident,contact=None):
        link=part.find('link/'+side)
        if link is None:link=ET.SubElement(part.find('link'),side)
        link.attrib.clear();link.attrib.update(elementType=kind,elementId=str(ident))
        if contact:link.set('contactPoint',contact)
    road_link(parts[0],'successor','junction',junction_id)
    parts[1].set('junction',str(junction_id));road_link(parts[1],'predecessor','road',road_id,'end');road_link(parts[1],'successor','road',tail,'start')
    road_link(parts[2],'predecessor','junction',junction_id)
    for i,part in enumerate(parts):
        for lane in part.findall('lanes/laneSection/right/lane'):
            links=lane.find('link')
            if links is None:links=ET.SubElement(lane,'link')
            for side in (['successor']if i==0 else ['predecessor']if i==2 else ['predecessor','successor']):
                old=links.find(side)
                if old is not None:links.remove(old)
                if i==1:ET.SubElement(links,side,id=lane.get('id'))
    position=list(root).index(road);root.remove(road)
    for i,part in enumerate(parts):root.insert(position+i,part)
    for other in root.findall('road'):
        if int(other.get('id'))==middle:continue
        link=other.find('link/predecessor')
        if link is not None and link.get('elementType')=='road'and link.get('elementId')==str(road_id):link.set('elementId',str(tail))
    for connection in root.findall('junction/connection'):
        if connection.get('incomingRoad')==str(road_id):connection.set('incomingRoad',str(tail))
    junction=next(j for j in root.findall('junction')if int(j.get('id'))==junction_id)
    connection=ET.SubElement(junction,'connection',id=str(len(junction.findall('connection'))),incomingRoad=str(road_id),connectingRoad=str(middle),contactPoint='start')
    for lane in lane_ids:ET.SubElement(connection,'laneLink',**{'from':str(lane),'to':str(lane)})
    original=deepcopy(mapping['roads'][str(road_id)])
    for rid,a,b in intervals:
        meta=deepcopy(original);meta['native_partition']=dict(original_road_id=road_id,original_interval_m=[a,b]);meta['junction_id']=junction_id if rid==middle else None
        for lane in meta.get('native_lanes',[]):lane['road_id']=rid
        mapping['roads'][str(rid)]=meta
    for key,spans in mapping['lane_to_road_intervals'].items():
        changed=[]
        for span in spans:
            if span['road_id']!=road_id:changed.append(span);continue
            stations=np.asarray(span.get('road_stations_m',[span['road_s_start_m'],span['road_s_end_m']]))
            source=np.asarray(span.get('source_stations_m',[span['source_s_start_m'],span['source_s_end_m']]))
            for rid,a,b in intervals:
                lo,hi=max(a,span['road_s_start_m']),min(b,span['road_s_end_m'])
                if hi<=lo:continue
                selected=np.unique(np.r_[lo,stations[(stations>lo)&(stations<hi)],hi]);values=np.interp(selected,stations,source)
                changed.append(dict(span,road_id=rid,road_s_start_m=lo-a,road_s_end_m=hi-a,source_s_start_m=float(values[0]),source_s_end_m=float(values[-1]),road_stations_m=(selected-a).tolist(),source_stations_m=values.tolist(),junction_id=junction_id if rid==middle else None))
        mapping['lane_to_road_intervals'][key]=changed
    for group in mapping['physical_junctions']:
        if group['id']==junction_id:
            group['movement_road_ids'].append(middle)
            group['source_lane_ids']=sorted(set(group['source_lane_ids'])|set(original['source_lane_ids']))
    for group in mapping['grouped_sections']:
        if any(l['road_id']==road_id for l in group['source_lanes']):
            group['native_sections']=[dict(road_id=rid,start_m=a,end_m=b)for rid,a,b in intervals]
    record=dict(source_road_id=road_id,parts=[dict(road_id=rid,start_m=a,end_m=b)for rid,a,b in intervals],junction_id=junction_id,lane_ids=lane_ids)
    mapping.setdefault('source_access_partitions',[]).append(record)
    return record
