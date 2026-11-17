"""Align selected native elevation intervals to measured physical support.

Retain the existing polynomial profile outside the selected intervals.
"""
import argparse,json,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np
from lxml import etree
from scripts.scene.revise_native_heights import retained_profile_interval

def support_change_intervals(samples, changed_keys, road_lengths):
    """Propose road intervals from contiguous changes within each lane.

    ``changed_keys`` contains (road_id, lane_id, s_m) sample identities.
    Extend each changed run to its nearest unchanged neighbours, then merge
    intervals across lanes to match the road's shared elevation profile.
    """
    changed_keys = set(changed_keys)
    changed_roads = {key[0] for key in changed_keys}
    lanes = defaultdict(list)
    for row in samples:
        if row['road_id'] in changed_roads:
            lanes[(row['road_id'], row['lane_id'])].append(row)
    road_ranges = defaultdict(list)
    for (road_id, lane_id), rows in sorted(lanes.items()):
        rows = sorted(rows, key=lambda row: row['s_m'])
        changed = [i for i, row in enumerate(rows)
                   if (road_id, lane_id, row['s_m']) in changed_keys]
        if not changed:
            continue
        groups = np.split(changed, np.flatnonzero(np.diff(changed) > 1) + 1)
        length = road_lengths[road_id]
        for group in groups:
            low = float(rows[max(0, int(group[0]) - 1)]['s_m'])
            high = float(rows[min(len(rows) - 1, int(group[-1]) + 1)]['s_m'])
            if low < .001:
                low = 0.
            if length - high < .001:
                high = length
            if high > low:
                road_ranges[road_id].append((low, high))
    intervals = []
    for road_id, ranges in sorted(road_ranges.items()):
        merged = []
        for low, high in sorted(ranges):
            if merged and low <= merged[-1][1] + 1e-8:
                merged[-1][1] = max(merged[-1][1], high)
            else:
                merged.append([low, high])
        intervals.extend(dict(road_id=road_id, start_m=low, end_m=high,
                              boundary_blend_m=0.) for low, high in merged)
    return intervals

def evaluate(rows,stations):
    rows=np.asarray(rows,float);stations=np.asarray(stations,float)
    indices=np.maximum(0,np.searchsorted(rows[:,0],stations,side='right')-1)
    r=rows[indices];t=stations-r[:,0]
    return r[:,1]+t*(r[:,2]+t*(r[:,3]+t*r[:,4]))

def replace_intervals(original,length,specs,samples,settings):
    result=[];reviews=[];cursor=0.
    for spec in sorted(specs,key=lambda r:r['start_m']):
        low,high=float(spec['start_m']),float(spec['end_m'])
        assert 0<=low<high<=length and low>=cursor
        if low>cursor:result.extend(retained_profile_interval(original,cursor,low))
        rows=[r for r in samples if low-1e-4<=r['s_m']<=high+1e-4]
        assert rows,'Selected interval has no physical samples'
        unresolved=[r for r in rows if r.get('surface_z_m') is None or
            (r['selection']!='source_owner' and r['candidate_z_spread_m']>settings['unowned_candidate_agreement_m'])]
        if unresolved:raise ValueError('Unresolved physical ownership in selected interval: '+str(unresolved[:2]))
        lanes=defaultdict(list)
        for row in rows:lanes[row['lane_id']].append(row)
        grid=np.linspace(low,high,max(2,int(np.ceil((high-low)/settings['station_spacing_m']))+1))
        grid=np.unique(np.r_[grid,[r['s_m'] for r in rows if low<r['s_m']<high]])
        floors=[]
        for lane,values in sorted(lanes.items()):
            values=sorted(values,key=lambda r:r['s_m'])
            floors.append(np.interp(grid,[r['s_m']for r in values],[r['surface_z_m']for r in values]))
        floors=np.asarray(floors);target=(floors.min(0)+floors.max(0))/2
        previous=evaluate(original,grid);weight=np.ones(len(grid))
        blend=float(spec.get('boundary_blend_m',0.))
        if low>0:
            if blend:weight=np.minimum(weight,np.clip((grid-low)/blend,0,1))
            else:weight[0]=0.
        if high<length:
            if blend:weight=np.minimum(weight,np.clip((high-grid)/blend,0,1))
            else:weight[-1]=0.
        target=previous+(target-previous)*weight
        slope=np.diff(target)/np.diff(grid)
        profile=np.c_[grid[:-1],target[:-1],slope,np.zeros((len(slope),2))]
        result.extend(profile.tolist());cursor=high
        residual=[r['surface_z_m']-float(np.interp(r['s_m'],grid,target)) for r in rows]
        reviews.append(dict(start_m=low,end_m=high,samples=len(rows),lane_ids=sorted(lanes),
            source_owned_samples=sum(r['selection']=='source_owner' for r in rows),
            single_floor_samples=sum(r['selection']!='source_owner' for r in rows),
            maximum_reference_change_m=float(abs(target-previous).max()),
            maximum_physical_residual_m=float(np.max(np.abs(residual))),
            maximum_transverse_spread_m=float(np.ptp(floors,axis=0).max()),
            maximum_encoded_grade=float(abs(slope).max()),boundary_blend_m=blend))
    if cursor<length:result.extend(retained_profile_interval(original,cursor,length))
    outside=np.linspace(0,length,1001)
    mask=np.ones(len(outside),bool)
    for s in specs:mask&=(outside<s['start_m'])|(outside>s['end_m'])
    error=abs(evaluate(original,outside[mask])-evaluate(result,outside[mask]))
    return result,reviews,dict(outside_evaluation_samples=int(mask.sum()),
        maximum_outside_polynomial_difference_m=float(error.max(initial=0.)))

def align(xodr,mapping,samples_file,conditions_file,output):
    condition=json.loads(conditions_file.read_text());settings=condition['native_height_alignment']
    specs=defaultdict(list)
    for s in settings['intervals']:specs[int(s['road_id'])].append(s)
    samples=defaultdict(list)
    for row in json.loads(samples_file.read_text()):samples[int(row['road_id'])].append(row)
    profiles={};reviews=[];nonheight={}
    for _,road in etree.iterparse(str(xodr),events=('end',),tag='road',huge_tree=True):
        rid=int(road.get('id'))
        if rid in specs:
            original=[[float(e.get(k))for k in ('s','a','b','c','d')]for e in road.find('elevationProfile')]
            length=float(road.get('length'))
            profile,detail,preservation=replace_intervals(original,length,specs[rid],samples[rid],settings)
            profiles[rid]=profile
            nonheight[rid]=[etree.tostring(e)for e in road if e.tag!='elevationProfile']
            reviews.append(dict(road_id=rid,length_m=length,intervals=detail,**preservation))
        road.clear()
        while road.getprevious()is not None:del road.getparent()[0]
    assert set(profiles)==set(specs)
    output.mkdir(parents=True,exist_ok=True)
    iterator=etree.iterparse(str(xodr),events=('start','end'),huge_tree=True);_,root=next(iterator)
    written=set()
    with etree.xmlfile(str(output/'roads.xodr'),encoding='utf-8')as writer:
        writer.write_declaration()
        with writer.element(root.tag,root.attrib):
            for event,e in iterator:
                if event!='end' or e.getparent()is not root:continue
                if e.tag=='road' and int(e.get('id'))in profiles:
                    rid=int(e.get('id'));profile=e.find('elevationProfile')
                    for child in list(profile):profile.remove(child)
                    for row in profiles[rid]:etree.SubElement(profile,'elevation',dict(zip(('s','a','b','c','d'),map(str,row))))
                    assert nonheight[rid]==[etree.tostring(child)for child in e if child.tag!='elevationProfile']
                    written.add(rid)
                writer.write(e);e.clear()
                while e.getprevious()is not None:del root[0]
    assert written==set(specs);shutil.copyfile(mapping,output/'road_lane_ids.json')
    report=dict(input_xodr=str(xodr),mapping=str(mapping),samples=str(samples_file),
        conditions=str(conditions_file),changed_roads=reviews,changed_native_roads=len(reviews),
        selected_non_elevation_children_exact=True,unselected_road_elements_written_unchanged=True,
        source_mapping_copied_exact=True,physical_geometry_modified=False,
        scope=__doc__,native_runtime_validation_pending=True)
    (output/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['xodr','mapping','samples','conditions','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();align(a.xodr,a.mapping,a.samples,a.conditions,a.output)
if __name__=='__main__':main()
