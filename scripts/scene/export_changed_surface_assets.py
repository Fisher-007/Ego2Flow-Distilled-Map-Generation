"""Compare two Blender scenes and export the changed surface tiles."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np


def array_values(collection, field, width=1, dtype=np.float32):
    values=np.empty(len(collection)*width,dtype=dtype)
    collection.foreach_get(field,values)
    return values


def snapshot(obj):
    mesh=obj.data
    arrays=dict(vertices=array_values(mesh.vertices,'co',3),
        loops=array_values(mesh.loops,'vertex_index',dtype=np.int32),
        face_sizes=array_values(mesh.polygons,'loop_total',dtype=np.int32),
        face_materials=array_values(mesh.polygons,'material_index',dtype=np.int32),
        smooth_faces=array_values(mesh.polygons,'use_smooth',dtype=np.bool_))
    for uv in mesh.uv_layers:arrays['uv:'+uv.name]=array_values(uv.data,'uv',2)
    return dict(arrays=arrays,matrix=[list(row)for row in obj.matrix_world],
        materials=[m.name if m else None for m in mesh.materials])


def equal_geometry(a,b):
    return a['matrix']==b['matrix'] and a['materials']==b['materials'] and a['arrays'].keys()==b['arrays'].keys() and all(np.array_equal(a['arrays'][k],b['arrays'][k])for k in a['arrays'])


def tile_rows(manifest):
    counts=defaultdict(int);result={}
    for row in manifest['objects']:
        base=(row['kind'],tuple(row['surface_tile_cell_xy']))
        key=base+(counts[base],);counts[base]+=1;result[key]=row
    return result


def main():
    import bpy
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['previous-assets','assets','previous-import','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.output.mkdir(parents=True,exist_ok=True)
    read=lambda path:json.loads(path.read_text())
    previous,current,installed=read(a.previous_assets),read(a.assets),read(a.previous_import)
    old_rows,new_rows=tile_rows(previous),tile_rows(current)
    visible={r['new_mesh'].rsplit('/',1)[-1].split('.')[0]:r for r in installed['surfaces']}
    bpy.ops.wm.open_mainfile(filepath=str(Path(previous['blend']).resolve()))
    old={key:snapshot(bpy.data.objects[row['name']])for key,row in old_rows.items()}
    bpy.ops.wm.open_mainfile(filepath=str(Path(current['blend']).resolve()))
    objects={key:bpy.data.objects[row['name']]for key,row in new_rows.items()}
    retained=[];changed=[];replacements=[];renaming=[];selected=[]
    next_id={kind:1+max([int(r['name'].rsplit('_',1)[-1])for r in previous['objects']if r['kind']==kind],default=-1)for kind in current['surface_kinds']}
    for obj in objects.values():obj.name='candidate_'+obj.name
    for key,row in new_rows.items():
        prior=old_rows.get(key);obj=objects[key]
        profile=row.get('collision_profile')
        old_binding=visible.get('map_assets_'+prior['name'],{}) if prior else {}
        same_profile=profile is None or profile==old_binding.get('component_collision_profile')
        if prior is not None and same_profile and equal_geometry(old[key],snapshot(obj)):
            retained.append(dict(previous=prior['name'],current=row['name'],tile=list(key[1]),kind=key[0],geometry_and_placement_exact=True))
            continue
        entry=deepcopy(row)
        if prior is not None:
            entry['name']=prior['name'];native='map_assets_'+prior['name']
            if native in visible:replacements.append(native)
        else:
            entry['name']=entry['kind']+'_'+str(next_id[entry['kind']]);next_id[entry['kind']]+=1
        obj.name=entry['name'];selected.append(obj);changed.append(entry)
        renaming.append(dict(current=row['name'],native_name=entry['name'],previous=prior['name']if prior else None,kind=entry['kind'],tile=list(key[1])))
    removed=[row for key,row in old_rows.items()if key not in new_rows]
    replacements.extend('map_assets_'+r['name']for r in removed if 'map_assets_'+r['name']in visible)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in selected:
        obj.select_set(True);obj.location=(0.,0.,0.)
    fbx=a.output/'map_assets.fbx'
    bpy.ops.export_scene.fbx(filepath=str(fbx.resolve()),use_selection=True,object_types={'MESH'},**current['fbx_settings'])
    report=dict(previous_assets=str(a.previous_assets.resolve()),current_assets=str(a.assets.resolve()),previous_import=str(a.previous_import.resolve()),
        retained_exact_tiles=retained,changed_tiles=renaming,removed_tiles=[r['name']for r in removed],
        replace_surface_names=sorted(set(replacements)),retained_count=len(retained),changed_count=len(changed),removed_count=len(removed),
        comparison='Exact comparison of vertices, loop topology, face materials, smoothing, UV coordinates, material '
                   'names, and world transforms.',
        scope='Replace changed surface tiles and reuse matching native assets. Check collision after importing and reopening the map.')
    (a.output/'selection_review.json').write_text(json.dumps(report,indent=2)+'\n')
    manifest=dict(current,fbx=str(fbx.resolve()),objects=changed,replace_surface_names=report['replace_surface_names'],surface_delta_review=str(a.output/'selection_review.json'),retained_source_assets=str(a.previous_assets.resolve()))
    (a.output/'assets.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:report[k]for k in ['retained_count','changed_count','removed_count','changed_tiles']}),flush=True)


if __name__=='__main__':main()
