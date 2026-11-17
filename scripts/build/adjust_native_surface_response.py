"""Adjust selected material base colors in a new map using source-reviewed gains.

Duplicate the materials and rebind their components to the adjusted copies.
"""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path
from scripts.build.native_scene_state import component_state,static_components

def texture_dependencies(material):
    import unreal
    edit=unreal.MaterialEditingLibrary
    properties=[unreal.MaterialProperty.MP_BASE_COLOR,unreal.MaterialProperty.MP_NORMAL,
        unreal.MaterialProperty.MP_ROUGHNESS,unreal.MaterialProperty.MP_SPECULAR,
        unreal.MaterialProperty.MP_METALLIC,unreal.MaterialProperty.MP_EMISSIVE_COLOR,
        unreal.MaterialProperty.MP_OPACITY,unreal.MaterialProperty.MP_OPACITY_MASK]
    pending=[edit.get_material_property_input_node(material,p)for p in properties]
    seen=set();textures=set()
    while pending:
        node=pending.pop()
        if node is None or node.get_path_name()in seen:continue
        seen.add(node.get_path_name())
        if isinstance(node,unreal.MaterialExpressionTextureSample):
            texture=node.get_editor_property('texture')
            if texture:textures.add(texture.get_path_name())
        pending.extend(edit.get_inputs_for_material_expression(material,node))
    return sorted(textures)

def configure(source,target,conditions,output):
    import unreal
    lib,level,edit=unreal.EditorAssetLibrary,unreal.EditorLevelLibrary,unreal.MaterialEditingLibrary
    if lib.does_asset_exist(target):raise ValueError('Use a new map')
    if not level.new_level_from_template(target,source):raise RuntimeError('Map clone failed')
    components=static_components();before={k:component_state(c)for k,c in components.items()}
    specs=json.loads(Path(conditions).read_text())['materials'];folder=target.rsplit('/Maps/',1)[0]+'/Appearance/SurfaceResponse'
    replacements={};material_records=[]
    properties=[unreal.MaterialProperty.MP_NORMAL,unreal.MaterialProperty.MP_ROUGHNESS,unreal.MaterialProperty.MP_SPECULAR,unreal.MaterialProperty.MP_METALLIC,unreal.MaterialProperty.MP_EMISSIVE_COLOR,unreal.MaterialProperty.MP_OPACITY,unreal.MaterialProperty.MP_OPACITY_MASK]
    def roots(material):
        return {str(prop):(edit.get_material_property_input_node(material,prop).get_name() if edit.get_material_property_input_node(material,prop) else None)for prop in properties}
    for spec in specs:
        original=lib.load_asset(spec['source_material'])
        if not isinstance(original,unreal.Material):raise ValueError('Selected source must be a Material: '+spec['source_material'])
        source_path=original.get_path_name()
        selected=set(spec['components']) if 'components' in spec else set(before)
        matched_components=[key for key,state in before.items()
            if (key in selected or key.rsplit(':PersistentLevel.',1)[-1] in selected)
            and source_path in state['materials']]
        matched=len(matched_components)
        if not matched:raise ValueError('Selected material has no current components: '+source_path)
        destination=folder+'/'+spec['id']
        material=lib.duplicate_asset(source_path,destination)
        if not material:raise RuntimeError('Material duplicate failed: '+destination)
        existing=edit.get_material_property_input_node(material,unreal.MaterialProperty.MP_BASE_COLOR)
        if not existing:raise ValueError('Selected material has no explicit base-color node: '+source_path)
        unmodified_roots=roots(material)
        textures=texture_dependencies(original)
        gain=edit.create_material_expression(material,unreal.MaterialExpressionMultiply,400,0)
        rgb=spec.get('gain_rgb')
        if rgb is not None:
            color=edit.create_material_expression(material,unreal.MaterialExpressionConstant3Vector,200,150)
            color.set_editor_property('constant',unreal.LinearColor(*map(float,rgb),1.))
            if not edit.connect_material_expressions(color,'',gain,'B'):raise RuntimeError('RGB gain input connection failed')
        else:
            gain.set_editor_property('const_b',float(spec['gain']))
        if not edit.connect_material_expressions(existing,spec.get('output_name',''),gain,'A'):raise RuntimeError('Base-color input connection failed')
        if not edit.connect_material_property(gain,'',unreal.MaterialProperty.MP_BASE_COLOR):raise RuntimeError('Base-color output connection failed')
        if roots(material)!=unmodified_roots:raise RuntimeError('Unexpected non-color material input change')
        edit.recompile_material(material);lib.save_loaded_asset(material,only_if_is_dirty=False)
        actual_textures=texture_dependencies(material)
        if actual_textures!=textures:raise RuntimeError('Material texture dependencies changed')
        for key in matched_components:
            for slot,value in enumerate(before[key]['materials']):
                if value!=source_path:continue
                if (key,slot) in replacements:raise ValueError('Overlapping material selections: '+key)
                replacements[key,slot]=material
        gain_record={'gain_rgb':list(map(float,rgb)),'gain_color_node':color.get_name()} if rgb is not None else {'gain':float(spec['gain'])}
        material_records.append(dict(id=spec['id'],source=source_path,material=material.get_path_name(),**gain_record,
            original_base_node=existing.get_class().get_name(),output_name=spec.get('output_name',''),matched_components=matched,
            selected_components=matched_components,
            textures=textures,texture_query='connected_expression_graph',non_color_roots=unmodified_roots,source_condition=spec))
    changed=[]
    for path,component in components.items():
        for slot,material_path in enumerate(before[path]['materials']):
            if (path,slot) in replacements:component.set_material(slot,replacements[path,slot])
        current=component_state(component)
        expected=dict(before[path]);expected['materials']=[replacements[path,i].get_path_name()if (path,i)in replacements else m for i,m in enumerate(expected['materials'])]
        if current!=expected:raise RuntimeError('Unexpected component state change: '+path)
        if current!=before[path]:changed.append(path)
    if not level.save_current_level():raise RuntimeError('Map save failed')
    before_path=Path(output).with_name('before_components.json');after_path=Path(output).with_name('after_components.json')
    before_path.write_text(json.dumps(before)+'\n')
    after={k:component_state(c)for k,c in components.items()};after_path.write_text(json.dumps(after)+'\n')
    Path(output).write_text(json.dumps(dict(source_map=source,map=target,conditions=conditions,materials=material_records,
        total_components=len(before),changed_material_components=len(changed),unchanged_components=len(before)-len(changed),
        changed_components=changed,before_components=str(before_path),after_components=str(after_path),
        geometry_collision_visibility_unchanged=True,passed=True,
        scope='Only explicit base-color gains on duplicated selected material identities. Source textures, UV, normals and other material output connections retained. Geometry/collision/visibility unchanged. Actual runtime appearance remains separate.'),indent=2)+'\n')

def verify(installation,output):
    import unreal
    report=json.loads(Path(installation).read_text());level=unreal.EditorLevelLibrary
    if not level.load_level(report['map']):raise RuntimeError('Saved map load failed')
    expected=json.loads(Path(report['after_components']).read_text());current=static_components()
    missing=[k for k in expected if k not in current];extra=[k for k in current if k not in expected]
    changed=[k for k in expected if k in current and component_state(current[k])!=expected[k]]
    materials=[];edit=unreal.MaterialEditingLibrary;lib=unreal.EditorAssetLibrary
    for spec in report['materials']:
        m=lib.load_asset(spec['material']);root=edit.get_material_property_input_node(m,unreal.MaterialProperty.MP_BASE_COLOR)
        if 'gain_rgb' in spec:
            inputs=edit.get_inputs_for_material_expression(m,root)
            color=next(n for n in inputs if n.get_name()==spec['gain_color_node']).get_editor_property('constant')
            gain=[float(color.r),float(color.g),float(color.b)]
            gain_matches=all(abs(x-y)<1e-6 for x,y in zip(gain,spec['gain_rgb']))
        else:
            gain=float(root.get_editor_property('const_b'))
            gain_matches=abs(gain-spec['gain'])<1e-6
        textures=texture_dependencies(m)
        original=lib.load_asset(spec['source']);source_textures=texture_dependencies(original)
        properties=[unreal.MaterialProperty.MP_NORMAL,unreal.MaterialProperty.MP_ROUGHNESS,
            unreal.MaterialProperty.MP_SPECULAR,unreal.MaterialProperty.MP_METALLIC,
            unreal.MaterialProperty.MP_EMISSIVE_COLOR,unreal.MaterialProperty.MP_OPACITY,
            unreal.MaterialProperty.MP_OPACITY_MASK]
        actual_roots={str(p):(edit.get_material_property_input_node(m,p).get_name() if edit.get_material_property_input_node(m,p) else None)for p in properties}
        matched=gain_matches and textures==source_textures and actual_roots==spec['non_color_roots']
        materials.append(dict(id=spec['id'],gain=gain,textures=textures,source_textures=source_textures,
            texture_query='connected_expression_graph',initial_recorded_textures=spec['textures'],
            non_color_roots_equal=actual_roots==spec['non_color_roots'],matched=matched))
    passed=not missing and not extra and not changed and all(x['matched']for x in materials)
    Path(output).write_text(json.dumps(dict(map=report['map'],installation=installation,total_components=len(expected),
        missing=missing,extra=extra,changed=changed,materials=materials,passed=passed,
        scope='Fresh saved-map verification of component state and duplicated material gain/texture inputs. Does not certify rendered quality or source reflectance.'),indent=2)+'\n')
    if not passed:raise RuntimeError('Saved surface-response verification failed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-map');p.add_argument('--name')
    p.add_argument('--conditions',type=Path);p.add_argument('--verify-report',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    project=Path(os.environ['CARLA_ROOT'])/'Unreal/CarlaUE4';root=str(Path(__file__).resolve().parents[2]);src=dst=None
    if a.verify_report:
        result=out/'reopen.json';body='verify(%r,%r)'%(str(a.verify_report.resolve()),str(result))
    else:
        if not all([a.source_map,a.name,a.conditions]):p.error('Installation needs source-map/name/conditions')
        target='/Game/MAP'+a.name+'/Maps/'+a.name+'/'+a.name
        src=project/'Content'/a.source_map.removeprefix('/Game/').rsplit('/',1)[0]/'OpenDrive'/(a.source_map.rsplit('/',1)[-1]+'.xodr')
        dst=project/'Content'/target.removeprefix('/Game/').rsplit('/',1)[0]/'OpenDrive'/(a.name+'.xodr')
        if dst.exists():raise ValueError('Use a new map output')
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        result=out/'installation.json';body='configure(%r,%r,%r,%r)'%(a.source_map,target,str(a.conditions.resolve()),str(result))
    script=out/'surface_response_ue.py';script.write_text('import sys\nsys.path.insert(0,%r)\nfrom scripts.build.adjust_native_surface_response import configure,verify\n'%root+body+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    for key in ['CONFIG','CACHE','DATA']:
        d=out/'runtime'/key.lower();d.mkdir(parents=True,exist_ok=True);env['XDG_'+key+'_HOME']=str(d)
    cmd=['taskset','-c',os.environ['MAP_CPUSET'],str(Path(os.environ['UE4_ROOT'])/'Engine/Binaries/Linux/UE4Editor'),str(project/'CarlaUE4.uproject'),
        '-run=pythonscript','-script='+str(script),'-nullrhi','-unattended','-nosourcecontrol','-nosound','-nocrashreports',
        '-abslog='+str(out/'editor.log'),'-ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False']
    start=time.monotonic()
    with (out/'editor.stdout.log').open('w')as log:proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    report=dict(argv=cmd,editor_returncode=proc.returncode,elapsed_seconds=time.monotonic()-start,result_exists=result.exists())
    if src is not None:report['opendrive_byte_identical']=src.read_bytes()==dst.read_bytes()
    (out/'execution.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if proc.returncode:raise SystemExit(1)
    if not result.exists():raise RuntimeError('No native result written')
if __name__=='__main__':main()
