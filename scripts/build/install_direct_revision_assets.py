"""Install assets from compiled revision conditions on retained map geometry.
"""
import argparse,json,math,os,shutil,subprocess
from pathlib import Path

def read(path):return json.loads(Path(path).read_text())
def dump(path,data):Path(path).write_text(json.dumps(data,indent=2)+'\n')
def component_state(c):
 t=c.get_world_transform();m=c.get_editor_property('static_mesh')
 return dict(mesh=m.get_path_name() if m else None,transform=[[float(getattr(v,k)) for k in axes] for v,axes in [(t.translation,'xyz'),(t.rotation,'xyzw'),(t.scale3d,'xyz')]],materials=[c.get_material(i).get_path_name() if c.get_material(i) else None for i in range(c.get_num_materials())],visible=c.is_visible(),collision=str(c.get_collision_profile_name()))
def material(unreal,folder,name,color=None,texture=None,period=2.):
 lib,edit=unreal.EditorAssetLibrary,unreal.MaterialEditingLibrary;tools=unreal.AssetToolsHelpers.get_asset_tools();path=folder+'/'+name
 m=lib.load_asset(path) if lib.does_asset_exist(path) else tools.create_asset(name,folder,unreal.Material,unreal.MaterialFactoryNew());edit.delete_all_material_expressions(m)
 if texture:
  task=unreal.AssetImportTask();task.filename=texture;task.destination_path=folder;task.destination_name=name+'_basecolor';task.automated=True;task.save=True;task.replace_existing=True;tools.import_asset_tasks([task]);t=lib.load_asset(task.imported_object_paths[0]);t.set_editor_property('srgb',True);t.set_editor_property('virtual_texture_streaming',False)
  for key in ['address_x','address_y']:t.set_editor_property(key,unreal.TextureAddress.TA_WRAP)
  lib.save_loaded_asset(t,only_if_is_dirty=False);n=edit.create_material_expression(m,unreal.MaterialExpressionTextureSample,0,0);n.texture=t;uv=edit.create_material_expression(m,unreal.MaterialExpressionTextureCoordinate,0,0);uv.u_tiling=2./period;uv.v_tiling=2./period;edit.connect_material_expressions(uv,'',n,'Coordinates');edit.connect_material_property(n,'RGB',unreal.MaterialProperty.MP_BASE_COLOR)
 else:
  n=edit.create_material_expression(m,unreal.MaterialExpressionConstant3Vector,0,0);n.constant=unreal.LinearColor(*color,1.);edit.connect_material_property(n,'',unreal.MaterialProperty.MP_BASE_COLOR)
 n=edit.create_material_expression(m,unreal.MaterialExpressionConstant,0,0);n.r=.9;edit.connect_material_property(n,'',unreal.MaterialProperty.MP_ROUGHNESS);m.set_editor_property('two_sided',True);edit.recompile_material(m);lib.save_loaded_asset(m,only_if_is_dirty=False);return m

def controls(config):
 import unreal
 from scripts.build import install_observed_signal_heads as signals,install_source_signs as signs,install_source_props as props
 from scripts.build.register_native_signal_groups import register_current_level
 c=read(config);out=Path(c['output']);level=unreal.EditorLevelLibrary;lib=unreal.EditorAssetLibrary;target=c['map'];package=target.rsplit('/Maps/',1)[0]
 source=None if lib.does_asset_exist(target) else c['source_map']
 signals.configure(target,c['conditions'],str(out/'signals.json'),source)
 signs.configure(target,c['sign_conditions'],str(out/'signs.json'))
 props.configure(target,c['conditions'],str(out/'props.json'))
 q=read(c['conditions']);selected=[x['native_construction']['settings'] for x in q['native_objects'] if x.get('native_construction',{}).get('kind')=='observed_signal_heads'];chosen={x['signal_id']:x for x in selected};bodies=[]
 for actor in level.get_all_level_actors():
  if actor.get_actor_label().startswith('MAP_SourceSignalCompanion_'):signals.hide_logical_display(unreal,actor)
  if not actor.get_actor_label().startswith('MAP_ObservedSignal_') or not hasattr(actor,'get_traffic_light_component'):continue
  control=actor.get_traffic_light_component();sid=control.get_sign_id()
  if sid not in chosen:continue
  yellow=material(unreal,package+'/Appearance/Signals','source_housing',color=chosen[sid]['body_linear_color'])
  rows=[]
  for comp in actor.get_components_by_class(unreal.StaticMeshComponent):
   if not comp.is_visible():continue
   name=comp.get_name();slots=range(comp.get_num_materials()) if name in ['Roadsign_TrafficLights_BotCover','Roadsign_TrafficLights_TopCover','basecover','StreetLight2'] else ([0] if name in ['GreenLight','YellowLight','RedLight','GreenLight2','YellowLight2','RedLight2'] else [])
   for index in slots:comp.set_material(index,yellow)
   if slots:rows.append(dict(component=name,slots=list(slots)))
  bodies.append(dict(signal_id=sid,material=yellow.get_path_name(),components=rows))
 physical=[]
 for spec in c.get('unbound_heads',[]):
  observation=read(spec['observation']);prefix='MAP_UnboundHead_'+observation['id']
  for actor in list(level.get_all_level_actors()):
   if actor.get_actor_label().startswith(prefix+'_'):level.destroy_actor(actor)
  source_actor=next(a for a in level.get_all_level_actors() if a.get_actor_label()=='MAP_ObservedSignal_'+spec['template_signal_id']);comps={x.get_name():x for x in source_actor.get_components_by_class(unreal.StaticMeshComponent)}
  pivot=signals.emitter_position(comps['RedLight']);p=observation['red_emitter_local_m'];target_point=[100*p[0],-100*p[1],100*p[2]];heading=chosen[spec['template_signal_id']]['approach_heading_local_rad'];delta=math.degrees(heading-observation['approach_heading_local_rad']);angle=math.radians(delta);dark=material(unreal,package+'/Appearance/Signals','unknown_lens',color=[.015,.015,.015]);yellow=lib.load_asset(package+'/Appearance/Signals/source_housing');rows=[]
  for name in ['GreenLight','YellowLight','RedLight','Roadsign_TrafficLights_BotCover','Roadsign_TrafficLights_TopCover']:
   src=comps[name];mesh=src.get_editor_property('static_mesh');t=src.get_world_transform();p=t.translation;dx,dy=p.x-pivot[0],p.y-pivot[1];position=unreal.Vector(target_point[0]+math.cos(angle)*dx-math.sin(angle)*dy,target_point[1]+math.sin(angle)*dx+math.cos(angle)*dy,target_point[2]+p.z-pivot[2]);rotation=src.get_world_rotation();rotation.yaw+=delta
   actor=level.spawn_actor_from_object(mesh,position,rotation);actor.set_actor_scale3d(t.scale3d);actor.set_actor_label(prefix+'_'+name);comp=actor.get_component_by_class(unreal.StaticMeshComponent);comp.set_collision_profile_name('NoCollision')
   for i in range(comp.get_num_materials()):comp.set_material(i,dark if name.endswith('Light') and i==1 else yellow)
   rows.append(dict(actor=actor.get_actor_label(),component=comp.get_name(),state=component_state(comp)))
  supports=signals.place_mast(unreal,dict(signal_id=observation['id'],support_segments=observation.get('support_segments',[]),mast_support={}),label_prefix=prefix+'_support') if observation.get('support_segments') else []
  physical.append(dict(observation=observation,parts=rows,supports=supports,logical_control_created=False))
 registry=register_current_level(unreal,True)
 if not level.save_current_level():raise RuntimeError('Cannot save direct control revision')
 dump(out/'control_assets.json',dict(map=target,bodies=bodies,unbound_heads=physical,registry=registry,controls=signals.native_control_snapshot(unreal),source_timing='Snapshot states only; runtime uses supplied explicit binding manifest. No observed full cycle.'))

def appearance(config):
 import unreal
 from scripts.assets.surface_materials import configure_ground
 from scripts.build.apply_ground_material_patches import geometry
 c=read(config);out=Path(c['output']);level,lib=unreal.EditorLevelLibrary,unreal.EditorAssetLibrary;target=c['map'];package=target.rsplit('/Maps/',1)[0]
 if not level.load_level(target):raise RuntimeError('Cannot open revision map')
 prior=read(c['ground']['source_bindings']);selected=prior['materials']['terrain'];specs=read(c['ground']['surface_materials'])['materials'];folder=prior['materials']['road'].rsplit('/',1)[0];ground=[]
 for actor in level.get_all_level_actors():
  for comp in actor.get_components_by_class(unreal.StaticMeshComponent):
   mat=comp.get_material(0)
   if comp.get_editor_property('static_mesh') and mat and mat.get_path_name() in [selected,package+'/Appearance/Context/observed_streetside.observed_streetside'] and comp.is_visible():ground.append(comp)
 if not ground:raise RuntimeError('Recorded terrain components not found')
 before={x.get_path_name():geometry(x) for x in ground}
 def tex(key):return specs[key].get('unreal_texture',specs[key].get('native_texture',folder+'/'+key+'_basecolor.'+key+'_basecolor'))
 mask=configure_ground(unreal,ground[0],package,Path(c['ground']['root']),grass_texture=tex('dormant_grass'),grass_gain=specs['dormant_grass'].get('native_basecolor_gain',1.),grass_period_m=specs['dormant_grass']['period_m'],concrete_texture=tex('sidewalk_concrete'),concrete_period_m=specs['sidewalk_concrete']['period_m'],concrete_gain=specs['sidewalk_concrete'].get('native_basecolor_gain',1.),asphalt_texture=tex('asphalt'),asphalt_period_m=specs['asphalt']['period_m'],asphalt_gain=specs['asphalt'].get('native_basecolor_gain',1.),asphalt_desaturate=False);mat=ground[0].get_material(0);ground_rows=[]
 for comp in ground:
  comp.set_material(0,mat)
  if geometry(comp)!=before[comp.get_path_name()]:raise RuntimeError('Terrain appearance changed geometry')
  ground_rows.append(dict(component=comp.get_path_name(),**geometry(comp)))
 dump(out/'ground.json',dict(map=target,material=mat.get_path_name(),components=ground_rows,geometry_and_collision_unchanged=True,patches=c['ground']['root'],source_bindings=c['ground']['source_bindings']))
 architecture=read(c['architecture_bindings'])['buildings'];facades=[]
 for entry in c['facade_overrides']:
  row=next(x for x in architecture if x['source_id']==entry['source_id']);spec=read(entry['materials'])['materials'][entry['family']];mat=material(unreal,package+'/Appearance/Frontage',entry['family'],texture=spec['texture'],period=spec['period_m']);found=[]
  for actor in level.get_all_level_actors():
   for comp in actor.get_components_by_class(unreal.StaticMeshComponent):
    mesh=comp.get_editor_property('static_mesh')
    if mesh is None or mesh.get_path_name()!=row['new_mesh'] or not comp.is_visible():continue
    prior_state=component_state(comp);slots=[]
    for i,slot in enumerate(mesh.get_editor_property('static_materials')):
     name=str(slot.get_editor_property('material_slot_name'))
     if name==entry['slot'] or name.endswith('_'+entry['slot']):comp.set_material(i,mat);slots.append(i)
    if not slots:raise RuntimeError('Selected wall material slot missing')
    after=component_state(comp)
    if any(after[k]!=prior_state[k] for k in ['mesh','transform','collision']):raise RuntimeError('Facade override changed geometry')
    found.append(dict(actor=actor.get_actor_label(),component=comp.get_name(),slots=slots,before=prior_state,state=after))
  if not found:raise RuntimeError('Selected source building missing')
  facades.append(dict(source_id=entry['source_id'],family=entry['family'],material=mat.get_path_name(),objects=found,geometry_unchanged=True))
 if not level.save_current_level():raise RuntimeError('Cannot save direct appearance revision')
 dump(out/'appearance.json',dict(map=target,ground_components=len(ground),facades=facades,retained_source_assets=True))

def verify(config):
 import unreal
 from scripts.build import install_observed_signal_heads as signals,install_source_signs as signs,install_source_props as props,apply_ground_material_patches as ground
 from scripts.build.register_native_signal_groups import configure as registry
 c=read(config);out=Path(c['output']);target=c['map'];level=unreal.EditorLevelLibrary
 signs.verify(target,str(out/'signs.json'),str(out/'signs_reopen.json'));props.verify(target,str(out/'props.json'),str(out/'props_reopen.json'));ground.verify(target,str(out/'ground.json'),str(out/'ground_reopen.json'));registry(target,str(out/'registry_reopen.json'),verify_only=True)
 expected=read(out/'control_assets.json');actual=signals.native_control_snapshot(unreal);errors=[]
 if expected['controls']!=actual:errors.append(dict(kind='controls',expected=expected['controls'],actual=actual))
 actors={a.get_actor_label():a for a in level.get_all_level_actors()};parts=[part for h in expected['unbound_heads'] for part in h['parts']]+[part for row in read(out/'appearance.json')['facades'] for part in row['objects']];found=0
 for row in parts:
  actor=actors.get(row['actor']);comp=next((x for x in actor.get_components_by_class(unreal.StaticMeshComponent) if x.get_name()==row['component']),None) if actor else None
  state=component_state(comp) if comp else None
  if state!=row['state']:errors.append(dict(actor=row['actor'],expected=row['state'],actual=state))
  else:found+=1
 content=Path(os.environ['CARLA_ROOT'])/'Unreal/CarlaUE4/Content';package=content/target[len('/Game/'):];nav=package.parent/'OpenDrive'/(package.name+'.xodr');same=nav.read_bytes()==Path(c['navigation']).read_bytes()
 report=dict(map=target,errors=errors,affected_parts=len(parts),matching_parts=found,control_count=len(actual),navigation_byte_identical=same,passed=not errors and same,scope='Fresh process saved-installation compatibility checks only. Independent static quality review remains pending.');dump(out/'reopen.json',report)
 if not report['passed']:raise RuntimeError('Saved revision installation differs from its receipts')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--step',choices=['controls','appearance','verify'],required=True);a=p.parse_args();c=read(a.config);out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
 if a.step=='controls':
  package=Path(os.environ['CARLA_ROOT'])/'Unreal/CarlaUE4/Content'/c['map'].removeprefix('/Game/');nav=package.parent/'OpenDrive'/(package.name+'.xodr');nav.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(c['navigation'],nav)
 script=out/(a.step+'_ue.py');script.write_text('import sys\nsys.path.insert(0,%r)\nfrom scripts.build.install_direct_revision_assets import %s\n%s(%r)\n'%(str(Path.cwd()),a.step,a.step,str(a.config.resolve())))
 command=['taskset','-c',os.environ['MAP_CPUSET'],str(Path(os.environ['UE4_ROOT'])/'Engine/Binaries/Linux/UE4Editor'),str(Path(os.environ['CARLA_ROOT'])/'Unreal/CarlaUE4/CarlaUE4.uproject'),'-run=pythonscript','-script='+str(script),'-nullrhi','-unattended','-nosourcecontrol','-nosound','-nocrashreports','-ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False']
 with (out/(a.step+'_editor.log')).open('w') as log:result=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
 dump(out/(a.step+'_execution.json'),dict(command=command,exit_code=result.returncode));print(dict(step=a.step,exit_code=result.returncode),flush=True)
 if result.returncode:raise RuntimeError('Native editor execution failed; preserve log and any saved receipts')
if __name__=='__main__':main()
