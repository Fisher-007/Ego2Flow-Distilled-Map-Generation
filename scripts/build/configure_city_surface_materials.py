"""Assign pavement and terrain materials to exported meshes."""
import argparse,json,os,subprocess
from pathlib import Path


def road_detail(unreal, material, uv, textures, strength):
    from scripts.assets.surface_materials import link
    edit = unreal.MaterialEditingLibrary
    def node(cls):
        return edit.create_material_expression(material, cls, 0, 0)

    for channel, texture in textures.items():
        sample = node(unreal.MaterialExpressionTextureSample)
        sample.set_editor_property('texture', texture)
        link(edit, uv, '', sample, '')
        output, pin = sample, 'R'
        if channel == 'normal_texture':
            sample.set_editor_property('sampler_type', unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
            pin = 'RGB'
            if strength != 1:
                flat = node(unreal.MaterialExpressionConstant3Vector)
                flat.set_editor_property('constant', unreal.LinearColor(0, 0, 1, 1))
                output = node(unreal.MaterialExpressionLinearInterpolate)
                output.set_editor_property('const_alpha', strength)
                link(edit, flat, '', output, 'A')
                link(edit, sample, 'RGB', output, 'B')
                pin = ''
            prop = unreal.MaterialProperty.MP_NORMAL
        else:
            compression = texture.get_editor_property('compression_settings')
            srgb = texture.get_editor_property('srgb')
            samplers = unreal.MaterialSamplerType
            if compression == unreal.TextureCompressionSettings.TC_MASKS:
                sampler = samplers.SAMPLERTYPE_MASKS
            elif compression == unreal.TextureCompressionSettings.TC_GRAYSCALE:
                sampler = samplers.SAMPLERTYPE_GRAYSCALE if srgb else samplers.SAMPLERTYPE_LINEAR_GRAYSCALE
            else:
                sampler = samplers.SAMPLERTYPE_COLOR if srgb else samplers.SAMPLERTYPE_LINEAR_COLOR
            sample.set_editor_property('sampler_type', sampler)
            prop = unreal.MaterialProperty.MP_ROUGHNESS
        if not edit.connect_material_property(output, pin, prop):
            raise RuntimeError('Could not bind road ' + channel)


def configure(map_path,root,materials_file,assets_file,output,road_variant=None):
    import unreal
    from scripts.assets.surface_materials import configure_ground,link,road_families
    lib,level=unreal.EditorAssetLibrary,unreal.EditorLevelLibrary
    level.load_level(map_path)
    specs=json.loads(Path(materials_file).read_text())['materials']
    manifest=json.loads(Path(assets_file).read_text())
    road_key, road_meshes = road_families(specs)
    road_names = {row['name'] for row in manifest['objects'] if row['kind'] == 'road'}
    unknown = road_meshes.keys() - road_names
    if unknown and not road_variant:
        raise ValueError('Road material selects unknown exported meshes: ' + ', '.join(sorted(unknown)))
    if road_variant:
        road_meshes = {name:key for name,key in road_meshes.items() if name in road_names}
    road_keys = sorted({road_key, *road_meshes.values()})
    kinds = ('road',) if road_variant else ('road', 'terrain', 'road_edge')
    selected={'map_assets_'+r['name']:r['kind'] for r in manifest['objects'] if r['kind'] in kinds}
    if road_variant and not road_names:
        raise ValueError('Select exported road meshes for the material comparison')
    components={k:[]for k in ('road','terrain','road_edge')};found=set();before={}
    def geometry_state(component):
        transform=component.get_world_transform()
        values=[]
        for key,axes in [('translation','xyz'),('rotation','xyzw'),('scale3d','xyz')]:
            value=transform.get_editor_property(key)
            values.extend(float(value.get_editor_property(axis))for axis in axes)
        return (component.get_editor_property('static_mesh').get_path_name(),values)

    for actor in level.get_all_level_actors():
        for c in actor.get_components_by_class(unreal.StaticMeshComponent):
            mesh=c.get_editor_property('static_mesh')
            if mesh and mesh.get_name()in selected:
                components[selected[mesh.get_name()]].append(c);found.add(mesh.get_name())
                before[c.get_path_name()]=geometry_state(c)
    if found!=set(selected):raise ValueError('Missing exported native surface tiles: '+str(sorted(set(selected)-found)))
    package=map_path.rsplit('/Maps/',1)[0];folder=package+'/Appearance/GeneratedGround'
    if road_variant:
        folder=package+'/Appearance/RoadCandidates/'+road_variant
    edit,tools=unreal.MaterialEditingLibrary,unreal.AssetToolsHelpers.get_asset_tools()
    textures={}
    details = {}
    detail_files = set()
    def asset_file(texture):
        package_name = texture.get_path_name().split('.')[0]
        mount, _, relative = package_name.lstrip('/').partition('/')
        roots = {'Game': unreal.Paths.project_content_dir(), 'Engine': unreal.Paths.engine_content_dir()}
        if mount not in roots:
            raise ValueError('Select a native road texture under /Game or /Engine')
        path = Path(unreal.Paths.convert_relative_path_to_full(roots[mount])) / relative
        return str(path.with_suffix('.uasset').resolve(strict=True))

    for key in road_keys:
        spec = specs[key]
        strength = float(spec.get('normal_strength', 1))
        if not 0 <= strength <= 1 or ('normal_strength' in spec and not spec.get('normal_texture')):
            raise ValueError('normal_strength requires a normal texture and a value between zero and one')
        details[key] = {}
        for field in ('normal_texture', 'roughness_texture'):
            if not spec.get(field):
                continue
            texture = lib.load_asset(spec[field])
            if not isinstance(texture, unreal.Texture):
                raise ValueError('Missing native road texture: ' + spec[field])
            detail_files.add(asset_file(texture))
            details[key][field] = texture
    keys = road_keys if road_variant else [*road_keys, 'dormant_grass', 'sidewalk_concrete']
    for key in dict.fromkeys(keys):
        if specs[key].get('unreal_texture'):
            tex=lib.load_asset(specs[key]['unreal_texture'])
            if not isinstance(tex,unreal.Texture):
                raise ValueError('Missing reviewed native surface texture: '+specs[key]['unreal_texture'])
            if key in road_keys and specs[key]['unreal_texture'].startswith(('/Game/','/Engine/')):
                detail_files.add(asset_file(tex))
            textures[key]=tex
            continue
        specs[key]['texture']=str((Path(materials_file).resolve().parent/specs[key]['texture']).resolve(strict=True))
        task=unreal.AssetImportTask();task.filename=specs[key]['texture'];task.destination_path=folder
        task.destination_name=key+'_basecolor';task.automated=True;task.replace_existing=True;task.save=True
        tools.import_asset_tasks([task]);tex=lib.load_asset(task.imported_object_paths[0])
        tex.set_editor_property('srgb',True);tex.set_editor_property('virtual_texture_streaming',False)
        tex.set_editor_property('address_x',unreal.TextureAddress.TA_WRAP);tex.set_editor_property('address_y',unreal.TextureAddress.TA_WRAP)
        lib.save_loaded_asset(tex,only_if_is_dirty=False);textures[key]=tex
    def material(key):
        name=key+'_world';path=folder+'/'+name
        m=lib.load_asset(path) if lib.does_asset_exist(path)else tools.create_asset(name,folder,unreal.Material,unreal.MaterialFactoryNew())
        edit.delete_all_material_expressions(m)
        node=lambda cls:edit.create_material_expression(m,cls,0,0)
        world=node(unreal.MaterialExpressionWorldPosition);mask=node(unreal.MaterialExpressionComponentMask)
        for k,v in [('r',True),('g',True),('b',False),('a',False)]:mask.set_editor_property(k,v)
        link(edit,world,'',mask,'');scale=node(unreal.MaterialExpressionMultiply)
        scale.set_editor_property('const_b',1./(100*specs[key]['period_m']));link(edit,mask,'',scale,'A')
        sample=node(unreal.MaterialExpressionTextureSample);sample.set_editor_property('texture',textures[key])
        link(edit,scale,'',sample,'')
        tone=node(unreal.MaterialExpressionMultiply)
        tone.set_editor_property('const_b',float(specs[key].get('native_basecolor_gain',1.)) if key in road_keys else 1.)
        link(edit,sample,'RGB',tone,'A');edit.connect_material_property(tone,'',unreal.MaterialProperty.MP_BASE_COLOR)
        channels = details.get(key, {})
        if channels:
            road_detail(unreal, m, scale, channels, float(specs[key].get('normal_strength', 1)))
        for k,v in [('ROUGHNESS',.95),('SPECULAR',.15)]:
            if k == 'ROUGHNESS' and 'roughness_texture' in channels:
                continue
            n=node(unreal.MaterialExpressionConstant);n.set_editor_property('r',v);edit.connect_material_property(n,'',getattr(unreal.MaterialProperty,'MP_'+k))
        edit.recompile_material(m);lib.save_loaded_asset(m,only_if_is_dirty=False);return m
    road_mats = {key: material(key) for key in road_keys}
    mats={'road':road_mats[road_key]}
    mask_report=None
    if not road_variant:
        mats['road_edge']=material('sidewalk_concrete')
        mask_report=configure_ground(unreal,components['terrain'][0],package,Path(root),
            grass_texture=textures['dormant_grass'].get_path_name(),grass_gain=1.,
            grass_period_m=specs['dormant_grass']['period_m'],
            concrete_texture=textures['sidewalk_concrete'].get_path_name(),concrete_period_m=specs['sidewalk_concrete']['period_m'],
            asphalt_texture=textures[road_key].get_path_name(),asphalt_period_m=specs[road_key]['period_m'],asphalt_gain=float(specs[road_key].get('native_basecolor_gain',1.)),asphalt_desaturate=False)
        mats['terrain']=components['terrain'][0].get_material(0)
    for kind,rows in components.items():
        for c in rows:
            mesh=c.get_editor_property('static_mesh')
            name=mesh.get_name()[len('map_assets_'):]
            if kind=='road':
                c.set_material(0,road_mats[road_meshes.get(name, road_key)])
            else:
                c.set_material(0,mats[kind])
    for rows in components.values():
        for c in rows:
            now=geometry_state(c)
            if now!=before[c.get_path_name()]:raise RuntimeError('Material binding altered source geometry: '+str(dict(component=c.get_path_name(),before=before[c.get_path_name()],after=now)))
    if not level.save_current_level():raise RuntimeError('Could not save native material bindings')
    surface=dict(default=road_key,meshes=road_meshes,variant=road_variant)
    if detail_files:
        surface['detail_files'] = sorted(detail_files)
    if road_variant or road_meshes:
        surface['bindings_by_mesh']={name:road_mats[road_meshes.get(name,road_key)].get_path_name()
                                     for name in sorted(road_names)}
    Path(output).write_text(json.dumps(dict(map=map_path,components={k:len(v)for k,v in components.items()},
        materials={k:v.get_path_name()for k,v in mats.items()},source_materials=specs,ground_mask=mask_report,
        road_surface=surface,
        native_basecolor_gains={key:float(specs[key].get('native_basecolor_gain',1.)) for key in road_keys},
        exported_geometry_and_transforms_unchanged=True,scope='World-space road textures with the selected repeat lengths, base colors and surface response.'),indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--map',required=True)
    p.add_argument('--road-variant',help='Bind a named pavement candidate only to the road meshes in the asset manifest')
    for k in ['root','materials','assets','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    script=out/'materials_ue.py';report=out/'bindings.json';pending=out/'bindings.pending.json'
    pending.unlink(missing_ok=True)
    script.write_text('import sys\nsys.path.insert(0,%r)\nfrom scripts.build.configure_city_surface_materials import configure\nconfigure(%r,%r,%r,%r,%r,%r)\n'%(str(Path.cwd()),a.map,str(a.root.resolve()),str(a.materials.resolve()),str(a.assets.resolve()),str(pending),a.road_variant))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    for key in ('CONFIG','CACHE','DATA'):
        d=out/'runtime'/key.lower();d.mkdir(parents=True,exist_ok=True);env['XDG_'+key+'_HOME']=str(d)
    command=['taskset','-c',os.environ['MAP_CPUSET'],str(Path(os.environ['UE4_ROOT'])/'Engine/Binaries/Linux/UE4Editor'),str(Path(os.environ['CARLA_ROOT'])/'Unreal/CarlaUE4/CarlaUE4.uproject'),'-run=pythonscript','-script='+str(script),'-nullrhi','-unattended','-nosourcecontrol','-nosound','-nocrashreports']
    with (out/'editor.log').open('w')as f:proc=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode or not pending.is_file():raise RuntimeError('Native ground material binding failed; inspect editor.log')
    result=json.loads(pending.read_text());result['editor_returncode']=proc.returncode
    pending.write_text(json.dumps(result,indent=2)+'\n')
    pending.replace(report)
    print(dict(report=str(report),editor_exit=proc.returncode))
if __name__=='__main__':main()
