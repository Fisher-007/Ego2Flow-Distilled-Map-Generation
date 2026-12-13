"""Register material references and reuse matching appearance inputs."""
import argparse,json,subprocess,sys
from pathlib import Path
from map_generation.information_graph import add_node,add_edge,compile_conditions,road_surface_tags


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('scene','graph','selection','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();scene=json.loads(a.scene.read_text());graph=json.loads(a.graph.read_text());selection=json.loads(a.selection.read_text())
    ways = {road['id']: road for road in scene.get('roads', [])}
    selected_ways = {'material:' + f['name']: set(f.get('source_way_ids', [])) for f in selection['families']}
    graph['edges'] = [e for e in graph['edges'] if not (
        e['relation'] == 'appearance_from' and e.get('status') == 'mapped_road_surface'
        and e['source'] in selected_ways and e['target'] not in selected_ways[e['source']])]
    subprocess.run([sys.executable,'-m','scripts.assets.prepare_frontage_materials','--selection',str(a.selection),
        '--output',str(a.output/'materials')],check=True)
    task='task:city_material_appearance';add_node(graph,dict(id=task,kind='simulation_task'))
    for family in selection['families']:
        key='material:'+family['name'];reference='material_reference:'+family['name']
        source=dict(image=family['source_image'],crop_xyxy=family['crop_xyxy'],area_id=family['area_id'])
        if 'metric_patch' in family and family.get('choice','enhance') == 'enhance':
            case=json.loads((a.output/'materials'/family['name']/'case.json').read_text())
            source['metric_patch']=case['source']['metric_patch']
        add_node(graph,dict(id=reference,kind='source_image',content=source))
        appearance = dict(family=family['name'], source_image=family['source_image'])
        mapped = {}
        for way_id in family.get('source_way_ids', []):
            tags = road_surface_tags(ways[way_id]['tags'])
            if not tags:
                raise ValueError(f'{way_id} has no mapped road surface for {family["name"]}')
            mapped[way_id] = tags
            add_node(graph, dict(id=way_id, kind='source_road', source='OSM', scene_ref=way_id, pavement_tags=tags))
        if mapped:
            appearance['mapped_pavement'] = mapped
        add_node(graph,dict(id=key,kind='material_family',content=family['description'],appearance=appearance,
            task_status={task:dict(complete=False,missing=['native_material_review'])}))
        add_edge(graph,key,'supported_by',reference,status='reviewed_AV2_material_crop')
        for way_id in mapped:
            add_edge(graph, key, 'appearance_from', way_id, status='mapped_road_surface')
        evidence=[reference, *mapped]
        if 'reuse_material' in family:
            recipe = family['reuse_material']
            ref_id = 'material_recipe:' + family['name']
            add_node(graph,dict(id=ref_id,kind='material_recipe',content=dict(
                manifest=str((a.selection.parent/recipe['manifest']).resolve()),family=recipe.get('family',family['name']))))
            add_edge(graph,key,'supported_by',ref_id,status='reused_material')
            evidence.append(ref_id)
        for index, crop in enumerate(family.get('color_references', [])):
            ref_id=f'{reference}:color:{index}'
            add_node(graph,dict(id=ref_id,kind='source_image',content=dict(image=crop['source_image'],
                crop_xyxy=crop['crop_xyxy'],light=crop['light'])))
            add_edge(graph,key,'supported_by',ref_id,status='reviewed_AV2_material_color')
            evidence.append(ref_id)
        add_edge(graph,task,'depends_on',key)
        graph['decisions'].append(dict(source_id=key,task=task,choice=family.get('choice','enhance'),agent=selection['agent'],
            reason=family.get('reason',selection['reason']),required_properties=family['required_properties'],evidence_ids=evidence))
    a.output.mkdir(parents=True,exist_ok=True)
    conditions=compile_conditions(graph,scene,task)
    for name,value in [('graph.json',graph),('conditions.json',conditions)]:
        (a.output/name).write_text(json.dumps(value,separators=(',',':'))+'\n')


if __name__=='__main__':main()
