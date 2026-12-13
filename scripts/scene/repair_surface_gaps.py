"""Fill selected road or ground gaps against their adjoining physical floor."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import shapely

from map_generation.access_fusion import restore_partition_boundaries
from map_generation.surface_edge_nodes import conform_surface_edges
from map_generation.surface_joins import cap_terrain_banks, fit_grade_vertices, repair_connection_closures, repair_internal_seams, repair_surface_joins
from map_generation.surface_voids import complete_ground_voids
from map_generation.surface_repair import carve_added_surfaces, fit_source_aprons, joined_regions, physical_gap_parts
from map_generation.shared_road_ground import realize_shared_ground
from map_generation.pavement_contacts import clear_registered_pavement, keep_pavement_exposed, refine_terrain_collision_edges, repair_native_contacts, source_clearance_regions
from map_generation.pavement_seams import trace_lane_seams
from map_generation.pavement_grade import repair_pavement_grades
from map_generation.pavement_profiles import pavement_folds
from map_generation.surface_audit import TopSurface, pavement_domains, road_domains
from scripts.scene.audit_surface_continuity import read, save


def trace_paved_margins(selection, scene, roads, geometry, sidewalks=()):
    margins = selection.get('paved_margins', [])
    if not any('seed_xy_m' in m for m in margins):
        return selection
    source = {a['id']:a for a in (scene or {}).get('assets',[]) if a.get('kind')=='drivable_area'}
    pavement = TopSurface([*roads['meshes'], *sidewalks])
    bounds = shapely.box(*geometry['bounds_xy_m'])
    resolved = []
    for margin in margins:
        if 'seed_xy_m' not in margin:
            resolved.append(margin)
            continue
        seed = shapely.Point(margin['seed_xy_m'])
        search = bounds
        if 'observed_pavement' in margin:
            measured = shapely.geometry.shape(margin['observed_pavement'])
            search = bounds.intersection(measured)
            if not search.covers(seed):
                raise ValueError('The seed is outside the observed pavement for '+margin['id'])
        source_ids = margin.get('source_drivable_ids',[])
        if source_ids and any(k not in source for k in source_ids):
            raise ValueError('Supply the registered drivable area in --scene for '+margin['id'])
        if source_ids:
            boundaries = [np.asarray(source[k]['boundary']) for k in source_ids]
            regions = [shapely.make_valid(shapely.Polygon(r[:,:2])) for r in boundaries]
            grades = [np.vstack((r,r[0])) for r in boundaries]
        else:
            regions = [shapely.Polygon(margin['polygon_xy_m'],margin.get('holes_xy_m',[]))]
            grades = [margin.get('reference_line_xyz_m')]
        missing = []
        band = margin.get('height_band_m',geometry['level_tolerance_m'])
        for region, grade in zip(regions, grades):
            domain = region.intersection(search)
            if domain.area == 0:
                continue
            if grade is None or np.asarray(grade).shape[1] < 3:
                x0,y0,x1,y1 = domain.bounds
                grade = [[x0,y0,margin['reference_z_m']],[x1,y1,margin['reference_z_m']]]
            cover = pavement.footprint(domain,shapely.LineString(grade),band,grid_size=1e-7)
            missing.append(domain.difference(cover))
        parts = [p for p in shapely.get_parts(shapely.union_all(missing)) if p.geom_type=='Polygon' and p.covers(seed)]
        if len(parts) != 1:
            raise ValueError('Choose a point inside a measured opening of the registered pavement: '+margin['id'])
        part, = parts
        resolved.append(dict(margin,polygon_xy_m=shapely.get_coordinates(part.exterior).tolist(),
                             holes_xy_m=[shapely.get_coordinates(r).tolist() for r in part.interiors]))
    return dict(selection,paved_margins=resolved)


def repair(geometry, selection, roads, terrain, spacing_m, apron_domains=None):
    groups = {'road': [], 'ground': []}
    findings = {r['id']:r for key in ('road_gaps','ground_gaps','pavement_seams') for r in geometry.get(key,[])}
    selected = []
    for item in selection.get('gaps',[]):
        row = findings[item['id']]
        if not item.get('evidence'):
            raise ValueError('Each selected gap needs a source or native observation')
        parts = [row] if apron_domains and item['id'] in apron_domains else physical_gap_parts(row)
        selected.extend((item, part) for part in parts)
    for item, row in selected:
        floor = item.get('reference_z_m', row['reference_z_m'])
        if floor is None:
            raise ValueError('Select the physical floor for ' + row['id'])
        band = item.get('height_band_m',item.get('source_apron',{}).get('height_band_m',geometry['level_tolerance_m']))
        group = 'ground' if row['kind']=='ground_gap' else 'road'
        contact = {}
        if row['kind']=='pavement_seam':
            contact = dict(adjoining_pavement=True)
            if item.get('surface_only'):
                contact['surface_only'] = True
                contact['road_step_tolerance_m'] = geometry.get('road_step_tolerance_m',.06)
            if 'pavement_material' in item:
                contact['pavement_material'] = item['pavement_material']
            if 'pavement_grade' in item:
                contact['pavement_grade'] = item['pavement_grade']
            region = shapely.Polygon(item['polygon_xy_m'],item.get('holes_xy_m',[]))
            if not region.covers(shapely.Point(row['location_xy_m'])):
                raise ValueError('The reviewed pavement region must contain its measured seam')
        elif apron_domains and item['id'] in apron_domains:
            region = apron_domains[item['id']]
        else:
            region = shapely.geometry.shape(row['geometry'])
        low, high = row.get('surveyed_z_range_m', (floor, floor))
        groups[group].append(dict(source_id=row['id'], footprint_wkt=region.wkt,
                                  floor_min_z_m=low-band, floor_ceiling_z_m=high+band,
                                  source_lane_id=row['owner'], evidence=item['evidence'], **contact))
    margins = selection.get('paved_margins',[])
    for item in margins:
        floor,band = item['reference_z_m'],item.get('height_band_m',geometry['level_tolerance_m'])
        blend = item['road_blend_m']
        if not item.get('evidence') or min(band,blend)<=0:
            raise ValueError('A paved margin needs source evidence, its floor and a positive edge blend')
        region = shapely.Polygon(item['polygon_xy_m'],item.get('holes_xy_m',[]))
        groups['road'].append(dict(source_id=item['id'],footprint_wkt=region.wkt,source_lane_id=item['id'],
                                  floor_min_z_m=floor-band,floor_ceiling_z_m=floor+band,
                                  road_step_tolerance_m=geometry.get('road_step_tolerance_m',.06),
                                  road_blend_m=blend,evidence=item['evidence']))
    road_patches, report = {'meshes':[]}, {'records':[]}
    if groups['road']:
        road_patches,report = complete_ground_voids(roads['meshes'],groups['road'],spacing_m,
            minimum_area_m2=geometry.get('shared_edge_precision_m',.0002)**2,include_previous=True,upward_only=True,
            paved_margin_ground=TopSurface([terrain]) if margins else None)
    for patch in road_patches['meshes']:
        margin = 'road_blend_m' in patch['source_region']
        patch.update(kind='source_paved_margin' if margin else 'road_gap_support',
                     source_lane_id=patch['source_region']['source_lane_id'],
                     traffic_lane=not (margin or patch['source_region'].get('surface_only',False)))
        if 'pavement_material' in patch['source_region']:
            patch['material'] = patch['source_region']['pavement_material']
    if groups['ground']:
        ground_patches, ground_report = complete_ground_voids(
            [terrain,*roads['meshes'],*road_patches['meshes']],groups['ground'],spacing_m,include_previous=True)
    else:
        ground_patches, ground_report = {'meshes':[]}, {'records':[]}
    return road_patches, ground_patches, report['records'] + ground_report['records']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('geometry','roads','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--terrain',type=Path)
    parser.add_argument('--selection',type=Path,help='Selected gaps and supporting evidence')
    parser.add_argument('--surface-joins',action='store_true',help='Join registered adjoining pavement and terrain surfaces')
    parser.add_argument('--joined',action='store_true',help='Rebuild contiguous, same-level road surfaces')
    parser.add_argument('--exposed-terrain',action='store_true',help='Remove terrain protruding inside physical pavement')
    parser.add_argument('--native-findings',type=Path,help='Resolve previous native terrain contacts in connected road seams')
    parser.add_argument('--scene',type=Path,help='Fused scene for deriving same-level regions')
    parser.add_argument('--sidewalks',type=Path,action='append',help='Sidewalk meshes adjoining a source margin or registered native edge')
    parser.add_argument('--regions',type=Path,help='Use reviewed shared-road selections')
    parser.add_argument('--plan-only',action='store_true',help='Write the selected regions for inspection')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--spacing-m',type=float,default=.5)
    args = parser.parse_args()
    if args.native_findings and not args.exposed_terrain:
        parser.error('--native-findings requires --exposed-terrain')
    args.output.mkdir(parents=True,exist_ok=True)
    geometry,roads = read(args.geometry),read(args.roads)
    if args.surface_joins or args.exposed_terrain:
        selection = read(args.selection) if args.selection else {}
        chosen = selection.get('pavement_clearance_regions',[])
        if any(r.get('source_lane_ids') for r in chosen):
            scene_path = args.scene or geometry.get('inputs',{}).get('scene')
            if not scene_path:
                parser.error('Supply --scene to select full source road widths')
            domains = road_domains(read(scene_path)['fusion_map']['lanes'],shapely.box(*geometry['bounds_xy_m']))
            chosen = source_clearance_regions(chosen,domains)
    if args.surface_joins:
        if not args.selection or not args.terrain:
            parser.error('--surface-joins requires --selection and --terrain')
        strips = [m for path in (args.sidewalks if args.sidewalks is not None else geometry.get('sidewalk_meshes',[]))
                  for m in read(path)['meshes']]
        if selection.get('grade_vertices'):
            roads, vertices = fit_grade_vertices(roads, selection['grade_vertices'])
            save(args.output/'grade_vertex_repairs.json', vertices)
        if selection.get('parallel_connections'):
            from map_generation.shared_connector import repair_parallel_connections
            roads, links = repair_parallel_connections(roads, selection['parallel_connections'])
            save(args.output/'parallel_connections.json', links)
        if selection.get('internal_seams'):
            roads, internal = repair_internal_seams(roads, selection['internal_seams'], geometry['level_tolerance_m'])
            save(args.output/'internal_surface_repairs.json', internal)
        roads,terrain,report = repair_surface_joins(roads,read(args.terrain),strips,selection.get('surface_joins',[]),
                                                   geometry['level_tolerance_m'],geometry.get('terrain_protrusion_tolerance_m',.003))
        if selection.get('connection_closures'):
            roads,closures = repair_connection_closures(roads,selection['connection_closures'],geometry['level_tolerance_m'])
            save(args.output/'connection_closure_repairs.json',closures)
        if selection.get('terrain_bank_caps'):
            terrain,caps = cap_terrain_banks(terrain,roads,selection['terrain_bank_caps'],geometry['level_tolerance_m'])
            save(args.output/'terrain_bank_cap_repairs.json',caps)
        if selection.get('native_join_edges'):
            road_count = len(roads['meshes'])
            surfaces = dict(meshes=[*roads['meshes'],*strips])
            fitted,terrain,nodes = conform_surface_edges(surfaces,terrain,selection['native_join_edges'])
            roads = dict(roads,meshes=fitted['meshes'][:road_count])
            sidewalks = fitted['meshes'][road_count:]
            if any(a is not b for a,b in zip(strips,sidewalks)):
                save(args.output/'pedestrian_meshes.json',dict(meshes=sidewalks))
            save(args.output/'surface_edge_nodes.json',nodes)
        if chosen:
            pavement = TopSurface(roads['meshes'])
            cuts = []
            for region in chosen:
                band = region.get('level_tolerance_m',geometry['level_tolerance_m'])
                terrain = clear_registered_pavement(terrain,pavement,region,band)
                cuts.append(dict(region=region,**terrain['report']['added_surface_cut']))
            save(args.output/'pavement_clearance_repairs.json',cuts)
        if selection.get('pavement_grade_repairs'):
            selected_ids = {key for row in selection['pavement_grade_repairs'] for key in row.get('fold_ids', [])}
            if any(s['id'] in selected_ids and 'sample_centers_m' not in s for s in geometry.get('pavement_folds', [])):
                scene = restore_partition_boundaries(read(args.scene or geometry['inputs']['scene']))
                bounds = shapely.box(*geometry['bounds_xy_m'])
                domains = road_domains(scene['fusion_map']['lanes'], bounds)
                driving, _ = pavement_domains(scene, domains, geometry)
                references = [TopSurface([m]) for m in geometry.get('measured_pavement_grades', [])]
                geometry['pavement_folds'] = pavement_folds(TopSurface(roads['meshes']), roads['meshes'],
                    bounds, geometry['level_tolerance_m'], references, shapely.STRtree(driving))
            roads, terrain, repairs = repair_pavement_grades(
                roads, terrain, geometry, selection['pavement_grade_repairs'], strips)
            save(args.output/'pavement_grade_repairs.json', repairs)
        save(args.output/'road_meshes.json',roads)
        save(args.output/'terrain_mesh.json',terrain)
        save(args.output/'surface_join_repairs.json',report)
        print(json.dumps(dict(joined_pairs=len(report), native_join_edges=len(selection.get('native_join_edges',[])),
                              parallel_connections=len(selection.get('parallel_connections',[])), output=str(args.output))))
        return
    if args.exposed_terrain:
        if args.joined or not args.terrain:
            parser.error('--exposed-terrain requires --terrain and operates on the current roads')
        terrain = read(args.terrain)
        if args.native_findings:
            roads,terrain,contacts = repair_native_contacts(roads,terrain,geometry,read(args.native_findings),selection)
            save(args.output/'native_contact_repairs.json',contacts)
            save(args.output/'road_meshes.json',roads)
        pavement = TopSurface(roads['meshes'])
        band = geometry['level_tolerance_m']
        clearance = geometry.get('terrain_protrusion_tolerance_m',.003)
        inputs = geometry.get('inputs',{})
        same_inputs = not args.native_findings and all(str(getattr(args,k).resolve()) == inputs.get(k) for k in ('roads','terrain'))
        regions = {r['region']['id']:r['region'] for r in geometry.get('pavement_clearances',[])
                   if r['faces'] or not same_inputs}
        regions.update((r['id'],r) for r in chosen)
        findings = geometry.get('terrain_intrusions') if same_inputs else None
        revised,findings = keep_pavement_exposed(terrain,pavement,regions.values(),band,clearance,findings)
        if selection.get('terrain_collision_edges'):
            revised,edges = refine_terrain_collision_edges(revised,selection['terrain_collision_edges'],band)
            save(args.output/'collision_edge_repairs.json',edges)
        save(args.output/'terrain_mesh.json',revised)
        save(args.output/'terrain_intrusions.json',findings)
        save(args.output/'gap_repair.json',revised['report']['removed_terrain_intrusions'])
        print(json.dumps(dict(exposed_terrain_faces=len(findings),output=str(args.output))))
        return
    if args.joined:
        if not args.scene and not args.regions:
            parser.error('--joined requires --scene or --regions')
        regions = read(args.regions) if args.regions else joined_regions(restore_partition_boundaries(read(args.scene)),roads,geometry)
        save(args.output/'surface_regions.json',regions)
        if args.plan_only:
            return
        if regions:
            result,report = realize_shared_ground(roads,regions,args.spacing_m,args.workers)
        else:
            result,report = roads,[]
        save(args.output/'road_meshes.json',result)
        save(args.output/'gap_repair.json',report)
        print(json.dumps({'shared_regions':len(report),'output':str(args.output)}))
        return
    if not args.selection or not (args.terrain or args.plan_only):
        parser.error('Supply --selection and --terrain to patch individual openings')
    selection = read(args.selection)
    domains = {}
    aprons = any(item.get('source_apron') for item in selection.get('gaps',[]))
    source_margins = any(item.get('source_drivable_ids') for item in selection.get('paved_margins',[]))
    seams = selection.get('adjoining_lane_seams',[])
    scene = restore_partition_boundaries(read(args.scene)) if args.scene and (aprons or source_margins or seams) else None
    if aprons:
        if not args.scene:
            parser.error('Supply the fused --scene for a source apron')
        roads,domains,fits = fit_source_aprons(roads,scene,geometry,selection)
        save(args.output/'source_apron_fit.json',fits)
    if seams:
        if scene is None:
            parser.error('Supply the fused --scene for adjoining lane seams')
        traced,report = trace_lane_seams(scene,roads['meshes'],geometry,seams)
        selection = dict(selection,gaps=[*selection.get('gaps',[]),*traced])
        del selection['adjoining_lane_seams']
        save(args.output/'source_seam_trace.json',report)
        save(args.output/'source_seam_selection.json',selection)
    sidewalks = []
    if selection.get('paved_margins') or (args.sidewalks and selection.get('gaps')):
        for path in args.sidewalks if args.sidewalks is not None else geometry.get('sidewalk_meshes',[]):
            sidewalks.extend(read(path)['meshes'])
    resolved = trace_paved_margins(selection,scene,roads,geometry,sidewalks)
    if resolved is not selection or args.plan_only:
        save(args.output/'paved_margin_selection.json',resolved)
    if args.plan_only:
        return
    selection = resolved
    terrain = read(args.terrain)
    result,ground,report = repair(geometry,selection,roads,terrain,args.spacing_m,domains)
    revised = dict(roads,meshes=roads['meshes'] + result['meshes'])
    floors = defaultdict(list)
    for mesh in result['meshes']:
        region = mesh['source_region']
        band = (region['floor_ceiling_z_m']-region['floor_min_z_m'])/2
        floors[round(band,9)].append(mesh)
    fitted = terrain
    cuts = []
    adjoining = list(roads['meshes'])
    for band,meshes in floors.items():
        fitted = carve_added_surfaces(fitted,meshes,band,roads=adjoining,sidewalks=sidewalks,
                                      clearance=geometry.get('terrain_protrusion_tolerance_m',.003))
        cuts.append(fitted['report']['added_surface_cut'])
        adjoining.extend(meshes)
    if ground['meshes']:
        import numpy as np
        vertices,faces = list(fitted['vertices']),list(fitted['faces'])
        for mesh in ground['meshes']:
            faces.extend((len(vertices)+np.asarray(mesh['faces'])).tolist())
            vertices.extend(mesh['vertices'])
        fitted = dict(fitted,vertices=vertices,faces=faces)
    save(args.output/'road_meshes.json',revised)
    save(args.output/'terrain_mesh.json',fitted)
    save(args.output/'road_patches.json',result)
    save(args.output/'ground_patches.json',ground)
    save(args.output/'gap_repair.json',report)
    if cuts:
        save(args.output/'surface_contacts.json',cuts)
    print(json.dumps(dict(selected_gaps=len(report),output=str(args.output),
                          open_bank_faces=sum(c['banks']['open_faces'] for c in cuts))))


if __name__=='__main__':
    main()
