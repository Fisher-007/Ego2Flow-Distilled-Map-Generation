"""Build pedestrian strips and curb ramps from selected source boundaries."""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.ops import polygonize
from scripts.scene.build_assets import prepare_terrain
from map_generation.roadside_profiles import (CURB_TOE_DEPTH_M, cross_section_xy, fit_to_pavement, joined_strip, opening_intervals,
                                             profile_rise, ramp_intervals, receiving_adjustment)
from map_generation.surface_audit import TopSurface, road_domains
from map_generation.access_fusion import restore_partition_boundaries
from map_generation.pavement_contacts import clearance_findings, keep_pavement_exposed, source_clearance_regions
from map_generation.export_geometry import edge_group_labels
from map_generation.surface_repair import carve_added_surfaces, clear_curb_fronts
from map_generation.roadside_grading import contact_edges, fit_ground, refine_ground
from map_generation.roadside_terrain import smooth_graded_fans
from scripts.scene.repair_support_surface import close_surface_edges


def curb_face_panel(line,st,side,base,top,offset=.01):
    sides = cross_section_xy(line,st,side,offset)
    xy = sides[[0,1,1,0],[1,1,2,2]]
    ids = [0,1,1,0]
    roof = np.column_stack((xy,np.maximum(top,base)[ids]+.0005))
    floor = np.column_stack((xy,base[ids]-.0005))
    faces = np.array([[0,1,2],[0,2,3]])
    if np.cross(roof[1]-roof[0],roof[2]-roof[0])[2]<0:
        faces = faces[:,::-1]
    return roof[faces],floor[faces]


def measured_edge_panels(spec,line,heights):
    panels = []
    for item in spec.get('terrain_front_edges',[]):
        wall = shapely.LineString(item['edge_local_xy_m'])
        if not item.get('evidence') or not wall.length:
            raise ValueError('A terrain edge in front of the curb needs its measured line and source evidence')
        knots = np.r_[0.,np.linalg.norm(np.diff(np.asarray(wall.coords),axis=0),axis=1).cumsum()]
        st = np.unique(np.r_[knots,np.linspace(0.,wall.length,max(2,int(np.ceil(wall.length/.05))+1))])
        points = shapely.line_interpolate_point(wall,st)
        source = shapely.line_interpolate_point(line,shapely.line_locate_point(line,points))
        base,top,_ = heights(shapely.get_coordinates(source))
        for i in range(len(st)-1):
            if st[i+1]-st[i] > 1e-7 and np.max(top[i:i+2]-base[i:i+2])>.003:
                panels.append(curb_face_panel(wall,st[i:i+2],'left',base[i:i+2],top[i:i+2],.001))
    return panels


def curb_faces(vertices,faces,polygon,line,spec,heights,opening_volumes,front_panels):
    openings = opening_intervals(spec,line)
    def quad(a,b,c,d):
        k = len(vertices)
        vertices.extend([a,b,c,d])
        faces.extend([[k,k+1,k+2],[k,k+2,k+3]])
    def point(xy,z):
        return [*xy,z]
    for ring in [polygon.exterior,*polygon.interiors]:
        xy = np.asarray(ring.coords)[:,:2]
        base,top,_ = heights(xy)
        for i,(a,b) in enumerate(zip(xy,xy[1:])):
            intervals = []
            selected_front = front_panels is not None and spec.get('fit_road_edge')
            if (openings or selected_front) and line.distance(shapely.Point(a))<1e-6 and line.distance(shapely.Point(b))<1e-6:
                sa,sb = (line.project(shapely.Point(p)) for p in (a,b))
                intervals = [r for r in openings if max(sa,sb)>r[0] and min(sa,sb)<r[1] and abs(sa-sb)>1e-8]
                if selected_front and abs(sa-sb)>1e-6 and np.max(top[i:i+2]-base[i:i+2])>.003:
                    front_panels.append(curb_face_panel(line,np.array([sa,sb]),spec['side'],base[i:i+2],top[i:i+2]))
            if not intervals:
                quad(point(a,top[i]),point(b,top[i+1]),point(b,base[i+1]-CURB_TOE_DEPTH_M),point(a,base[i]-CURB_TOE_DEPTH_M))
                continue
            cuts = sorted({0.,1.,*((s-sa)/(sb-sa) for r in intervals for s in r[:2] if min(sa,sb)<s<max(sa,sb))})
            for ta,tb in zip(cuts,cuts[1:]):
                st = sa+np.array([ta,tb])*(sb-sa)
                front = np.stack((a+ta*(b-a),a+tb*(b-a)))
                p,q = front
                floor,z,_ = heights(front)
                opening = next((r for r in intervals if r[0]<st.mean()<r[1]),None)
                if opening is None:
                    quad(point(p,z[0]),point(q,z[1]),point(q,floor[1]-CURB_TOE_DEPTH_M),point(p,floor[0]-CURB_TOE_DEPTH_M))
                    continue
                lo,hi,sill,height,recess = opening
                bottom = floor+sill
                ceiling = bottom+height
                if np.any(ceiling>=z):
                    raise ValueError('The curb opening intersects the walking surface: '+spec['id'])
                back = cross_section_xy(line,st,spec['side'],recess)[:,2,:]
                u,v = back
                if opening_volumes is not None:
                    approach = min(.08,(hi-lo)/4)
                    front_clear = front-(back-front)*(approach/recess)
                    roof = np.column_stack((np.stack((front_clear[0],front_clear[1],v,u)),ceiling[[0,1,1,0]]))
                    corners = [[0,1,2],[0,2,3]]
                    if np.cross(roof[1]-roof[0],roof[2]-roof[0])[2]<0:
                        corners = [f[::-1] for f in corners]
                    opening_volumes.setdefault(height,[]).append(dict(id=spec['id']+'/inlet',vertices=roof.tolist(),faces=corners))
                quad(point(p,z[0]),point(q,z[1]),point(q,ceiling[1]),point(p,ceiling[0]))
                quad(point(p,bottom[0]),point(q,bottom[1]),point(q,floor[1]-CURB_TOE_DEPTH_M),point(p,floor[0]-CURB_TOE_DEPTH_M))
                quad(point(u,ceiling[0]),point(v,ceiling[1]),point(v,bottom[1]),point(u,bottom[0]))
                quad(point(p,ceiling[0]),point(q,ceiling[1]),point(v,ceiling[1]),point(u,ceiling[0]))
                quad(point(u,bottom[0]),point(v,bottom[1]),point(q,bottom[1]),point(p,bottom[0]))
                if min(abs(st[0]-lo),abs(st[0]-hi))<1e-7:
                    quad(point(p,ceiling[0]),point(u,ceiling[0]),point(u,bottom[0]),point(p,bottom[0]))
                if min(abs(st[1]-lo),abs(st[1]-hi))<1e-7:
                    quad(point(v,ceiling[1]),point(q,ceiling[1]),point(q,bottom[1]),point(v,bottom[1]))


def measured_walk_cells(parts, line, spec):
    stations = np.array([s for s, _ in spec['curb_height_profile_m'] if 0 < s < line.length])
    if not len(stations):
        return parts, parts
    rails = cross_section_xy(line, stations, spec['side'], 1.)
    origin = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    outward = rails[:, 2] - origin
    cuts = shapely.linestrings(np.stack((origin-.001*outward, origin+2*spec['width_m']*outward),axis=1))
    roofs, shells = [], []
    for part in parts:
        edges = shapely.union_all([part.boundary,*cuts], grid_size=1e-8)
        cells = [p for p in polygonize(edges) if part.covers(p.representative_point())]
        roofs.extend(cells)
        shells.extend(shapely.get_parts(shapely.orient_polygons(shapely.union_all(cells),exterior_cw=True)))
    return roofs, shells


def build_strip(spec, pavement=None, earth=None, band=1., opening_volumes=None, front_panels=None):
    original = spec
    spec,_ = joined_strip(spec)
    if pavement is not None and spec.get('fit_road_edge'):
        spec = fit_to_pavement(spec,pavement,earth,band)
    source = np.asarray(spec['polyline_local_xyz_m'], float)
    lengths = np.linalg.norm(np.diff(source[:, :2], axis=0), axis=1)
    stations = np.r_[0., np.cumsum(lengths)]
    line = shapely.LineString(source[:, :2])
    intervals = ramp_intervals(spec,line)
    direction = -1. if spec.get('side', 'right') == 'right' else 1.
    polygon = (shapely.from_wkt(spec['footprint_wkt']) if 'footprint_wkt' in spec else
               line.buffer(direction*spec['width_m'], single_sided=True, join_style='round'))
    parts = [p for p in shapely.get_parts(polygon) if p.geom_type == 'Polygon' and p.area > 1e-7]
    if not parts:
        raise ValueError('Pedestrian strip has no walking surface: '+spec['id'])
    parts = [shapely.orient_polygons(shapely.segmentize(p,.4), exterior_cw=True) for p in parts]
    roofs, shells = measured_walk_cells(parts,line,spec) if spec.get('curb_height_profile_m') else (parts,parts)
    triangles = [t for p in roofs for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p))]
    inferred = spec.get('kind') == 'inferred_street_curb'
    vertices=[];faces=[];edge_raises=[]
    def heights(xy):
        points=shapely.points(xy)
        st=shapely.line_locate_point(line, points)
        base=np.interp(st,stations,source[:,2])
        edge=profile_rise(spec,st,intervals,0.)
        fraction=np.clip(shapely.distance(points,line)/spec['width_m'],0.,1.)
        top = base+profile_rise(spec,st,intervals,fraction*spec['width_m'])
        if inferred and earth is not None:
            soil = earth.heights(xy,base,band,top=True)
            if not spec.get('fit_roadside_ground'):
                top = np.fmax(top,soil+.015)
            base = np.fmin(base,soil)
        return base, top+receiving_adjustment(spec,st,stations,source[:,2],intervals,fraction*spec['width_m']), edge
    xy = np.vstack([np.asarray(t.exterior.coords)[:3,:2] for t in triangles])
    _,z,edge = heights(xy)
    vertices = np.column_stack([xy,z]).tolist()
    indices = np.arange(len(xy)).reshape(-1,3)
    tri = xy[indices]
    flip = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]) < 0
    indices[flip] = indices[flip,::-1]
    faces = indices.tolist()
    edge_raises = edge.tolist()
    top_face_count=len(faces)
    for part in shells:
        curb_faces(vertices,faces,part,line,spec,heights,opening_volumes,front_panels)
    if front_panels is not None:
        front_panels.extend(measured_edge_panels(spec,line,heights))
    return dict(id=spec['id'],kind='inferred_street_curb' if inferred else 'observed_pedestrian_strip',vertices=vertices,faces=faces,
                source_lane_ids=spec.get('source_lane_ids',[]),source_condition=original if original.get('end_joins') else spec,
                source_lane_id=spec['id'],top_face_count=top_face_count), dict(id=spec['id'],length_m=float(stations[-1]),
                    area_m2=float(polygon.area),valid_polygon=bool(polygon.is_valid),
                    width_m=spec['width_m'],curb_height_m=spec['curb_height_m'],
                    minimum_edge_raise_m=float(min(edge_raises)),maximum_edge_raise_m=float(max(edge_raises)),
                    method='Source polyline single-sided finite buffer with constrained triangulation; source edge and explicit flush ramp profile retained.',
                    ramps=spec.get('ramps',[]))


def clear_curb_openings(terrain,volumes):
    report = terrain.get('report',{})
    cuts = []
    for height,roofs in volumes.items():
        terrain = carve_added_surfaces(terrain,roofs,.0005,lower=-height-.0005,close_edges=False)
        cut = terrain['report']['added_surface_cut']
        cuts.append(dict(height_m=height,curbs=sorted(set(cut['surface_ids'])),affected_faces=cut['affected_faces']))
    if cuts:
        terrain['report'] = dict(report,curb_openings=cuts)
    return terrain


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['scene','roads','terrain','conditions','output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--existing',type=Path,help='Keep installed pedestrian meshes when adding street frontages')
    p.add_argument('--edge-groups',type=Path,help='Native wall groups indexed on the input terrain')
    p.add_argument('--grade-reference',type=Path,help='Terrain before roadside grading when revisiting a built surface')
    a=p.parse_args();r=lambda f:json.loads(f.read_text())
    scene,roads,terrain,condition=restore_partition_boundaries(r(a.scene)),r(a.roads),r(a.terrain),r(a.conditions)
    a.output.mkdir(parents=True,exist_ok=True)
    strips=[];records=[];opening_volumes={};front_panels=[]
    existing=r(a.existing)['meshes'] if a.existing else []
    installed={m['id'] for m in existing}
    if a.edge_groups:
        groups = r(a.edge_groups)['groups']
        n_faces = len(terrain['seam_faces'])
        labels = edge_group_labels(n_faces,groups)
        terrain['seam_face_parents'] = np.arange(n_faces)
        if not (condition.get('prepared_terrain') or 'final_surface_edge_closure' in terrain.get('report',{})):
            p.error('--edge-groups requires prepared terrain with its installed wall faces')
    band = condition.get('level_tolerance_m',1.)
    pavement = earth = None
    if any(spec.get('fit_road_edge') for spec in condition['strips']):
        pavement, earth = TopSurface(roads['meshes']), TopSurface([terrain])
    elif any(spec.get('kind')=='inferred_street_curb' for spec in condition['strips']):
        earth = TopSurface([terrain])
    for spec in condition['strips']:
        if spec['id'] in installed:
            continue
        mesh,report=build_strip(spec,pavement,earth,band,opening_volumes,front_panels)
        if not report['valid_polygon']:raise ValueError('Selected pedestrian strip folds: '+spec['id'])
        strips.append(mesh);records.append(report)
    tops=[dict(m,faces=m['faces'][:m['top_face_count']]) for m in strips
          if m['kind']!='inferred_street_curb' or m['source_condition'].get('fit_roadside_ground')]
    if condition.get('fit_roadside_ground'):
        earth = earth or TopSurface([terrain])
        for mesh in existing:
            if mesh.get('kind') != 'inferred_street_curb':
                continue
            top = np.asarray(mesh['faces'][:mesh['top_face_count']],dtype=int)
            mid = np.asarray(mesh['vertices'])[top].mean(1)
            if np.isfinite(earth.heights(mid[:,:2],mid[:,2],band)).any():
                tops.append(dict(mesh,faces=top.tolist()))
    combined=dict(roads,meshes=roads['meshes']+tops)
    if not tops:
        final = terrain
    elif condition.get('prepared_terrain') or 'final_surface_edge_closure' in terrain.get('report',{}):
        final = carve_added_surfaces(terrain,tops,band,roads=roads['meshes'],sidewalks=existing+strips,
                                     clearance=condition.get('terrain_protrusion_tolerance_m',.003))
        (a.output/'surface_contacts.json').write_text(json.dumps([final['report']['added_surface_cut']])+'\n')
    else:
        scene=dict(scene,terrain=dict(scene['terrain'],vertices=terrain['vertices'],faces=terrain['faces']))
        (a.output/'carved').mkdir(exist_ok=True)
        prepare_terrain(scene,combined,a.output/'carved',close_edges=False)
        final=r(a.output/'carved/terrain_mesh.json')
        close_surface_edges(final,combined)
    final = clear_curb_openings(clear_curb_fronts(final,front_panels),opening_volumes)
    grading = {}
    if condition.get('fit_roadside_ground') or a.grade_reference:
        pavement = pavement or TopSurface(roads['meshes'])
        walks = TopSurface(existing+strips)
        tolerance = condition.get('ground_join_tolerance_m',.06)
        protected = shapely.from_wkt(condition['registered_ground_wkt']) if condition.get('registered_ground_wkt') else None
        earth = TopSurface([final])
        original = TopSurface([r(a.grade_reference)]) if a.grade_reference else earth
        edges,before = contact_edges(scene,roads['meshes'],existing+strips,final,pavement,
                                      earth,walks,band,tolerance,protected_ground=protected)
        final,changes = fit_ground(final,edges,pavement,band,measured_walks=existing+strips,
                                   protected_ground=protected,walk_surface=walks)
        refined = 0
        if len(edges):
            earth = TopSurface([final])
            residual,_ = contact_edges(scene,roads['meshes'],existing+strips,final,pavement,earth,walks,band,
                                       tolerance,failed_only=True,protected_ground=protected)
            final,refined = refine_ground(final,residual,earth,pavement,walks,band,protected)
        grading = dict(before=before,updated_vertices=changes,refined_faces=refined)
        if any(changes.values()) or refined or a.grade_reference:
            paving = TopSurface(roads['meshes']+existing+strips)
            final,fans = smooth_graded_fans(final,original,band,protected,pavement=paving)
            grading['smoothed_ground_patches'] = fans
            regions = condition.get('pavement_clearance_regions',[])
            if any(r.get('source_lane_ids') for r in regions):
                domains = road_domains(scene['fusion_map']['lanes'],shapely.box(*np.asarray(scene['map_region_bbox_local_xy']).ravel()))
                regions = source_clearance_regions(regions,domains)
            affected = [r['region'] for r in clearance_findings(final,pavement,regions,band) if r['faces']]
            final,intrusions = keep_pavement_exposed(final,pavement,affected,band,condition.get('terrain_protrusion_tolerance_m',.003))
            grading.update(pavement_regions=[r['id'] for r in affected],cleared_terrain_faces=len(intrusions))
        (a.output/'roadside_ground.json').write_text(json.dumps(grading)+'\n')
    if a.edge_groups:
        parents = final.pop('seam_face_parents')
        owners = np.full(len(parents),-1,dtype=int)
        owners[parents>=0] = labels[parents[parents>=0]]
        updated,removed = [],[]
        for i,group in enumerate(groups):
            indices = np.flatnonzero(owners==i)
            if len(indices):
                updated.append(dict(group,face_indices=indices.tolist()))
            else:
                removed.append(group['id'])
        (a.output/'native_wall_groups.json').write_text(json.dumps(dict(groups=updated,removed_groups=removed))+'\n')
        (a.output/'native_wall_parents.json').write_text(json.dumps(dict(input_faces=n_faces,source_face_indices=parents.tolist()))+'\n')
    if not strips:
        empty = dict(asset_name=condition['asset_name'],components=[],scope=condition['scope'])
        for name,value in [('pedestrian_meshes',dict(meshes=existing)),('terrain_mesh',final),
                           ('rigid_condition',empty),('report',dict(strips=[],roadside_ground=grading))]:
            (a.output/(name+'.json')).write_text(json.dumps(value)+'\n')
        return
    origin=np.mean(np.concatenate([np.asarray(m['vertices']) for m in strips]),axis=0)
    vertices=np.concatenate([np.asarray(m['vertices']) for m in strips])
    dimensions=np.ptp(vertices-origin,axis=0)
    rigid=dict(asset_name=condition['asset_name'],materials={'concrete':dict(color=[.42,.41,.38],roughness=.96)},
        expected_dimensions_lwh_m=dimensions.tolist(),components=[dict(type='mesh',name=m['id'],
            vertices_m=(np.asarray(m['vertices'])-origin).tolist(),faces=m['faces'],material='concrete')for m in strips],
        placement_origin_local_xyz_m=origin.tolist(),scope=condition['scope'])
    outputs={'terrain_mesh.json':final,'pedestrian_meshes.json':dict(meshes=existing+strips),
             'rigid_condition.json':rigid,'report.json':dict(source_condition=str(a.conditions),strips=records,roadside_ground=grading,
                source_road_geometry_unchanged=True,source_navigation_unchanged=True,
                terrain_method='Existing current terrain clipped only where selected road/sidewalk support exists; closures rebuilt against the final complete union.',
                placement_origin_local_xyz_m=origin.tolist(),scope=condition['scope'])}
    for name,value in outputs.items():(a.output/name).write_text(json.dumps(value)+'\n')
    print(json.dumps(outputs['report.json'],indent=2))


if __name__=='__main__':main()
