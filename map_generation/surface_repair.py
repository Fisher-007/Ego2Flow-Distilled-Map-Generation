"""Cut road and sidewalk footprints into the terrain."""
from collections import defaultdict

import numpy as np
import shapely

from .av2_surfaces import mesh_triangles, plane_z
from .curb_fronts import steep_terrain_faces

_UNIT = np.array([[0.,0.],[1.,0.],[0.,1.]])


def _cut_polygon(triangle, top, band, lower=None, bottom=None):
    xy = triangle[:,:2]
    edges = np.roll(top[:,:2],-1,axis=0)-top[:,:2]
    rel = xy[:,None,:]-top[None,:,:2]
    inside = edges[None,:,0]*rel[:,:,1] - edges[None,:,1]*rel[:,:,0]
    if np.any(inside.max(axis=0) < -1e-11):
        return None
    z = plane_z(np.repeat(top[None],3,axis=0),xy)
    dz = triangle[:,2]-z
    above = (dz-(-band if lower is None else lower) if bottom is None else
             triangle[:,2]-plane_z(np.repeat(bottom[None],3,axis=0),xy))
    bounds = np.column_stack((inside,band-dz,above))
    if np.any(bounds.max(axis=0)<-1e-11):
        return None
    poly = list(_UNIT)
    for f0,f1,f2 in bounds.T:
        if min(f0,f1,f2) >= -1e-11:
            continue
        if not poly:
            return None
        grad = np.array([f1-f0,f2-f0])
        clipped = []
        for a,b in zip(poly,poly[1:]+poly[:1]):
            sa,sb = f0+a@grad,f0+b@grad
            if sa >= 0:
                clipped.append(a)
            if (sa>=0) != (sb>=0):
                clipped.append(a+(b-a)*sa/(sa-sb))
        poly = clipped
    if len(poly) >= 3:
        part = shapely.MultiPoint(poly).convex_hull
        if part.area > 1e-12:
            return part
    return None


def subtract_face_regions(vertices, faces, cuts):
    if not cuts:
        return vertices,faces,np.arange(len(faces))
    verts = np.asarray(vertices,dtype=float)
    indices = np.asarray(faces,dtype=int)
    tri = verts[indices]
    unit = shapely.Polygon(_UNIT)
    keep = np.ones(len(indices),dtype=bool)
    new = []
    parents = []
    for i,pieces in cuts.items():
        keep[i] = False
        removed = shapely.union_all(pieces,grid_size=1e-10)
        remain = shapely.difference(unit,removed,grid_size=1e-10)
        fragments = shapely.get_parts(shapely.constrained_delaunay_triangles(remain))
        fragments = fragments[shapely.area(fragments)>1e-12]
        if len(fragments):
            uv = shapely.get_coordinates(shapely.orient_polygons(fragments)).reshape(-1,4,2)[:,:3]
            new.extend(tri[i,0]+uv@(tri[i,1:]-tri[i,0]))
            parents.extend([i]*len(uv))
    updated_vertices = list(vertices)
    updated_faces = indices[keep].tolist()
    if new:
        new = np.asarray(new).reshape(-1,3)
        updated_faces.extend((len(verts)+np.arange(len(new)).reshape(-1,3)).tolist())
        updated_vertices.extend(new.tolist())
    return updated_vertices,updated_faces,np.r_[np.flatnonzero(keep),np.asarray(parents,dtype=int)]


def retain_pavement_material(terrain, result, parents):
    if 'pavement_face_indices' in terrain:
        paved = np.zeros(len(terrain['faces']),dtype=bool)
        paved[np.asarray(terrain['pavement_face_indices'],dtype=int)] = True
        result['pavement_face_indices'] = np.flatnonzero(paved[parents]).tolist()


def retain_edge_parents(terrain, result, parents):
    if 'seam_face_parents' in terrain:
        result['seam_face_parents'] = np.asarray(terrain['seam_face_parents'])[parents]


def _internal_wall_cuts(tri, cuts, tree, tops, band, lower):
    pieces = [(i,p) for i,parts in cuts.items() for p in parts]
    walls = tri[[i for i,_ in pieces]]
    uv = shapely.get_coordinates(shapely.centroid([p for _,p in pieces]))
    centers = walls[:,0] + np.einsum('ij,ijk->ik',uv,walls[:,1:]-walls[:,:1])
    normal = np.cross(walls[:,1]-walls[:,0],walls[:,2]-walls[:,0])
    length = np.linalg.norm(normal[:,:2],axis=1)
    vertical = abs(normal[:,2]) < 1e-6*length
    offset = normal[:,:2]/np.maximum(length[:,None],1e-12)*1e-7
    probes = (centers[:,None,:2]+np.array([-1.,1.])[None,:,None]*offset[:,None]).reshape(-1,2)
    rows,faces = tree.query(shapely.points(probes),predicate='intersects')
    dz = centers[rows//2,2] - plane_z(tops[faces],probes[rows])
    covered = np.zeros(len(probes),bool)
    covered[rows[(dz>=(-band if lower is None else lower)) & (dz<=band)]] = True
    result = defaultdict(list)
    for k in np.flatnonzero(~vertical | covered.reshape(-1,2).all(1)):
        i,part = pieces[k]
        result[i].append(part)
    return result


def _cut_faces(vertices, faces, tops, tree, band, lower=None, bottoms=None, selected=None, affected=None,
               preserve_banks=False):
    cuts = defaultdict(list)
    if len(faces):
        tri = np.asarray(vertices)[np.asarray(faces)]
        indices = np.arange(len(tri)) if selected is None else selected
        xy = tri[indices, :, :2]
        low,high = xy.min(axis=1),xy.max(axis=1)
        pairs = tree.query(shapely.box(low[:,0],low[:,1],high[:,0],high[:,1]))
        for face, patch in zip(indices[pairs[0]], pairs[1]):
            part = _cut_polygon(tri[face],tops[patch],band,lower,None if bottoms is None else bottoms[patch])
            if part is not None:
                cuts[int(face)].append(part)
    if preserve_banks and cuts:
        cuts = _internal_wall_cuts(tri,cuts,tree,tops,band,lower)
    if affected is not None:
        affected.extend(faces[i] for i in cuts)
    vertices,faces,parents = subtract_face_regions(vertices,faces,cuts)
    return vertices,faces,parents,len(cuts)


def clear_curb_fronts(terrain,panels):
    if not panels:
        return terrain
    tops = np.concatenate([p[0] for p in panels])
    bottoms = np.concatenate([p[1] for p in panels])
    winding = np.cross(tops[:,1]-tops[:,0],tops[:,2]-tops[:,0])[:,2]
    valid = abs(winding)>1e-12
    tops,bottoms,winding = tops[valid],bottoms[valid],winding[valid]
    tops[winding<0],bottoms[winding<0] = tops[winding<0,::-1],bottoms[winding<0,::-1]
    tree = shapely.STRtree(shapely.polygons(tops[:,:,:2]))
    result = dict(terrain)
    count = 0
    if terrain.get('seam_faces'):
        result['seam_vertices'],result['seam_faces'],parents,count = _cut_faces(
            terrain['seam_vertices'],terrain['seam_faces'],tops,tree,0.,bottoms=bottoms)
        retain_edge_parents(terrain,result,parents)
    terrain_count = 0
    if terrain.get('faces'):
        steep = steep_terrain_faces(np.asarray(terrain['vertices'])[terrain['faces']])
        if len(steep):
            result['vertices'],result['faces'],parents,terrain_count = _cut_faces(
                terrain['vertices'],terrain['faces'],tops,tree,0.,bottoms=bottoms,selected=steep)
            retain_pavement_material(terrain,result,parents)
    result['report'] = dict(terrain.get('report',{}),
                            curb_fronts=dict(affected_edge_faces=count,affected_terrain_faces=terrain_count))
    return result


def carve_added_surfaces(terrain, meshes, band=1., lower=None, *, roads=(), sidewalks=(),
                         clearance=.003, close_edges=True):
    meshes = [m for m in meshes if len(m['faces'])]
    if not meshes:
        return terrain
    tops = np.concatenate([mesh_triangles(m) for m in meshes])
    nz = np.cross(tops[:,1]-tops[:,0],tops[:,2]-tops[:,0])[:,2]
    tops = tops[nz>1e-12]
    tree = shapely.STRtree(shapely.polygons(tops[:,:,:2]))
    result = dict(terrain)
    counts = {}
    affected = []
    for prefix in ('','seam_'):
        v,f = prefix+'vertices',prefix+'faces'
        if f in terrain:
            result[v],result[f],parents,counts[f] = _cut_faces(terrain[v],terrain[f],tops,tree,band,lower,
                affected=affected if not prefix and close_edges else None, preserve_banks=bool(prefix and close_edges))
            if not prefix:
                retain_pavement_material(terrain,result,parents)
            else:
                retain_edge_parents(terrain,result,parents)
    report = dict(affected_faces=counts,level_tolerance_m=band,surface_ids=[m['id'] for m in meshes])
    if close_edges:
        from .surface_joins import close_cut_banks
        result,report['banks'] = close_cut_banks(result,terrain,affected,meshes,roads,sidewalks,band,clearance)
    result['report'] = dict(terrain.get('report',{}),added_surface_cut=report)
    return result


def fit_approach_grades(meshes, center, spec, level_tolerance_m):
    from .surface_audit import TopSurface
    refs = spec['reference_mesh_ids']
    mutable = spec['mutable_mesh_ids']
    indices = {}
    for i, mesh in enumerate(meshes):
        indices.setdefault(mesh['id'], []).append(i)
    surface = TopSurface([meshes[i] for k in refs for i in indices[k]])
    outer = float(spec.get('blend_radius_m',3.5))
    inner = float(spec.get('full_weight_radius_m',1.25))
    band = float(spec.get('height_band_m',level_tolerance_m))
    if not 0 <= inner < outer or band <= 0:
        raise ValueError('Use a positive height band and a blend radius outside the full-weight radius')
    changed = []
    for index in sorted({i for k in mutable for i in indices[k]}):
        mesh = meshes[index]
        if mesh['id'] in refs or mesh.get('kind') in ('av2_boundary_surface','av2_grounded_junction'):
            raise ValueError('A measured road reference cannot be an editable approach: '+mesh['id'])
        xyz = np.asarray(mesh['vertices'],dtype=float)
        distance = np.linalg.norm(xyz[:,:2]-center,axis=1)
        ids = np.flatnonzero(distance < outer)
        if not len(ids):
            continue
        points = shapely.points(xyz[ids,:2])
        faces = surface.tree.nearest(points)
        nearest = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(surface.polys[faces],points),0))
        target = plane_z(surface.tri[faces],nearest)
        weight = np.clip((outer-distance[ids])/(outer-inner),0.,1.)
        delta = (target-xyz[ids,2]) * weight**2 * (3.-2.*weight)
        close = np.linalg.norm(nearest-xyz[ids,:2],axis=1) <= outer
        delta[~close | (abs(target-xyz[ids,2]) > band)] = 0.
        xyz[ids,2] += delta
        meshes[index] = dict(mesh,vertices=xyz.tolist())
        changed.append(dict(mesh=mesh['id'],changed_vertices=int((abs(delta)>1e-6).sum()),
                            max_vertical_change_m=float(abs(delta).max())))
    return changed


def fit_source_aprons(roads, scene, geometry, selection):
    meshes = list(roads['meshes'])
    sources = {a['id']:a for a in scene['assets'] if a.get('kind')=='drivable_area'}
    gaps = {row['id']:row for row in geometry['road_gaps']}
    domains, records = {}, []
    for item in selection['gaps']:
        spec = item.get('source_apron')
        if not spec:
            continue
        gap = gaps[item['id']]
        refs = spec['reference_mesh_ids']
        mutable = spec['mutable_mesh_ids']
        if not refs or not mutable or not gap.get('source_drivable_ids') or not item.get('evidence'):
            raise ValueError('Select measured road references, inferred approaches and an observed apron')
        patch = shapely.geometry.shape(gap['geometry'])
        extent = shapely.union_all([shapely.make_valid(shapely.Polygon(np.asarray(sources[k]['boundary'])[:,:2]))
                                    for k in gap['source_drivable_ids']])
        domain = patch.buffer(spec.get('apron_buffer_m',.45),quad_segs=8).intersection(extent)
        if domain.is_empty:
            raise ValueError('The selected apron has no registered source coverage')
        domains[item['id']] = domain
        center = np.asarray(patch.intersection(extent).centroid.coords[0])[:2]
        changed = fit_approach_grades(meshes,center,spec,geometry['level_tolerance_m'])
        records.append(dict(gap=item['id'],source_areas=gap['source_drivable_ids'],reference_meshes=refs,
                            apron_area_m2=domain.area,approaches=changed,evidence=item['evidence']))
    return dict(roads,meshes=meshes),domains,records


def _level(lane):
    tags = lane.get('source_tags',{})
    if tags.get('layer') is not None:
        return str(tags['layer'])
    if tags.get('bridge') not in (None,'no'):
        return '1'
    if tags.get('tunnel') not in (None,'no'):
        return '-1'
    return '0'


def polygon_record(polygon):
    return dict(polygon_xy_m=list(polygon.exterior.coords),
                holes_xy_m=[list(r.coords) for r in polygon.interiors])


def physical_gap_parts(row):
    if 'surveyed_floor' not in row:
        yield row
        return
    for n, part in enumerate(row['surveyed_floor']['uncovered_parts'], 1):
        low, high = part['z_range_m']
        yield dict(row, id=f"{row['id']}:surveyed-{n}", parent_gap=row['id'], geometry=part['geometry'],
                   reference_z_m=(low + high)/2, surveyed_z_range_m=[low, high])


def joined_regions(scene, roads, audit, approach_m=4.):
    lanes = {l['id']:l for l in scene['fusion_map']['lanes']}
    features = defaultdict(list)
    for row in audit['road_steps'] + audit['pavement_seams'] + audit['road_gaps']:
        if row['kind']=='road_gap':
            if not (row['between_road_faces'] or row['centerline_intersection_m']>.02 or not row['inferred_boundary']):
                continue
            candidates = [(part, shapely.geometry.shape(part['geometry'])) for part in physical_gap_parts(row)]
        else:
            candidates = [(row, shapely.Point(row['location_xy_m']))]
        level = row.get('source_layer') or _level(lanes[row['owner']])
        features[level].extend(candidates)
    meshes = [m for m in roads['meshes'] if m['faces']]
    bounds = []
    levels = []
    for m in meshes:
        xyz = np.asarray(m['vertices'])
        bounds.append(shapely.box(*xyz[:,:2].min(0),*xyz[:,:2].max(0)))
        known = [m.get(k) for k in ('source_lane_id','from_source_lane_id','to_source_lane_id')]
        known.extend(m.get('source_lane_ids') or [])
        levels.append({_level(lanes[k]) for k in known if k in lanes})
    mesh_tree = shapely.STRtree(bounds)
    result = []
    for level,entries in sorted(features.items()):
        shapes = [s for _,s in entries]
        tree = shapely.STRtree(shapes)
        combined = shapely.union_all(shapely.buffer(shapes,approach_m,quad_segs=3))
        for polygon in shapely.get_parts(combined):
            region = polygon.simplify(min(.12,approach_m/10),preserve_topology=True)
            nearby = [entries[i] for i in tree.query(region,predicate='intersects')]
            if not nearby:
                continue
            refs = np.asarray([r['reference_z_m'] for r,_ in nearby])
            allowed = []
            for i in mesh_tree.query(region,predicate='intersects'):
                m = meshes[i]
                if levels[i] and level not in levels[i]:
                    continue
                tri = mesh_triangles(m)
                xy = shapely.polygons(tri[:,:,:2])
                touched = tri[shapely.intersects(xy,region)]
                if not len(touched):
                    continue
                if touched[:,:,2].min() <= refs.max()+audit['level_tolerance_m'] and touched[:,:,2].max() >= refs.min()-audit['level_tolerance_m']:
                    allowed.append(m['id'])
            seams = [(r,s) for r,s in nearby if r['kind']=='pavement_seam']
            seam_scopes = shapely.union_all([s.buffer(approach_m,quad_segs=3) for _,s in seams])
            gaps = [dict(polygon_record(s),source_gap=r.get('parent_gap',r['id'])) for r,s in nearby if r['kind']=='road_gap']
            result.append(dict(polygon_record(region),mesh_ids=sorted(allowed),source_layer=level,
                finding_ids=list(dict.fromkeys(r.get('parent_gap',r['id']) for r,_ in nearby)),height_solver='direct',profile_screening_weight=.12,
                contact_gap_m=max((r['width_m'] for r,_ in seams),default=0.)*1.05,
                contact_gap_regions=[polygon_record(p) for p in shapely.get_parts(seam_scopes)],
                reviewed_surface_regions=gaps))
    return result
