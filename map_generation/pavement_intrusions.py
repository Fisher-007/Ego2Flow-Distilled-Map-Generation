"""Find terrain faces visible inside a physical road and remove their overlapping portions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import shapely

from scripts.scene.build_assets import BOOLEAN_GRID_M

from .av2_surfaces import plane_z
from .surface_repair import _cut_polygon, retain_edge_parents, retain_pavement_material, subtract_face_regions

_FACE_GRID = 1e-11
_PROBE_M = .001


def observed_bank(triangle, faces):
    if not len(faces):
        return False
    tol = 2*BOOLEAN_GRID_M
    within = ((faces.min(1)<=triangle.min(0)+tol) & (faces.max(1)>=triangle.max(0)-tol)).all(1)
    source = faces[within]
    normal = np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0])
    separation = np.abs(np.einsum('nki,ni->nk',triangle-source[:,:1],normal))
    return np.any(np.max(separation,axis=1)<=tol*np.linalg.norm(normal,axis=1))


def _cover_on_floor(triangle, base, covers, band, lower):
    xy = triangle[:,:2]
    origin, slope = base
    base_z = origin[2] + (xy-origin[:2]) @ slope
    anchor = np.column_stack((xy,base_z))
    hidden = []
    for top,gradient in covers:
        height = top[0,2]+(xy-top[0,:2])@gradient
        layer = height-base_z
        if layer.max() <= 1e-8 or layer.min() > band or (triangle[:,2]-height).min() > lower:
            continue
        covered = _cut_polygon(triangle,top,lower,-band)
        if covered is None:
            continue
        if layer.min() < 1e-8 or layer.max() > band:
            same_floor = _cut_polygon(anchor,top,-1e-8,-band)
            if same_floor is None:
                continue
            covered = covered.intersection(same_floor)
        if covered.area:
            hidden.append(covered)
    return shapely.union_all(hidden, grid_size=_FACE_GRID) if hidden else None


def _covered_area(first, second):
    overlap = shapely.intersection(first, second, grid_size=_FACE_GRID)
    if isinstance(overlap, shapely.GeometryCollection):
        overlap = shapely.union_all([p for p in overlap.geoms if p.area], grid_size=_FACE_GRID)
    return overlap if overlap.area else None


def _split_fragment(triangle, road, part, pavement, gradients, nearby, band, lower, normal, *, measure_cover=False):
    covers = [(pavement.tri[j],gradients[j]) for j in nearby if j != road]
    if not covers:
        return part, None
    base = pavement.tri[road][0], gradients[road]
    hidden = _cover_on_floor(triangle,base,covers,band,lower)
    if hidden is None:
        return part, None
    lateral = np.linalg.norm(normal[:2])
    if lateral > .05:
        for sign in (-1.,1.):
            shifted = triangle.copy()
            shifted[:,:2] += sign*.001*normal[:2]/lateral
            side = _cover_on_floor(shifted,base,covers,band,lower)
            if side is None:
                return part, None
            hidden = _covered_area(hidden, side)
            if hidden is None:
                return part, None
    visible = shapely.difference(part, hidden, grid_size=_FACE_GRID)
    covered = _covered_area(part, hidden) if measure_cover else None
    return visible, covered


def _gradients(triangles):
    normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    return -normals[:,:2]/normals[:,2,None]


def _overlaps(vertices, faces, pavement, band, lower, selection=None, bank_faces=(), inspected=None,
              covered_points=None, gradients=None):
    vertices = np.asarray(vertices,dtype=float)
    indices = np.asarray(faces,dtype=int)
    banks = np.asarray(bank_faces,dtype=float).reshape(-1,3,3)
    if gradients is None:
        gradients = _gradients(pavement.tri)
    all_ids = np.arange(len(indices)) if selection is None else np.asarray(selection,dtype=int)
    for start in range(0,len(all_ids),4096):
        ids = all_ids[start:start+4096]
        tri = vertices[indices[ids]]
        lo,hi = tri[:,:,:2].min(1),tri[:,:,:2].max(1)
        ti,ri = pavement.tree.query(shapely.box(lo[:,0]-.001,lo[:,1]-.001,hi[:,0]+.001,hi[:,1]+.001))
        if not len(ti):
            continue
        top = pavement.tri[ri,0]
        zs = top[:,None,2]+np.einsum('nki,ni->nk',tri[ti,:,:2]-top[:,None,:2],gradients[ri])
        delta = tri[ti,:,2]-zs
        keep = (delta.max(1)>=lower) & (delta.min(1)<=band)
        if not keep.any():
            continue
        shade = defaultdict(list)
        margin = .001*np.linalg.norm(gradients[ri],axis=1)
        potential = (delta.min(1)<=lower+margin) & (delta.max(1)>=-band-margin)
        for j,k in zip(ti[potential],ri[potential]):
            shade[j].append(k)
        ti,ri = ti[keep],ri[keep]
        hulls = shapely.convex_hull(shapely.polygons(tri[:,:,:2]))
        keep = shapely.intersects(hulls[ti],pavement.polys[ri])
        intersections, points, refs = [], [], []
        for j,k in zip(ti[keep],ri[keep]):
            t = tri[j]
            part = _cut_polygon(t,pavement.tri[k],band,lower)
            if part is None:
                continue
            face_normal = np.cross(t[1]-t[0],t[2]-t[0])
            area_scale = np.linalg.norm(face_normal)
            if part.area*area_scale <= 1e-6:
                continue
            normal = face_normal/area_scale
            visible, covered = _split_fragment(t,k,part,pavement,gradients,shade.get(j,()),band,lower,normal,
                                               measure_cover=covered_points is not None)
            if covered is not None and covered.area*area_scale > 1e-6:
                uv = np.asarray(covered.representative_point().coords[0])
                pos = t[0]+uv@(t[1:]-t[0])
                covered_points.append((int(ids[j]),pos,pavement.tri[k,0,2]+(pos[:2]-pavement.tri[k,0,:2])@gradients[k],normal))
            for piece in ((part,) if visible is part else shapely.get_parts(visible)):
                if piece.area*area_scale <= 1e-6:
                    continue
                uv = np.asarray(piece.representative_point().coords[0])
                pos = t[0]+uv@(t[1:]-t[0])
                intersections.append((int(ids[j]),k,piece,pos,normal,piece.area*area_scale))
                points.append(pos[:2])
                refs.append(pavement.tri[k,0,2]+(pos[:2]-pavement.tri[k,0,:2])@gradients[k])
        if not intersections:
            continue
        offsets = _PROBE_M*np.array([[1,0],[-1,0],[0,1],[0,-1]])
        probes = (np.asarray(points)[:,None,:]+offsets).reshape(-1,2)
        support = pavement.heights(probes,np.repeat(refs,4),min(.1,band)).reshape(-1,4)
        enclosed = np.isfinite(support).all(axis=1)
        normal = np.array([item[4] for item in intersections])
        walls = np.flatnonzero(enclosed & (abs(normal[:,2])<1e-6))
        if inspected is None:
            walls = [i for i in walls if observed_bank(vertices[indices[intersections[i][0]]],banks)]
        if len(walls):
            offsets = normal[walls,None,:2]*np.array([-2.,2.])[None,:,None]*BOOLEAN_GRID_M
            close = (np.asarray(points)[walls,None,:]+offsets).reshape(-1,2)
            heights = pavement.heights(close,np.repeat(np.asarray(refs)[walls],2),min(.1,band))
            enclosed[walls] = np.isfinite(heights.reshape(-1,2)).all(axis=1)
            if inspected is not None:
                inspected.update(intersections[i][0] for i in walls if not enclosed[i])
        for i in np.flatnonzero(enclosed):
            yield (*intersections[i],float(refs[i]))


def _measure_terrain_faces(vertices, faces, pavement, gradients, field, band, clearance,
                           banks, inspect, keep_covers, selection):
    found = {}
    inspected = set() if inspect else None
    covered = [] if keep_covers else None
    for i,_,part,point,normal,area,z in _overlaps(vertices,faces,pavement,band,clearance,selection,
                           bank_faces=banks,inspected=inspected,covered_points=covered,gradients=gradients):
        rise = float(point[2]-z)
        entry = found.get(i)
        if entry is None or rise > entry['rise_m']:
            found[i] = dict(id=f'{field}-{i}',field=field,face_index=i,point_enu_m=point.tolist(),
                            road_z_m=z,rise_m=rise,normal=normal.tolist(),visible_fragment_area_m2=float(area))
    witnesses = []
    if covered:
        points = np.array([p for _,p,_,_ in covered])
        heights = pavement.heights(points[:,:2],[z for _,_,z,_ in covered],band,top=True)
        witnesses = [dict(id=f'covered-{field}-{i}',field='covered-'+field,face_index=i,
                     point_enu_m=p.tolist(),road_z_m=float(h),rise_m=float(p[2]-h),normal=n.tolist(),
                     covering_road=True) for (i,p,_,n),h in zip(covered,heights) if np.isfinite(h)]
    return list(found.values()), intrusion_probes(witnesses), inspected


def _open_terrain_worker(inputs):
    global _terrain_inputs
    _terrain_inputs = inputs


def _terrain_worker(bounds):
    return _measure_terrain_faces(*_terrain_inputs, np.arange(*bounds))


def patch_intrusions(terrain, original, pavement, patch, band, clearance):
    slopes = _gradients(pavement.tri)
    findings = []
    for prefix in ('','seam_'):
        field = prefix+'faces'
        if not len(terrain.get(field,())):
            continue
        vertices = np.asarray(terrain[prefix+'vertices'],dtype=float)
        faces = np.asarray(terrain[field],dtype=int)
        split = faces[:,0] >= len(original.get(prefix+'vertices',()))
        indices = np.flatnonzero(split)
        if len(patch.tri):
            lower,upper = shapely.total_bounds(patch.polys).reshape(2,2)
            xy = vertices[faces,:2]
            nearby = ((xy.max(1)>=lower-_PROBE_M) & (xy.min(1)<=upper+_PROBE_M)).all(1)
            ids = np.flatnonzero(nearby & ~split)
            hulls = shapely.convex_hull(shapely.polygons(xy[ids]))
            rows,_ = patch.tree.query(hulls,predicate='dwithin',distance=_PROBE_M)
            indices = np.union1d(indices,ids[rows])
        banks = terrain.get('observed_bank_faces_enu_m',()) if prefix else ()
        hits,_,_ = _measure_terrain_faces(vertices,faces,pavement,slopes,field,band,clearance,
                                          banks,False,False,indices)
        findings.extend(hit for hit in hits if split[hit['face_index']])
        hits = [hit for hit in hits if not split[hit['face_index']]]
        if not hits:
            continue
        points = shapely.points([hit['point_enu_m'][:2] for hit in hits])
        row,face = patch.tree.query(points,predicate='dwithin',distance=_PROBE_M)
        links = shapely.shortest_line(points[row],patch.polys[face])
        z = plane_z(patch.tri[face],shapely.get_coordinates(shapely.get_point(links,-1)))
        on_floor = abs(z-np.asarray([hit['road_z_m'] for hit in hits])[row])<=band
        findings.extend(hits[i] for i in np.unique(row[on_floor]))
    return findings


def terrain_intrusions(terrain, pavement, band=1., clearance=.003, *, inspected_banks=None, cover_controls=None, workers=1):
    rows = []
    gradients = _gradients(pavement.tri)
    for prefix in ('', 'seam_'):
        field = prefix+'faces'
        count = len(terrain.get(field, ()))
        if not count:
            continue
        banks = terrain.get('observed_bank_faces_enu_m',()) if prefix else ()
        inputs = (np.asarray(terrain[prefix+'vertices'],dtype=float),np.asarray(terrain[field],dtype=int),
                  pavement,gradients,field,band,clearance,banks,bool(prefix and inspected_banks is not None),
                  cover_controls is not None)
        if workers > 1 and count > 4096:
            chunks = [(start,min(count,start+4096)) for start in range(0,count,4096)]
            method = 'fork' if 'fork' in multiprocessing.get_all_start_methods() else 'spawn'
            with ProcessPoolExecutor(max_workers=min(workers,len(chunks)),mp_context=multiprocessing.get_context(method),
                                     initializer=_open_terrain_worker,initargs=(inputs,)) as pool:
                results = list(pool.map(_terrain_worker,chunks))
        else:
            results = [_measure_terrain_faces(*inputs,None)]
        witnesses = []
        for findings, covers, inspected in results:
            rows.extend(findings)
            witnesses.extend(covers)
            if inspected:
                inspected_banks.update(inspected)
        if witnesses:
            for row in intrusion_probes(witnesses):
                x,y,_ = row['point_enu_m']
                cell = (int(np.floor(x/10)),int(np.floor(y/10)),int(np.floor(row['road_z_m'])))
                row['id'] += '/'+'/'.join(map(str,cell))
                cover_controls.append(row)
    return rows


def intrusion_probes(rows):
    selected = {}
    for row in rows:
        xyz = row['point_enu_m']
        key = (row['field'],int(np.floor(xyz[0]/10)),int(np.floor(xyz[1]/10)),int(np.floor(row['road_z_m'])))
        if key not in selected or row['rise_m'] > selected[key]['rise_m']:
            selected[key] = row
    return list(selected.values())


def registered_clearance_probes(conditions):
    probes = {}
    for row in conditions:
        if not row.get('evidence'):
            raise ValueError('Identify the native contact and the source of the intended road surface')
        normal = np.asarray(row['normal'], dtype=float)
        xyz = np.asarray(row['point_enu_m'], dtype=float)
        if (xyz.shape != (3,) or normal.shape != (3,) or not np.isfinite([*xyz, *normal, row['road_z_m']]).all()
                or np.linalg.norm(normal) == 0.):
            raise ValueError('A registered terrain probe needs an ENU point, road height and face normal')
        name = row['id']
        probe = dict(row, id='graph/'+name, graph_probe_id=name)
        if name in probes and probes[name] != probe:
            raise ValueError(f'Conflicting terrain observations for graph probe {name}')
        probes[name] = probe
    return list(probes.values())


def clear_intrusions(terrain, pavement, findings, band=1., clearance=.003):
    result = dict(terrain)
    counts = {}
    passes = {}
    for prefix in ('','seam_'):
        v,f = prefix+'vertices',prefix+'faces'
        selected = [row['face_index'] for row in findings if row['field']==f]
        if not selected:
            continue
        parents = np.arange(len(terrain[f]))
        candidates = selected
        banks = terrain.get('observed_bank_faces_enu_m',()) if prefix else ()
        lower = -.03
        passes[f] = []
        while len(candidates):
            cuts = defaultdict(list)
            for i,road,part,*_ in _overlaps(result[v],result[f],pavement,band,lower,candidates,banks):
                if lower == clearance:
                    triangle = np.asarray([result[v][j] for j in result[f][i]])
                    part = _cut_polygon(triangle,pavement.tri[road],band,-.03)
                    lo, hi = triangle[:,:2].min(0)-.001, triangle[:,:2].max(0)+.001
                    nearby = pavement.tree.query(shapely.box(*lo,*hi))
                    slopes = dict(zip(nearby,_gradients(pavement.tri[nearby])))
                    n = np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
                    part, _ = _split_fragment(triangle,road,part,pavement,slopes,nearby,band,-.03,n/np.linalg.norm(n))
                if not part.is_empty:
                    cuts[i].append(part)
            if cuts:
                result[v],result[f],source = subtract_face_regions(result[v],result[f],cuts)
                parents = parents[source]
                candidates = np.flatnonzero(np.isin(source,candidates))
                passes[f].append(len(cuts))
            elif lower == clearance:
                break
            lower = clearance
        if not prefix:
            retain_pavement_material(terrain,result,parents)
        else:
            retain_edge_parents(terrain,result,parents)
        counts[f] = len(selected)
    result['report'] = dict(terrain.get('report',{}),removed_terrain_intrusions=counts,
                            terrain_intrusion_cut_passes=passes)
    return result
