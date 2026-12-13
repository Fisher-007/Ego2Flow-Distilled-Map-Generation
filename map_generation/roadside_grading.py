"""Fit adjoining urban terrain to driveway edges and the backs of sidewalks."""
from itertools import groupby

import numpy as np
import shapely

from .av2_surfaces import mesh_triangles, plane_z
from .roadside_context import URBAN_STREETS
from .roadside_profiles import joined_strip
from .surface_repair import retain_pavement_material


def _rim(mesh):
    triangles = mesh_triangles(mesh)[:mesh.get('top_face_count')]
    up = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,2] > 1e-12
    top = triangles[up]
    edges = np.stack((top,np.roll(top,-1,axis=1)),axis=2).reshape(-1,2,3)
    _,index = np.unique(np.round(edges[:,:,:2],7).reshape(-1,2),axis=0,return_inverse=True)
    _,first,count = np.unique(np.sort(index.reshape(-1,2),axis=1),axis=0,return_index=True,return_counts=True)
    edges = edges[first[count==1]]
    length = np.linalg.norm(edges[:,1,:2]-edges[:,0,:2],axis=1)
    edges,length = edges[length>.001],length[length>.001]
    pieces = np.ceil(length/.4).astype(int)
    owner = np.repeat(np.arange(len(edges)),pieces)
    station = np.arange(len(owner))-np.repeat(np.cumsum(pieces)-pieces,pieces)
    t = np.column_stack((station,station+1))/pieces[owner,None]
    return edges[owner,:1]+t[:,:,None]*(edges[owner,1:]-edges[owner,:1])


def _street_level(tags):
    return tags.get('bridge','no') == 'no' and tags.get('tunnel','no') == 'no' and str(tags.get('layer','0')) == '0'


def contact_edges(scene, roads, sidewalks, terrain, pavement, earth, walks, band, tolerance, *, failed_only=False, protected_ground=None):
    access = {l['id'] for l in scene.get('fusion_map',{}).get('lanes',[])
              if l.get('source_tags',{}).get('highway') == 'service' and _street_level(l['source_tags'])}
    streets = [shapely.LineString(np.asarray(w['reference_line'])[:,:2]) for w in scene.get('roads',[])
               if w.get('tags',{}).get('highway') in URBAN_STREETS and _street_level(w['tags'])]
    street_tree = shapely.STRtree(streets)
    banks = [shapely.MultiPoint(np.asarray(t)[:,:2]).convex_hull for t in terrain.get('observed_bank_faces_enu_m',[])]
    protected = shapely.union_all(banks).buffer(.3)
    if protected_ground is not None:
        protected = protected.union(protected_ground)
    boundary, owners, metadata = [], [], []
    def add(edge,mesh,kind):
        if len(edge):
            owners.extend([len(metadata)]*len(edge))
            boundary.append(edge)
            metadata.append((mesh['id'],kind))
    for mesh in roads:
        if mesh.get('source_lane_id') not in access or not streets:
            continue
        edge = _rim(mesh)
        points = shapely.points(edge[:,:,:2].mean(1))
        near = street_tree.query(points,predicate='dwithin',distance=20.)[0]
        add(edge[np.unique(near)],mesh,'driveway')
    for mesh in sidewalks:
        source = mesh.get('source_condition')
        if not source or 'polyline_local_xyz_m' not in source:
            continue
        profile,_ = joined_strip(source)
        front = shapely.LineString(np.asarray(profile['polyline_local_xyz_m'])[:,:2])
        edge = _rim(mesh)
        back = shapely.distance(shapely.points(edge[:,:,:2].mean(1)),front) > .10
        add(edge[back],mesh,'sidewalk')
    if not boundary:
        return np.empty((0,2,3)),dict(sampled=0,failures=[],controls=[])
    edge = np.concatenate(boundary)
    owner = np.asarray(owners)
    middle = edge.mean(1)
    vector = edge[:,1,:2]-edge[:,0,:2]
    normal = vector[:,[1,0]] * [1.,-1.]
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    outside = middle[:,:2]+normal*.025
    inside = middle[:,:2]-normal*.025
    ref = middle[:,2]
    soil = earth.heights(outside,ref,band,top=True)
    road_z = pavement.heights(outside,ref,band,top=True)
    walk_z = walks.heights(outside,ref,band,top=True)
    paving = np.fmax(road_z,walk_z)
    eligible = np.isfinite(soil) & ~np.isfinite(paving)
    eligible &= ~shapely.intersects(protected,shapely.points(outside))
    ground_side = soil-ref
    failed = eligible & (abs(ground_side)>tolerance)
    failures = []
    for j in np.unique(owner[failed]):
        ix = np.flatnonzero(failed & (owner==j))
        k = ix[np.argmax(abs(ground_side[ix]))]
        name,kind = metadata[j]
        failures.append(dict(surface=name,kind=kind,sections=len(ix),delta_m=float(ground_side[k]),
            target_z_m=float(ref[k]),soil_z_m=float(soil[k]),inside_xy_m=inside[k].tolist(),
            outside_xy_m=outside[k].tolist(),edge_enu_m=edge[k].tolist()))
    controls = []
    for kind in ('driveway','sidewalk'):
        ids = [i for i,(_,use) in enumerate(metadata) if use==kind]
        candidates = np.flatnonzero(eligible & np.isin(owner,ids))
        if not len(candidates):
            continue
        interior = pavement if kind=='driveway' else walks
        measured = interior.heights(inside[candidates],ref[candidates],band,top=True)
        candidates = candidates[np.isfinite(measured) & (abs(measured-ref[candidates])<.02)]
        if len(candidates):
            ranked = candidates[np.argsort(abs(ground_side[candidates]),kind='stable')]
            k = ranked[-1] if abs(ground_side[ranked[-1]])>tolerance else ranked[int(.9*(len(ranked)-1))]
            name = metadata[owner[k]][0]
            controls.append(dict(id='roadside join/'+kind+'/'+name, surface='road_margin' if kind=='driveway' else 'walkway',
                receiving_surface='terrain',points_enu_m=[[*inside[k],ref[k]],[*outside[k],ref[k]]],
                expected_rise_m=0.,tolerance_m=tolerance,evidence='Same-level terrain adjoining '+name))
    if failed_only:
        use = np.zeros(len(edge),dtype=bool)
        if np.any(failed):
            close,_ = shapely.STRtree(shapely.linestrings(edge[failed,:,:2])).query(
                shapely.points(middle[:,:2]),predicate='dwithin',distance=.8)
            use[close] = True
            use &= eligible
    else:
        use = eligible & np.isin(owner,np.unique(owner[failed]))
    return edge[use],dict(sampled=int(eligible.sum()),failures=failures,controls=controls)


def _blend_vertices(vertices, guides, tree, width, band, fixed_pavement=None, fixed_boundary=None,
                    fixed_vertices=(), adjoining=()):
    if not vertices:
        return vertices,0
    xyz = np.asarray(vertices,dtype=float)
    unique,inverse = np.unique(xyz,axis=0,return_inverse=True)
    points = shapely.points(unique[:,:2])
    indices,dist = tree.query_nearest(points,max_distance=width,return_distance=True,all_matches=False)
    ids,nearest = indices
    segments = guides[nearest]
    delta = segments[:,1]-segments[:,0]
    frac = np.clip(((unique[ids,:2]-segments[:,0,:2])*delta[:,:2]).sum(1)/(delta[:,:2]**2).sum(1),0.,1.)
    target = segments[:,0,2]+frac*delta[:,2]
    weight = np.clip((width-dist)/(width-.08),0.,1.)
    weight = weight*weight*(3.-2.*weight)
    weight[abs(target-unique[ids,2])>band] = 0.
    if fixed_pavement is not None:
        paved = fixed_pavement.heights(unique[ids,:2],unique[ids,2],band,top=True)
        target = np.where(np.isfinite(paved),np.minimum(target,paved-.004),target)
    change = (target-unique[ids,2])*weight
    if adjoining:
        xy,level = unique[ids,:2],unique[ids,2]
        attached = np.zeros(len(ids),dtype=bool)
        for offset in ((0.,0.),(.001,0.),(-.001,0.),(0.,.001),(0.,-.001)):
            for surface in adjoining:
                attached |= np.isfinite(surface.heights(xy+offset,level,.002))
        change[attached] = 0.
    if fixed_boundary is not None:
        change[shapely.intersects(fixed_boundary,points[ids])] = 0.
    if len(fixed_vertices):
        change[np.isin(ids,inverse[fixed_vertices])] = 0.
    unique[ids,2] += change
    return unique[inverse].tolist(),int((abs(change)>1e-7).sum())


def registered_faces(vertices, faces, protected):
    if protected is None or protected.is_empty or not len(faces):
        return np.empty(0,dtype=int)
    triangles = np.asarray(vertices)[np.asarray(faces)][:,:,:2]
    lo,hi = triangles.min(1),triangles.max(1)
    boxes = shapely.box(lo[:,0],lo[:,1],hi[:,0],hi[:,1])
    nearby,_ = shapely.STRtree(shapely.get_parts(protected)).query(boxes)
    indices = np.unique(nearby)
    polygons = shapely.convex_hull(shapely.multipoints(triangles[indices]))
    return indices[shapely.intersects(protected,polygons)]


def fit_ground(terrain, edges, pavement, band, width=1.2, *, measured_walks=(), protected_ground=None,
               walk_surface=None):
    if not len(edges):
        return terrain,{}
    tree = shapely.STRtree(shapely.linestrings(edges[:,:,:2]))
    fronts = []
    for mesh in measured_walks:
        spec = mesh.get('source_condition',{})
        if spec.get('fit_road_edge'):
            profile,_ = joined_strip(spec)
            fronts.append(shapely.LineString(np.asarray(profile['polyline_local_xyz_m'])[:,:2]))
    protected = shapely.union_all(fronts).buffer(.10) if fronts else None
    result, counts = dict(terrain),{}
    for key in ('vertices','seam_vertices'):
        if key in terrain:
            faces = np.asarray(terrain[key.replace('vertices','faces')],dtype=int)
            fixed = np.unique(faces[registered_faces(terrain[key],faces,protected_ground)])
            result[key],counts[key] = _blend_vertices(terrain[key],edges,tree,width,band,pavement,
                protected if key=='seam_vertices' else None,fixed,
                (pavement,walk_surface) if walk_surface is not None else (pavement,))
    return result,counts


def refine_ground(terrain, edges, earth, pavement, walks, band, protected_ground=None):
    if not len(edges):
        return terrain,0
    direction = edges[:,1,:2]-edges[:,0,:2]
    normal = direction[:,[1,0]] * [1.,-1.]
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    stations = np.linspace(0.,1.,5)
    profile = edges[:,:1] + (edges[:,1:]-edges[:,:1])*stations[None,:,None]
    distances = np.array([.002,.025,.09,.22])
    xy = (profile[:,:,None,:2]+normal[:,None,None,:]*distances[None,None,:,None]).reshape(-1,2)
    z = np.repeat(profile[:,:,2].ravel(),len(distances))
    ids = shapely.STRtree(shapely.linestrings(edges[:,:,:2])).nearest(shapely.points(xy))
    seg = edges[ids]
    delta = seg[:,1]-seg[:,0]
    t = np.clip(((xy-seg[:,0,:2])*delta[:,:2]).sum(1)/(delta[:,:2]**2).sum(1),0.,1.)
    nearest_z = seg[:,0,2]+t*delta[:,2]
    z = np.where(abs(z-nearest_z)<band,nearest_z,z)
    soil = earth.heights(xy,z,band,top=True)
    fixed = np.fmax(pavement.heights(xy,z,band,top=True),walks.heights(xy,z,band,top=True))
    select = np.isfinite(soil) & ~np.isfinite(fixed)
    if protected_ground is not None:
        select &= ~shapely.intersects(protected_ground,shapely.points(xy))
    xy,z,soil = xy[select],z[select],soil[select]
    depth = np.tile(distances,len(edges)*len(stations))[select]
    z = z+(soil-z)*np.clip((depth-.09)/.35,0.,1.)
    samples,ids = earth.tree.query(shapely.points(xy),predicate='covered_by')
    same = np.abs(plane_z(earth.tri[ids],xy[samples])-soil[samples])<1e-5
    samples,ids = samples[same],ids[same]
    verts = np.asarray(terrain['vertices'])
    faces = np.asarray(terrain['faces'])
    tri = verts[faces]
    up = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]>1e-12
    parents = np.flatnonzero(up)[ids]
    protected_faces = set(registered_faces(verts,faces,protected_ground)) if protected_ground is not None else set()
    order = np.argsort(parents,kind='stable')
    new,source = [],[]
    for face,group in groupby(order,key=parents.__getitem__):
        si = samples[list(group)]
        pieces = [(tri[face],si)]
        if face in protected_faces:
            domain = shapely.Polygon(tri[face,:,:2])
            split = [domain.intersection(protected_ground),domain.difference(protected_ground)]
            pieces = []
            for i,part in enumerate(split):
                tiles = shapely.get_parts(shapely.constrained_delaunay_triangles(part))
                tiles = tiles[shapely.area(tiles)>1e-14]
                if not len(tiles):
                    continue
                corners = shapely.get_coordinates(shapely.orient_polygons(tiles)).reshape(-1,4,2)[:,:3]
                levels = plane_z(np.repeat(tri[face:face+1],corners.size//2,axis=0),corners.reshape(-1,2))
                for tile,xyz in zip(tiles,np.dstack((corners,levels.reshape(-1,3)))):
                    controls = si[shapely.covers(tile,shapely.points(xy[si]))] if i else si[:0]
                    pieces.append((xyz,controls))
        for base,controls in pieces:
            if not len(controls):
                new.append(base)
                source.append(face)
                continue
            points = np.vstack((base,np.column_stack((xy[controls],z[controls]))))
            coords,idx = np.unique(points[:,:2],axis=0,return_index=True)
            polygons = shapely.get_parts(shapely.delaunay_triangles(shapely.MultiPoint(coords)))
            corners = shapely.get_coordinates(shapely.orient_polygons(polygons)).reshape(-1,4,2)[:,:3]
            indices = {tuple(p):i for p,i in zip(coords,idx)}
            parts = [[indices[tuple(p)] for p in t] for t in corners]
            new.extend(points[parts])
            source.extend([face]*len(parts))
    if not new:
        return terrain,0
    keep = np.flatnonzero(~np.isin(np.arange(len(faces)),np.unique(source)))
    updates = np.asarray(new).reshape(-1,3)
    result = dict(terrain,vertices=np.vstack((verts,updates)).tolist(),
                  faces=np.vstack((faces[keep],len(verts)+np.arange(len(updates)).reshape(-1,3))).tolist())
    retain_pavement_material(terrain,result,np.r_[keep,source])
    return result,len(np.unique(source))
