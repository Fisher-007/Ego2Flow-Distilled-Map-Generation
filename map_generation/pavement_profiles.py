"""Measure pavement folds and road edges in local ENU coordinates."""
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .av2_surfaces import mesh_triangles, plane_z


def group_sites(samples, kind, distance):
    groups = []
    for mesh in sorted({s['mesh'] for s in samples}):
        rows = [s for s in samples if s['mesh'] == mesh]
        xyz = np.asarray([s['xyz_m'] for s in rows])
        pairs = cKDTree(xyz).query_pairs(distance, output_type='ndarray')
        edges = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(rows), len(rows)))
        count, labels = connected_components(edges, directed=False)
        for label in range(count):
            indices = np.flatnonzero(labels == label)
            if kind == 'pavement_fold' and (len(indices) < 2 or np.ptp(xyz[indices,:2],axis=0).max() < .15):
                continue
            peak = max((rows[i] for i in indices), key=lambda r:r['deviation_m'])
            x,y,z = peak['xyz_m']
            group = dict(peak, id=f'{kind}/{mesh}/{x:.3f},{y:.3f},{z:.3f}', kind=kind,
                         samples=len(indices), in_travel=any(rows[i].get('in_travel', True) for i in indices),
                         bounds_xy_m=[*xyz[indices, :2].min(0).tolist(), *xyz[indices, :2].max(0).tolist()])
            if kind == 'pavement_fold':
                group['sample_centers_m'] = xyz[indices].tolist()
            groups.append(group)
    return groups


def pavement_folds(road, meshes, bounds, band, references=(), driving_domains=None):
    tri = road.tri
    normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    gradient = -normal[:,:2]/normal[:,2,None]
    slope = np.linalg.norm(gradient, axis=1)
    ids = np.flatnonzero((slope > .15) & (np.ptp(tri[:,:,2],axis=1) >= .045))
    samples = []
    for start in range(0,len(ids),16000):
        batch = ids[start:start+16000]
        center = tri[batch].mean(1)
        ref = center[:,2]
        direction = gradient[batch]/slope[batch,None]
        xy = center[:,:2]
        run = np.ptp(np.einsum('ijk,ik->ij',tri[batch,:,:2]-xy[:,None],direction),axis=1)
        radius = 1.25
        low, high = xy-radius*direction, xy+radius*direction
        sides = np.column_stack([road.heights(p,ref,band,top=True) for p in (low,high)])
        grade = (sides[:,1]-sides[:,0])/(2*radius)
        delta = (slope[batch]-grade)*np.minimum(run,.65)
        top = road.heights(xy,ref,band,top=True)
        keep = ((abs(top-ref)<.005) & (delta>.045) & (slope[batch]-grade>.12)
                & shapely.covers(bounds,shapely.points(xy)))
        if driving_domains is not None:
            in_lane = np.zeros(len(xy), bool)
            covered,_ = driving_domains.query(shapely.points(xy),predicate='intersects')
            in_lane[covered] = True
            keep &= in_lane
        for surface in references:
            for i in np.flatnonzero(keep):
                measured = surface.heights(tri[batch[i],:,:2],tri[batch[i],:,2],band,top=True)
                if np.isfinite(measured).all() and max(abs(measured-tri[batch[i],:,2])) <= .02:
                    keep[i] = False
        for i in np.flatnonzero(keep):
            mesh = meshes[road.mesh_index[batch[i]]]
            corners = tri[batch[i],:,:2]
            along = corners@direction[i]
            ends = xy[i]+.9*(corners[[along.argmin(),along.argmax()]]-xy[i])
            samples.append(dict(mesh=mesh['id'],xyz_m=center[i].tolist(), deviation_m=float(delta[i]),
                                local_grade=float(slope[batch[i]]), approach_grade=float(grade[i]),
                                profile_xy_m=[low[i].tolist(),*ends.tolist(),high[i].tolist()]))
    return group_sites(samples,'pavement_fold',1.25)


def exposed_edges(tri):
    if not len(tri):
        return np.empty((0,2,3))
    _, vertices = np.unique(np.round(tri.reshape(-1,3),6),axis=0,return_inverse=True)
    faces = vertices.reshape(-1,3)
    a,b = faces.ravel(),np.roll(faces,-1,axis=1).ravel()
    base = int(faces.max())+1
    _,idx,counts = np.unique(np.minimum(a,b)*base+np.maximum(a,b),return_index=True,return_counts=True)
    edges = idx[counts == 1]
    return tri[edges[:,None]//3,(edges[:,None]+[0,1])%3]


def cross_section_faces(meshes):
    parts = []
    for mesh in meshes:
        for prefix in ('','seam_'):
            if not len(mesh.get(prefix+'faces',())):
                continue
            tri = mesh_triangles(dict(vertices=mesh[prefix+'vertices'],faces=mesh[prefix+'faces']))
            normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            parts.append(tri[np.linalg.norm(normal[:,:2],axis=1) > .25*abs(normal[:,2])])
    tri = np.concatenate(parts) if parts else np.empty((0,3,3))
    xy = tri[:,:,:2]
    envelopes = shapely.box(*xy.min(1).T,*xy.max(1).T)
    return tri,shapely.STRtree(envelopes)


def wall_hits(tri, tree, origins, ends):
    rays = shapely.linestrings(np.stack((origins[:,:2],ends[:,:2]),axis=1))
    row, face = tree.query(rays)
    u,v = tri[face,1]-tri[face,0],tri[face,2]-tri[face,0]
    direction = (ends-origins)[row]
    cross = np.cross(direction,v)
    det = np.einsum('ij,ij->i',u,cross)
    valid = abs(det)>1e-12
    divisor = np.where(valid,det,1.)
    offset = origins[row]-tri[face,0]
    a = np.einsum('ij,ij->i',offset,cross)/divisor
    q = np.cross(offset,u)
    b = np.einsum('ij,ij->i',direction,q)/divisor
    t = np.einsum('ij,ij->i',v,q)/divisor
    hit = np.zeros(len(origins),bool)
    hit[row[valid & (a>=-1e-7) & (b>=-1e-7) & (a+b<=1+1e-7) & (t>=0) & (t<=1)]] = True
    return hit


def terrain_joints(ground, road, meshes, terrain, sidewalks, bounds, band, driving_domains=None, walks=()):
    edges = exposed_edges(ground.tri)
    delta = edges[:,1]-edges[:,0]
    lengths = np.linalg.norm(delta[:,:2],axis=1)
    valid = lengths>1e-5
    edges,delta,lengths = edges[valid],delta[valid],lengths[valid]
    count = np.ceil(lengths/.5).astype(int)
    idx = np.repeat(np.arange(len(edges)),count)
    times = (np.arange(len(idx))-np.repeat(np.cumsum(count)-count,count)+.5)/count[idx]
    sites = edges[idx,0]+times[:,None]*delta[idx]
    unit = delta[idx,:2]/lengths[idx,None]
    inward = np.column_stack((-unit[:,1],unit[:,0]))
    walls = None
    samples = []
    for start in range(0,len(sites),16000):
        block = slice(start,start+16000)
        xy,z,n = sites[block,:2],sites[block,2],inward[block]
        inside,outside = xy+.015*n,xy-.015*n
        rows,faces,_ = road._hits(outside,z,band,True)
        if not len(rows):
            continue
        soil_out = ground.heights(outside[rows],z[rows],band,top=True)
        soil_in = ground.heights(inside[rows],z[rows],band,top=True)
        paved = plane_z(road.tri[faces],xy[rows])
        gap = z[rows]-paved
        keep = (~np.isfinite(soil_out) & (abs(soil_in-z[rows])<.02) & (abs(gap)>.035)
                & (abs(gap)<=band) & shapely.contains(bounds,shapely.points(xy[rows])))
        rows,faces,paved,gap = rows[keep],faces[keep],paved[keep],gap[keep]
        if not len(rows):
            continue
        cover = np.zeros(len(rows),bool)
        ceiling = np.maximum(z[rows],paved)-.003
        for surface in [road,*walks]:
            on_road = surface.heights(outside[rows],z[rows],band,top=True)
            on_ground = surface.heights(inside[rows],z[rows],band,top=True)
            at_edge = surface.heights(xy[rows],z[rows],band,top=True)
            cover |= (on_road>=ceiling) & (on_ground>=ceiling) & (at_edge>=ceiling)
        rows,faces,paved,gap = rows[~cover],faces[~cover],paved[~cover],gap[~cover]
        if not len(rows):
            continue
        in_travel = np.ones(len(rows),bool)
        if driving_domains is not None:
            in_travel[:] = False
            touched,_ = driving_domains.query(shapely.linestrings(np.stack((outside[rows],inside[rows]),axis=1)),
                                              predicate='intersects')
            in_travel[touched] = True
            for walk in walks:
                in_travel |= np.isfinite(walk.heights(inside[rows],z[rows],band))
                in_travel |= np.isfinite(walk.heights(outside[rows],z[rows],band))
        if walls is None:
            walls = cross_section_faces([terrain,*meshes,*sidewalks])
        levels = paved[:,None]+gap[:,None]*np.array([.25,.5,.75])
        left = np.repeat(outside[rows],3,axis=0)
        right = np.repeat(inside[rows],3,axis=0)
        covered = wall_hits(*walls,np.c_[left,levels.ravel()],np.c_[right,levels.ravel()]).reshape(-1,3)
        for j in np.flatnonzero(~covered.all(axis=1)):
            i = rows[j]
            samples.append(dict(mesh=meshes[road.mesh_index[faces[j]]]['id'],xyz_m=[*xy[i].tolist(),float(z[i])],in_travel=bool(in_travel[j]),
                                deviation_m=float(abs(gap[j])),road_z_m=float(paved[j]),ground_z_m=float(z[i]),
                                profile_xy_m=[outside[i].tolist(),inside[i].tolist()]))
    return group_sites(samples,'open_terrain_joint',.85)

def profile_controls(folds, joints, previous, road, ground, walks, band):
    by_id = {row['id']:{k:row[k] for k in ('id','kind','xyz_m','profile_xy_m')}
             for row in (*previous,*folds,*joints)}
    for row in by_id.values():
        points = row['profile_xy_m']
        z = row['xyz_m'][2]
        surfaces = [road] if row['kind']=='pavement_fold' else [road,ground,*walks]
        heights = np.max([np.nan_to_num(s.heights(points,z,band,top=True),nan=-np.inf)
                          for s in surfaces],axis=0)
        row['surface_z_m'] = [float(v) if np.isfinite(v) else None for v in heights]
    return list(by_id.values())
