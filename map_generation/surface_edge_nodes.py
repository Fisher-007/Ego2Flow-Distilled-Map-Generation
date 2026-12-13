"""Align observed pavement boundaries and match their mesh subdivisions."""
from collections import defaultdict

import numpy as np
import shapely

from .av2_surfaces import plane_z
from .surface_repair import retain_pavement_material


EDGE_TOLERANCE_M = 2e-6


def edge_faces(mesh, vertex_key, face_key, start, direction, length):
    xyz = np.asarray(mesh[vertex_key],dtype=float)
    faces = np.asarray(mesh[face_key],dtype=int).reshape(-1,3)
    along = (xyz-start) @ direction
    error = np.linalg.norm(xyz-start-along[:,None]*direction,axis=1)
    on = error<=EDGE_TOLERANCE_M
    edges = []
    for i in range(3):
        j = (i+1)%3
        a,b = along[faces[:,i]],along[faces[:,j]]
        selected = (on[faces[:,i]] & on[faces[:,j]] & (abs(a-b)>EDGE_TOLERANCE_M) &
                    (np.minimum(a,b)<length+EDGE_TOLERANCE_M) & (np.maximum(a,b)>-EDGE_TOLERANCE_M))
        for f in np.flatnonzero(selected):
            edges.append((int(f),i,float(a[f]),float(b[f])))
    return edges


def split_faces(mesh, vertex_key, face_key, cuts, fitted_points=None):
    if not cuts:
        return mesh,0
    vertices = list(mesh[vertex_key])
    faces = []
    parents = []
    for i,source in enumerate(mesh[face_key]):
        if i not in cuts:
            faces.append(source)
            parents.append(i)
            continue
        original = np.asarray([vertices[v] for v in source],dtype=float)
        boundary = []
        for k in range(3):
            boundary.append(source[k])
            for t in sorted(cuts[i].get(k,())):
                point = original[k]+t*(original[(k+1)%3]-original[k])
                boundary.append(len(vertices))
                vertices.append(fitted_points[i,k,t] if fitted_points is not None else point.tolist())
        if len(cuts[i])==1:
            side, = cuts[i]
            opposite = source[(side+2)%3]
            j = boundary.index(opposite)
            edge = boundary[j+1:]+boundary[:j]
            added = [[a,b,opposite] for a,b in zip(edge,edge[1:])]
        else:
            center = len(vertices)
            vertices.append(original.mean(0).tolist())
            added = [[a,b,center] for a,b in zip(boundary,boundary[1:]+boundary[:1])]
        faces.extend(added)
        parents.extend([i]*len(added))
    result = dict(mesh,**{vertex_key:vertices,face_key:faces})
    if face_key=='faces':
        parents = np.asarray(parents)
        retain_pavement_material(mesh,result,parents)
        if 'top_face_count' in mesh:
            result['top_face_count'] = int(np.count_nonzero(parents<mesh['top_face_count']))
    return result,len(faces)-len(mesh[face_key])


def conform_fitted_edges(mesh, before, parents, changed_start):
    xyz = np.asarray(mesh['vertices'], dtype=float)
    triangles = xyz[np.asarray(mesh['faces'], dtype=int)]
    xy = triangles[:, :, :2]
    edges = np.stack((xy,np.roll(xy,-1,axis=1)),axis=2).reshape(-1,2,2)
    vectors = edges[:,1]-edges[:,0]
    lengths = np.linalg.norm(vectors,axis=1)
    tolerance = 1e-7
    normal_z = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])[:,2]
    valid = np.flatnonzero((lengths>4*tolerance) & np.repeat(normal_z>1e-12,3))
    lines = shapely.linestrings(edges[valid])
    tree = shapely.STRtree(lines)
    revised = np.flatnonzero(valid//3>=changed_start)
    one,two = tree.query(lines[revised],predicate='dwithin',distance=tolerance)
    one,two = valid[revised[one]],valid[two]
    pairs = np.unique(np.sort(np.c_[one,two],axis=1),axis=0)
    a,b = pairs.T
    shorter = lengths[a]<lengths[b]
    long,short = np.where(shorter,b,a),np.where(shorter,a,b)
    direction = vectors[long]/lengths[long,None]
    relative = edges[short]-edges[long,:1]
    stations = np.einsum('nki,ni->nk',relative,direction)
    distance = np.linalg.norm(relative-stations[:,:,None]*direction[:,None,:],axis=2)
    eligible = ((distance.max(1)<=tolerance) & (stations[:,0]-stations[:,1]>2*tolerance) &
                (np.minimum(stations[:,0],lengths[long])-np.maximum(stations[:,1],0.)>2*tolerance))
    take,which = np.nonzero(eligible[:,None] & (stations>tolerance) & (stations<lengths[long,None]-tolerance))
    if not len(take):
        return mesh,0
    long,short = long[take],short[take]
    fraction = stations[take,which]/lengths[long]
    knot = triangles[short//3,(short%3+which)%3]
    base_long = plane_z(before[parents[long//3]],knot[:,:2])
    base_short = plane_z(before[parents[short//3]],knot[:,:2])
    z = triangles[long//3,long%3,2] + fraction*(triangles[long//3,(long+1)%3,2]-triangles[long//3,long%3,2])
    differs = (abs(base_long-base_short)<=1e-5) & (abs(z-knot[:,2])>1e-7)
    cuts = defaultdict(lambda:defaultdict(list))
    points = {}
    last = {}
    for k in np.lexsort((fraction,long)):
        if not differs[k]:
            continue
        index,side = divmod(int(long[k]),3)
        t = float(fraction[k])
        if (t-last.get((index,side),-1.))*lengths[long[k]]<=tolerance:
            continue
        cuts[index][side].append(t)
        points[index,side,t] = knot[k].tolist()
        last[index,side] = t
    return split_faces(mesh,'vertices','faces',cuts,points)


def align_surface_edge(mesh, vertex_key, face_key, reference, observed, tolerance):
    if mesh.get('kind') in ('av2_boundary_surface','av2_grounded_junction'):
        raise ValueError('Keep the surveyed pavement as the fixed edge of the join')
    a,b = np.asarray(observed,dtype=float)
    vector = b-a
    length = np.linalg.norm(vector)
    if length<=EDGE_TOLERANCE_M or tolerance<=0:
        raise ValueError('Provide the measured moving edge and a positive alignment tolerance')
    unit = vector/length
    segments = edge_faces(mesh,vertex_key,face_key,a,unit,length)
    if not segments:
        raise ValueError('No moving surface edge matches the recorded segment')
    start,end = reference
    axis = end-start
    extent = np.linalg.norm(axis)
    axis = axis/extent
    low,high = np.sort((np.asarray(observed)-start)@axis)
    low,high = max(0.,low),min(extent,high)
    if high-low<=EDGE_TOLERANCE_M:
        raise ValueError('Select the overlapping sections of the two boundaries')
    xyz = np.asarray(mesh[vertex_key],dtype=float)
    faces = np.asarray(mesh[face_key],dtype=int)
    cuts = defaultdict(lambda:defaultdict(list))
    for index,side,_,_ in segments:
        p,q = (xyz[faces[index,[side,(side+1)%3]]]-start)@axis
        for station in (low,high):
            if min(p,q)+EDGE_TOLERANCE_M<station<max(p,q)-EDGE_TOLERANCE_M:
                cuts[index][side].append((station-p)/(q-p))
    if cuts:
        mesh,_ = split_faces(mesh,vertex_key,face_key,cuts)
        xyz = np.asarray(mesh[vertex_key],dtype=float)
        faces = np.asarray(mesh[face_key],dtype=int)
        segments = edge_faces(mesh,vertex_key,face_key,a,unit,length)
    indices = {faces[i,j] for i,side,_,_ in segments for j in (side,(side+1)%3)}
    on = np.array(sorted(indices),dtype=int)
    along = (xyz[on]-start)@axis
    keep = (along>=low-EDGE_TOLERANCE_M)&(along<=high+EDGE_TOLERANCE_M)
    on = on[keep]
    fitted = start+np.clip(along[keep],low,high)[:,None]*axis
    delta = np.linalg.norm(fitted-xyz[on],axis=1)
    if not len(delta) or delta.max()>tolerance:
        raise ValueError('The recorded road edges are outside the selected alignment tolerance')
    originals = xyz[on]
    targets = dict(zip(map(tuple,originals),fitted))
    bounds = (xyz>=originals.min(0)) & (xyz<=originals.max(0))
    for i in np.flatnonzero(bounds.all(axis=1)):
        target = targets.get(tuple(xyz[i]))
        if target is not None:
            xyz[i] = target
    return dict(mesh,**{vertex_key:xyz.tolist()}),dict(aligned_vertices=len(delta),max_alignment_m=float(delta.max()))


def conform_surface_edges(roads, terrain, selections):
    roads = dict(roads,meshes=list(roads['meshes']))
    road_indices = {m['id']:i for i,m in enumerate(roads['meshes'])}
    reports = []
    for selection in selections:
        names = selection['surfaces']
        if len(names) not in (1,2) or len(set(names))!=len(names) or not selection.get('evidence'):
            raise ValueError('Identify the surfaces and the native observation of their common edge')
        edge = np.asarray(selection['edge_enu_m'],dtype=float)
        start,end = edge
        length = np.linalg.norm(end-start)
        if length<=EDGE_TOLERANCE_M:
            raise ValueError('Choose distinct endpoints of a measured source edge')
        alignment = {}
        if 'moving_edge_enu_m' in selection:
            if len(names)!=2:
                raise ValueError('Select a fixed source edge and an adjoining surface')
            moving = names[1]
            ground = moving in ('terrain','terrain_edges')
            v,f = ('seam_vertices','seam_faces') if moving=='terrain_edges' else ('vertices','faces')
            mesh = terrain if ground else roads['meshes'][road_indices[moving]]
            fitted,alignment = align_surface_edge(mesh,v,f,edge,selection['moving_edge_enu_m'],selection['max_alignment_m'])
            if ground:
                terrain = fitted
            else:
                roads['meshes'][road_indices[moving]] = fitted
        direction = (end-start)/length
        center = (np.asarray(selection['point_enu_m'])-start) @ direction
        reach = selection.get('reach_m',length)
        if reach<=0:
            raise ValueError('Choose a positive extent along the observed interface')
        members = []
        for name in names:
            v,f = ('seam_vertices','seam_faces') if name=='terrain_edges' else ('vertices','faces')
            mesh = terrain if name in ('terrain','terrain_edges') else roads['meshes'][road_indices[name]]
            boundaries = edge_faces(mesh,v,f,start,direction,length)
            if not any(min(a,b)<=center+reach and max(a,b)>=center-reach for _,_,a,b in boundaries):
                raise ValueError('No shared edge on '+name+' at '+selection['id'])
            if len(names)==1 and len({i for i,_,a,b in boundaries
                                      if min(a,b)-EDGE_TOLERANCE_M<=center<=max(a,b)+EDGE_TOLERANCE_M})<2:
                raise ValueError('An internal edge needs two adjoining faces at the observed station')
            members.append((name,v,f,boundaries))
        stations = np.sort(np.unique([t for _,_,_,segments in members for _,_,a,b in segments for t in (a,b)
                                    if -EDGE_TOLERANCE_M<=t<=length+EDGE_TOLERANCE_M and abs(t-center)<=reach]))
        if 'max_spacing_m' in selection:
            spacing = float(selection['max_spacing_m'])
            if spacing<=EDGE_TOLERANCE_M or not 0<=center<=length:
                raise ValueError('Select a positive spacing and an observation along the source edge')
            low,high = max(0.,center-reach),min(length,center+reach)
            knots = np.linspace(low,high,int(np.ceil((high-low)/spacing))+1)
            stations = np.unique(np.r_[stations,knots,center])
        if len(stations):
            stations = stations[np.r_[True,np.diff(stations)>EDGE_TOLERANCE_M]]
        stats = []
        for name,v,f,segments in members:
            cuts = defaultdict(lambda:defaultdict(list))
            for index,side,a,b in segments:
                lo,hi = sorted((a,b))
                interior = stations[(stations>lo+EDGE_TOLERANCE_M)&(stations<hi-EDGE_TOLERANCE_M)]
                if len(interior):
                    cuts[index][side].extend(((interior-a)/(b-a)).tolist())
            mesh = terrain if name in ('terrain','terrain_edges') else roads['meshes'][road_indices[name]]
            revised,added = split_faces(mesh,v,f,cuts)
            if name in ('terrain','terrain_edges'):
                terrain = revised
            else:
                roads['meshes'][road_indices[name]] = revised
            stats.append(dict(surface=name,split_faces=len(cuts),additional_triangles=added))
        reports.append(dict(id=selection['id'],edge_enu_m=edge.tolist(),matched_stations=len(stations),surfaces=stats,**alignment))
    return roads,terrain,reports
