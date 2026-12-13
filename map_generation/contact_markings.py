"""Project lane markings onto the updated road surface."""
import numpy as np
import shapely

from .av2_surfaces import mesh_triangles,plane_z
from .shared_road_ground import clip_outside
from .road_markings import RoadSurface


def redrape_contact(mesh, previous_support, revised_patch, offset=.002, diagnostics=None):
    return _update_contact(mesh,previous_support,shapely.from_wkt(revised_patch['support_domain_wkt']),
                           revised_patch,offset,diagnostics)


def withdraw_contact(mesh, previous_support, domain):
    return _update_contact(mesh,previous_support,domain)


def _intersect_domain(polygons, domain):
    shapely.prepare(domain)
    hit=shapely.intersects(domain,polygons)
    boundary=hit & ~shapely.covers(domain,polygons)
    parts=polygons.copy()
    parts[~hit]=shapely.Polygon()
    ids=np.flatnonzero(boundary)
    cutting=polygons[ids]
    if len(cutting) and shapely.get_num_coordinates(domain)>2048:
        bounds=shapely.bounds(cutting)
        cells=np.floor((bounds[:,:2]+bounds[:,2:])/40.).astype(np.int64)
        _,owners=np.unique(cells,axis=0,return_inverse=True)
        for group in range(int(owners.max())+1):
            selected=np.flatnonzero(owners==group)
            local=domain.intersection(shapely.box(*bounds[selected,:2].min(0),*bounds[selected,2:].max(0)))
            parts[ids[selected]]=shapely.intersection(cutting[selected],local)
    else:
        parts[ids]=shapely.intersection(cutting,domain)
    return parts


def _update_contact(mesh, previous_support, domain, revised_patch=None, offset=.002, diagnostics=None):
    vertices=np.asarray(mesh['vertices']);faces=np.asarray(mesh['faces'])
    x0,y0,x1,y1=domain.bounds;candidates=[]
    for start in range(0,len(faces),250000):
        xy=vertices[faces[start:start+250000],:2]
        lower=xy.min(1);upper=xy.max(1)
        hit=(lower[:,0]<=x1)&(upper[:,0]>=x0)&(lower[:,1]<=y1)&(upper[:,1]>=y0)
        candidates.extend((start+np.flatnonzero(hit)).tolist())
    candidates=np.asarray(candidates,dtype=int)
    if not len(candidates):return mesh,dict(changed_triangles=0)
    tri=vertices[faces[candidates]];parts=_intersect_domain(shapely.polygons(tri[:,:,:2]),domain)
    positive=shapely.area(parts)>1e-12;candidates,tri,parts=candidates[positive],tri[positive],parts[positive]
    if not len(candidates):return mesh,dict(changed_triangles=0)
    old=np.concatenate([mesh_triangles(m)for m in previous_support])
    tree=shapely.STRtree(shapely.polygons(old[:,:,:2]))
    points=shapely.point_on_surface(parts);xy=shapely.get_coordinates(points)
    z=plane_z(tri,xy);pairs=tree.query(points,predicate='dwithin',distance=.003)
    delta=np.full(len(points),np.inf)
    np.minimum.at(delta,pairs[0],abs(plane_z(old[pairs[1]],xy[pairs[0]])-z[pairs[0]]))
    selected=delta<.02;candidates,tri,parts=candidates[selected],tri[selected],parts[selected]
    if not len(candidates):return mesh,dict(changed_triangles=0,other_layer_faces=int((~selected).sum()))
    paint=shapely.union_all(parts)
    if revised_patch is None:
        projected=np.empty((0,3,3));checks=None
    else:
        support=RoadSurface(dict(meshes=[revised_patch]), region=paint, diagnostics=diagnostics)
        projected,checks=support.cut_and_drape(paint,offset)
    remainder=clip_outside(dict(vertices=tri.reshape(-1,3).tolist(),faces=np.arange(tri.size//3).reshape(-1,3).tolist()),domain)
    kept=mesh_triangles(remainder) if remainder['faces'] else np.empty((0,3,3))
    extra=np.concatenate([kept,projected])
    keep=np.ones(len(faces),dtype=bool);keep[candidates]=False
    original_vertices = mesh['vertices'] if isinstance(mesh['vertices'], list) else vertices.tolist()
    result=dict(mesh,vertices=original_vertices+extra.reshape(-1,3).tolist(),
        faces=np.concatenate([faces[keep],np.arange(extra.size//3).reshape(-1,3)+len(vertices)]).tolist())
    return result,dict(changed_triangles=len(candidates),new_triangles=len(extra),other_layer_faces=int((~selected).sum()),
        paint_area_m2=paint.area,projection=checks,
        method=('Withdraw paint only where its previous support layer was retired; preserve other layers and the remaining footprint.'
                if revised_patch is None else
                'Existing paint footprint and color retained; previous support height selects the changed layer, then paint is split against the new physical triangles.'))
