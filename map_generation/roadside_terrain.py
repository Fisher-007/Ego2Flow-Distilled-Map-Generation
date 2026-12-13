"""Smooth newly folded soil between fixed pavement and the surrounding terrain."""
import numpy as np
import shapely
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scripts.scene.build_assets import BOOLEAN_GRID_M

from .av2_surfaces import plane_z
from .shared_road_ground import surface_laplacian, triangulate_domain
from .surface_audit import TopSurface, closest_planes


def gradients(triangles):
    normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    return np.degrees(np.arctan2(np.linalg.norm(normal[:,:2],axis=1),normal[:,2])), normal[:,2]/2


def _surface_parts(triangles):
    _,nodes = np.unique(np.round(triangles.reshape(-1,3),6),axis=0,return_inverse=True)
    nodes = nodes.ravel()
    ordered = np.argsort(nodes,kind='stable')
    same = nodes[ordered[:-1]]==nodes[ordered[1:]]
    a,b = ordered[:-1][same]//3,ordered[1:][same]//3
    graph = coo_matrix((np.ones(len(a)),(a,b)),shape=(len(triangles),)*2)
    return connected_components(graph,directed=False)[1]


def graded_fans(terrain, original, band):
    vertices = np.asarray(terrain['vertices'])
    faces = np.asarray(terrain['faces'],dtype=int).reshape(-1,3)
    tri = vertices[faces]
    angle,area = gradients(tri)
    length = np.linalg.norm(tri[:,:,:2]-np.roll(tri[:,:,:2],1,axis=1),axis=2).max(1)
    soil = area>1e-12
    soil &= (angle<89.) | (2*area>BOOLEAN_GRID_M*length)
    soil[np.asarray(terrain.get('pavement_face_indices',[]),dtype=int)] = False
    floor = np.flatnonzero(soil)
    patches = shapely.polygons(tri[floor,:,:2])
    tree = shapely.STRtree(patches)
    steep = np.flatnonzero(soil & (angle>32.) & (length>.55) & (length**2>12*area))
    if not len(steep):
        return []
    mid = tri[steep].mean(1)
    parent = closest_planes(original,mid[:,:2],mid[:,2],.0001)
    ok = parent>=0
    slope = gradients(original.tri[parent[ok]])[0]
    old_z = plane_z(original.tri[parent[ok]],mid[ok,:2])
    steep = steep[ok][(slope<24.) & (angle[steep[ok]]-slope>22.) & (abs(old_z-mid[ok,2])<band)]
    if not len(steep):
        return []
    _,nodes,counts = np.unique(np.round(tri[steep].reshape(-1,3),6),axis=0,return_inverse=True,return_counts=True)
    folded = steep[(counts[nodes].reshape(-1,3)>=4).any(1)]
    if not len(folded):
        return []
    neighborhoods = shapely.get_parts(shapely.union_all(shapely.buffer(shapely.polygons(tri[folded,:,:2]),.6,
                                                      quad_segs=2),grid_size=1e-8))
    _,region = tree.query(neighborhoods,predicate='intersects')
    ids = floor[np.unique(region)]
    groups = _surface_parts(tri[ids])
    flagged = np.isin(ids,folded)
    parts = []
    for group in np.unique(groups[flagged]):
        selected = ids[groups==group]
        tips = ids[(groups==group)&flagged]
        if len(tips)>=4 and area[tips].sum()>.025:
            parts.append((selected,tips))
    return parts


def _levels(surface, xy, ref):
    face = closest_planes(surface,xy,ref,.0001)
    values = np.broadcast_to(ref,(len(xy),)).astype(float).copy()
    keep = face>=0
    values[keep] = plane_z(surface.tri[face[keep]],xy[keep])
    return values


def _grade_rim(ring, surface):
    xy = np.asarray(ring.coords)
    start,delta = xy[:-1],np.diff(xy,axis=0)
    edges = shapely.linestrings(np.stack((start,xy[1:]),axis=1))
    edge,face = surface.tree.query(edges,predicate='intersects')
    cuts = shapely.intersection(edges[edge],surface.polys[face],grid_size=1e-9)
    points,part = shapely.get_coordinates(cuts,return_index=True)
    edge = edge[part]
    length = np.linalg.norm(delta,axis=1)
    station = np.einsum('ij,ij->i',points-start[edge],delta[edge])/length[edge]
    interior = (station>1e-8) & (station<length[edge]-1e-8)
    owner = np.r_[np.arange(len(start)),edge[interior]]
    s = np.r_[np.zeros(len(start)),station[interior]]
    order = np.lexsort((s,owner))
    owner,s = owner[order],s[order]
    keep = np.r_[True,(np.diff(owner)!=0) | (np.diff(s)>1e-8)]
    owner,s = owner[keep],s[keep]
    return start[owner]+delta[owner]*(s/length[owner])[:,None]


def _smooth_patch(domain, current, original, ref, spacing):
    domain = shapely.Polygon(_grade_rim(domain.exterior,current),
                             [_grade_rim(ring,current) for ring in domain.interiors])
    xy,faces = triangulate_domain(domain,spacing)
    if not len(faces):
        return np.empty((0,3,3))
    actual = _levels(current,xy,ref)
    source = _levels(original,xy,actual)
    fixed = shapely.dwithin(shapely.points(xy),domain.boundary,2e-7)
    change = actual-source
    free = ~fixed
    if free.any():
        laplacian,area = surface_laplacian(xy,faces)
        system = laplacian[free][:,free]+diags(area[free])
        change[free] = spsolve(system,-laplacian[free][:,fixed]@change[fixed])
    return np.column_stack((xy,source+change))[faces]


def smooth_graded_fans(terrain, original, band, protected=None, spacing=.20, *, pavement=None):
    groups = graded_fans(terrain,original,band)
    if not groups:
        return terrain,[]
    vertices = np.asarray(terrain['vertices'])
    faces = np.asarray(terrain['faces'],dtype=int)
    tri = vertices[faces]
    keep = np.ones(len(faces),dtype=bool)
    additions,report = [],[]
    for selected,tips in groups:
        local = tri[selected]
        polygons = shapely.polygons(local[:,:,:2])
        union = shapely.union_all(polygons,grid_size=1e-9)
        if shapely.area(polygons).sum()-union.area>max(.0001,union.area*1e-5):
            continue
        registered = union.intersection(protected) if protected is not None else shapely.GeometryCollection()
        if pavement is not None:
            nearby = pavement.tree.query(union.envelope.buffer(.08),predicate='intersects')
            levels = pavement.tri[nearby,:,2]
            nearby = nearby[(levels.min(1)<local[:,:,2].max()+band) & (levels.max(1)>local[:,:,2].min()-band)]
            if len(nearby):
                paving = shapely.union_all(pavement.polys[nearby],grid_size=1e-8)
                registered = registered.union(union.intersection(paving.buffer(.055,quad_segs=4)))
        domain = union.difference(registered) if not registered.is_empty else union
        if domain.area<.025:
            continue
        current = TopSurface([dict(vertices=local.reshape(-1,3),faces=np.arange(local.size//3).reshape(-1,3))])
        patches = []
        for part in shapely.get_parts(domain):
            if part.geom_type=='Polygon' and part.area>1e-10:
                patch = _smooth_patch(part,current,original,float(np.median(local[:,:,2])),spacing)
                if len(patch):
                    patches.append(patch)
        if not patches:
            continue
        if not registered.is_empty and registered.area>0:
            for face in np.flatnonzero(shapely.intersects(polygons,registered)):
                tiles = shapely.get_parts(shapely.constrained_delaunay_triangles(polygons[face].intersection(registered)))
                tiles = tiles[shapely.area(tiles)>1e-14]
                if len(tiles):
                    xy = shapely.get_coordinates(shapely.orient_polygons(tiles)).reshape(-1,4,2)[:,:3]
                    z = plane_z(np.repeat(local[face:face+1],xy.size//2,axis=0),xy.reshape(-1,2))
                    patches.append(np.dstack((xy,z.reshape(-1,3))))
        smooth = np.concatenate(patches)
        additions.append(smooth)
        keep[selected] = False
        a = gradients(tri[tips])[0]
        report.append(dict(center_xy_m=list(domain.representative_point().coords[0]),area_m2=domain.area,
                           folded_faces=len(tips),maximum_fold_deg=float(a.max()),surface_faces=len(smooth)))
    if not additions:
        return terrain,report
    new = np.concatenate(additions).reshape(-1,3)
    kept = np.flatnonzero(keep)
    result = dict(terrain,vertices=np.vstack((vertices,new)).tolist(),
                  faces=np.vstack((faces[keep],len(vertices)+np.arange(len(new)).reshape(-1,3))).tolist())
    if 'pavement_face_indices' in terrain:
        result['pavement_face_indices'] = np.flatnonzero(np.isin(kept,terrain['pavement_face_indices'])).tolist()
    return result,report
