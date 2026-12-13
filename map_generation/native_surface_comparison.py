"""Compare saved native road surfaces with their source mesh."""
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
from scipy.spatial import cKDTree

def surface_distance(points,triangles):
 tree=shapely.STRtree(shapely.polygons(triangles[:,:,:2]));results=[]
 for begin in range(0,len(points),2048):
  points_chunk=points[begin:begin+2048];pair=tree.query(shapely.points(points_chunk[:,:2]),predicate='dwithin',distance=5.);t=triangles[pair[1]];p=points_chunk[pair[0]];a,b,c=t[:,0],t[:,1],t[:,2];ab=b-a;ac=c-a;normal=np.cross(ab,ac);n2=(normal*normal).sum(-1);signed=((p-a)*normal).sum(-1);projected=p-normal*np.divide(signed,n2,out=np.zeros_like(signed),where=n2>0)[:,None];rel=projected-a;d00=(ab*ab).sum(-1);d01=(ab*ac).sum(-1);d11=(ac*ac).sum(-1);d20=(rel*ab).sum(-1);d21=(rel*ac).sum(-1);den=d00*d11-d01*d01;u=np.divide(d11*d20-d01*d21,den,out=np.zeros_like(den),where=den>0);w=np.divide(d00*d21-d01*d20,den,out=np.zeros_like(den),where=den>0);inside=(den>0)&(u>=0)&(w>=0)&(u+w<=1);dist=np.where(inside,abs(signed)/np.sqrt(np.maximum(n2,1e-300)),np.inf)
  for x,y in [(a,b),(b,c),(c,a)]:
   edge=y-x;e2=(edge*edge).sum(-1);ratio=np.clip(np.divide(((p-x)*edge).sum(-1),e2,out=np.zeros_like(e2),where=e2>0),0,1);dist=np.minimum(dist,np.linalg.norm(p-x-edge*ratio[:,None],axis=-1))
  minimum=np.full(len(points_chunk),np.inf);np.minimum.at(minimum,pair[0],dist);results.extend(minimum)
 return np.asarray(results)

def triangle_probes(triangles):
    t=np.asarray(triangles)
    return np.concatenate([t.reshape(-1,3),t.mean(1),(t[:,0]+t[:,1])*.5,(t[:,1]+t[:,2])*.5,(t[:,2]+t[:,0])*.5])

def same_corner_errors(source, target, chunk_size=1024):
    source=np.asarray(source);target=np.asarray(target)
    tree=cKDTree(target.mean(1));errors=[]
    for start in range(0,len(source),chunk_size):
        t=source[start:start+chunk_size]
        _,ix=tree.query(t.mean(1),k=min(16,len(target)))
        if ix.ndim==1:ix=ix[:,None]
        pair=np.linalg.norm(t[:,None,:,None,:]-target[ix][:,:,None,:,:],axis=-1)
        haus=np.maximum(pair.min(-1).max(-1),pair.min(-2).max(-1))
        errors.extend(haus.min(1))
    return np.asarray(errors)

def triangle_dimensions(triangles):
    t=np.asarray(triangles)
    edges=np.stack([t[:,1]-t[:,0],t[:,2]-t[:,1],t[:,0]-t[:,2]],axis=1)
    area=np.linalg.norm(np.cross(edges[:,0],-edges[:,2]),axis=1)*.5
    longest=np.linalg.norm(edges,axis=2).max(1)
    return area,2*area/np.maximum(longest,1e-30)


def welded_corner_coverage(source_vertices, source_faces, saved_vertices, saved_faces,
                           coordinate_tolerance):
    vertices = np.asarray(source_vertices, dtype=float)
    faces = np.asarray(source_faces, dtype=int).reshape(-1, 3)
    saved = np.asarray(saved_vertices, dtype=float)
    triangles = saved[np.asarray(saved_faces, dtype=int).reshape(-1, 3)]
    active = np.unique(faces)
    if not len(active) or not len(triangles):
        raise ValueError("Corner coverage requires two sections containing faces")

    forward = cKDTree(vertices[active]).query(saved)[0]
    reverse = cKDTree(saved).query(vertices[active])[0]
    missing = active[reverse > coordinate_tolerance]
    imported_corner_max = float(forward.max())
    raw_passed = imported_corner_max <= coordinate_tolerance and not len(missing)
    details = []
    if len(missing):
        _, heights = triangle_dimensions(vertices[faces])
        distances = surface_distance(vertices[missing], triangles)
        for vertex, distance in zip(missing, distances):
            incident = np.flatnonzero(np.any(faces == vertex, axis=1))
            details.append(dict(source_vertex=int(vertex),
                                incident_faces=incident.tolist(),
                                incident_altitudes=heights[incident].tolist(),
                                native_surface_distance=float(distance),
                                only_subresolution_faces=bool(
                                    np.all(heights[incident] <= coordinate_tolerance))))

    return dict(raw_corner_check=raw_passed, coordinate_tolerance=coordinate_tolerance,
                imported_to_source_corner_max=imported_corner_max,
                welded_source_corners=details,
                covered=imported_corner_max <= coordinate_tolerance and all(
                    row['only_subresolution_faces']
                    and row['native_surface_distance'] <= coordinate_tolerance
                    for row in details))


def matched_face_orientation(source, imported, corner_tolerance_m=.001):
    source = np.asarray(source)
    imported = np.asarray(imported)
    source_normals = np.cross(source[:, 1] - source[:, 0], source[:, 2] - source[:, 0])
    imported_normals = np.cross(imported[:, 1] - imported[:, 0], imported[:, 2] - imported[:, 0])
    source_lengths = np.linalg.norm(source_normals, axis=1)
    imported_lengths = np.linalg.norm(imported_normals, axis=1)
    source_ids = np.flatnonzero(source_lengths > 1e-8)
    imported_ids = np.flatnonzero(imported_lengths > 1e-8)
    errors, cosines = [], []
    if len(source_ids) and len(imported_ids):
        tree = cKDTree(source[source_ids].mean(1))
        for start in range(0, len(imported_ids), 1024):
            ids = imported_ids[start:start + 1024]
            triangles = imported[ids]
            _, nearest = tree.query(triangles.mean(1), k=min(16, len(source_ids)))
            if nearest.ndim == 1:
                nearest = nearest[:, None]
            candidates = source[source_ids[nearest]]
            distances = np.linalg.norm(
                triangles[:, None, :, None, :] - candidates[:, :, None, :, :], axis=-1)
            hausdorff = np.maximum(distances.min(-1).max(-1), distances.min(-2).max(-1))
            best = hausdorff.argmin(1)
            rows = np.arange(len(ids))
            error = hausdorff[rows, best]
            target = source_ids[nearest[rows, best]]
            cosine = np.einsum('ij,ij->i', imported_normals[ids], source_normals[target])
            cosine /= imported_lengths[ids] * source_lengths[target]
            errors.extend(error)
            cosines.extend(cosine[error <= corner_tolerance_m])
    cosines = np.asarray(cosines)
    return dict(
        matched_faces=len(cosines),
        unmatched_imported_faces=int(len(imported_ids) - len(cosines)),
        opposite_faces=int((cosines < -.99).sum()),
        aligned_faces=int((cosines > .99).sum()),
        normal_dot_min=float(cosines.min()) if len(cosines) else None,
        normal_dot_max=float(cosines.max()) if len(cosines) else None,
        maximum_corner_error_m=float(max(errors)) if errors else None,
        source_oriented_area_vector=(source_normals.sum(0) / 2).tolist(),
        imported_oriented_area_vector=(imported_normals.sum(0) / 2).tolist(),
        corner_tolerance_m=corner_tolerance_m)


def _clip_signed_plane(polygon, normal, origin, boundary, less_equal):
    result = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        da = float((a - origin) @ normal - boundary)
        db = float((b - origin) @ normal - boundary)
        inside_a = da <= 0 if less_equal else da >= 0
        inside_b = db <= 0 if less_equal else db >= 0
        if inside_a:
            result.append(a)
        if inside_a != inside_b:
            result.append(a + (b - a) * da / (da - db))
    return result


def clip_to_road_grade(triangles, line, band):
    points = shapely.points(triangles[:, :, :2].reshape(-1, 2))
    stations = shapely.line_locate_point(line, points)
    reference = shapely.get_z(shapely.line_interpolate_point(line, stations)).reshape(-1, 3)
    return clip_to_height_band(triangles, triangles[:, :, 2] - reference, band)


def clip_to_height_band(triangles, delta, band):
    inside = (abs(delta) <= band).all(axis=1)
    crossing = ~inside & (delta.min(axis=1) < band) & (delta.max(axis=1) > -band)
    partial = []
    normal = np.array([0., 0., 0., 1.])
    origin = np.zeros(4)
    for tri, dz in zip(triangles[crossing], delta[crossing]):
        part = _clip_signed_plane(list(np.column_stack((tri, dz))), normal, origin, band, True)
        part = _clip_signed_plane(part, normal, origin, -band, False)
        if len(part) >= 3:
            partial.append(np.asarray(part)[:, :3])
    return inside, partial


def local_slab_coverage(target, opponents, tolerance_m):
    origin = target[0]
    u = target[1] - origin
    u = u / np.linalg.norm(u)
    normal = np.cross(target[1] - origin, target[2] - origin)
    normal = normal / np.linalg.norm(normal)
    basis = np.stack([u, np.cross(normal, u)], axis=1)
    domain = Polygon((target - origin) @ basis)
    distances = (opponents - origin) @ normal
    selected = np.flatnonzero(
        (distances.min(1) <= tolerance_m)
        & (distances.max(1) >= -tolerance_m))
    polygons = []
    details = []
    for i in selected:
        clipped = _clip_signed_plane(
            list(opponents[i]), normal, origin, tolerance_m, True)
        clipped = _clip_signed_plane(
            clipped, normal, origin, -tolerance_m, False)
        if len(clipped) < 3:
            continue
        projected = Polygon((np.asarray(clipped) - origin) @ basis)
        if projected.area <= 1e-12 or not projected.intersects(domain):
            continue
        overlap = projected.intersection(domain)
        if overlap.area <= 1e-12:
            continue
        polygons.append(overlap)
        details.append(dict(
            opponent_index=int(i),
            local_overlap_area_m2=float(overlap.area),
            original_whole_triangle_max_plane_distance_m=float(abs(distances[i]).max()),
            excluded_by_original_whole_triangle_test=bool(abs(distances[i]).max() > tolerance_m)))
    covered = unary_union(polygons)
    missing = domain.difference(covered)
    return dict(
        target_area_m2=float(domain.area),
        uncovered_area_m2=float(missing.area),
        continuous_coverage_within_original_slab=bool(missing.area <= 1e-10),
        tolerance_m=tolerance_m,
        contributors=details)
