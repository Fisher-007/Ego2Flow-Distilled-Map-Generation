"""Locate terrain closures between the street and the visible face of a curb."""
import numpy as np
import shapely

from .roadside_profiles import CURB_TOE_DEPTH_M, cross_section_xy, joined_strip, opening_intervals


def _front_samples(mesh, strip, line):
    vertices = np.asarray(mesh['vertices'])
    faces = mesh['faces'][mesh['top_face_count']:]
    samples = []
    for upper, lower in zip(faces[::2], faces[1::2]):
        a, b, foot_b = vertices[upper]
        foot_a = vertices[lower[-1]]
        ends = np.array([a, b])[:, :2]
        if (shapely.distance(line, shapely.points(ends)).max() > .00015 or
                np.linalg.norm(ends - np.array([foot_a, foot_b])[:, :2], axis=1).max() > .0002):
            continue
        count = max(1, int(np.ceil(np.linalg.norm(b[:2] - a[:2]) / .015)))
        along = ((np.arange(count) + .5) / count)[:, None]
        top = a + along * (b - a)
        base = foot_a + along * (foot_b - foot_a)
        base[:, 2] += CURB_TOE_DEPTH_M
        solid = top[:, 2] - base[:, 2] > .035
        for fraction in (.22, .5, .78):
            samples.append((base + fraction * (top - base))[solid])
    if not samples:
        return np.empty((0, 3)), np.empty(0)
    points = np.concatenate(samples)
    stations = shapely.line_locate_point(line, shapely.points(points[:, :2]))
    solid = np.ones(len(points), dtype=bool)
    for start, end, *_ in opening_intervals(strip, line):
        solid &= (stations < start - .008) | (stations > end + .008)
    return points[solid], stations[solid]


def steep_terrain_faces(triangles):
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    return np.flatnonzero(abs(normal[:, 2]) < .15*np.linalg.norm(normal, axis=1))


def surface_ray_hits(points, normals, triangles, tree, reach_m, *, top_start=None):
    origins = points - reach_m * normals
    ends = points + .002 * normals
    lines = shapely.linestrings(np.stack((origins[:, :2], ends[:, :2]), axis=1))
    rays, faces = tree.query(lines)
    tri = triangles[faces]
    direction = normals[rays]
    relative = origins[rays] - tri[:, 0]
    edge_a, edge_b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross_a = np.cross(direction, edge_b)
    determinant = (edge_a * cross_a).sum(axis=1)
    cross_b = np.cross(relative, edge_a)
    with np.errstate(divide='ignore', invalid='ignore'):
        u = (relative * cross_a).sum(axis=1) / determinant
        v = (direction * cross_b).sum(axis=1) / determinant
        distance = (edge_b * cross_b).sum(axis=1) / determinant
        limit = reach_m - 2e-6
        if top_start is not None:
            limit = np.where(faces >= top_start, reach_m + 2e-5, limit)
        hit = ((abs(determinant) > 1e-10) & (u >= -1e-9) & (v >= -1e-9) &
               (u + v <= 1 + 1e-9) & (distance > 1e-6) & (distance < limit))
    return rays[hit], faces[hit], reach_m - distance[hit]


def terrain_curb_faces(terrain):
    selected = []
    for prefix in ('', 'seam_'):
        indices = np.asarray(terrain.get(prefix+'faces', ()), dtype=int)
        if not len(indices):
            continue
        vertices = np.asarray(terrain[prefix+'vertices'], dtype=float)
        for start in range(0, len(indices), 65536):
            triangles = vertices[indices[start:start+65536]]
            faces = steep_terrain_faces(triangles)
            if len(faces):
                selected.append(triangles[faces])
    if not selected:
        return None
    triangles = np.concatenate(selected)
    xy = triangles[:, :, :2]
    tree = shapely.STRtree(shapely.box(*(xy.min(1)-1e-5).T, *(xy.max(1)+1e-5).T))
    return triangles, tree


def existing_terrain_curbs(walls, pavement, ground, xy, normals, reference, rise, tolerance):
    offsets = np.array([-.28, -.12, .18, .38])
    section = xy[:,None,:] + offsets[None,:,None]*normals[:,None,:]
    ref = np.repeat(reference, 2)
    inner = pavement.heights(section[:,:2].reshape(-1,2),ref,1.,top=True).reshape(-1,2)
    outer = ground.heights(section[:,2:].reshape(-1,2),ref,1.,top=True).reshape(-1,2)
    height = outer[:,0]-inner[:,1]
    supported = ((height > .03) & (abs(height-rise) <= tolerance) &
                 (abs(inner[:,1]-inner[:,0]) <= tolerance) & (abs(outer[:,1]-outer[:,0]) <= tolerance))
    ids = np.flatnonzero(supported)
    if not len(ids):
        return ids, section[ids,:3], height[ids]
    levels = inner[ids,1,None] + height[ids,None]*np.array([.25,.5,.75])
    points = np.column_stack((np.repeat(section[ids,2],3,axis=0),levels.ravel()))
    direction = np.column_stack((np.repeat(normals[ids],3,axis=0),np.zeros(len(points))))
    rays, _, depth = surface_ray_hits(points, direction, *walls, offsets[2]-offsets[1])
    first = np.full(len(points),-np.inf)
    np.maximum.at(first,rays,depth)
    first = first.reshape(-1,3)
    good = np.flatnonzero(np.isfinite(first).all(axis=1))
    same_face = np.ptp(first[good], axis=1) <= tolerance[ids[good]]
    selected = ids[good[same_face]]
    return selected, section[selected,:3], height[selected]


def curb_fronts(terrain, meshes, strips):
    selected = {s['id']: s for s in strips if s.get('fit_road_edge')}
    fronts = [m for m in meshes if m.get('id') in selected and 'top_face_count' in m]
    if not fronts:
        return [], []
    walls = (np.asarray(terrain['seam_vertices'])[terrain['seam_faces']] if terrain.get('seam_faces')
             else np.empty((0,3,3)))
    tops = (np.asarray(terrain['vertices'])[terrain['faces']] if terrain.get('faces')
            else np.empty((0,3,3)))
    steep = steep_terrain_faces(tops)
    triangles = np.concatenate((walls,tops[steep]))
    if not len(triangles):
        return [],[]
    lower = triangles[:, :, :2].min(axis=1) - 1e-5
    upper = triangles[:, :, :2].max(axis=1) + 1e-5
    tree = shapely.STRtree(shapely.box(*lower.T, *upper.T))
    coverage, probes = [], []
    for mesh in fronts:
        strip, origin = joined_strip(selected[mesh['id']])
        line = shapely.LineString(strip['polyline_local_xyz_m'])
        points, stations = _front_samples(mesh, strip, line)
        if not len(points):
            continue
        sections = cross_section_xy(line, stations, strip['side'], 1.)
        normals = np.column_stack(((sections[:, 2] - sections[:, 1]) / 2, np.zeros(len(points))))
        rays, faces, depths = surface_ray_hits(points, normals, triangles, tree, .075,top_start=len(walls))
        coverage.append(dict(strip=mesh['id'], samples=len(points), intersections=len(rays)))
        order = np.lexsort((-depths, faces))
        _, first = np.unique(faces[order], return_index=True)
        for i in order[first]:
            ray, face = rays[i], int(faces[i])
            xy = triangles[face, :, :2]
            side = np.argmax(np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1))
            field = 'seam' if face<len(walls) else 'terrain'
            index = face if face<len(walls) else int(steep[face-len(walls)])
            probes.append(dict(id=f"{mesh['id']}/{field}-{index}", strip=mesh['id'], **{field+'_face':index},
                station_m=float(stations[ray] - origin), nose_enu_m=points[ray].tolist(),
                normal_enu=normals[ray].tolist(), obstruction_offset_m=float(depths[i]),
                edge_local_xy_m=xy[[side, (side + 1) % 3]].tolist()))
    return coverage, probes
