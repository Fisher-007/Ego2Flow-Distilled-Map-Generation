"""Join parallel lanes at their existing cross sections."""

from collections import defaultdict

import numpy as np
import shapely
from scipy.spatial import cKDTree


def _stations(points):
    distances = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    if not len(distances) or np.any(distances <= 0):
        raise ValueError('Order the pavement edge vertices along its driving direction')
    s = np.r_[0., np.cumsum(distances)]
    return s / s[-1]


def joined_boundaries(lanes, start, end):
    start, end = np.asarray(start, float), np.asarray(end, float)
    lanes = [(np.asarray(r, float), np.asarray(l, float)) for r, l in lanes]
    if len(lanes) < 2 or start.shape != end.shape or start.shape != (len(lanes)+1, 3):
        raise ValueError('Supply a retained vertex at each boundary of both lane profiles')
    right, left = lanes[0][0], lanes[-1][-1]
    if not (np.allclose([right[0], left[0]], start[[0, -1]], rtol=0, atol=.001) and
            np.allclose([right[-1], left[-1]], end[[0, -1]], rtol=0, atol=.001)):
        raise ValueError('The outer edges must meet the two registered cross sections')
    result = [right.copy()]
    for i in range(1, len(lanes)):
        a, b = lanes[i-1][1], lanes[i][0]
        u, v = _stations(a), _stations(b)
        t = u if len(u) >= len(v) else v
        xy = np.column_stack([.5*(np.interp(t,u,a[:,d]) + np.interp(t,v,b[:,d])) for d in (0,1)])
        xy[0], xy[-1] = start[i,:2], end[i,:2]
        s = _stations(xy)
        z = start[i,2] + s * (end[i,2] - start[i,2])
        result.append(np.column_stack([xy,z]))
    result.append(left.copy())
    return result


def triangulate_lanes(right_to_left_enu_m):
    lines = [np.asarray(row, float) for row in right_to_left_enu_m]
    if len(lines) < 3:
        raise ValueError('Select both outer edges and at least one shared divider')
    stations = [_stations(line) for line in lines]
    starts = np.cumsum([0] + [len(line) for line in lines])
    faces = []
    for i, (right, left) in enumerate(zip(stations, stations[1:])):
        r, l = 0, 0
        for _ in range(len(right) + len(left) - 2):
            a, b = starts[i] + r, starts[i + 1] + l
            if l + 1 == len(left) or (r + 1 < len(right) and right[r+1] <= left[l+1]):
                faces.append((a, a+1, b))
                r += 1
            else:
                faces.append((a, b+1, b))
                l += 1
    xyz = np.concatenate(lines)
    faces = np.asarray(faces, dtype=int)
    triangles = xyz[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    if np.any(normals[:, 2] <= 0):
        raise ValueError('A lane reverses or crosses its neighbour along the connector')
    polygons = shapely.polygons(triangles[:, :, :2])
    area = shapely.union_all(polygons)
    if (area.geom_type != 'Polygon' or area.interiors or
            shapely.area(polygons).sum() - area.area > 1.e-7):
        raise ValueError('The assembled lanes have overlaps or an opening')
    return xyz, faces


def repair_parallel_connections(roads, selections):
    by_mesh = defaultdict(list)
    for row in selections:
        by_mesh[row['mesh']].append(row)
    meshes = list(roads['meshes'])
    lookup = {m['id']: i for i, m in enumerate(meshes)}
    reports = []
    for name, rows in by_mesh.items():
        mesh = meshes[lookup[name]]
        original = np.asarray(mesh['vertices'], float)
        faces = np.asarray(mesh['faces'], int)
        keep = np.ones(len(faces), bool)
        blocks, additions = [original], []
        offset = len(original)
        for row in rows:
            lanes = row['source_lane_ids']
            lines = row['right_to_left_enu_m']
            if (not row['evidence'] or len(set(lanes)) != len(lines)-1 or len(lanes) != len(lines)-1):
                raise ValueError('Identify the distinct through lanes and their shared pavement evidence')
            selected = np.unique(np.asarray(row['replace_faces'], int))
            if not len(selected) or selected[0] < 0 or selected[-1] >= len(faces) or not keep[selected].all():
                raise ValueError('Register each replaced pavement face once in its original component')
            points, patch = triangulate_lanes(lines)
            old = original[faces[selected]]
            fixed = np.vstack([lines[0], lines[-1], *[[line[0], line[-1]] for line in lines[1:-1]]])
            delta = float(cKDTree(old.reshape(-1, 3)).query(fixed)[0].max())
            if delta > .001:
                raise ValueError('Use intact cross sections and retained rims from the selected pavement')
            keep[selected] = False
            blocks.append(points)
            additions.append(patch + offset)
            offset += len(points)
            reports.append(dict(id=row['id'], mesh=name, evidence=row['evidence'], source_lane_ids=lanes,
                                replaced_faces=selected.tolist(), added_faces=len(patch), max_end_or_rim_change_m=delta))
        joined = np.concatenate([faces[keep], *additions])
        used, index = np.unique(joined.ravel(), return_inverse=True)
        meshes[lookup[name]] = dict(mesh, vertices=np.concatenate(blocks)[used].tolist(),
                                    faces=index.reshape(-1, 3).tolist())
    return dict(roads, meshes=meshes), reports
