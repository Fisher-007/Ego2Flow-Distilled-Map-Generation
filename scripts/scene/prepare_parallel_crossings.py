"""Build parallel zebra bars within AV2 crossing boundaries.

Select a common axis from nearby driving lanes and project the bars onto
native road collision surfaces.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import shapely

from map_generation.crossing_markings import zebra_paint


def upward_faces(vertices, faces):
    """Orient road paint toward +Z in ENU before Blender/UE coordinate conversion."""
    faces = np.asarray(faces, dtype=int).reshape(-1, 3).copy()
    triangles = np.asarray(vertices)[faces]
    normal_z = np.cross(triangles[:, 1]-triangles[:, 0],
                        triangles[:, 2]-triangles[:, 0])[:, 2]
    downward = normal_z < 0
    faces[downward] = faces[downward][:, [0, 2, 1]]
    return faces


def nearby_axis(native, samples, normal, cache):
    """At junctions, check nearby driving lanes beyond the single nearest turn."""
    import carla
    from scipy.spatial import cKDTree
    if not cache:
        waypoints = [w for w in native.generate_waypoints(3.)
                     if w.lane_type == carla.LaneType.Driving]
        xyz = np.asarray([[w.transform.location.x, -w.transform.location.y,
                           w.transform.location.z] for w in waypoints])
        yaw = np.radians([w.transform.rotation.yaw for w in waypoints])
        cache.update(xyz=xyz, directions=np.c_[np.cos(yaw), -np.sin(yaw)],
                     tree=cKDTree(xyz[:, :2]))
    xyz, directions = cache['xyz'], cache['directions']
    selected = []
    for p in samples:
        ids = np.asarray(cache['tree'].query_ball_point(p[:2], 12.), dtype=int)
        ids = ids[(np.abs(xyz[ids, 2]-p[2]) < 1.) &
                  (np.abs(directions[ids]@normal) > .9)]
        if len(ids):
            k = ids[np.argmin(np.linalg.norm(xyz[ids, :2]-p[:2], axis=1))]
            selected.append(directions[k]*np.sign(directions[k]@normal))
    if len(selected) >= 2 and max(np.linalg.norm(d-selected[0]) for d in selected) <= .25:
        return selected
    return []


def clip_supported_faces(points, heights, faces, query_height):
    """Clip partial cells at the road boundary instead of dropping whole triangles."""
    vertices = [list(p)+[float(h)] for p, h in zip(points, heights)]
    result = []
    edge_vertices = {}
    for face in faces:
        supported = np.isfinite(np.asarray(heights)[face])
        if supported.all():
            result.append(face.tolist())
            continue
        if not supported.any():
            continue
        polygon = []
        for i in range(3):
            j = (i+1) % 3
            if supported[i]:
                polygon.append(int(face[i]))
            if supported[i] == supported[j]:
                continue
            key = tuple(sorted([int(face[i]), int(face[j])]))
            if key not in edge_vertices:
                good, bad = (face[i], face[j]) if supported[i] else (face[j], face[i])
                inside, outside = points[good].copy(), points[bad].copy()
                height = heights[good]
                while np.linalg.norm(inside-outside) > .01:
                    middle = (inside+outside)*.5
                    z = query_height(*middle)
                    if np.isfinite(z):
                        inside, height = middle, z
                    else:
                        outside = middle
                edge_vertices[key] = len(vertices)
                vertices.append([*inside, float(height)])
            polygon.append(edge_vertices[key])
        result.extend([polygon[0], polygon[i], polygon[i+1]]
                      for i in range(1, len(polygon)-1))
    vertices = np.asarray(vertices)
    faces = upward_faces(vertices, result)
    triangles = vertices[faces]
    area2 = np.cross(triangles[:, 1]-triangles[:, 0],
                     triangles[:, 2]-triangles[:, 0])[:, 2]
    return vertices, faces[area2 > 1e-10]


def prepare(world, scan, source_report, state, output, minimum_fan_deg=8.,
            native_inspection=None):
    import carla
    native = world.get_map()
    active = {v['mesh'] for v in state['components'].values()
              if v['visible'] and not v['hidden_in_game']}
    settings = {r['source_id']: r['settings'] for r in source_report['records']}
    meshes, rows, previous, skipped = [], [], [], []
    axis_cache = {}
    for record in scan['records']:
        if record['native']['mesh'] not in active:
            continue
        spec = settings[record['source_id']]
        if spec['pattern'] != 'zebra' or 'bar_direction_xy' in spec:
            continue
        pts = np.asarray(record['points'], float)
        vertical_offset = 0.
        if native_inspection:
            key = record['native']['component'].split(':PersistentLevel.', 1)[-1]
            bounds = native_inspection['components'][key]['bounds_enu_m']
            vertical_offset = (bounds[0][2]+bounds[1][2])*.5-float(pts[:, 2].mean())
            pts[:, 2] += vertical_offset
        a, b = pts[:2], pts[2:]
        if np.linalg.norm(a[0]-b[0])+np.linalg.norm(a[1]-b[1]) > np.linalg.norm(a[0]-b[1])+np.linalg.norm(a[1]-b[0]):
            b = b[::-1]
        bars = b[:, :2]-a[:, :2]
        fan = math.degrees(math.acos(float(np.clip(np.dot(*bars)/np.prod(np.linalg.norm(bars, axis=1)), -1, 1))))
        if fan < minimum_fan_deg:
            continue
        long_axis = a[1, :2]-a[0, :2]+b[1, :2]-b[0, :2]
        normal = np.array([-long_axis[1], long_axis[0]])
        normal /= np.linalg.norm(normal)
        directions, samples = [], []
        axis_method = 'nearest_driving_lane'
        for fraction in [.2, .5, .8]:
            p = (a[0]+b[0])*.5*(1-fraction)+(a[1]+b[1])*.5*fraction
            samples.append(p)
            wp = native.get_waypoint(carla.Location(p[0], -p[1], p[2]),
                                    project_to_road=True, lane_type=carla.LaneType.Driving)
            q = wp.transform.location
            yaw = math.radians(wp.transform.rotation.yaw)
            direction = np.array([math.cos(yaw), -math.sin(yaw)])
            if np.linalg.norm([q.x-p[0], -q.y-p[1]]) < 12 and abs(q.z-p[2]) < 1 and abs(direction@normal) > .9:
                directions.append(direction*np.sign(direction@normal))
        if not directions or max(np.linalg.norm(d-directions[0]) for d in directions) > .25:
            directions = nearby_axis(native, samples, normal, axis_cache)
            axis_method = 'nearby_driving_lane_consensus'
        if not directions:
            skipped.append(dict(source_id=record['source_id'], reason='No consistent nearby road axis', fan_deg=fan))
            continue
        direction = np.mean(directions, axis=0)
        direction /= np.linalg.norm(direction)
        updated = dict(spec, bar_direction_xy=direction.tolist(),
                       axis_method=axis_method,
                       axis_provenance='Common native driving direction within the retained AV2 crossing extent; inferred display axis, reviewed against source images.')
        paint = zebra_paint([a[:, :2], b[:, :2]], updated)
        x0, y0, x1, y1 = paint.bounds
        cells = [shapely.box(x, y, x+.5, y+.5) for x in np.arange(x0, x1, .5)
                 for y in np.arange(y0, y1, .5)]
        clipped = shapely.intersection(cells, paint)
        pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(clipped))
        triangles = np.asarray([np.asarray(t.exterior.coords)[:3] for t in pieces
                                if t.area > 1e-9])
        points, inverse = np.unique(triangles.reshape(-1, 2), axis=0, return_inverse=True)
        plane = np.linalg.lstsq(np.c_[pts[:, :2], np.ones(len(pts))], pts[:, 2], rcond=None)[0]
        def query_height(x, y):
            z = float(np.dot([x, y, 1], plane))
            hits = world.cast_ray(carla.Location(x, -y, z+1.2), carla.Location(x, -y, z-1.2))
            road = [h.location.z for h in hits if h.label == carla.CityObjectLabel.Roads]
            return max(road) + spec['normal_offset_m'] if road else np.nan
        heights = np.asarray([query_height(x, y) for x, y in points])
        vertices, faces = clip_supported_faces(points, heights,
                                              inverse.reshape(-1, 3), query_height)
        area = float(shapely.area(shapely.polygons(vertices[faces, :2])).sum())
        if area < paint.area*.65:
            skipped.append(dict(source_id=record['source_id'], reason='Insufficient native road support', road_area_m2=area, requested_area_m2=paint.area))
            continue
        name = record['mesh_name'].removeprefix('markings_')+'_parallel'
        meshes.append(dict(id=name, color='white', vertices=vertices.tolist(), faces=faces.tolist(),
                           semantic_class='RoadLines', collision_required='NoCollision', cast_shadow_required=False))
        # Remove unused vertices with missing support before serialization/export.
        used, mapped = np.unique(faces, return_inverse=True)
        meshes[-1].update(vertices=vertices[used].tolist(), faces=mapped.reshape(-1, 3).tolist())
        previous.append(dict(mesh=record['native']['mesh']))
        rows.append(dict(source_id=record['source_id'], source_logs=record['source_logs'],
                         previous_mesh=record['native']['mesh'], mesh_id=name, fan_deg=fan,
                         native_vertical_offset_m=vertical_offset,
                         road_boundary_resolution_m=.01, projection_cell_m=.5,
                         settings=updated, realized_area_m2=area, requested_area_m2=paint.area))
        print('PARALLEL_CROSSING', record['source_id'], round(fan, 1), len(faces), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output/'markings.json').write_text(json.dumps(dict(meshes=meshes)))
    (output/'previous_paint.json').write_text(json.dumps(dict(paint=previous), indent=2))
    (output/'selection.json').write_text(json.dumps(dict(map=native.name, records=rows, skipped=skipped,
        source_extent_retained=True, geometry_and_navigation_modified=False,
        native_installation_and_rendered_review_pending=True), indent=2))


def main():
    import carla
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['scan', 'source-report', 'state', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--native-inspection', type=Path,
                   help='Saved native component bounds locate the existing physical crossing height')
    a = p.parse_args()
    client = carla.Client('127.0.0.1', a.port)
    client.set_timeout(120)
    world = client.get_world()
    original = world.get_settings()
    settings = world.get_settings()
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    try:
        prepare(world, *[json.loads(path.read_text()) for path in [a.scan, a.source_report, a.state]], a.output,
                native_inspection=json.loads(a.native_inspection.read_text()) if a.native_inspection else None)
    finally:
        world.apply_settings(original)


if __name__ == '__main__':
    main()
