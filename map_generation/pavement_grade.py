"""Fit road grades and check contact with surrounding terrain."""
from collections import defaultdict

import numpy as np
import shapely

from .av2_surfaces import plane_z
from .pavement_intrusions import _overlaps
from .shared_road_ground import refit_pavement_grade
from .surface_audit import TopSurface


def _ground_faces(terrain, bounds):
    for prefix in ('', 'seam_'):
        if not len(terrain.get(prefix + 'faces', ())):
            continue
        xyz = np.asarray(terrain[prefix + 'vertices'], dtype=float)
        faces = np.asarray(terrain[prefix + 'faces'], dtype=int)
        lower, upper = bounds
        xy = xyz[faces, :2]
        near = ((xy.max(axis=1) >= lower) & (xy.min(axis=1) <= upper)).all(axis=1)
        yield prefix, xyz, faces, np.flatnonzero(near)


def _exposures(terrain, pavement, bounds, band, clearance, *, target=None):
    parts = defaultdict(list)
    for prefix, xyz, faces, indices in _ground_faces(terrain, bounds):
        banks = terrain.get('observed_bank_faces_enu_m', ()) if prefix else ()
        overlaps = _overlaps(xyz, faces, pavement, band, clearance, indices, bank_faces=banks)
        for face, road, part, _, _, _, _ in overlaps:
            triangle = xyz[faces[face]]
            corners = triangle[0] + shapely.get_coordinates(part) @ (triangle[1:] - triangle[0])
            if target is not None:
                owner, region, reference = target
                if (pavement.mesh_index[road] != owner or abs(corners[:, 2].mean()-reference) >= band
                        or not region.intersects(shapely.MultiPoint(corners[:, :2]).convex_hull)):
                    continue
            paved = np.broadcast_to(pavement.tri[road], (len(corners), 3, 3))
            rise = float((corners[:, 2] - plane_z(paved, corners[:, :2])).max())
            parts[prefix, face].append((part, rise))
    return {key: (shapely.union_all([p for p, _ in items]), max(h for _, h in items))
            for key, items in parts.items()}


def _new_exposures(before, after):
    return {key: rise for key, (part, rise) in after.items()
            if key not in before or rise > before[key][1] + 1e-6
            or part.difference(before[key][0]).area > 1e-9}


def _lower_inferred_ground(terrain, pavement, owner, affected, region, reference, settings,
                           band, clearance, protected):
    if not settings.get('evidence') or terrain.get('height_source') in ('observed', 'surveyed', 'source_measured'):
        raise ValueError('Identify the inferred terrain under the reviewed pavement')
    xyz = np.asarray(terrain['vertices'], dtype=float)
    faces = np.asarray(terrain['faces'], dtype=int)
    limit = min(settings.get('max_drop_m', .06), .06)
    candidates = [face for prefix, face in affected if not prefix]
    ids = np.unique(faces[candidates])
    points = xyz[ids]
    xy, z = points[:, :2], points[:, 2]
    drops = z - pavement.heights(xy, z, band, top=True) + clearance
    eligible = shapely.contains_xy(region, xy[:, 0], xy[:, 1]) & (abs(z-reference) < band)
    eligible &= (drops > 0) & (drops <= limit)
    eligible &= pavement.top_meshes(xy, z, band) == owner
    for surface in protected:
        eligible &= ~np.isfinite(surface.heights(xy, z, band))
    fixed = {tuple(p) for p in terrain.get('seam_vertices', ())}
    points, index = np.unique(xyz, axis=0, return_inverse=True)
    index = index.ravel()
    triangles = index[faces]
    adjacent = triangles[np.isin(triangles, index[ids[eligible]]).any(axis=1)]
    edges = np.concatenate([adjacent[:, [0, 1]], adjacent[:, [1, 2]], adjacent[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed.update(map(tuple, points[np.unique(edges[counts == 1])]))
    movement = np.zeros(len(points))
    for i, drop in zip(ids[eligible], drops[eligible]):
        if tuple(xyz[i]) not in fixed:
            movement[index[i]] = drop
    points[:, 2] -= movement
    adjusted = dict(terrain, vertices=points[index].tolist())
    return adjusted, dict(vertices=int(np.count_nonzero(movement)), max_drop_m=float(movement.max()),
                          evidence=settings['evidence'])


def repair_pavement_grades(roads, terrain, geometry, selections, sidewalks=()):
    band = geometry['level_tolerance_m']
    clearance = geometry.get('terrain_protrusion_tolerance_m', .003)
    meshes = list(roads['meshes'])
    owners = {mesh['id']: i for i, mesh in enumerate(meshes)}
    folds = {r['id']: r for r in geometry.get('pavement_folds', [])}
    measured = [TopSurface([m]) for m in geometry.get('measured_pavement_grades', [])]
    protected = measured + ([TopSurface(sidewalks)] if sidewalks else [])
    reports = []
    current = TopSurface(meshes)
    for row in selections:
        owner = owners[row['mesh']]
        mesh = meshes[owner]
        sites = [folds[key] for key in row.get('fold_ids', [])]
        if any(s['mesh'] != mesh['id'] for s in sites):
            raise ValueError('Select folds on the same physical road mesh')
        if row.get('terrain_only'):
            if not row.get('inferred_terrain'):
                raise ValueError('Supply the source for the inferred ground below the road')
            region = shapely.Polygon(row['polygon_xy_m'], row.get('holes_xy_m', []))
            reference = row['reference_z_m']
            report = dict(mesh=mesh['id'], vertices=0, max_change_m=0.)
            revised = current
        else:
            fitted, report = refit_pavement_grade(mesh, row, band, sites=sites, pavement=current, measured=protected)
            old = np.asarray(mesh['vertices'])
            new = np.asarray(fitted['vertices'])
            changed = np.abs(old[:, 2]-new[:, 2]) > 1e-9
            if not changed.any():
                reports.append(report)
                continue
            faces = np.asarray(mesh['faces'], dtype=int)
            moved = faces[changed[faces].any(axis=1)]
            region = shapely.union_all(shapely.polygons(old[moved, :2]))
            reference = float(np.median(new[changed, 2]))
            meshes[owner] = fitted
            revised = TopSurface(meshes)
        bounds = np.asarray(region.bounds).reshape(2, 2)
        for area in row.get('preserve_polygons_xy_m', []):
            region = region.difference(shapely.Polygon(area))
        target = (owner, region, reference) if row.get('terrain_only') else None
        before = _exposures(terrain, current, bounds, band, clearance, target=target)
        after = before if revised is current else _exposures(terrain, revised, bounds, band, clearance)
        affected = _new_exposures(before, after)
        if target:
            affected = {key: rise for key, (_, rise) in after.items()}
            if not affected:
                raise ValueError('No exposed terrain under the selected pavement')
        report.update(fold_ids=[s['id'] for s in sites], terrain_faces_before=len(before),
                      terrain_faces_after_fit=len(after))
        if affected and row.get('inferred_terrain'):
            terrain, report['ground_adjustment'] = _lower_inferred_ground(
                terrain, revised, owner, affected, region, reference, row['inferred_terrain'],
                band, clearance, protected)
            after = _exposures(terrain, revised, bounds, band, clearance, target=target)
        if target and after:
            raise ValueError(f"{mesh['id']}: {len(after)} terrain fragments still exposed")
        unresolved = _new_exposures(before, after)
        if unresolved:
            raise ValueError(f"{mesh['id']}: grade exposes {len(unresolved)} new or larger terrain fragments")
        report['terrain_faces_after'] = len(after)
        reports.append(report)
        current = revised
    return dict(roads, meshes=meshes), terrain, reports
