"""Fill gaps in the ground left by removed objects."""
import numpy as np
import shapely
from scipy.sparse import diags
from scipy.sparse.linalg import cg

from scripts.scene.build_assets import BOOLEAN_GRID_M
from .av2_surfaces import mesh_triangles, plane_z
from .pavement_profiles import exposed_edges
from .shared_road_ground import triangulate_domain, surface_laplacian
from .native_surface_comparison import _clip_signed_plane, clip_to_road_grade


def _pavement_contacts(xy, tree, triangles, tolerance):
    points = shapely.points(xy)
    row, face = tree.query(points, predicate='dwithin', distance=tolerance)
    links = shapely.shortest_line(points[row], tree.geometries[face])
    foot = shapely.get_coordinates(shapely.get_point(links, -1))
    z = np.full(len(xy), -np.inf)
    np.maximum.at(z, row, plane_z(triangles[face], foot))
    return z


def _check_margin(triangles, tree, floor, tolerance, selection):
    edges = exposed_edges(triangles)
    middle = edges.mean(1)
    street = _pavement_contacts(middle[:,:2], tree, floor, tolerance)
    joined = np.flatnonzero(np.isfinite(street))
    if not len(joined):
        return dict(contacts=0)
    steps = abs(street[joined] - middle[joined,2])
    peak = int(np.argmax(steps))
    xy = middle[joined[peak],:2].tolist()
    if steps[peak] > selection.get('road_step_tolerance_m', .06):
        raise ValueError(f"{selection['source_id']}: pavement step of {steps[peak]:.4f} m at {xy}")
    return dict(contacts=len(joined), max_step_m=float(steps[peak]), peak_xy_m=xy)


def _exposed_bank_heights(z, xy, domain, floor_tree, triangles, reach):
    rim = np.flatnonzero(np.isfinite(z))
    points = shapely.points(xy[rim])
    at, face = floor_tree.query(points, predicate='dwithin', distance=reach)
    segments = shapely.shortest_line(points[at], floor_tree.geometries[face])
    near = shapely.length(segments) > 1e-8
    np.maximum.at(z, rim[at[~near]], plane_z(triangles[face[~near]], xy[rim[at[~near]]]))
    at, face, segments = at[near], face[near], segments[near]
    same_bank = shapely.relate_pattern(segments, domain, 'F********')
    at, face = at[same_bank], face[same_bank]
    end = shapely.get_coordinates(shapely.get_point(segments[same_bank], -1))
    np.maximum.at(z, rim[at], plane_z(triangles[face], end))


def _ground_grade(xy,faces,z,fixed,bottom,ceiling):
    origin = xy[fixed].mean(0)
    design = np.c_[xy-origin, np.ones(len(xy))]
    grade = np.linalg.lstsq(design[fixed], z[fixed], rcond=None)[0]
    prior = design @ grade
    free = ~fixed
    if free.any():
        laplacian, _ = surface_laplacian(xy, faces)
        system = laplacian[free][:, free]
        rhs = -laplacian[free][:, fixed] @ (z[fixed]-prior[fixed])
        residual, status = cg(system, rhs, rtol=1e-10, atol=1e-10,
                              maxiter=3000, M=diags(1/system.diagonal()))
        if status or not np.isfinite(residual).all():
            raise RuntimeError('Ground void height interpolation did not converge')
        z[free] = prior[free] + residual
    constrained_vertices = 0
    if ceiling is not None:
        constrained_vertices = int((z[free] > ceiling).sum())
        z[free] = np.minimum(z[free], ceiling)
    if bottom is not None:
        z[free] = np.maximum(z[free], bottom)
    return z,constrained_vertices


def complete_ground_voids(meshes, selections, spacing_m=.5,
                          minimum_area_m2=.001, contact_tolerance_m=1e-5, include_previous=False,
                          upward_only=False, paved_margin_ground=None):
    triangles = np.concatenate([mesh_triangles(m) for m in meshes if m['faces']])
    if upward_only:
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        triangles = triangles[normals[:,2]>1e-12]
    polygons = shapely.polygons(triangles[:, :, :2])
    keep = shapely.area(polygons) > 1e-10
    triangles, polygons = triangles[keep], polygons[keep]
    tree = shapely.STRtree(polygons)
    patches, records, added = [], [], []
    for selection in selections:
        region = shapely.from_wkt(selection['footprint_wkt'])
        grade = selection.get('pavement_grade')
        margin = 'road_blend_m' in selection or (selection.get('surface_only') and not grade)
        reach = max(contact_tolerance_m, grade['bank_probe_m']) if grade else contact_tolerance_m
        if margin:
            reach = max(reach, 2*BOOLEAN_GRID_M)
        indices = tree.query(region, predicate='dwithin', distance=reach)
        floor_triangles = triangles[indices]
        if include_previous:
            near = [tri for bound,tri in added if bound.intersects(region)]
            if near:
                floor_triangles = np.concatenate([floor_triangles, *near])
        if grade and len(floor_triangles):
            inside, partial = clip_to_road_grade(floor_triangles, shapely.LineString(grade['line_xyz_m']),
                                                 grade['height_band_m'])
            pieces = list(floor_triangles[inside])
            for polygon in partial:
                pieces.extend([polygon[0], polygon[i], polygon[i+1]] for i in range(1, len(polygon)-1))
            floor_triangles = np.asarray(pieces).reshape(-1, 3, 3)
        if grade:
            banks = shapely.polygons(floor_triangles[:, :, :2])
            bearing = shapely.area(banks) > 1e-10
            bank_triangles = floor_triangles[bearing]
            bank_tree = shapely.STRtree(banks[bearing])
        ceiling = selection.get('floor_ceiling_z_m')
        bottom = selection.get('floor_min_z_m')
        for boundary, upper in ((bottom, False), (ceiling, True)):
            if boundary is None:
                continue
            zs = floor_triangles[:, :, 2]
            within = zs.max(1) <= boundary if upper else zs.min(1) >= boundary
            crosses = (zs.min(1) < boundary) & (zs.max(1) > boundary)
            pieces = list(floor_triangles[within])
            for triangle in floor_triangles[crosses]:
                poly = _clip_signed_plane(list(triangle), np.array([0., 0., 1.]), np.zeros(3), boundary, upper)
                pieces.extend([poly[0], poly[i], poly[i+1]] for i in range(1, len(poly)-1))
            floor_triangles = np.asarray(pieces).reshape(-1, 3, 3)
        floor_polygons = shapely.polygons(floor_triangles[:, :, :2])
        valid_floor = shapely.area(floor_polygons) > 1e-10
        clipped_zero_area_faces = int((~valid_floor).sum())
        floor_triangles = floor_triangles[valid_floor]
        floor_polygons = floor_polygons[valid_floor]
        coverage = shapely.union_all(floor_polygons, grid_size=1e-6)
        missing = region.difference(coverage)
        parts = shapely.get_parts(missing)
        parts = parts[shapely.area(parts) >= minimum_area_m2]
        domain = shapely.union_all(parts)
        record = dict(source_id=selection['source_id'],
                      requested_area_m2=region.area, uncovered_area_m2=missing.area,
                      selected_area_m2=domain.area,
                      omitted_small_area_m2=missing.area-domain.area,
                      clipped_zero_area_faces=clipped_zero_area_faces,
                      floor_ceiling_z_m=ceiling)
        if domain.is_empty:
            records.append(record)
            continue
        xy, faces = triangulate_domain(domain, spacing_m)
        if margin:
            edges = np.diff(floor_triangles[:,:,:2], axis=1, append=floor_triangles[:,:1,:2])
            width = 2*shapely.area(floor_polygons) / np.linalg.norm(edges, axis=2).max(1)
            resolved = width > 2*BOOLEAN_GRID_M
            floor_triangles = floor_triangles[resolved]
            floor_polygons = floor_polygons[resolved]
        floor_tree = shapely.STRtree(floor_polygons)
        if margin:
            z = _pavement_contacts(xy, floor_tree, floor_triangles, reach)
            if len(parts)>1:
                anchors = shapely.STRtree(shapely.points(xy[np.isfinite(z)]))
                touched,_ = anchors.query(parts,predicate='dwithin',distance=reach)
                if len(np.unique(touched))!=len(parts):
                    raise ValueError(f"{selection['source_id']}: select margins connected to the adjoining pavement")
            height_source = 'Exposed adjoining pavement on the selected floor'
        else:
            contacts = floor_tree.query(shapely.points(xy), predicate='dwithin', distance=contact_tolerance_m)
            heights = plane_z(floor_triangles[contacts[1]], xy[contacts[0]])
            if selection.get('adjoining_pavement'):
                z = np.full(len(xy), -np.inf)
                np.maximum.at(z, contacts[0], heights)
                if grade:
                    _exposed_bank_heights(z, xy, domain, bank_tree, bank_triangles, grade['bank_probe_m'])
                height_source = 'Exposed adjoining asphalt banks on the registered road floor'
            else:
                z = np.full(len(xy), np.inf)
                np.minimum.at(z, contacts[0], heights)
                height_source = 'Lowest adjoining physical support; harmonic interpolation within uncovered source footprint'
        fixed = np.isfinite(z)
        if not fixed.any():
            raise ValueError('Ground void has no adjoining physical height evidence')
        if 'road_blend_m' in selection:
            reference = (bottom+ceiling)/2
            ground = paved_margin_ground.heights(xy, reference, (ceiling-bottom)/2, top=True)
            points = shapely.points(xy)
            distance = shapely.distance(points, floor_tree.geometries[floor_tree.nearest(points)])
            anchor = np.isfinite(ground) & (distance >= selection['road_blend_m']) & ~fixed
            z[anchor] = ground[anchor]
            fixed |= anchor
            height_source = 'Adjoining road edge and measured paved ground on the selected floor'
        z,constrained_vertices = _ground_grade(xy,faces,z,fixed,None if grade else bottom,
                                               None if grade else ceiling)
        xyz = np.column_stack([xy, z])
        tri = xyz[faces]
        winding = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])[:, 2]
        faces[winding < 0] = faces[winding < 0, ::-1]
        if margin:
            record['pavement_contact'] = _check_margin(xyz[faces],floor_tree,floor_triangles,reach,selection)
        patch = dict(id='ground_void:'+selection['source_id'],
                     kind='inferred_ground_void_support',
                     source_region=selection, vertices=xyz.tolist(),
                     faces=faces.tolist(), traffic_lane=False,
                     height_source=height_source)
        patches.append(patch)
        if include_previous:
            added.append((domain.envelope, xyz[faces]))
        record.update(mesh_id=patch['id'], fixed_contact_vertices=int(fixed.sum()),
                      interpolated_vertices=int((~fixed).sum()),
                      height_range_m=[float(z.min()), float(z.max())],
                      layer_ceiling_constrained_vertices=constrained_vertices,
                      realized_area_m2=float(abs(winding).sum()/2),
                      existing_surface_overlap_m2=float(domain.intersection(coverage).area),
                      existing_upper_surface_xy_overlap_m2=float(domain.intersection(
                          shapely.union_all(polygons[indices], grid_size=1e-6)).area))
        records.append(record)
    return dict(meshes=patches), dict(records=records, existing_surfaces_unchanged=True,
        settings=dict(spacing_m=spacing_m, minimum_area_m2=minimum_area_m2,
                      contact_tolerance_m=contact_tolerance_m),
        scope='Inferred ground beneath gaps on the selected level. Retain existing surfaces and overhead decks. Check '
              'visibility and driving in CARLA.')
