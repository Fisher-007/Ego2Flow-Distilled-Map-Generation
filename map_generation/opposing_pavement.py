"""Build the measured inner pavement of two opposite lanes on one source street."""
import numpy as np
import shapely

from map_generation.av2_surfaces import mesh_triangles
from map_generation.packed_surfaces import strip_mesh
from map_generation.pavement_seams import _registered_osm_way
from map_generation.shared_road_ground import clip_outside
from scripts.scene.build_assets import surface_heights


def _native_bank_knots(sections, triangles):
    polygons = shapely.polygons(triangles[:, :, :2])
    keep = shapely.area(polygons) > 1.e-12
    triangles, polygons = triangles[keep], polygons[keep]
    tree = shapely.STRtree(polygons)
    knots = []
    for start, end in zip(sections, sections[1:]):
        fractions = [0., 1.]
        for side in (0, 2):
            edge = shapely.LineString([start[side, :2], end[side, :2]])
            ids = tree.query(edge, predicate='intersects')
            crossings = shapely.intersection(edge, shapely.boundary(polygons[ids]))
            points = shapely.points(shapely.get_coordinates(crossings))
            fractions.extend(shapely.line_locate_point(edge, points, normalized=True))
        t = np.unique(np.round(fractions, 10))
        knots.extend(start + x * (end - start) for x in t[:-1])
    knots = np.asarray([*knots, sections[-1]])
    bank_discrepancy = []
    for side in (0, 2):
        heights = surface_heights(triangles, tree, knots[:, side, :2], 'opposing pavement bank')
        bank_discrepancy.append(float(np.max(np.abs(knots[:, side, 2] - heights))))
        knots[:, side, 2] = heights
    return knots, bank_discrepancy, triangles, tree


def realize_opposing_pavement(scene, roads, selections):
    ways = {w['id']: w for w in scene['roads'] if w.get('source') == 'osm'}
    lanes = {lane['id']: lane for lane in scene['fusion_map']['lanes']}
    meshes = {m['id']: m for m in roads['meshes']}
    reviews = []
    for selection in selections:
        lane_ids = selection['source_lane_ids']
        pair = [lanes[key] for key in lane_ids]
        way = _registered_osm_way(ways, selection['source_way_id'], pair)
        if (len(pair) != 2 or len({l['edge_id'].startswith('-') for l in pair}) != 2
                or any(l.get('source') != 'osm_sumo' or l.get('internal') or
                       'passenger' not in l.get('allowed_classes', ()) for l in pair)):
            raise ValueError('Select two opposite external motor lanes on the same undivided street')
        sections = np.asarray([[s[k] for k in ('left_bank_enu_m', 'axis_enu_m', 'right_bank_enu_m')]
                               for s in selection['sections']], dtype=float)
        if len(sections) < 2 or sections.shape[1:] != (3, 3) or not np.isfinite(sections).all():
            raise ValueError('Provide at least two ordered surveyed cross-sections in map ENU')
        left, axis, right = sections.transpose(1, 0, 2)
        domain = shapely.Polygon(np.vstack((left, axis[-1], right[::-1], axis[0]))[:, :2])
        if not domain.is_valid or domain.area == 0:
            raise ValueError('The registered banks must enclose one continuous pavement')
        inside = domain.buffer(-1.e-5)
        if any(inside.intersects(shapely.LineString(l['centerline'])) for l in pair):
            raise ValueError('The repair extends beyond a retained motor lane centerline')
        selected = [meshes[key] for key in selection['mesh_ids']]
        if not selected or any(m.get('kind') in ('av2_boundary_surface', 'av2_grounded_junction')
                               for m in selected):
            raise ValueError('Select the actual inferred road surfaces on both sides')
        triangles = np.concatenate([mesh_triangles(m) for m in selected])
        polygons = shapely.polygons(triangles[:, :, :2])
        triangles = triangles[shapely.intersects(polygons, domain)]
        knots, bank_deltas, triangles, tree = _native_bank_knots(sections, triangles)
        key = 'opposing_pavement_' + selection['id']
        if key in meshes:
            raise ValueError('Duplicate registered pavement selection: ' + key)
        half_meshes = [strip_mesh(knots[:, side], knots[:, 1]) for side in (0, 2)]
        vertices, indices = np.unique(np.concatenate([h['vertices'] for h in half_meshes]),
                                      axis=0, return_inverse=True)
        faces = np.vstack([np.asarray(half_meshes[0]['faces']),
                           np.asarray(half_meshes[1]['faces']) + len(half_meshes[0]['vertices'])])
        faces = indices.reshape(-1)[faces]
        face_polys = shapely.polygons(vertices[faces][:, :, :2])
        if (abs(shapely.area(face_polys).sum() - domain.area) > 1.e-6 * max(1., domain.area)
                or not domain.buffer(1.e-6).covers(shapely.union_all(face_polys))):
            raise ValueError('The registered axis must stay between its two banks along the whole strip')
        sample_xy = vertices[:, :2]
        matches = tree.query(shapely.points(sample_xy), predicate='dwithin', distance=2.e-5)
        supported = np.unique(matches[0])
        original = surface_heights(triangles, tree, sample_xy[supported], 'original pavement')
        maximum_change = float(np.max(np.abs(original - vertices[supported, 2])))
        contacts = []
        for row in (knots[0], knots[-1]):
            offsets = np.linspace(0., 1., 11)
            cut = np.vstack([row[side] + offsets[:, None] * (row[1] - row[side])
                             for side in (0, 2)])
            pairs = tree.query(shapely.points(cut[:, :2]), predicate='dwithin', distance=2.e-5)
            covered = np.unique(pairs[0])
            actual = surface_heights(triangles, tree, cut[covered, :2], 'receiving road')
            contacts.append(dict(tested=len(cut), supported=len(covered),
                                 max_height_difference_m=float(np.max(abs(actual - cut[covered, 2])))))
        for mesh in selected:
            clipped = clip_outside(mesh, domain, preserve_unselected_winding=True)
            if clipped['faces']:
                meshes[mesh['id']] = clipped
            else:
                del meshes[mesh['id']]
        meshes[key] = dict(id=key, kind='inferred_shared_road_ground', source_lane_ids=lane_ids,
                           source_way_id=way['id'], vertices=vertices.tolist(), faces=faces.tolist())
        reviews.append(dict(id=key, source_way_id=way['id'], source_lane_ids=lane_ids,
                            original_mesh_ids=selection['mesh_ids'], area_m2=domain.area,
                            registered_sections=len(sections), realized_sections=len(knots),
                            max_height_change_m=maximum_change, compared_original_vertices=len(supported),
                            bank_interpolation_difference_from_native_m=bank_deltas,
                            receiving_cut_profiles=contacts))
    return dict(roads, meshes=list(meshes.values())), reviews
