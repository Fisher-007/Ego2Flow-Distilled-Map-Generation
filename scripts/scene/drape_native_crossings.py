"""Drape selected AV2 crossing bars onto the saved native road triangulation."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely

from map_generation.crossing_markings import zebra_paint
from map_generation.road_markings import RoadSurface


def drape(selection, scan, native_roads, previous_report, output):
    source = {r['source_id']: r for r in scan['records']}
    triangles = np.concatenate([np.asarray(m['vertices'])[np.asarray(m['faces'])]
                                for m in native_roads['meshes']])
    terrain = np.concatenate([np.full(len(m['faces']), m.get('support_kind') == 'terrain')
                              for m in native_roads['meshes']])
    polygons = shapely.polygons(triangles[:, :, :2])
    tree = shapely.STRtree(polygons)
    meshes, records = [], []
    output.mkdir(parents=True, exist_ok=True)
    for row in selection['records']:
        raw = source[row['source_id']]
        pts = np.asarray(raw['points'], float)
        pts[:, 2] += row.get('native_vertical_offset_m', 0.)
        paint = zebra_paint([pts[:2, :2], pts[2:, :2]], row['settings'])
        ids = tree.query(paint, predicate='intersects')
        if row['settings'].get('support_kind') != 'unchanged_AV2_drivable_terrain_apron':
            ids = ids[~terrain[ids]]
        plane = np.linalg.lstsq(np.c_[pts[:, :2], np.ones(len(pts))], pts[:, 2], rcond=None)[0]
        centers = triangles[ids].mean(axis=1)
        near_plane = np.abs(centers[:, 2]-np.c_[centers[:, :2], np.ones(len(centers))]@plane) < 1.2
        if not near_plane.any() and row.get('native_height_policy') == 'source_plane_fallback_for_multilevel_native_paint':
            # The midpoint of paint spanning two levels can lie in free space.
            # Use the observed source plane only when it has native support;
            # retain an already supported native layer in shifted source frames.
            raw_plane = plane.copy()
            raw_plane[2] -= row.get('native_vertical_offset_m', 0.)
            near_plane = np.abs(centers[:, 2]-np.c_[centers[:, :2], np.ones(len(centers))]@raw_plane) < 1.2
            if near_plane.any():
                row = dict(row, native_vertical_offset_m=0.,
                           native_height_policy='source_plane_after_unsupported_multilevel_midpoint')
        ids = ids[near_plane]
        if not len(ids):
            raise ValueError('No native support on the selected layer for '+row['source_id']+
                             '; check the exported extent, source plane and recorded support_kind')
        local = triangles[ids]
        surface = RoadSurface(dict(meshes=[dict(vertices=local.reshape(-1, 3).tolist(),
                              faces=np.arange(local.size//3).reshape(-1, 3).tolist())]))
        requested = paint.intersection(surface.footprint)
        lifted, checks = surface.cut_and_drape(requested, row['settings']['normal_offset_m'])
        # Compare to the already selected collision projection at its recorded
        # boundary precision. A fixed area ratio can reject a millimetric edge
        # correction when the earlier approximation sat just above that ratio.
        checks['boundary_area_tolerance_m2'] = paint.length*row.get('road_boundary_resolution_m', .01)
        prior_area = row.get('realized_area_m2')
        if prior_area is not None:
            checks['area_difference_from_ray_projection_m2'] = requested.area-prior_area
        if (checks['max_interpolation_gap_m'] > .0001 or
                not len(lifted) or (prior_area is not None and
                requested.area+checks['boundary_area_tolerance_m2'] < prior_area)):
            (output/'projection_failure.json').write_text(json.dumps(dict(
                source_id=row['source_id'], supported_area_m2=requested.area,
                requested_area_m2=paint.area, checks=checks), indent=2))
            raise ValueError('Native paint projection failed: '+row['source_id'])
        vertices, inverse = np.unique(lifted.reshape(-1, 3), axis=0, return_inverse=True)
        meshes.append(dict(id=row['mesh_id'], source_id=row['source_id'], color='white', vertices=vertices.tolist(),
                           faces=inverse.reshape(-1, 3).tolist(), asset_origin_enu_m=vertices.mean(axis=0).tolist(),
                           semantic_class='RoadLines', collision_required='NoCollision', cast_shadow_required=False))
        records.append(dict(row, projection='Native visible LOD0 road triangle partition',
                            projection_checks=checks, realized_area_m2=float(requested.area)))
        print('EXACT_DRAPE', row['source_id'], len(lifted), checks['max_interpolation_gap_m'], flush=True)
    (output/'markings.json').write_text(json.dumps(dict(meshes=meshes)))
    (output/'selection.json').write_text(json.dumps(dict(selection, records=records,
        projection='Native road triangle partition; geometry and navigation retained'), indent=2))
    (output/'previous_paint.json').write_text(json.dumps(previous_report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['selection', 'scan', 'native-roads', 'previous-report', 'output']:
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    drape(*[json.loads(path.read_text()) for path in
            [a.selection, a.scan, a.native_roads, a.previous_report]], a.output)


if __name__ == '__main__':
    main()
