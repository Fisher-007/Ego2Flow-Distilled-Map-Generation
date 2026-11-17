"""Finite observed cuts retain source mass outside their declared 3D extent."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import shapely

from scripts.scene.prepare_observed_building_openings import build, cut_solid


def polygon(solid):
    return shapely.Polygon(solid['exterior'], solid.get('holes', []))


class ObservedBuildingOpeningsTest(unittest.TestCase):


    def test_overlapping_cuts_preserve_holes_and_unselected_height_bands(self):
        solid = dict(exterior=[[0, 0], [10, 0], [10, 6], [0, 6]],
            holes=[[[1, 1], [3, 1], [3, 3], [1, 3]]],
            base_z_m=0., roof_z_m=8., height_m=8., material='retained')
        openings = [dict(footprint_xy_m=[[x, -1], [x+2, -1], [x+2, 2], [x, 2]],
                         bottom_z_m=1., top_z_m=4.) for x in (4., 5.)]
        before = deepcopy((solid, openings))
        parts, removed = cut_solid(solid, openings)
        self.assertAlmostEqual(removed, 18.)
        self.assertAlmostEqual(sum(polygon(p).area * p['height_m'] for p in parts), 430.)
        cuts = shapely.union_all([shapely.Polygon(o['footprint_xy_m']) for o in openings])
        for height in (.5, 2., 6.):
            actual = shapely.union_all([polygon(p) for p in parts
                                       if p['base_z_m'] < height < p['roof_z_m']])
            expected = polygon(solid).difference(cuts) if height == 2. else polygon(solid)
            self.assertTrue(actual.equals(expected))
        self.assertTrue(all(p['material'] == 'retained' for p in parts))
        self.assertEqual((solid, openings), before)

    def test_partial_plan_keeps_identity_materials_and_finite_roof_underside(self):
        solid = dict(exterior=[[0, 0], [10, 0], [10, 10], [0, 10]], holes=[],
                     base_z_m=2., roof_z_m=8., height_m=6.)
        building = dict(solid, id='observed_roof', solid_parts=[solid],
            style={'family': 'retained'}, material_overrides={'roof': 'source_material'},
            previous_mesh_names=['existing_mesh'], retain_primitive_material=True)
        plan = dict(buildings=[building, dict(solid, id='unselected')],
            preserve_native_materials=True, mesh_prefix='observed')
        conditions = dict(previous_native_import='existing_import.json',
            scope='Finite measured underside correction; permissions remain separate.',
            evidence=['observed_underside.json'], buildings=[dict(building_id='observed_roof',
                openings=[dict(footprint_xy_m=[[0, 0], [5, 0], [5, 10], [0, 10]],
                               bottom_z_m=2., top_z_m=4.)])])
        before = deepcopy((plan, conditions))
        result, reports = build(plan, conditions)
        self.assertEqual(len(result['buildings']), 1)
        self.assertFalse(result['replace_complete_building_set'])
        self.assertEqual(result['previous_native_import'], 'existing_import.json')
        row = result['buildings'][0]
        self.assertEqual(row['previous_source_ids'], ['observed_roof'])
        for key in ('style', 'material_overrides', 'previous_mesh_names', 'retain_primitive_material'):
            self.assertEqual(row[key], building[key])
        self.assertAlmostEqual(reports[0]['removed_volume_m3'], 100.)
        self.assertAlmostEqual(sum(polygon(p).area * p['height_m'] for p in row['solid_parts']), 500.)
        low = shapely.union_all([polygon(p) for p in row['solid_parts'] if p['base_z_m'] < 3. < p['roof_z_m']])
        high = shapely.union_all([polygon(p) for p in row['solid_parts'] if p['base_z_m'] < 6. < p['roof_z_m']])
        self.assertTrue(low.equals(shapely.box(5, 0, 10, 10)))
        self.assertTrue(high.equals(polygon(solid)))
        self.assertTrue(reports[0]['native_validation_pending'])
        self.assertEqual(result['observed_opening_conditions'], conditions)
        self.assertEqual((plan, conditions), before)


if __name__ == '__main__':
    unittest.main()
