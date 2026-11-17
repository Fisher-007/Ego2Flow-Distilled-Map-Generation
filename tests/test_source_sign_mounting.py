from copy import deepcopy
import math
import unittest
from map_generation.source_sign_mounting import resolve_mounting, panel_front_extent


class SourceSignMountingTest(unittest.TestCase):
    def fixture(self):
        panel=dict(id='speed',center_local_xyz_m=[0.,0.,2.],front_normal_xyz=[0.,-1.,0.],height_m=1.,support_segments=[dict(id='pole',from_local_xyz_m=[0.,.017,0.],to_local_xyz_m=[0.,.017,4.],diameter_m=.12)])
        return panel

    def test_radius_not_only_axis_must_clear_backing(self):
        panel=self.fixture();before=deepcopy(panel)
        panel['support_mounting']=dict(segment_id='pole',panels=[dict(source_id='speed',back_depth_m=.025)],translation_direction_local_xyz=[0.,1.,0.],clearance_m=.002)
        segments,report=resolve_mounting(panel,[panel])
        self.assertAlmostEqual(report['panels'][0]['before_front_extent_m'],.043)
        self.assertAlmostEqual(report['translation_distance_m'],.070)
        self.assertAlmostEqual(panel_front_extent(segments[0],panel),-.027)
        self.assertEqual(panel['support_segments'],before['support_segments'])

    def test_shared_support_honors_both_panel_normals(self):
        panel=self.fixture();second=dict(id='bus',center_local_xyz_m=[-.03,0.,3.],front_normal_xyz=[.5,-math.sqrt(.75),0.],height_m=.5)
        panel['support_mounting']=dict(segment_id='pole',panels=[dict(source_id=p['id'],back_depth_m=.025)for p in [panel,second]],translation_direction_local_xyz=[0.,1.,0.],clearance_m=.002)
        segments,report=resolve_mounting(panel,[panel,second])
        self.assertTrue(all(x['back_clearance_m']>=.002-1e-10 for x in report['panels']))
        self.assertAlmostEqual(min(x['back_clearance_m']for x in report['panels']),.002)
        self.assertEqual(segments[0]['diameter_m'],.12)
        self.assertEqual([segments[0][k][2]for k in ['from_local_xyz_m','to_local_xyz_m']],[0.,4.])

    def test_legacy_segments_unchanged_without_mounting_contract(self):
        panel=self.fixture();segments,report=resolve_mounting(panel,[panel])
        self.assertEqual(segments,panel['support_segments']);self.assertIsNone(report)
        self.assertIsNot(segments,panel['support_segments'])
