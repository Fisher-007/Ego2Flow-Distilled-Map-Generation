import unittest

import numpy as np
import shapely
from shapely.affinity import translate

from map_generation.crossing_markings import build_crossings, zebra_paint
from scripts.agent.prepare_crossing_conditions import prepare


class CrossingTests(unittest.TestCase):
    def test_measured_ladder_survives_reversed_source_boundary(self):
        paints = []
        for reverse in (False, True):
            edge2 = [[-3, 1, 0], [3, 1, 0]]
            crossing = dict(id='av2:crossing:1', kind='pedestrian_crossing', source='av2',
                edge1=[[-3, -1, 0], [3, -1, 0]], edge2=edge2[::-1] if reverse else edge2)
            scene = dict(lanes=[], assets=[crossing], fusion_map=dict(lanes=[
                dict(id='ground', source_tags={}, successors=[])]))
            graph = dict(source_scene='scene.json', nodes=[], edges=[], decisions=[])
            review = dict(agent='test', reason='Retain observed irregular ladder bars',
                display_default=dict(pattern='ladder', width_m=.2, normal_offset_m=.002,
                    bar_direction_xy=[0, 1], bars=[
                        dict(center_xy=[-2, 0], width_m=.4),
                        dict(center_xy=[.5, 0], width_m=.6)]))
            roads = dict(meshes=[dict(id='ground', source_lane_id='ground',
                vertices=[[-4, -2, 0], [4, -2, 0], [4, 2, 0], [-4, 2, 0]],
                faces=[[0, 1, 2], [0, 2, 3]])])
            result = build_crossings(scene, roads, prepare(graph, scene, review))
            self.assertTrue(result['report']['passed'])
            mesh = result['meshes'][0]
            triangles = np.asarray(mesh['vertices'])[mesh['faces']]
            np.testing.assert_allclose(triangles[:, :, 2], .002)
            paint = shapely.union_all(shapely.polygons(triangles[:, :, :2]))
            for point in [(-2, 0), (.5, 0), (2, 1), (2, -1)]:
                self.assertTrue(paint.contains(shapely.Point(point)))
            self.assertFalse(paint.contains(shapely.Point(0, 0)))
            paints.append(paint)
        self.assertLess(paints[0].symmetric_difference(paints[1]).area, 1e-9)

    def test_unequal_boundaries_keep_parallel_paint(self):
        edges = [np.array([[-5., 0.], [5., 0.]]),
                 np.array([[-2., 3.], [3., 3.]])]
        paint = zebra_paint(edges, dict(stripe_width_m=.5, stripe_gap_m=.6))
        extent = shapely.Polygon(np.concatenate([edges[0], edges[1][::-1]]))
        self.assertLess(paint.difference(extent).area, 1e-9)
        # Parallel bars occupy the same lateral positions at both road edges.
        first = paint.intersection(shapely.LineString([[-1.5, .75], [1.5, .75]]))
        second = paint.intersection(shapely.LineString([[-1.5, 2.25], [1.5, 2.25]]))
        self.assertGreater(first.length, 0)
        self.assertLess(first.symmetric_difference(translate(second, yoff=-1.5)).length, 1e-9)


    def test_uncovered_crossing_remains_a_failed_report_record(self):
        crossings=[dict(id=f'av2:crossing:{index}',kind='pedestrian_crossing',source='av2',
            edge1=[[x,-1,0],[x+2,-1,0]],edge2=[[x,1,0],[x+2,1,0]])
            for index,x in enumerate([0,10])]
        scene=dict(lanes=[],assets=crossings,fusion_map=dict(lanes=[
            dict(id='ground',source_tags={},successors=[])]))
        graph=dict(source_scene='scene.json',nodes=[],edges=[],decisions=[])
        review=dict(agent='test',reason='Retain supported and uncovered source crossings',
            display_default=dict(pattern='parallel_boundaries',width_m=.3,normal_offset_m=.002))
        conditions=prepare(graph,scene,review)
        roads=dict(meshes=[dict(id='ground',source_lane_id='ground',
            vertices=[[-1,-2,0],[3,-2,0],[3,2,0],[-1,2,0]],faces=[[0,1,2],[0,2,3]])])
        result=build_crossings(scene,roads,conditions)
        self.assertFalse(result['report']['passed'])
        self.assertEqual(result['report']['source_crossings'],2)
        self.assertEqual(len(result['report']['records']),2)
        supported,uncovered=result['report']['records']
        self.assertGreater(supported['realized_area_m2'],0)
        self.assertGreater(len(result['meshes'][0]['faces']),0)
        self.assertEqual(uncovered['source_id'],crossings[1]['id'])
        self.assertEqual(uncovered['realized_area_m2'],0)
        self.assertAlmostEqual(uncovered['outside_road_area_m2'],uncovered['requested_area_m2'])
        self.assertEqual(uncovered['projection'],dict(cells=0,max_interpolation_gap_m=0.0))
        self.assertEqual(result['meshes'][1]['vertices'],[])
        self.assertEqual(result['meshes'][1]['faces'],[])

    def test_source_crossing_survives_graph_and_surface_construction(self):
        crossing=dict(id='av2:crossing:1',kind='pedestrian_crossing',source='av2',
            edge1=[[-3,-1,0],[3,-1,0]],edge2=[[-3,1,0],[3,1,0]])
        ground=dict(id='ground',source_tags={},successors=[])
        bridge=dict(id='bridge',source_tags={'bridge':'yes'},successors=[])
        scene=dict(lanes=[],assets=[crossing],fusion_map=dict(lanes=[ground,bridge]))
        graph=dict(source_scene='scene.json',nodes=[],edges=[],decisions=[])
        review=dict(agent='test',reason='visible missing crossing',display_default=dict(
            pattern='parallel_boundaries',width_m=.3,normal_offset_m=.002,pattern_source='assumption'))
        conditions=prepare(graph,scene,review)
        roads=dict(meshes=[dict(id=k,source_lane_id=k,vertices=[[-4,-4,z],[4,-4,z],[4,4,z],[-4,4,z]],
            faces=[[0,1,2],[0,2,3]]) for k,z in [('ground',0.),('bridge',5.)]])
        result=build_crossings(scene,roads,conditions)
        self.assertTrue(result['report']['passed'])
        self.assertEqual(result['report']['source_crossings'],1)
        mesh=result['meshes'][0]
        triangles=np.asarray(mesh['vertices'])[mesh['faces']]
        np.testing.assert_allclose(triangles[:,:,2],.002)
        paint=shapely.union_all(shapely.polygons(triangles[:,:,:2]))
        self.assertAlmostEqual(paint.area,3.6)
        self.assertFalse(paint.contains(shapely.Point(0,0)))
        self.assertIn('paired_view_review',conditions['unresolved'][0]['pending_properties'])


if __name__=='__main__':unittest.main()
