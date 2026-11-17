"""Check paint support across overlapping road planes and source layers."""
import unittest
import json
from pathlib import Path
import numpy as np
import shapely
from map_generation.road_markings import RoadSurface, build_markings,source_surface_layers

class PaintTests(unittest.TestCase):


    def test_observed_boundary_below_osm_bridge_stays_visible_on_source_ground(self):
        lane=dict(id='av2:1',source='av2',is_intersection=False,
                  left_mark_type='SOLID_WHITE',right_mark_type='NONE',
                  left_boundary=[[-2,0,0],[2,0,0]])
        bridge=dict(id='osm:deck',source='osm_sumo',source_tags={'bridge':'yes','layer':'1'})
        roads=dict(meshes=[dict(id=key,source_lane_id=key,
            vertices=[[-3,-1,z],[3,-1,z],[3,1,z],[-3,1,z]],faces=[[0,1,2],[0,2,3]])
            for key,z in [('av2:1',0.),('osm:deck',5.)]])
        result=build_markings(dict(fusion_map=dict(lanes=[lane,bridge])),roads)
        self.assertTrue(result['report']['passed'])
        np.testing.assert_allclose(np.asarray(result['meshes'][0]['vertices'])[:,2],.002)

    def test_bridge_and_underpass_paint_keep_their_source_levels(self):
        scene=dict(fusion_map=dict(lanes=[
            dict(id='bridge',source_tags={'bridge':'yes','layer':'1'},successors=['movement']),
            dict(id='movement',internal=True,source_tags={'highway':'primary'},successors=['bridge_exit']),
            dict(id='bridge_exit',source_tags={'bridge':'yes','layer':'1'},successors=[]),
            dict(id='ground',source_tags={},successors=[]),
            dict(id='passage',source_tags={'tunnel':'building_passage'},successors=[])]))
        roads=dict(meshes=[dict(id=k,source_lane_id=k,
            vertices=[[-2,-2,z],[2,-2,z],[2,2,z],[-2,2,z]],faces=[[0,1,2],[0,2,3]])
            for k,z in [('bridge',5.),('ground',0.)]])
        levels,groups=source_surface_layers(scene,roads)
        self.assertEqual(levels['movement'],1.)
        self.assertEqual(levels['passage'],0.)
        for level,height in [(0.,0.),(1.,5.)]:
            paint,review=RoadSurface(dict(meshes=groups[level])).cut_and_drape(shapely.box(-1,-.06,1,.06),.002)
            np.testing.assert_allclose(paint[:,:,2],height+.002)
            self.assertLess(review['max_interpolation_gap_m'],1e-8)


    def test_connected_city_stripe_keeps_area_and_fold_across_tiles(self):
        roads={'meshes':[]}
        for a,b,z0,z1 in [(0,125,0,2),(125,250,2,0)]:
            roads['meshes'].append({'vertices':[[a,-1,z0],[b,-1,z1],[b,1,z1],[a,1,z0]],
                                    'faces':[[0,1,2],[0,2,3]]})
        triangles,report=RoadSurface(roads).cut_and_drape(shapely.box(0,-.06,250,.06),.002)
        self.assertEqual(report['spatial_batches'],6)
        self.assertLess(report['max_interpolation_gap_m'],1e-8)
        # Check the draped area rather than normal-offset XY at the fold.
        cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        self.assertAlmostEqual(np.linalg.norm(cross,axis=1).sum()/2,30*np.sqrt(1+.016**2))

    def test_close_to_higher_neighbor_stays_on_its_actual_surface(self):
        roads={'meshes':[{'vertices':[[x0,-1,z],[x1,-1,z],[x1,1,z],[x0,1,z]],
                         'faces':[[0,1,2],[0,2,3]]} for x0,x1,z in [(-1,0,0),(0,1,1)]]}
        xyz,_,_=RoadSurface(roads).project(np.array([[-1e-8,0.],[1e-8,0.]]))
        np.testing.assert_array_equal(xyz[:,2],[0.,1.])


    def test_crossing_planes_follow_top_surface(self):
        xy=np.array([[-2.,-2.],[2.,-2.],[0.,2.]])
        roads={'meshes':[{'vertices':np.column_stack([xy,sign*.1*xy[:,0]]).tolist(),'faces':[[0,1,2]]} for sign in [-1,1]]}
        surface=RoadSurface(roads)
        triangles,report=surface.cut_and_drape(shapely.box(-.5,-1.,.5,0.),.002)
        self.assertGreater(report['crossing_plane_partitions'],0)
        self.assertLess(report['max_interpolation_gap_m'],1e-8)
        self.assertGreater(len(triangles),2)

    def test_double_yellow_has_two_strokes_and_preserves_gap(self):
        roads={'meshes':[{'vertices':[[-5,-5,0],[5,-5,0],[5,5,0],[-5,5,0]],'faces':[[0,1,2],[0,2,3]]}]}
        lane={'id':'av2:1','source':'av2','is_intersection':False,'left_mark_type':'DOUBLE_SOLID_YELLOW',
              'left_boundary':[[-2,0,0],[2,0,0]],'right_mark_type':'NONE'}
        result=build_markings({'fusion_map':{'lanes':[lane]}},roads)
        self.assertTrue(result['report']['passed'])
        m=result['meshes'][0];tri=np.array(m['vertices'])[np.array(m['faces'])]
        paint=shapely.union_all(shapely.polygons(tri[:,:,:2]))
        self.assertAlmostEqual(paint.area,2*4*.12)
        self.assertFalse(paint.intersects(shapely.Point(0,0)))
        self.assertTrue(paint.covers(shapely.Point(0,.12)))
        self.assertTrue(paint.covers(shapely.Point(0,-.12)))

if __name__=='__main__':unittest.main()
