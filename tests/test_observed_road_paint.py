"""Source-camera glyph recovery preserves a stencil hole on a sloping road."""
import unittest

import numpy as np
import shapely

from scripts.scene.recover_observed_paint import recover


class ObservedRoadPaintTest(unittest.TestCase):
    def test_calibrated_stencil_on_existing_slope(self):
        image=np.zeros((101,101,3),np.uint8)
        image[20:81,20:81]=220
        image[40:61,40:61]=0
        camera=dict(K_av2=[[100,0,50],[0,100,50],[0,0,1]],origin_city_xyz=[0,0,0],
                    city_SE3_camera_cv=[[1,0,0,0],[0,-1,0,0],[0,0,-1,10],[0,0,0,1]])
        road=dict(id='source_road',vertices=[[-8,-8,-.8],[8,-8,.8],[8,8,.8],[-8,8,-.8]],faces=[[0,1,2],[0,2,3]])
        spec=dict(id='observed_stencil',semantic='test symbol',image_polygon_uv=[[10,10],[90,10],[90,90],[10,90]],surface_offset_m=.002)
        result,report,_,_=recover(camera,image,spec,[road])
        vertices=np.asarray(result['vertices']);triangles=vertices[result['faces']]
        footprint=shapely.union_all(shapely.polygons(triangles[:,:,:2]))
        self.assertFalse(footprint.covers(shapely.Point(0,0)))
        self.assertTrue(footprint.covers(shapely.Point(2,0)))
        self.assertLess(report['source_ray_max_reprojection_error_px'],1e-9)
        # The shared paint builder offsets along the original road normal.
        distance=(vertices[:,2]-.1*vertices[:,0])/np.sqrt(1.01)
        np.testing.assert_allclose(distance,.002,atol=1e-9)
        self.assertEqual(road['vertices'][0],[-8,-8,-.8])

    def test_centered_asset_keeps_the_world_space_source_glyph(self):
        image=np.zeros((101,101,3),np.uint8);image[20:81,20:81]=220
        camera=dict(K_av2=[[100,0,50],[0,100,50],[0,0,1]],origin_city_xyz=[0,0,0],
                    city_SE3_camera_cv=[[1,0,0,-3946],[0,-1,0,514],[0,0,-1,20],[0,0,0,1]])
        road=dict(id='source',vertices=[[-3954,506,10],[-3938,506,10],[-3938,522,10],[-3954,522,10]],faces=[[0,1,2],[0,2,3]])
        spec=dict(id='symbol',semantic='source symbol',image_polygon_uv=[[10,10],[90,10],[90,90],[10,90]],surface_offset_m=.002)
        original,_,_,_=recover(camera,image,spec,[road])
        centered,_,_,_=recover(camera,image,dict(spec,center_native_origin=True),[road])
        self.assertEqual(original['vertices'],centered['vertices']);self.assertEqual(original['faces'],centered['faces'])
        self.assertEqual(centered['asset_origin_enu_m'],[-3946.,514.,0.])


if __name__=='__main__':unittest.main()
