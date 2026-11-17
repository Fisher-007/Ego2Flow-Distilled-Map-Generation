import copy
import json
import unittest
import numpy as np

from map_generation.surface_patch import prepare_road_patch,refresh_edge_support,prepare_context_patch


class SurfacePatchTests(unittest.TestCase):
    def test_context_patch_retains_paving_on_selected_faces_after_reordering(self):
        before = dict(
            vertices=[[1,1,0],[3,1,0],[3,3,0],[1,3,0],
                      [21,1,0],[23,1,0],[23,3,0],[21,3,0]],
            faces=[[0,1,2],[0,2,3],[4,5,6],[4,6,7]],
            seam_vertices=[[1,0,0],[2,0,0],[2,0,.2]], seam_faces=[[0,1,2]])
        after = copy.deepcopy(before)
        for point in after['vertices'][:4]:
            point[2] = .15
        after['faces'] = [before['faces'][i] for i in [2,1,3,0]]
        after['pavement_face_indices'] = [0,3]
        after['pavement_region_wkt'] = 'MULTIPOLYGON (((1 1,3 1,3 3,1 1)),((21 1,23 1,23 3,21 1)))'
        original = copy.deepcopy(after)
        assets = dict(surface_tile_size_m=10,objects=[
            dict(name='terrain_0',kind='terrain',surface_tile_cell_xy=[0,0]),
            dict(name='terrain_1',kind='terrain',surface_tile_cell_xy=[2,0]),
            dict(name='road_edge_0',kind='road_edge',surface_tile_cell_xy=[0,0])])
        patch, report = prepare_context_patch(before,after,assets,[[0,0],[4,4]])
        # The paved triangle stays paved when its global index 3 becomes local 1.
        self.assertEqual(patch['pavement_face_indices'],[1])
        triangles = np.asarray(patch['vertices'])[patch['faces']]
        np.testing.assert_array_equal(triangles[1],[[1,1,.15],[3,1,.15],[3,3,.15]])
        self.assertEqual(patch['pavement_region_wkt'],after['pavement_region_wkt'])
        self.assertEqual(report['replace_surface_names'],['map_assets_road_edge_0','map_assets_terrain_0'])
        self.assertTrue(report['all_unselected_geometry_exact'])
        self.assertEqual(after,original)

    def test_triangulated_clearance_edges_find_their_source_floor(self):
        road=dict(vertices=[[0,0,5],[2,0,5],[0,2,5]],faces=[[0,1,2]])
        new=copy.deepcopy(road)
        for p in new['vertices']:p[2]+=.15
        terrain=dict(seam_vertices=[[0,0,5],[2,0,5],[2,0,5.2],
            [0,0,0],[2,0,0],[2,0,.2]],seam_faces=[[0,1,2],[3,4,5]])
        before=copy.deepcopy(terrain)
        report=refresh_edge_support(terrain,dict(meshes=[road]),dict(meshes=[new]),source_height_matched_vertices=True)
        self.assertEqual(report['changed_endpoints'],2)
        self.assertEqual(terrain['seam_vertices'][2:],before['seam_vertices'][2:])
        self.assertEqual(terrain['seam_faces'],before['seam_faces'])

    def test_local_ramp_moves_matching_road_edge_and_keeps_other_floor_and_ground(self):
        road=dict(vertices=[[0,0,5],[2,0,5],[2,2,5],[0,2,5]],faces=[[0,1,2],[0,2,3]])
        new=copy.deepcopy(road)
        for point in new['vertices']:point[2]+=.15
        terrain=dict(seam_vertices=[[0,0,5],[2,0,5],[2,0,5.2],[0,0,5.2],
            [0,0,0],[2,0,0],[2,0,.2],[0,0,.2]],seam_faces=[[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        before=copy.deepcopy(terrain)
        report=refresh_edge_support(terrain,dict(meshes=[road]),dict(meshes=[new]))
        self.assertEqual(report['changed_endpoints'],2)
        self.assertAlmostEqual(report['maximum_height_change_m'],.15)
        self.assertEqual(terrain['seam_vertices'][2:],before['seam_vertices'][2:])
        self.assertEqual(terrain['seam_faces'],before['seam_faces'])
        self.assertEqual([p[:2]for p in terrain['seam_vertices']],[p[:2]for p in before['seam_vertices']])

    def test_local_contact_replaces_whole_cell_with_unchanged_neighbor_and_retains_other_tile(self):
        def strip(key,x,z=0):
            return dict(id=key,vertices=[[x,0,z],[x+2,0,z],[x+2,2,z],[x,2,z]],faces=[[0,1,2],[0,2,3]])
        before=dict(meshes=[strip('contact',1),strip('neighbor',5),strip('far',21)])
        after=copy.deepcopy(before);after['meshes'][0]=strip('contact',1,.15)
        assets=dict(surface_tile_size_m=10,objects=[dict(name='road_0',kind='road',faces=4),dict(name='road_1',kind='road',faces=2)])
        patch,report=prepare_road_patch(before,after,assets,{'contact'})
        json.dumps(report)
        self.assertEqual(report['replace_surface_names'],['map_assets_road_0'])
        self.assertEqual(report['selected_cells'],[[0,0]])
        self.assertEqual(report['surface_name_offset'],2)
        self.assertEqual(patch['meshes'],after['meshes'][:2])
        # Reuse the explicit cell identities after the first partial import.
        next_assets=dict(surface_tile_size_m=10,objects=[dict(name='road_1',kind='road',faces=2,surface_tile_cell_xy=[2,0]),
            dict(name='road_2',kind='road',faces=4,surface_tile_cell_xy=[0,0])])
        again=copy.deepcopy(after);again['meshes'][0]=strip('contact',1,.18)
        _,next_report=prepare_road_patch(after,again,next_assets,{'contact'})
        self.assertEqual(next_report['replace_surface_names'],['map_assets_road_2'])


if __name__=='__main__':unittest.main()
