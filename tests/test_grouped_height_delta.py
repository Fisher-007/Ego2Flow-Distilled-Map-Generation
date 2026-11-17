import copy
import json
from pathlib import Path
import tempfile
import unittest

from lxml import etree
import numpy as np

from scripts.scene.revise_native_heights import revise


class GroupedHeightDeltaTests(unittest.TestCase):
    def test_split_groups_keep_native_corrections_and_boundary_mapping(self):
        def lane(key,y):
            return dict(id=key,source='osm_sumo',width_m=3.,successors=[],
                        centerline=[[0.,y,0.],[100.,y,0.]],
                        left_boundary=[[0.,y+1.5,0.],[100.,y+1.5,0.]],
                        right_boundary=[[0.,y-1.5,0.],[100.,y-1.5,0.]])
        a,b=lane('a',0.),lane('b',3.)
        fixed=lane('fixed',20.);fixed['source']='av2'
        before=dict(fusion_map=dict(lanes=[a,b,fixed]))
        after=copy.deepcopy(before)
        for changed in after['fusion_map']['lanes'][:2]:
            for field in ('centerline','left_boundary','right_boundary'):
                for point in changed[field]:point[2]=1.+.02*point[0]
        records=copy.deepcopy([a,b])
        for record in records:
            record['source_chain']=[dict(source_lane_id=record['id'],chord_start_m=0.,chord_end_m=100.)]
        section=dict(source_lane_records=records,reference_source_lane_id='a',
                     reference_source_interval_m=[20.,80.],source_lanes=[dict(road_id=10)],
                     native_sections=[dict(road_id=10,start_m=0.,end_m=30.),
                                      dict(road_id=11,start_m=30.,end_m=60.)],
                     samples=[dict(s_m=s,widths_m=[3.,3.],
                                   source_center_chord_stations_m=[20.+s,20.+s],
                                   reference_xyz=[20.+s,0.,.015],boundary_z_m=[-.01,.02,.03])
                              for s in (0.,30.,60.)])
        mapping=dict(grouped_sections=[section],roads={
            '10':dict(kind='lane_group'),'11':dict(kind='lane_group'),
            '99':dict(kind='lane',scene_lane_id='fixed',source_interval_m=[0.,100.])})
        root=etree.Element('OpenDRIVE')
        for rid,correction in [(10,.01),(11,.022),(99,7.)]:
            road=etree.SubElement(root,'road',id=str(rid),length='30',junction='-1')
            etree.SubElement(road,'planView',unchanged='XY')
            profile=etree.SubElement(road,'elevationProfile')
            for s,a0,slope in [(0.,correction,.001),(13.,correction+.013,-.002)]:
                etree.SubElement(profile,'elevation',s=str(s),a=str(a0),b=str(slope),c='0',d='0')
            etree.SubElement(road,'lanes',unchanged='widths and permissions')

        def height(road,station):
            rows=road.findall('elevationProfile/elevation')
            row=next(r for r in reversed(rows) if float(r.get('s'))<=station)
            x=station-float(row.get('s'));a0,b0,c0,d0=[float(row.get(k))for k in ('a','b','c','d')]
            return a0+x*(b0+x*(c0+x*d0))

        with tempfile.TemporaryDirectory() as temp:
            roads=Path(temp)/'before';roads.mkdir();output=Path(temp)/'after'
            (roads/'road_lane_ids.json').write_text(json.dumps(mapping))
            (roads/'roads.xodr').write_bytes(etree.tostring(root))
            revise(before,after,roads,output)
            result=etree.parse(str(output/'roads.xodr'))
            for rid,start in [(10,20.),(11,50.)]:
                old=root.find(f"road[@id='{rid}']");new=result.find(f"road[@id='{rid}']")
                for station in (0.,7.,12.9,13.,23.,29.9):
                    self.assertAlmostEqual(height(new,station)-height(old,station),
                                           1.+.02*(start+station),places=9)
                for tag in ('planView','lanes'):
                    self.assertEqual(etree.tostring(old.find(tag)),etree.tostring(new.find(tag)))
            self.assertEqual(etree.tostring(root.find("road[@id='99']")),
                             etree.tostring(result.find("road[@id='99']")))
            updated=json.loads((output/'road_lane_ids.json').read_text())
            new_section=updated['grouped_sections'][0]
            self.assertEqual(updated['roads'],mapping['roads'])
            self.assertEqual(new_section['native_sections'],section['native_sections'])
            for old,new in zip(section['samples'],new_section['samples']):
                delta=1.+.02*(20.+old['s_m'])
                self.assertAlmostEqual(new['reference_xyz'][2],.015+delta,places=9)
                np.testing.assert_allclose(new['boundary_z_m'],np.asarray(old['boundary_z_m'])+delta)
                self.assertEqual(new['widths_m'],old['widths_m'])
                self.assertEqual(new['source_center_chord_stations_m'],old['source_center_chord_stations_m'])
            self.assertEqual(before['fusion_map']['lanes'][2],after['fusion_map']['lanes'][2])


if __name__=='__main__':unittest.main()
