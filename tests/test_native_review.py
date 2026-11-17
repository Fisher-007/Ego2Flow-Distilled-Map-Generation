"""Check source crossing associations and selected display changes."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.build.retire_duplicate_crossing_display import configure
from scripts.scene.scan_source_crossings import scan


class NativeReviewTests(unittest.TestCase):
    def test_crossing_scan_retains_source_logs_and_selects_active_displays(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = root / 'camera.json'
            camera.write_text(json.dumps(dict(origin_city_xyz=[100, 200, 5],
                              observation_context=dict(map_source_log_ids=['a', 'b']))))
            crossing = dict(id=7, edge1=[dict(x=100, y=200, z=5), dict(x=104, y=200, z=5)],
                            edge2=[dict(x=100, y=202, z=5), dict(x=104, y=202, z=5)])
            for log in ('a', 'b'):
                path = root / 'train' / log / 'map/log_map_archive_fixture.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(pedestrian_crossings=[crossing])))
            source = root / 'source.json'
            source.write_text(json.dumps(dict(records=[
                dict(mesh_id='first', source_id='av2:crossing:7'),
                dict(mesh_id='second', source_id='av2:crossing:7')])))
            state = dict(components={
                'first': dict(mesh='/Game/markings_first.markings_first', visible=True, hidden_in_game=False),
                'second': dict(mesh='/Game/markings_second.markings_second', visible=False, hidden_in_game=True)})
            result = scan(dict(views=[dict(camera=str(camera))]), [root], source, state)
            self.assertEqual(result['active_mapped_crossings'], 1)
            self.assertEqual(result['records'][0]['source_logs'], ['a', 'b'])
            self.assertEqual(result['records'][0]['points'][0], [0, 0, 0])

    def test_duplicate_retirement_preserves_the_selected_source_display(self):
        class Component:
            def __init__(self, name):
                self.name, self.visible, self.hidden, self.collision = name, True, False, 'BlockAll'
            def get_editor_property(self, key):
                if key == 'hidden_in_game':
                    return self.hidden
                return SimpleNamespace(get_name=lambda: self.name, get_path_name=lambda: '/Game/' + self.name)
            def get_path_name(self):
                return 'Fixture.' + self.name
            def is_visible(self):
                return self.visible
            def set_visibility(self, value):
                self.visible = value
            def set_hidden_in_game(self, value):
                self.hidden = value
            def set_collision_profile_name(self, value):
                self.collision = value
            def get_collision_profile_name(self):
                return self.collision

        kept, retired, unrelated = [Component(name) for name in ('kept', 'retired', 'road')]
        actor, level = Mock(), Mock()
        actor.get_components_by_class.return_value = [kept, retired, unrelated]
        level.get_all_level_actors.return_value = [actor]
        unreal = SimpleNamespace(EditorLevelLibrary=level, StaticMeshComponent=Component)
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules', {'unreal': unreal}):
            conditions, output = Path(directory) / 'conditions.json', Path(directory) / 'result.json'
            conditions.write_text(json.dumps(dict(map='/Game/Fixture', source_log='a', reason='Same source crossing',
                kept=[dict(mesh_name='kept')], retired=[dict(mesh_name='retired')])))
            configure(str(conditions), str(output))
            self.assertEqual((retired.visible, retired.hidden, retired.collision), (False, True, 'NoCollision'))
            for component in (kept, unrelated):
                self.assertEqual((component.visible, component.hidden, component.collision), (True, False, 'BlockAll'))
            self.assertTrue(json.loads(output.read_text())['passed'])
            level.save_current_level.assert_called_once()


if __name__ == '__main__':
    unittest.main()
