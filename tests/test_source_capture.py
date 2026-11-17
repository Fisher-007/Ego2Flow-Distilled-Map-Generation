"""Check simulator ownership and state restoration during source-view capture."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.assets.render_source_views import capture_world


class SourceCaptureTests(unittest.TestCase):
    def test_connected_capture_retains_and_restores_weather_and_lights(self):
        world, light = Mock(), Mock()
        original_weather = SimpleNamespace(cloudiness=32.0)
        world.get_weather.side_effect = lambda: deepcopy(original_weather)
        world.get_actors.return_value.filter.return_value = [light]
        light.get_state.return_value = 'Green'
        light.is_frozen.return_value = False
        client = Mock()
        client.get_world.return_value = world
        carla = SimpleNamespace(Client=Mock(return_value=client))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            weather = output / 'weather.json'
            weather.write_text(json.dumps(dict(cloudiness=65)))
            for selected, expected in ((None, 32.0), (weather, 65.0)):
                with self.subTest(weather=selected), patch.dict('sys.modules', {'carla': carla}), \
                     patch.dict('os.environ', {'MAP_RPC_PORT': '25000'}), \
                     patch('scripts.assets.render_source_views.subprocess.Popen') as launch, \
                     patch('scripts.assets.render_source_views.stop_server') as stop:
                    world.set_weather.reset_mock()
                    args = SimpleNamespace(connect=True, weather=selected, output=output)
                    with self.assertRaisesRegex(RuntimeError, 'capture failed'):
                        with capture_world(args) as actual:
                            self.assertIs(actual, world)
                            self.assertEqual(world.set_weather.call_args.args[0].cloudiness, expected)
                            light.freeze.assert_called_with(True)
                            raise RuntimeError('capture failed')
                    self.assertEqual(world.set_weather.call_args.args[0].cloudiness, 32.0)
                    light.set_state.assert_called_with('Green')
                    light.freeze.assert_called_with(False)
                    launch.assert_not_called()
                    stop.assert_not_called()

    def test_owned_capture_stops_its_server_on_startup_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(connect=False, output=Path(directory), map='/Game/Fixture',
                                   weather=None, startup_timeout=1)
            with patch.dict('sys.modules', {'carla': SimpleNamespace()}), \
                 patch.dict('os.environ', {'MAP_RPC_PORT': '25000', 'MAP_GPU': '0', 'MAP_CPUSET': '0'}), \
                 patch('scripts.assets.render_source_views.socket.socket'), \
                 patch('scripts.assets.render_source_views.subprocess.Popen') as launch, \
                 patch('scripts.assets.render_source_views.wait_for_world', side_effect=TimeoutError), \
                 patch('scripts.assets.render_source_views.stop_server') as stop:
                with self.assertRaises(TimeoutError):
                    with capture_world(args):
                        self.fail('Capture entered before the server was ready')
                stop.assert_called_once_with(launch.return_value)


if __name__ == '__main__':
    unittest.main()
