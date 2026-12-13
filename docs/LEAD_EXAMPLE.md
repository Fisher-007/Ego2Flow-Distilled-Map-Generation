# Dynamic review with LEAD

In this example, LEAD (TFv6 RegNetY032 ensemble) controls the first vehicle. CARLA BasicAgent controls five background vehicles at a target speed of 20 km/h. The simulation runs at 20 Hz for 120 seconds.

## Configuration

1. Install LEAD from the `cvpr2026` branch in a separate environment. Keep `config.json` and the three checkpoints in one directory.
2. Copy [learned_policy.py](../examples/adapters/learned_policy.py) to your adapter directory and implement `run_policy`.
3. Copy `examples/lead/model.example.json` to `configs/lead-model.local.json`. Set `source_root` and `checkpoint_paths`. Resolve sensor, navigation, and controller paths relative to the model configuration directory.
4. In `configs/build.local.json`, set `dynamic_policy` to the contents of [adapter.example.json](../examples/lead/adapter.example.json). Update `command` and `cwd` for your installation.

Append the following to `instructions` in `build.local.json`.

```text
Set observation_seconds to 120 and route_planner to source_native.
Include route.lane_ids and route.positions in the routes file. Use the scene's local
coordinate frame for positions. Base the scenario on examples/lead/scenario.example.json
and set roads_directory to the directory containing the current road_lane_ids.json.
```

## Implement `run_policy`

1. Connect to CARLA on `resources.port` and verify the loaded `map_asset`. Plan the route with `map_generation.native_route_planner.NativeRoutePlanner` at 1 m resolution. Use a common georeference for the route and GNSS readings.
2. Set `LEAD_CLOSED_LOOP_CONFIG` from the navigation and controller files. Load the ensemble in SensorAgent and configure sensors from `sensor_config`.
3. Run synchronously with the configured time step and seed. Apply the brakes for one second after each vehicle spawns. Start collecting synchronized LEAD inputs 0.5 seconds after the first vehicle spawns.
4. Record trajectories, controls, sensor timestamps, collisions, traffic rule events, and request counts. Remove your actors and restore world settings in `finally`. Leave CARLA running.

Return the [dynamic policy result](../configs/workflows/instructions/dynamic_policy.md#result) with `policy.name` set to `LEAD`, the checkpoint paths, and the settings used.

## Run

```bash
python build_map.py doctor --config configs/build.local.json
python build_map.py run --config configs/build.local.json
```

The reviewer runs the adapter and registers `result.json` as `dynamic_policy_results`.
