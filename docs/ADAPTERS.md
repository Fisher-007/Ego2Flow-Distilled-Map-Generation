# Adapter API

Driving policies and planning models run as external processes with JSON inputs and outputs.

## Command configuration

Define each adapter in the build or test configuration.

```json
{
  "name": "LEAD",
  "command": ["/path/to/lead-env/bin/python", "/path/to/user-adapters/learned_policy.py"],
  "cwd": "/path/to/user-adapters",
  "config": "lead-model.local.json"
}
```

Resolve `cwd`, `config`, and executable paths relative to the configuration file. Resolve script paths relative to `cwd`.

Read the request file passed to `--request` and load settings from `request.adapter_config`. Write the result to `--output`. Each run saves both files alongside `output.log` and `execution.json`.

On success, return `execution_status: "completed"`, the requested `map_name` and `revision`, and a nonempty list of `evidence` files. Resolve relative paths from the result directory. Exit with a nonzero code on failure.

The workflow sets `CUDA_VISIBLE_DEVICES`, `MAP_CPUSET`, `MAP_GPU`, and `MAP_RPC_PORT`. The selected GPU appears as `cuda:0`.

## Dynamic policy

Implement `run_policy` in [learned_policy.py](../examples/adapters/learned_policy.py). Set `dynamic_policy` in the build configuration and describe the route and scenario formats in `instructions`. Follow the [dynamic policy interface](../configs/workflows/instructions/dynamic_policy.md) to connect to the running simulator.

## Paired testing

`test_map.py` calls `prepare` to pair real and simulated views, then runs `predictor` on each set.

The test inherits the build's graphics environment and `CARLA_ROOT`. `MAP_RUNTIME_DIR` points to `runtime/` in the test output directory.

### Pair preparation

`prepare_pair` receives `map_name`, `revision`, `artifacts`, `carla_root`, `resources`, and the `cases` file path. Start CARLA on the test port, load the delivered map, and capture the views. Close CARLA before returning the result.

```json
{
  "execution_status": "completed",
  "map_name": "ExampleMap",
  "revision": 1,
  "real_inputs": "real_inputs.json",
  "sim_inputs": "sim_inputs.json",
  "evidence": ["capture.json"],
  "limitations": []
}
```

Keep both input files identical except for image paths. Save simulator ticks in `capture.json`.

| Field | Contents |
| --- | --- |
| `coordinate_frame` | `anchor_ego_forward_left_m` (X forward, Y left, in meters) |
| `future_times_s` | Positive, increasing times in seconds from the anchor |
| `cases[]` | Unique `case_id`, source `log_id`, anchor `timestamp_ns`, `context`, and ordered `views` |
| `context` | Ego motion history and task instructions available at the anchor |
| `views[]` | `camera`, exposure `timestamp_ns` at or before the anchor, `image` path, 3×3 `intrinsics`, and 4×4 `camera_to_ego` |

### Prediction

`predict` receives `map_name`, `revision`, `resources`, `side` (`real` or `sim`), and `inputs`. Return the requested `side`. Copy `coordinate_frame` and `future_times_s` from the JSON file at `request.inputs`.

Use identical `model.name`, `model.checkpoint`, and `model.settings` on both sides. Each entry in `cases` contains one XY point per prediction time.

```json
{
  "case_id": "example_anchor",
  "valid": true,
  "trajectory_xy_m": [[2,0], [4,0], [6,0], [8,0], [10,0], [12,0], [14,0], [16,0], [18,0], [20,0]]
}
```

For failed predictions, return `valid: false`, `trajectory_xy_m: null`, and an `error` message.

### Scores

`scores.json` uses predictions from real images as the reference. In `paired_cases_summary.sim_vs_real.by_horizon`, `ade_m` averages Euclidean distances through `time_s` and `fde_m` measures the distance at `time_s`, both in meters.

`requested_cases` counts prepared cases. `paired_valid_cases` counts cases with two valid predictions. See `cases[].failures` for missing or invalid predictions. Both metrics are `null` if no pairs are valid.
