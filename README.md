# Distilled Map Generation

![Map construction from source data through static and dynamic review](assets/Figure2.png)

## Overview

Distilled Map Generation builds drivable CARLA maps from Argoverse 2 (AV2) sensor data and road geometry, OpenStreetMap (OSM), and terrain elevation. A traffic information graph links source observations to roads, traffic controls, and scene assets.
The construction agent uses Scenario Dreamer to complete missing road geometry and Cosmos to generate materials. Static review compares the compiled map with source observations. Dynamic review tests driving with CARLA BasicAgent and a learned policy. Both reviewers can request changes to the map.

To build scenes from sources beyond AV2 and OSM, adapt the input pipeline to read and align the new sensor and map data. The demo below showcases map construction results using different data sources.

![Real and simulated camera views, simulated LiDAR, and a bird's-eye view of the reconstructed scene](assets/demo.gif)

## Installation

Use Linux x86-64 with Python 3.10, an NVIDIA GPU, Vulkan, FFmpeg, `taskset`, and `patch`.

```bash
python3.10 -m venv /path/to/map-env
source /path/to/map-env/bin/activate
python -m pip install -r requirements/map.txt
```

Follow [Environment setup](docs/ENVIRONMENT.md) to install CARLA 0.9.16 with UE4.26 and its Python client, Blender 4.5, SUMO 1.27, Scenario Dreamer, and Cosmos.

## Configuration

Prepare the [input data](docs/INPUTS.md) and copy the build configuration.

```bash
cp configs/build.example.json configs/build.local.json
export MAP_AGENT_API_KEY='your-api-key'
```

Edit `configs/build.local.json` using the [configuration reference](configs/README.md).

- Set `input.city`, `input.data_root`, and either `input.bbox_city_xy` or `input.city_config`.
- Set the software paths, GPU, CPU cores, simulator port, and output directory.
- Set `agent.base_url` and `agent.model` for a Chat Completions endpoint that supports images and structured responses.
- Implement `run_policy` for the installed driving policy and set `dynamic_policy`. The [LEAD example](docs/LEAD_EXAMPLE.md) covers the adapter and traffic settings.

## Run

### Build a map

Run `prepare-native` once per CARLA installation to apply the patches and build the editor plugin. Then check the environment and start construction.

```bash
python build_map.py prepare-native --config configs/build.local.json
python build_map.py doctor --config configs/build.local.json
python build_map.py run --config configs/build.local.json
```

On completion, `<output>/result.json` lists the map name, revision, and artifact paths. The examples below use `runs/ExampleMap` as the output directory.

### Manage a run

Check progress and API usage, then resume an interrupted run.

```bash
python build_map.py status --run runs/ExampleMap
python build_map.py run --run runs/ExampleMap
```

Use `--max-actions 20` to pause after 20 agent actions. The default is unlimited.

If the status is `blocked`, read the latest finding in `events.jsonl` and write the requested information to `answer.txt`.

```bash
python build_map.py respond --run runs/ExampleMap --instruction answer.txt
python build_map.py run --run runs/ExampleMap
```

To pause and stop background jobs, press Ctrl+C in the foreground terminal, then run the following command.

```bash
python build_map.py stop --run runs/ExampleMap
```

To revise a completed map, describe the changes in `feedback.txt` and reopen the run.

```bash
python build_map.py reopen --run runs/ExampleMap --instruction feedback.txt
python build_map.py run --run runs/ExampleMap
```

### Load the map

```bash
python run_tool.py run --run runs/ExampleMap --tool run_carla -- \
  /Game/MAPExampleMap/Maps/ExampleMap/ExampleMap
```

### Run individual tools

```bash
python run_tool.py list --stage structure
python run_tool.py run --run runs/ExampleMap --tool generate_corridor -- --help
```

Arguments after `--` go to the selected tool.

### Evaluate a planning model

For optional downstream evaluation, follow the [OneVL example](docs/ONEVL_EXAMPLE.md) to configure the adapters and prepare `configs/onevl.local.json`.

```bash
python test_map.py doctor --run runs/ExampleMap --config configs/onevl.local.json
python test_map.py run --run runs/ExampleMap --config configs/onevl.local.json
```

`scores.json` reports ADE and FDE between the model's predictions on simulated and real images.
