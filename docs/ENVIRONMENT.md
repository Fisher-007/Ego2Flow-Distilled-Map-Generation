# Environment setup

Use separate Python environments for map construction, Scenario Dreamer, and Cosmos. Set the paths below under `software` in `configs/build.local.json`.

## Map tools

Install `requirements/map.txt` with Python 3.10 and `requirements/blender.txt` with Blender's bundled Python. Use the CARLA client wheel built for the installed server. Match SUMO's `netconvert` and `SUMO_HOME` to the version of `sumolib` in the map environment.

## Scenario Dreamer

Clone [Scenario Dreamer](https://github.com/princeton-computational-imaging/scenario-dreamer#setup) and run `conda env create -f environment.yml` from the repository root.

For road completion, download the **Waymo LDM Large** and **Waymo Autoencoder** from the [pretrained checkpoints](https://github.com/princeton-computational-imaging/scenario-dreamer#pretrained-checkpoints). Save both under `checkpoints/` in the data directory. Keep the latent statistics in the source repository at `metadata/latent_stats/scenario_dreamer_autoencoder_waymo.pkl`.

| Configuration field | Path |
| --- | --- |
| `scenario_dreamer_python` | Python executable in the `scenario-dreamer` environment |
| `scenario_dreamer_source` | Repository root containing `cfgs/`, `metadata/`, `models/`, and `utils/` |
| `scenario_dreamer_data` | Data directory containing `checkpoints/` |
| `scenario_dreamer_checkpoint` | Full path to `checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt` |
| `scenario_dreamer_autoencoder` | Full path to `checkpoints/scenario_dreamer_autoencoder_waymo/last.ckpt` |

## Cosmos

Follow the installation steps in NVIDIA's [Cosmos 3 Diffusers transfer notebook](https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cookbooks/cosmos3/generator/transfer/run_video_transfer_with_diffusers.ipynb). The environment must provide `Cosmos3OmniModularPipeline`, `UniPCMultistepScheduler`, and `cosmos_guardrail`.

This example uses Cosmos3-Super for appearance generation. Request access to [Cosmos Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail) on Hugging Face. Activate the Cosmos environment and run these commands in the directory where the weights will be stored.

```bash
hf auth login
hf download nvidia/Cosmos3-Super --local-dir cosmos-model
hf download nvidia/Cosmos-1.0-Guardrail --local-dir cosmos-guardrail-models/nvidia--Cosmos-Guardrail1
hf download Qwen/Qwen3Guard-Gen-0.6B --local-dir cosmos-guardrail-models/Qwen--Qwen3Guard-Gen-0.6B
```

| Configuration field | Path |
| --- | --- |
| `cosmos_python` | Python executable in the Cosmos environment |
| `cosmos_model` | Full path to `cosmos-model/` containing the Diffusers pipeline and weights |
| `cosmos_guardrail_root` | Full path to `cosmos-guardrail-models/` containing both snapshots |

Use `--group-offload` with the transfer tool to offload model layers to the CPU.

## CARLA and Unreal

Follow the [CARLA 0.9.16 Linux build instructions](https://carla.readthedocs.io/en/0.9.16/build_linux/) with UE4.26. Build the Python 3.10 client in a separate environment with `requirements/carla-build.txt`, then install the wheel in the map environment.

Use a dedicated CARLA build. Set `carla_root` and `ue_root` to the source directories with the following layout.

```text
CARLA_ROOT/
├── Unreal/CarlaUE4/CarlaUE4.uproject
├── Unreal/CarlaUE4/{Content,Config,Plugins,Binaries}/
├── PythonAPI/carla/
└── Util/BuildTools/Import.py
UE4_ROOT/
├── Engine/Binaries/Linux/UE4Editor
└── Engine/Build/BatchFiles/Linux/Build.sh
```

After configuring `configs/build.local.json`, install the patches and plugin and compile the editor.

```bash
python build_map.py prepare-native --config configs/build.local.json
```

Each run creates a separate project for generated map assets. To package the editor plugin for reuse with a prepared CARLA installation, run the following command and set `software.editor_tools_package` to `/path/to/editor-tools/package`.

```bash
python run_tool.py run --config configs/build.local.json --tool prepare_editor_tools -- \
  --package-only --output /path/to/editor-tools
```

For offscreen rendering, configure Vulkan and the display under `environment`. Set `DISPLAY` and `VK_ICD_FILENAMES` as needed. `MAP_VULKAN_LOADER` adds a loader directory to `LD_LIBRARY_PATH`.

## Model API

Set `agent.base_url` to the API root, including `/v1` if required. The client appends `/chat/completions`. Choose a model that accepts images and set `response_mode` to `json_schema` or `tool_call`. All three roles inherit the same settings unless overridden in `agent.roles`.

Pass provider options in `agent.parameters`. For endpoints that support explicit prompt caching, set `"prompt_cache_options": {"mode": "explicit"}`. To request implicit caching, set the mode to `implicit`.

`python build_map.py status --run runs/ExampleMap` reports request counts, token usage, and cache statistics returned by the provider.

To change settings for an existing run, stop the foreground runner and save the contents of the `agent` object, including `"provider": "http"`, in a separate JSON file.

```bash
python -m scripts.workflow.run configure-agent --run runs/ExampleMap \
  --config /absolute/agent-settings.json
```

The workflow uses the updated settings for subsequent requests. Pending requests keep their original settings.
