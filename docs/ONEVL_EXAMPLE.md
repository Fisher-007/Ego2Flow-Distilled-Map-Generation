# Paired planning evaluation with OneVL

Compare the trajectories that `xiaomi-research/OneVL_Impromptu` predicts from matched AV2 and CARLA images. Each trajectory contains ten waypoints at 0.5-second intervals over 5 seconds.

## Configuration

Install OneVL and its weights in a separate environment. The evaluation used PyTorch 2.8.0+cu128 and Transformers 4.57.1. Copy [paired_test.py](../examples/adapters/paired_test.py) to your adapter directory and implement `prepare_pair` and `predict`.

```bash
cp examples/onevl/test.example.json configs/onevl.local.json
cp examples/onevl/cases.example.json configs/source-cases.local.json
cp examples/onevl/prepare.example.json configs/pair-preparation.local.json
cp examples/onevl/model.example.json configs/onevl-model.local.json
```

| File in `configs/` | Settings |
| --- | --- |
| `onevl.local.json` | New output directory, resources, and free CARLA port. Use the map environment for `prepare` and the OneVL environment for `predictor`. |
| `source-cases.local.json` | Unique case ID, AV2 log ID, split, and anchor timestamp in nanoseconds |
| `pair-preparation.local.json` | AV2 sensor root, map registration, and actor mapping |
| `onevl-model.local.json` | Model paths and `prompt_source` pointing to Impromptu-VLA's `q7_argoverse.py` |

## Implement `prepare_pair`

1. Select the latest image at or before the anchor from `ring_front_center`, `ring_front_right`, and `ring_front_left`, in that order. Each image must be at most 75 ms old.
2. From 2.5 seconds of ego poses, compute position, velocity, and acceleration at −1.5, −1.0, −0.5, and 0 seconds. Use 0.5-second backward differences in the anchor ego frame (X forward, Y left).
3. Match camera calibration, exposure times, and actor states in CARLA using `prepare_replay_clip`, `replay_dynamic_history`, and `render_av2_view`.
4. Write `real_inputs.json` and `sim_inputs.json` with identical motion history and camera metadata. Close CARLA and return the [input paths and capture evidence](ADAPTERS.md#paired-testing).

## Implement `predict`

Format the four states with `state_format`, using seconds before the anchor for `age_s`. Join them with a comma and a space in `motion_prompt`. Combine `user_p`, `motion_prompt`, and `horizon_prompt` in that order.

Place the images before the text, remove `<image>` placeholders, apply the chat template, and append `inference.latent_prefix`.

Use the same checkpoint and `inference` settings for both inputs. Save the raw output and return XY waypoints in the anchor ego frame (meters).

## Run

Set `--run` to the completed build directory.

```bash
python test_map.py doctor --run runs/ExampleMap --config configs/onevl.local.json
python test_map.py run --run runs/ExampleMap --config configs/onevl.local.json
```

Read ADE and FDE from `paired_cases_summary.sim_vs_real.by_horizon` in `scores.json`. Use the same valid case IDs when comparing maps.
