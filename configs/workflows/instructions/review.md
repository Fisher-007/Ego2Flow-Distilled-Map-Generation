# Review procedures

Apply the procedures for the assigned static or dynamic review role.

Static review uses source-aligned views prepared by `prepare_city_view_snapshots`, `prepare_city_review_views`, and `render_city_views`. Geometry measurements include `probe_pavement`, `measure_native_road_support`, and `review_packed_roads`. Check roads together with terrain, markings, curbs, and grounded assets.

Inspect the trajectory views selected by `prepare_observation_views` using `render_source_views --connect` with the running review server, including source-supported changes between the selected anchors. For decisions with `review_views`, record `view_checks` containing `view_id`, `source_image`, `native_image`, `passed`, and the observed findings. Run `information_graph review` to associate missing or failed view checks with the affected properties. Recheck modified views and adjacent dependencies; identify any evidence reused from an unchanged area.

For a reviewed single-state signal observation, use `with_source_signal_snapshot --module scripts.assets.render_source_views -- ... --connect` with the corresponding bindings, map, port, and report arguments. The wrapper restores the previous signal state after capture; phased programs use the per-tick replay interface.

Dynamic review prepares source routes with `prepare_city_driving_routes` and `prepare_city_transfer_routes`, resolves them with `check_city_driving_plans --native-planner`, and drives the plans with `drive_city_routes`. `check_multilane_runtime` measures lane transitions. `drive_traffic` checks route interactions with the applicable signal bindings.

Check controls after reopening the saved map. Confirm controller membership, logical and visible signal states, entry into trigger volumes, and exit by the complete vehicle body. Retain driving failures in the report and distinguish control behavior from map geometry or signal installation problems.

Run the configured learned policy under sustained traffic demand using `scripts.testing.run_dynamic --run ... --request ... --output ...`. The user-supplied runner documentation defines the routes and scenario input schema. Register `result.json` as `dynamic_policy_results` and inspect its control records, demand accounting, and driving outcomes. Use the [dynamic-policy interface](dynamic_policy.md).

For source-time replay, use `scripts.assets.prepare_replay_clip` with the source log, split, time window, camera, scene, and actor layers, followed by `scripts.scene.replay_dynamic_history`. Local images use `--local-images`. Replay frames, static view indexes, and driving plans have separate formats.

Use the current manifest's scene, physical support, actor appearance, replay assets, signal conditions, and weather for both review and delivery. Pass selected rigid assets through `--replay-assets`; check that they appear in the capture's placement records. Source trajectory states remain separate from native asset fitting.

Apply recorded weather with `apply_weather --profiles ... --profile ... --map ... --port ...`. The profile file contains `profiles`, keyed by profile ID, with `weather` holding CARLA weather fields and `scope` describing the selected lighting conditions. Retain that file in the runtime manifest.

Review reports contain the current `revision`, evidence paths, coverage, and findings. An accepted report uses `status: "pass"`. Feedback identifies the source/location, observed issue, affected conditions, and requested change. It returns construction to the affected stage and invalidates dependent completion; affected artifacts are registered again after revision.

