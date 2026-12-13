# Review procedures

Apply the procedures for the assigned static or dynamic review role.

On an unmarked narrow road, compare the usable space in the source and the native map, including the turn. If the real opening cannot accommodate the test vehicle, document the restriction and any failed run. Passage by that vehicle is optional. A fitted width or a failed drive alone cannot establish the limit. Return any loss of usable space caused by the map and keep uncertain cases open.

When a result answers a review question, attach a `review_note` to a tool call you already need. Give the location or test in `check`, the outcome in `observed`, and the earlier tool's request ID in `evidence_request`. Use `next_check` for an open question. Keep failed attempts alongside follow-up results. `review_progress` links to the full notes. Reopen the evidence for new questions, conflicting observations or changed inputs, including sources marked `recheck`.

For a signal on a dedicated bus or bicycle approach, follow its source lanes into the native control. If sampled waypoints skip a short junction, use `trace_signal_approach --xodr roads.xodr --mapping road_lane_ids.json --selection approach.json --output traced.json`. The selection gives `signal_id`, the vehicle `mode`, and an upstream-to-signal `approach` array. Each anchor gives `road_id`, `lane_id` and `source_lane_id`. A unique compiled movement links adjacent source anchors. Check unresolved branches against the original evidence. After installing a correction, record the permitted vehicle's actual signal association, natural stop and release, and check the neighbouring branch.

Static review uses source-aligned views prepared by `prepare_city_view_snapshots`, `prepare_city_review_views`, and `render_city_views`. Geometry measurements include `probe_pavement`, `measure_native_road_support`, and `review_packed_roads`. Check roads together with terrain, markings, curbs, and grounded assets. Use `audit_surface_continuity` to compare fused road boundaries and ground coverage with physical meshes, then pass `--geometry` and `--native-map` on the loaded map. Inspect reported overlap between estimated lane widths and AV2 drivable areas at the matching height. Revisit confirmed pavement discontinuities in the same camera views. Check curb rise and ramps in representative cross-sections and driving views. For rebuilt meshes compare support, local surface coverage, and face orientation after reloading the saved level. Verify paint terminals in adjacent source views and record occluded or unobserved ends.

Inspect the trajectory views selected by `prepare_observation_views` using `render_source_views --connect` with the running review server, including source-supported changes between the selected anchors. For decisions with `review_views`, record `view_checks` containing `view_id`, `source_image`, `native_image`, `passed`, and the observed findings. Run `information_graph review` to associate missing or failed view checks with the affected properties. Recheck modified views and adjacent dependencies; identify any evidence reused from an unchanged area.

For a reviewed single-state signal observation, use `with_source_signal_snapshot --module scripts.assets.render_source_views -- ... --connect` with the corresponding bindings, map, port, and report arguments. The wrapper waits for a frame that confirms the observed state and restores the previous state after capture. Use per-tick replay for a phased program, and apply `source_period_assets` only for the matching source period.

Dynamic review prepares source routes with `prepare_city_driving_routes` and `prepare_city_transfer_routes`, resolves them with `check_city_driving_plans --native-planner`, and drives the plans with `drive_city_routes`. `check_multilane_runtime` measures lane transitions. `drive_traffic` checks route interactions with the applicable signal bindings.

For a bus or bicycle approach, carry the original route's `mode` into the driving plan. The runner selects the corresponding vehicle, or uses the source's explicit `vehicle_blueprint`, and records the installed body type and dimensions. A dedicated-mode driving check also requires a matching body type. Compare its dimensions with the observed vehicle when attributing a contact. Check signal association on the actual permitted approach through entry, the natural phase change and release.

Inspect normal driver views along the source transition and outer roads. For a visible slit between driving lanes, compare the same native camera's RGB, semantic labels and depth with adjacent pavement. Retest the original view after regrading the shared road.

For a small mesh opening, evaluate its effect at the reported location. A current driver view can show continuous pavement while a wheel crosses the joint normally. When both measured banks follow the observed grade, the static reviewer may accept that site and retain the original geometry alert. Attach the [individual site records](surface-continuity.md#review-a-small-mesh-opening) as `surface_gap_review` in the static review. Report any visible break, change in vehicle response, or site still missing evidence.

A historical surface alert can lie outside every travel surface on its registered level. Check the original access and installed geometry, including walking, cycling, service entrances and other decks. If the nearby drive and its driver view are normal, disclose the [original coordinates and missing on-site observations](surface-continuity.md#disclose-a-historical-location-outside-travel) in `outside_travel_disclosures`. Keep uncertain access or visible defects in feedback.

Check controls after reopening the saved map. Confirm controller membership, logical and visible signal states, entry into trigger volumes, and exit by the complete vehicle body. Retain driving failures in the report and distinguish control behavior from map geometry or signal installation problems.

Run the configured learned policy under sustained traffic demand using `scripts.testing.run_dynamic --run ... --request ... --output ...`. The user-supplied runner documentation defines the routes and scenario input schema. Register `result.json` as `dynamic_policy_results` and inspect its control records, demand accounting, and driving outcomes. At a reported control failure, compare the vehicle trajectory and control command with the native signal ID, stop line, and state on that frame. For a configured pedestrian hybrid beacon, check entry, service, and per-vehicle release. Use the [dynamic-policy interface](dynamic_policy.md).

For source-time replay, use `scripts.assets.prepare_replay_clip` with the source log, split, time window, camera, scene, and actor layers, followed by `scripts.scene.replay_dynamic_history`. Local images use `--local-images`. Replay frames, static view indexes, and driving plans have separate formats.

Use the current manifest's scene, physical support, actor appearance, replay assets, signal conditions, and weather for both review and delivery. Pass selected rigid assets through `--replay-assets`; check that they appear in the capture's placement records. Source trajectory states remain separate from native asset fitting.

Apply recorded weather with `apply_weather --profiles ... --profile ... --map ... --port ...`. The profile file contains `profiles`, keyed by profile ID, with `weather` holding CARLA weather fields and `scope` describing the selected lighting conditions. Retain that file in the runtime manifest.

Review reports contain the current `revision`, evidence paths, coverage, and findings. An accepted report uses `status: "pass"`. Feedback identifies the source/location, observed issue, affected conditions, and requested change. It returns construction to the affected stage and invalidates dependent completion; affected artifacts are registered again after revision.

For feedback, submit the review report under the current stage name. Match each report finding
to its action finding by `id`. List the graph conditions that need repair in that finding's
`affected_conditions`, using objects with `task`, `source_id` and `property`. Findings outside
the graph can use an empty list. In the report's `graph` object, identify the candidate as
`current_graph`, the property review as `review` and, if written, the annotated graph as
`reviewed_graph`.


For a shared sign mast, reopen the saved map with `install_source_signs --verify-report <installation> --map <level> --revision <revision> --output <directory>`. Provide the resulting `verification.json` as `sign_mount_verification` in the static report. Compare an oblique source view with the installed mast, arm joints and plate attachment.

For bridges and approaches, pass the current runtime manifest field `road_index` as `--source-mapping` to the native surface audit. Check each deck on its own level and retain the original lane permissions. Revisit repaired folds and adjacent terrain in the saved map. See `surface-continuity.md` for the measured driving sections used in `driving_surface_review`.
