# Construction recipe

The agent receives input configuration, environment paths, allocated resources, the run directory, and stage artifacts. Inspect tool signatures before calling a command:

```bash
python -m scripts.workflow.inventory --stage fusion --signatures
python -m scripts.workflow.inventory --tool pack_lane_groups --signatures
python -m scripts.workflow.inventory --module scripts.scene.prepare_city_ground
```

Tools perform source retrieval, geometry, sampling, export, and measurement. The construction agent selects sources and conditions; reviewers interpret the resulting evidence.

## Sources and fusion

1. Read the configured inputs. Use an existing `city_config` and catalog, or run `index_city_network` for the requested splits. For local data, use `index_local_sources`. Both index tools take `input.data_root/av2`; `prepare_city_selection` and construction tools take `input.data_root`. Preserve each catalog entry's split and apply the configured city, region, and log selection.
2. Inspect `propose_city_areas` and `review_city_coverage`. Write a selection containing `city`, `selected_candidate_ids`, `bbox_city_xy`, and `selection_rationale`. `prepare_city_selection` creates `city_config.json` and `area_selection.json`. Set `prototype_id` to the map name and retain the measured XYZ origin.
3. Prepare source views with `fetch_city_evidence` and `plot_city_evidence`. In local mode, read existing images, calibration, poses, and LiDAR into the same view-index format.
   Use `prepare_observation_views` for each observed trajectory to include its endpoints and changes in position, heading, and time. Check the available interval and missing images, then add views where markings, controls, access, or occlusion change. Keep the surrounding camera views as complementary evidence. If local time coverage is sparse and downloads are enabled, use `download_trajectory_views` to select synchronized frames from the AV2 camera timeline.
4. Use configured OSM and DEM files or acquire them with `fetch_osm_region` and `prepare_terrain`. Terrain preparation uses a selected raster ID/name and `coarse.terrain_bounds_local_xy`.
5. Run `build_coarse` and `check_coarse`. Set the route check's `start_lane/end_lane` from passenger-permitted lanes in the converted SUMO network. `map_generation.coarse.convert_osm` can produce that network before the complete coarse build.
   Use `prepare_complete_source_terrain` when retained source roads or buildings extend beyond the DEM sampling domain. It uses the configured DEM, spacing, and vertical registration.
6. Inspect registration, overlaps, source epochs, and ownership. Write source and geometry reviews, then run `assemble_city_sources` and `fuse_city_sources`. Assembly paths are relative to `data_root`; vector-map files retain the `log_map_archive_` prefix.
7. Use `restore_city_access`, `review_city_access`, and `review_city_reachability` to classify interfaces by missing geometry, permissions, source disagreement, or native representation.
   To retry unresolved ports, supply both `--retry-unresolved` and `--reuse-candidates` with the earlier access report, using the scene from before access restoration. Preserve verified source references to lanes outside the available local map.

Stage artifacts:

| Stage | Artifacts |
| --- | --- |
| `source_selection` | `city_config`, `source_catalog`, `area_selection` |
| `coarse` | `coarse_scene` |
| `fusion` | `fused_scene`, `source_review` |

For OSM roads without a surveyed width, check `corridor_clearance.sections` in `fusion_review.json`. Compare the pavement and vehicle sweep with the original walls and observed travel. An open side has no measured wall distance. Where the source confirms an unmarked road is too narrow for the test vehicle, retain the restriction and record the outcome without requiring passage. Preserve building footprints and access rights. Use the fitted scene for connectors, roadsides, pavement and OpenDRIVE.

Fusion fits OSM bridge decks to the two approaches and records the supporting lanes in the graph. For an existing fused scene, use `project_bridge_profiles --from-approaches` before packing lanes. Resolve missing support or a lower crossing with source evidence. Rebuild physical surfaces, markings and OpenDRIVE from the same profile.

## Information graph

`prepare_city_controls` retrieves source control evidence. For a finding that covers several source objects, record each object, view, and affected condition separately. After reviewing images, use `prepare_city_graph` with the scene, city configuration, and a `visual_review` containing `agent` and `areas`. Each area supplies `area_id`, `log_id`, `views`, and `findings`; findings identify retained attributes and their evidence.

For a through road that ends at an AV2 boundary, the graph links the open approach to the downstream lane when the original directed OSM/SUMO route permits a passenger car. Check both ends in native navigation, follow the original lane permissions and heights, and drive a vehicle across the repaired interval.

The `information_graph inspect/revise/compile` commands connect observations, roads, objects, tasks, decisions, and construction conditions. Use the construction role's identity for `--agent`. `bind_city_control_approaches` and `prepare_signal_controls` link controlled lanes, stopping positions, and observed signal orientation.

For properties that span the observed trajectory, include `complete_window_coverage` in `required_properties` and list the corresponding view IDs in `review_views`. Compiled conditions carry these IDs into construction and review. The independent reviewer records each source/native pair in `view_checks`; incomplete or failed checks remain open findings.

When a selected sensor log includes LiDAR, use `propose_observed_curbs --scene SCENE --log-dir LOG --output DIR`. Confirm candidates in registered camera views, identify parking margins and access ramps, and retain the supported portions in the graph.

Submit `information_graph` and `generation_conditions`.

## Structure generation

For a single gap:

1. Run `prepare_access_corridor --scene ... --graph ... --seam ... --reason ... --output ...` to produce the corridor scene, graph, decision, and metadata.
2. Run `scripts.assets.generate_feedback_road sample` in the Scenario Dreamer environment with `--decision`, `--source-dir`, `--output`, `--information-graph`, and `--graph-task city_corridor_generation`. Checkpoints come from the configured environment.
3. Review the sample and `raw_review_input.json`. Set `road.revision` parameters in the decision file for `repair`, then call `assemble`, which reads `repair_review_input.json`.
4. Apply geometric constraints with `constrain_generated_corridor` and merge the accepted result with `apply_access_corridor`. Coupled interfaces use `group_access_repair_regions` and `generate_access_group`.

Record source coverage, commands, model inputs and outputs, constraints, acceptance decisions, and protected geometry in `structure_report`. Fully observed interfaces retain their source geometry. Submit `structure_report` and `road_scene`.

## Appearance generation

1. Select source image crops, material properties, and spatial scales for `prepare_city_materials`. Set regional `material_context` and any material-family overrides.
2. For each new case in `materials/cases.json`, run `scripts.appearance.cosmos3_transfer` in the Cosmos environment with `--model`, `--case`, `--guardrail-root`, `--information-conditions`, `--information-scope material_only`, and `--output`. Store its result in the case's `generated/` directory.
3. Review `generated_*.png`, then convert accepted images with `scripts.assets.materialize_frontage_materials --root ...`.
4. Prepare building support before `prepare_city_architecture`, which uses `final_support_range_m`. Export and import the resulting geometry and materials into the native map.
5. Use the canopy, landcover, actor-layer, and actor-appearance tools for the corresponding source observations. Keep moving actors separately controllable.

Use `recover_observed_signs` for selected image regions supported by measured sign planes, and `recover_observed_paint` for road symbols projected onto retained physical surfaces. Crossing conditions support parallel boundaries, zebra bars, and individually measured ladder bars. Shared sign supports use the selected pole radius, panel depth, and mounting clearance. Record these choices in the graph before installation.

Use `inspect_native_scene` and `scan_source_crossings` to compare active crossing displays with their source records. When multiple logs produce duplicate displays, record the source choice and apply `retire_duplicate_crossings` to the selected meshes. Use `adjust_surface_response` for reviewed material color changes, followed by its `--verify-report` check and source-aligned rendering.

Submit `appearance_report`, `asset_manifest`, and a `road_appearance_plan` with separate calibration and review views. At compile, compare the bound road material with the calibration views and submit its `road_calibration` report. See the [road appearance procedure](road-appearance.md).

## Native assembly

`build_roads --scene ... --output ... --workers ... --carla-root ... --native-planner` creates road geometry, OpenDRIVE, and source mappings. Assemble multi-lane geometry as follows:

1. Find source chains with `review_native_corridors`; use `prepare_coarse_lane_groups` for parallel coarse lanes. Its `review.json` includes `cycle_pavement`, which samples the facing edges of a source-mapped on-road cycle lane and its adjacent motor lane. For a reported height change, compare the shared road grade with local ground observations and the saved native surfaces. Keep the separate route permissions when repairing their common pavement.
2. Define accepted groups by common ports, successors, and lateral order. `groups.json` has the form `{"groups": [[["lane_a", "lane_b"], ["lane_c", "lane_d"]]]}`: each outer entry is a group, its columns are ordered left to right, and each column is a longitudinal lane chain.
3. Compile sections with `prepare_native_sections`, then run `pack_lane_groups --group groups.json ...` using the section cache and spacing. Review native topology for all retained roads.
4. Build physical road surfaces with `build_packed_surfaces` and terrain/support with `prepare_city_ground`. Use `reconstruct_selected_source_ground` when retained lanes or buildings require ground heights from a registered AV2 layer. For a local repair, check the complete road and terrain support in one coordinate frame, preserve face orientation, and follow marking endpoints across adjacent views.
5. Export assets with `build_assets`. Run `export_frontage_architecture.py` through Blender using `--background --python-exit-code 1 --python ... -- ...`.
6. Import with `scripts.build.import_map --package MAP<name> --map-name <name> ...`. Install navigation, materials, signs, buildings, vegetation, and replacement surfaces using the corresponding build tools.
7. Bind source signal displays with `install_observed_signal_heads` and `register_native_signal_groups`; `--opendrive-triggers` selects lane-validity triggers. Reopen the map to inspect saved bindings and use `prewarm_carla` to prepare its cache.

To repeat the bike–motor edge measurement on a saved fused scene, run `python -m scripts.scene.prepare_coarse_lane_groups --scene SCENE --check-cycle-pavement --output DIR`. The resulting `cycle_pavement.json` locates intervals on the motor-side boundary and records both edge heights.

For source-selected entry boxes, provide `--signal-volumes` and `--runtime-map` to `install_observed_signal_heads`. This saves controller references, overlap callbacks, and entry volumes with the authored signal display. Additional confirmed entries use `compile_reviewed_signal_additions`, `add_observed_signal_entries`, or `group_observed_signal_entries`; observed STOP controls use `add_observed_stops`. Verify saved controls after reopening the map, including state changes and vehicle entry and exit. Reuse saved OpenDRIVE identities for existing lights and lane-specific approach bindings. Keep measured lens positions when adjusting housings. Apply declared speed units and crossing-beacon programs only where the source supports them.

Use `withdraw_inferred_controls` to remove explicitly rejected inferred control bindings from a new OpenDRIVE candidate. Configure reviewed native controller cohorts with `configure_signal_phases`, then reopen them with `--verify-only`. Keep phase conditions and timing provenance in the runtime manifest.

Apply local revisions to the selected geometry and its dependencies. Height updates retain existing corrections outside the revised source intervals; shared-ground conditions can add measured support regions. Use `prepare_source_pedestrian_strips` for source-selected pedestrian boundaries and ramps, and `install_revision_assets` for compiled asset revisions. Reimported ground masks replace their existing textures. Recheck affected material slots, collision surfaces, markings, and nearby objects.

If the Unreal editor crashes during shutdown after saving, retain its exit code, log and save receipt. Open the saved candidate in a fresh process and compare the affected packages, components and collision surfaces with the intended changes. A successful independent readback lets construction resume at the CARLA test. Repeat installation for any missing or mismatched changes.

Use `export_native_road_support` when paint draping requires the loaded map's actual triangles, including overlapping layers and local folds.

Tracked jobs set `MAP_CPUSET`, `MAP_GPU`, and `MAP_RPC_PORT`. CUDA sees the assigned GPU as logical device 0; CARLA uses its physical Vulkan adapter index. Start `bash scripts/env/run_carla.sh <level>` as a `service=true` job and run measurements on the same resource slot.

Submit `native_build` and `runtime_manifest`. The manifest lists the native map, scene, roads, physical surfaces, graph conditions, materials, assets, controls, source/camera registration, and route inputs.

Repair short pavement folds from connected `fold_ids` on the affected mesh. Check the road, adjacent junctions and terrain together. Lower inferred terrain only where it protrudes into a supported road grade. Measure road coverage, same-level joins, terrain contacts and roadside profiles with `audit_surface_continuity`. Submit `geometry.json` as `surface_geometry` at compile. Register source evidence and original coordinates for confirmed pavement defects. Use a consistent source-supported height on each ordinary curb segment and taper it at observed access points. Follow the [surface measurement and repair procedure](surface-continuity.md) to repair affected meshes and verify them on the saved level.

## Static and dynamic review

Reviewers follow the [review procedures](review.md). Construction addresses their feedback before delivery.

## Delivery

`delivery_manifest` links the native map, loading and actor/control initialization instructions, review coverage, and remaining limitations. `reproduction_manifest` lists sources, models, generated and adopted artifacts, code/configuration files, and command order. Stop the run's remaining services before submitting delivery.

After delivery, `test_map.py` can run paired planning evaluation through its preparation and prediction adapters.

For plates sharing a mast, list each plate under `support_mounting.panels`. Fit the mast and connected arms against source views from different angles. A direct clamp can span up to 4 cm. For a larger offset, fit a physical bracket and reference its `bracket_segment_id` on the plate. A measured mast direction can be supplied in `axis_reference` with `direction_local_xyz`, `tolerance_deg` and `evidence`.
