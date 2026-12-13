# Road and roadside surfaces

Use local AV2 measurements to complete ordinary street edges in the observed area and on comparable OSM streets. Run `plan_outer_roadsides --scene SCENE --roads ROADS --terrain TERRAIN --conditions CONDITIONS --existing PEDESTRIAN_MESHES --output PLAN`. Omit `--existing` for the first build. Supply accepted LiDAR strips or measured profiles with `height_source: observed`. Where AV2 shows a flush roadside throughout, record `roadside_style.observed_form: flush` and its evidence. The plan reports coverage by street and data source, keeps mapped openings and separate levels, and locates steps between paved accesses and adjoining terrain.

Build accepted AV2 strips first. Pass `PLAN/curb_profiles.json` to `prepare_source_pedestrian_strips` with the current surfaces and `--existing` pointing to their pedestrian meshes. If a previously inferred sidewalk covers a surveyed margin, rebuild the affected sidewalk and terrain from the surfaces preceding that inference, retaining accepted road edits. Install the pedestrian asset and updated terrain, including its edge components. Grading also smooths folded soil against its original slope. To revisit a built slope, use the completed frontage plan, current surfaces and `--grade-reference TERRAIN_BEFORE_GRADING`. Keep the combined `pedestrian_meshes.json` beside the final road and terrain files for source replay. The native audit checks representative street curbs, driveway and sidewalk joins, and repeats earlier joins when given `--previous`.

When replaying an installed map, check that a sidewalk actually returned by CARLA appears in the pedestrian mesh input. Some native exports combine sidewalks and terrain. With the original per-section face ranges, run `separate_saved_sidewalks --snapshot NATIVE/result.json --terrain terrain.json --ownership source_parent_sections.json --output recovered`. Pass `recovered/terrain.json` and `--sidewalks recovered/sidewalks.json` to the audit. At the same street position, compare both measured banks with the original image or survey and their first native surfaces. A raised median, a roadside drain and a flush vehicle entrance need different profiles.

When assembling those inputs, use `ground_input_section(part)` from the same tool before matching triangles to motor roads. This includes an explicitly tagged, physical sidewalk even when the exporter already calls its kind `sidewalk`. Keep the original component, material section and triangle counts so a driveway crossing a sidewalk can be verified for both uses.

Two close samples can land on the same sidewalk while the actual curb stands farther to one side. Place sections along the edge seen in the original camera and LiDAR, including its ends and adjacent openings. For each section supply `id`, `center_enu_m`, `outward_xy` (pointing from the carriageway to the roadside) and the source reference. Put the target `map` URI and the list of `sections` in one JSON file. Run `python -m scripts.scene.measure_native_curb_edge --sections sections.json --port PORT --output native_edges.json`. Each section records the entire height profile and, at sharp changes, three horizontal returns from the lower bank. Compare their positions with the observed curb foot. A curb can already exist beside the registered point, end early, slope down into a driveway, or fall away in the wrong direction. Use the supported portion of the street for the next repair.

If the installed terrain uses separate wall components, pass its `--edge-groups FILE` when rebuilding. Use the resulting `native_wall_groups.json` for the new export and retire any groups listed as removed.

When replacing pavement beside existing ground, trace the outline of the **installed** surface. An older Terrain component can carry the part of the street or sidewalk immediately outside that outline. In the same `measure_native_curb_edge --sections` input, supply `repair_outlines` with each repair's `id`, `source`, local ENU GeoJSON `geometry`, `reference_z_m`, `station_spacing_m` and positive `bank_distances_m`. Include the source `observed_pavement` polygon when available, with holes for observed islands. For example, spacing 0.14 m and banks [0.025, 0.12] m sample four positions at each station. The output follows both the exterior and inner rings and records where each position lies. Compare the same outline on both revisions. If the repair moves the edge, measure its new outline too. Match lost support or a changed rise to the source lane, crossing, sidewalk or planting bed before choosing the surface to restore.

Carry an observed curb station into the strip as `surveyed_curb_sections`, with its distance along the native strip in `station_m` and each original sweep group's `source` and three `source_bands` in `surveys`. The compiled and native checks use the measured bank positions for curb height. Review the exposed surface and the separate face or drain returns at the built curb.

## Measure the physical map

On a street with parking between the travel lane and the sidewalk, register the space occupied by vehicles as a `pavement_regions` polygon. Use the same ENU coordinates and floor as the original street. Record the source for the polygon, its `reference_z_m` or a graded `reference_line_xyz_m`, and any holes for islands. Locate the curb on the outer edge with a source photo, a measured profile or a corroborated survey. In that curb's `strips` entry, use `inside_surface: parking` (or `paved_margin`), the associated `source_lane_ids`, and `paved_margin_region_id` naming the polygon. The audit measures support across the parking surface and the rise at the observed curb. The frontage planner uses the same region when placing sidewalks on that floor. An OSM sidewalk tag locates the side of the street. The actual position and height come from the registered street evidence. [OSM sidewalk tags](https://wiki.openstreetmap.org/wiki/Key:sidewalk) · [OSM street parking](https://wiki.openstreetmap.org/wiki/Street_parking)

Check longitudinal grade, cross-lane continuity and native collision support on drivable surfaces, including transitions between data sources. For roadsides, use one source-supported rise per ordinary segment, taper it at observed entrances and inspect representative cross-sections and driving views. Investigate individual edge pixels when they reveal a defect on the driving surface or an access route.

For an independent footway or cycleway over a mapped tunnel, inspect the graph edge `crosses_above_tunnel`. It locates the intersection on both original OSM ways, including paths absent from the imported traffic lanes. Follow the shared nodes from the surface path to its actual crossings and branches. Verify the two physical floor heights separately and test headroom from the lower floor with its permitted user. A plan-view intersection supplies positions for these checks. The upper elevation and the tunnel headroom need local measurements. Selected source ways carry these relations in `source_layer_crossings`.

An independently mapped sidewalk or crossing carries its original axis and tags in `mapped_walk`. Its `shares_mapped_walk_node` edges identify the actual nodes it shares with driveways, crossings and branches. Follow the source interval through these joins. Use available street images, dated overhead views or survey to locate its surface. Record material inferred from comparable AV2 streets as an estimate. Check what a pedestrian sees along the line and what a driver sees where it crosses a vehicle entrance.

Run the audit with the fused scene, exported road and terrain meshes, and the registered surface conditions. Add `--sidewalks WALKS` for separate sidewalk meshes. Pass `--previous OLD_GEOMETRY` to revisit earlier defects at their original coordinates.

When a saved road component combines the faces of several lanes, recover the turn identities from its current navigation before measuring. Run `python -m scripts.scene.register_surface_junction_lanes --scene SCENE --opendrive CURRENT.xodr --source-mapping road_lane_ids.json --conditions CONDITIONS --output TURN_CONDITIONS` and pass `TURN_CONDITIONS` to the audit. It traces the original passenger lanes through their registered station ranges and the installed Driving lane sections. Compare reported wheel positions with the same lane and height in the cold map.

To locate the contact edge on a registered wheel path, run `python -m scripts.scene.probe_junction_wheelbands --geometry DIR/geometry.json --source-mapping road_lane_ids.json --map MAP --port PORT --ray-workers 2 --output DIR/wheelbands.json`. An engine collision edge can lie several centimetres from the exported triangle edge. The tool checks 7.5 cm in each direction on the installed lane and resolves large height changes at up to 5 mm spacing. The default threshold comes from the geometry audit; `--min-height 0.06` selects larger steps for a first repair batch. `--route-intervals ROUTES.json` restricts measurement to a JSON array of `{"scene":"S01","road_id":101,"lane_id":-1,"start_m":3.0,"end_m":17.0}` records. For stacked roads, compare the support heights with the registered lane level and overhead clearance. Drive the original approach to check the effect on a vehicle.

```bash
python -m scripts.scene.audit_surface_continuity \
  --scene SCENE --roads ROADS --terrain TERRAIN --sidewalks WALKS \
  --conditions CONDITIONS --revision N --output DIR
```

At a stacked crossing, resolve each road, lane and station against the installed OpenDRIVE before matching the original probe. An OSM layer describes vertical order. On an upper deck (`layer` greater than one), a bare-earth bank can sit on a different level. If either end relies on terrain alone, the graph keeps those heights in `provisional_banks` and requests a connected approach or same-level survey. Check the existing pavement and navigation at the retained deck height while that request stays open. Keep the original layer measurements and the stations covered by the survey.

For a bridge over a legal driving lane, check the upper approach and the space a vehicle occupies below. Register the lower lane centre and wheel tracks in `native_columns`. Each entry carries an `id`, its `floor_enu_m` and its `source`. Set `vehicle_height_m` from the actual model in the scenario, or provide the source-supported `clear_headroom_m` in the selection. The probe locates the lower pavement, then reads physical returns upwards and downwards from 2 cm above it to the selected height. Set `vehicle_bottom_m` to a measured body clearance when available. A missing lower road or a return inside the vehicle height identifies a site for an actual drive. Repeat the same columns after a repair.

```bash
python -m scripts.scene.measure_road_layer_clearance \
  --selection CROSSING.json --native-map MAP --port PORT --output DIR
```

When the source establishes a paved parking bay and its surveyed outer boundary, the bay can also be registered without a measured sidewalk width. Put `inside_surface: parking` or `paved_margin`, `source_lane_ids`, and `side` on the `pavement_regions` entry. Supply its footprint, holes, elevation and evidence. The audit keeps the inferred lane-edge curb outside the supported same-floor interval. Record the signed rise from pavement to roadside with `road_margin` contacts at the surveyed stations. A physical curb strip requires its measured width and a height or longitudinal rise profile.

Record the following source-supported conditions under `surface_continuity`.

| Condition | Selection |
| --- | --- |
| `strips` | Record the physical edge, side, width, height, ramps and source. Identify parking strips and paved margins. In `end_joins`, register continuing paths with `path_local_xyz_m` and evidence, or record an observed terminal. A measured receiving walk can specify `receiving_top_z_m` and `transition_m`. Use `receiving_surface: paved_access` at a verified driveway. |
| `contacts` | Select one or two ENU positions, their intended surface, rise and source. For pavement that must be exposed, set `require_exposed`. Include `source_drivable_ids` at a surveyed boundary to compare native returns immediately inside and outside the boundary. |
| `ground_gap_references` | Where the input terrain has no elevation at a reported ground gap, register the selected source survey at the probe's exact XY. Supply `point_enu_m` and `evidence` identifying the original measurement and its registration. This selects the level for the native ray. The compiled opening remains in the geometry results. |
| `inferred_road_controls` | At an OSM control whose elevation comes from the terrain prior, the Agent can register the original `owner`, `location_xy_m`, `road_mapping` (compiled lane mapping, relative to this condition file), `road_id`, `lane_id`, `lane_type`, `wheel_offset_m`, `support_tolerance_m` and `evidence` for the unsurveyed grade. The tool locates the original station on that lane and tests the first blocking surface at its center and both wheel positions. The report retains the nominal elevation and its original ray. A surveyed AV2 position uses its source elevation. |
| `driving_edges` | For an undivided carriageway, register the fused lane `owner`, `side`, `station_range_m`, `id` and source evidence. The audit measures pavement support, horizontal gaps and abrupt height changes across the interval. |
| `pavement_regions`, `pavement_clearance_regions` | Register observed aprons or exposed road surfaces with a polygon, elevation and source. For a bridge, select the full `source_lane_ids` and keep the lower floor and banks as controls. |
| `view_rays`, `surface_windows` | For a first contact, give its ID, source, expected labels and ENU ray or calibrated pixel. For a solid image region, give `id`, `evidence`, `semantic_view`, `polygon_px` and `max_depth_m`. Set `pixel_center_offset_px` to 0.5 for intrinsics expressed from the raster corner. |

Use `surface: road_margin` for an observed outer boundary. Place the first point on pavement and the second at the roadside, then compare their measured height difference. Use `surface: road` with `require_exposed` for the driving surface and its approaches.

At a crossing or access with a measured ground elevation, register the observation in the contact's `points_enu_m`. Set `observed_floor_tolerance_m` from the local source coverage and vertical uncertainty. Both the exported surface and the installed CARLA support report their signed height error at each point. For a crossing, use the original registered camera and ground returns with annotated actors removed. Retain the sweep evidence, distinguish driving pavement from the curb ends, and check the local approaches after a repair.

`driving_edge_grade_changes` groups abrupt height differences at physical road edges by lane and station. Exposed joins between opposing lanes of one undivided OSM road appear in `opposing_road_openings` and must be closed for static acceptance. Inspect the affected intervals in source and driver views. Register the continuous pavement and the original camera window, repair the common edge along its length, and repeat both measurements.

On an undivided two-way street, the two lane centers can legitimately sit at different heights across the road grade. When separately built lanes form an artificial step at their shared edge, register the continuous asphalt from the survey and street imagery. Use the existing `shared_ground` tool with `settings.opposing_carriageways` on a `shared_inferred_road_ground` construction condition. Give each continuous stretch its own `id`, `source_way_id` (e.g. `osm:way:71`), the two fused `source_lane_ids`, the actual `mesh_ids`, and ordered `sections`. Each section supplies `left_bank_enu_m`, `axis_enu_m` and `right_bank_enu_m` as XYZ in map metres. Bind the common axis to the locally registered survey and take the banks from the installed road, within the two lane centers. Record the original survey and receiving pavement in the condition. The tool welds both halves along the surveyed axis and matches the outer cuts to the retained triangle planes. Compare the two reported end profiles with the actual approaches and drive through both transitions before accepting the repair. OpenDRIVE, the outer lane halves and markings retain their own evidence.

To locate recurring motor-street candidates in an existing audit, run `python -m scripts.scene.group_opposing_pavement_steps --scene scene.json --geometry geometry.json --native native.json --output opposing-runs.json`. It pairs nearby recorded stations from the two permitted directions of each external OSM road section and groups them along the original road axis. Inspect each candidate against measured pavement, dividers, local traffic and the driver's view. The report keeps each original location and native result, including missing measurements. Short or one-sided findings remain in the original audit.

For a two-way cycle path, `opposing_cycleway_grade_candidates` pairs the two SUMO directions of the same OSM section where their registered edges meet in XY. It reports both lane IDs, stations and reference elevations. At a reported location, measure the actual collision surfaces across the join, identify the path and its grade in the available street views or terrain survey, and ride the permitted path in both directions. A bicycle can stay upright enough to finish while leaning sharply along an artificial step. Inspect the wheel tracks, roll and rider view. Where the source confirms a single pavement, register the affected stretch as a `driving_edges` condition and reconnect both directions across the width used by riders. Preserve the measured longitudinal slope, camber, and separate decks. Judge completion from the repeated native sections and ride.

Where a rider leans despite nearly level readings at a seam, measure the pavement under both physical wheel supports of each axle. Supply the first blocking height at each wheel and original axle indices. Use ground-class survey points from the same level and paved strip, registered in the map's horizontal coordinates. Heights can use a different constant vertical datum. The comparison measures signed crossfall from the first wheel to the second, reports the number and residual of supporting points, and leaves a survey angle empty where its ground returns do not surround both wheel locations. Read the angles together with the driver's view, body roll and any local changes of grade.

```sh
python -m scripts.scene.compare_wheel_crossfalls --wheels ride/first-supports.json \
  --survey first ground-a.npz xyz --survey second ground-b.npz xyz \
  --output review/actual-wheel-crossfalls.json
```

Each wheel observation in `rows` carries `label`, `frame`, `s_actual_m`, and optionally `roll_deg`. Set `first_hits` to the ordered wheel samples, each with `xy` in map ENU and `z_first` equal to `[surface_label, height_m]` or `null`. Add one `{"wheels":[i,j]}` per axle to `original_wheel_crossfalls`. Each named NPZ array contains east, north and elevation in metres in its first three columns.

Read the `trips` summary alongside arrival and contact events. It gives each ride's peak body roll, its route station, the number of measured axles at that frame with matching survey coverage, and the median and maximum slope error over paired axles. Use the original wheel positions and nearby source geometry to investigate an unusual roll even when the rider reaches the destination.

For an entrance, parking departure or cycle-path join, follow the actual wheels through the repair and onto the next original surface. A vehicle can arrive with zero collision callbacks while both axles drop at the far end. Compare the wheel paths and driver frames at that end with the original street grade. If an unlabelled overlap appears over a road, the wheelband probe also saves the blocking sensor trace. Use the returned height, the component's collision settings and the vehicle passage to establish which surface carries the wheels.

After changing a lane's physical height, measure directly under its OpenDRIVE waypoint and across the permitted width. A smooth join at a painted line can move a steep slope into the riding or walking surface. Run `python -m scripts.scene.probe_junction_wheelbands --registered-waypoints stations.json --map MAP --port PORT --world-id EPISODE --output lane-profiles.json` before and after installing the repair. Supply an array of `{"road_id":42,"lane_id":-1,"station_m":12.5}` records with the target map's original road, lane and station. Each profile retains the first blocking label and height, the signed height from surface to waypoint at the exact center, and the rise between adjacent transverse samples. Positive lateral offsets point left in the direction of travel. The default interval spans the native lane. Set `lateral_limits_m` to the measured paved limits for a source-confirmed shared section. Compare both versions with local surveyed grade and the actual curb or verge.

At the end of a repaired lane, follow its source-confirmed movement through the join and onto the receiving pavement. Use the actual vehicle's wheel offsets for `lateral_limits_m` and give successive stations the same `travel_path` value in driving order. The `travel_grades` output measures longitudinal rise and plan distance along each wheel line and the centre, including where the OpenDRIVE road ID changes. Compare the steepest portion with the original survey. Drive far enough for the rear wheels to clear the join. On a shared motor and cycling repair, measure and drive each permitted movement.

At a paved entrance, trace the surfaces on both sides along the full visible opening. Where two service lanes meet a surveyed street, fit both lane ends and their shared edge to the surveyed grade together. Repeat the original camera window across the full entrance.

When two AV2 drives cover one street at different elevations, compare the original vehicle-lane interiors on both sides of the join. Run `python -m scripts.scene.compare_av2_street_grades --section street.json --output grades.json`. Supply `center_enu_m`, `tangent_xy`, and two `sources` in order, each with the original vector `map` and registered `camera_json`. Paths are relative to the section file or absolute. The default one-metre grid spans 60 metres before and after the anchor and 8 metres across each side. Read the counts with the height differences. A ground raster may end inside a surveyed lane. Use independent ground returns or street control points to establish the local slope, preserving both measured curbs and verified levels. Recheck the full permitted width, the OpenDRIVE height and an off-centre vehicle start as well as the centreline.

For a generated AV2–OSM transition, inspect `road_gaps[].surveyed_floor` when the released axis falls outside the original AV2 lane's height band. The report keeps the opening measured at the released axis and gives the remaining asphalt footprint at the surveyed grade. Compare the saved OpenDRIVE waypoints and cold-world road/terrain returns at these same positions. Selecting the gap for repair uses its surveyed `uncovered_parts`. Separately register any source-confirmed pavement beyond the surveyed lane, and correct a displaced navigation axis in the fused input.

`junction_sightlines` suggests driver views where a ray passes through a turning-lane join while both adjacent rays reach nearby asphalt. Recreate a representative pose in the saved level. Register any visible opening in `surface_windows` and repeat the original view after repair.

Before importing a repair for a source-confirmed opening, check where its final triangles lie in the original driving image. Run `python -m scripts.scene.check_surface_window_repair --capture CAPTURE --window WINDOW.json --meshes ROAD_MESHES.json --mesh-id ID --output coverage.json`. Use the original calibrated capture directory and the registered surface window. An optional `connected_pixel: [u, v]` selects one opening inside its polygon. The output counts original rays intercepted by the selected faces, reports front-facing coverage and locates remaining holes. Recheck the saved level from the same camera after import.

`junction_driving` measures the top of the pavement along the center and four interior tracks of passenger turns. Two overlapping road surfaces can form a step even when the camera and collision rays both return road. For affected same-level movements, reconstruct one continuous paved area with `repair_surface_gaps --joined --regions REGIONS`, retaining the approach grades and surveyed surfaces. Use `--previous` to repeat the original contacts and turn tracks. Cross the most affected turn in the saved map and compare the road height beneath the vehicle.

Inspect unclassified edges against source images and record remaining uncertainty in `roadside_evidence`. For a visible curb inlet, record its endpoints, evidence, `base_clearance_m`, `opening_height_m` and `recess_m` in `face_openings`. For an obstructed curb front, use the original `curb_front_probes` and register the measured `edge_local_xy_m` under `terrain_front_edges`.

## Repair the selected geometry

If a road ray finds asphalt where the audit reports an opening, compare the prepared mesh with the saved native LOD at the exact registered position. A visible triangle can support vehicles while all three shading normals have zero vertical component. For each confirmed omission, register the `component`, `section`, original `face` index, `xy_enu_m`, observed `first_surface: [label, elevation_m]`, `support_tolerance_m` and `evidence` under `faces`. Run `restore_saved_pavement_faces --snapshot result.json --roads ORIGINAL/road.json --observations OBSERVED.json --output RECONCILED` through the tool runner, or use the Python module directly. Feed the resulting `RECONCILED/road.json` to the usual audit. The result retains the original vertex positions, material and native component. A visible gap in the installed road still needs a map repair.

`repair_surface_gaps` takes `--geometry GEOMETRY --roads ROADS --terrain TERRAIN --output DIR`. Pass adjoining walks with `--sidewalks`. Export the revised meshes together.

Use `paved_margins` for a parking bay or shoulder. Keep the measured curb separate and check `pavement_contact` in `gap_repair.json`. For a combined edit, pass the existing roads and walks to `carve_added_surfaces` as `roads` and `sidewalks`. Inspect `surface_contacts.json` after adding pavement or cutting a walk into prepared terrain. Recheck any open bank from the original driving view before import.

A painted boundary between an AV2 motor lane and a bicycle lane can carry continuous pavement. For a measured opening, select the two documented neighbors and side in `adjoining_lane_seams`, set `shared_cycle_lane_pavement` to true and name the observed `source_drivable_ids`. Check the source paint and both native banks. The tool follows the original AV2 line across the permitted sections of both lanes after fusion. The patch retains each lane's access permissions. Repeat the original wheel and cross-section measurements after native installation.

Read `plan_measurements` for each traced opening. The original transect can run almost parallel to a crack. The report measures the uncovered distance along that transect and across the long axis of the opening's oriented rectangle at the same point. For a bent strip this second direction describes the selected footprint as a whole. The report includes its area, rectangle dimensions and whether it reaches the edge of the selected region. Use the measurements together with the bank heights, actual wheel passage and driver view to judge the site's effect.

On an OSM service road, two directions of an alley or parking aisle can share one paved surface. To repair an observed break, follow the original way through the measured interval and check both exposed banks, the source surface, and any island, curb or barrier between them. Supply `source_way_id`, the two existing lanes, `registered_ids`, `station_range_m`, and their shared `service_pavement_mode` of `delivery` or `bicycle`. The repair fills the measured opening on its existing grade and retains the route permissions. Inspect the result from the original driving position and traverse it with the permitted vehicle.

On a multi-lane OSM street, an opening between two lanes travelling together can lie several metres from the original street centreline. In `adjoining_lane_seams`, set `same_direction_pavement: true` and identify the original `source_way_id`, adjacent SUMO lanes, owner's `side`, `registered_ids` and `station_range_m`. The repair follows the two original lane edges, preserves their surface material and leaves their permitted movements intact. For a motor lane next to a cycle lane, check the source side and its separation. Where the banks have different grades or materials, inspect the road survey and the actual rider or driver path.

Where a same-layer ground survey covers both banks, use `measure_surveyed_pavement` with the original section centre, normal and signed probe offsets. Adjacent tiles from the same survey can be read together. Compare the two physical first returns with `probe_difference_m` at those coordinates. Use the bank ranges to check how far the ground observations extend along the road. A protected cycle strip can have continuous asphalt inside the strip, a driveway entrance, and a real divider beside it. Check their positions in the source imagery before selecting the extent of a repair.

Use `bracketed_probe_heights_m` for construction grades. An empty value marks a bank with insufficient ground returns at that station. Where the original pavement continues, register the neighbouring supported stations used to interpolate the grade. Carry the measured transverse slope across the complete cycling or driving width, including its outer wheel path. Compare physical axle supports, rider roll and collision events along the original path after the repair.

After regrading continuous asphalt, measure the exposed surface at the shared line as well as its two banks. Old ground can stand above the repaired line even when both wheels on the banks touch asphalt. Include every terrain component that crosses the surveyed repair footprint. Supply that footprint, its floor and its source in `pavement_clearance_regions` in the same `--surface-joins` selection. The tool cuts intersecting ground against the final pavement and reports the affected faces. Check the first return at the original crest, walk or drive across it where permitted, and keep the observed roadside curb and dividers.

If the original lane polygons leave a slit at a confirmed continuous stripe, register the two `source_lane_ids` and the measured local outline as `observed_pavement` GeoJSON. Include the surveyed line and both banks within the observed length. Preserve real dividers as holes in this outline. The geometry audit and the repair use the same section.

When carrying a seam finding from a preliminary measurement or an earlier build, include its original `pavement_seams` row in the rule's `registered_sites`. A new measurement can assign the old number to a different point. The repair locates each site by its source lane, side, original station, ENU position and floor within the current audit tolerances. These sites take precedence over numeric IDs. The trace records the previous and current numbers together. A missing or ambiguous match stays in the trace for the reviewer to revisit at the original coordinates.

When grading a surveyed strip that crosses native road components, locate the portions of the existing pavement that the strip replaces. A triangle can reach under a lane line even when its centre lies in the neighbouring tile. Supply each short section's original ENU outline in metres and its measured lower and upper elevations, for example `{"height_tolerance_m":0.045,"sections":[{"id":"stripe-1","xy_m":[[0,0],[0.3,0],[0.3,2],[0,2]],"previous_z_m":[3.1,3.16]}]}`. Set the tolerance from the registered floor. Use `previous_road_owners.json` to clip the old faces in each affected component. Assign the new surface to its intended component, reproject the original paint with `redrape_contact`, and read back the pavement and stripe together.

```bash
python -m scripts.scene.prepare_road_patch --previous-roads native_roads.json \
  --locate-previous-owners surveyed_sections.json --output registered_owners
```

| Finding | Repair |
| --- | --- |
| Missing pavement or a same-level road step | Select the measured gap, or use `--joined` to reconstruct a common road surface. For a surveyed apron, supply `--scene` and `source_apron` with fixed `reference_mesh_ids` and inferred `mutable_mesh_ids`. |
| Incomplete paved shoulder or gutter | Register `paved_margins` with polygon, elevation, height band, road blend and evidence. A `seed_xy_m` and `source_drivable_ids` trace the connected opening. Where a camera is occluded or the survey covers only part of the lower pavement, supply its measured ENU Polygon or MultiPolygon as `observed_pavement`. Keep raised islands and unresolved slopes outside that geometry. Inspect `paved_margin_selection.json` with `--plan-only`. |
| Exposed terrain within pavement | Use `--exposed-terrain`. Add `--native-findings NATIVE_JSON` if native probes still meet an internal wall. Use `terrain_collision_edges` with the measured boundary, native points and support offsets when the collision surface crosses a surveyed rim. |
| Two adjoining surfaces leave a vertical opening | Use `--surface-joins --selection SELECTION`. Each `surface_joins` entry supplies two `surfaces`, `seed_xy_m`, `reference_z_m`, mode and evidence. Use `bank` for pavement adjoining terrain, or `smooth` to fit the second, inferred road to the first over `blend_m`. Set `reach_m` or `polygon_xy_m` to bound the selected contact. |
| Raised sidewalk or ramp | Run `prepare_source_pedestrian_strips` with the registered profile. Check the street-facing curb, rear ground contact and both endpoints after rebuilding. |

When a native pixel still sees through a geometrically closed edge, compare the source triangles with the saved mesh and the original pixel footprint. If a long triangle edge meets shorter edges at different subdivisions, pass `native_join_edges` in the same selection. Record the surface IDs, original `edge_enu_m` endpoints, observed `point_enu_m`, `reach_m` and evidence. Terrain tops and edge faces use `terrain` and `terrain_edges`. For a retained common edge with a raster gap, `max_spacing_m` adds matching stations around the observation. An internal edge uses one mesh ID. For a measured offset, list the fixed surface first and record the adjoining pavement, terrain or bank edge in `moving_edge_enu_m`. Bound the correction with `max_alignment_m`. Only the overlapping length of the two edge segments is aligned.

When the saved road tiles disagree at a shared source vertex, use the `shared_tile_origins` setting in `--coordinate-conditions`. Give the adjoining asset names under `tiles` and one nearby `origin_enu_m`. Export and replace both components, then check the same view and collision surface.

For a measured step between two pieces of the same inferred road mesh, use `internal_seams` with the `mesh` ID, `fixed_faces`, `moving_faces`, `seeds_xy_m`, `reach_m`, `blend_m` and evidence. Face indices refer to the input road mesh. Select the connected pavement on each side and retain the receiving grade. Check `connection_end_grades` for same-lane connectors after changing a road grade. It reports the measured parent edges, height differences and affected intervals along each original end section. Use the current road and native view to select exposed joins. For a road connection with two known parents, `connection_closures` takes its `mesh`, `from_edge_xy_m`, `to_edge_xy_m`, `reference_z_m` and evidence. Each retained piece follows the two road ends within its own footprint.

`connection_end_grades.grade_changes` lists connectors whose face angle differs from both adjacent roads. Where the source shows continuous asphalt, select the inferred approach with `blend_parent` and give its available `blend_m`. The connector follows the fixed road grade and the selected approach returns to its original elevation over that distance. Register adjoining boundaries under `preserve_edges_xy_m` when they must stay fixed.

Check `approach_grade` for the maximum and area-weighted 95th percentile longitudinal slope before and after blending. Register height pairs along the approach and across its next physical edge. When a short inferred patch adjoins surveyed pavement along its side, use that surveyed grade across the patch and any adjoining inferred connector.

Where a narrow junction triangle folds up between two pavement faces, register its `grade_vertices` with the inferred `mesh`, `vertex_enu_m`, adjoining `reference_face` index, `max_change_m`, `id` and evidence. All copies of the vertex take the adjacent road grade at their original plan coordinates.

If a nearby wall protrudes into the road or is conspicuous from the driving route after regrading, register a `terrain_bank_caps` entry with its `id`, `face_indices`, `edge_xy_m` endpoints, `pavement_mesh_ids`, `reference_z_m` and evidence. The repair follows both surfaces along the edge. Verify clear space above the new grade and solid contact below it at the original stations. Use the replacement face indices in `terrain_bank_cap_repairs.json` for separately exported edge groups.

If collision from a saved edge tile reaches across a measured pavement boundary, isolate that component and recheck the same coordinates. To export opposing walls as separate components, run `build_assets --edge-groups FILE`. Each entry in `groups` supplies an `id`, source `face_indices` from the input terrain's `seam_faces`, and `evidence`. The exported asset records identify each group and its parent tile. Include both in a partial replacement and repeat the original contact tests.

## Verify the saved level

For bridges and approaches, add `--source-mapping road_lane_ids.json` to the native audit. Use the `road_index` from the installed runtime manifest. Each sample follows its source lane to the corresponding OpenDRIVE road, section, lane and station. The report keeps the ordinary Driving query alongside the mapped waypoint. Restricted movements retain their original permissions. Check the physical surface and the mapped height against the same deck profile.

For a large stationary map, `--ray-workers 4` (or `MAP_SURFACE_RAY_WORKERS=4`) distributes the registered vertical measurements across four CARLA clients. Run them within the city's allocated CPUs and keep that map loaded throughout the audit. The default uses one client.

Reload the native map and run the audit with `--geometry GEOMETRY --native-map MAP --semantic-views VIEWS`. Include the registered source camera views and oblique views of roads beyond source coverage. Supply current semantic IDs, depth and camera calibration. For remapped AV2 frames, set `camera_json` to the capture metadata. The ray uses the same nearest overscan pixel as the saved semantic and depth images. After a road, sidewalk or terrain change, recapture the affected registered views. Pass the earlier camera index with `--previous-semantic-views` to compare the same poses. Inspect `near_ground_sky.json` for new openings along the road and adjoining ground. Register confirmed openings and retest the affected road, adjacent solid ground and genuine sky or grade separations. Submit `surface_continuity.json` at static review.

Compare visible seams in the original and rebuilt RGB crops at the same pose. Where a vehicle casts a shadow across the seam, repeat the capture with only that vehicle removed and retain both views. For an artificial line on continuous pavement, register an `appearance_profile` in its surface window. Provide the line's `pixels`, a `flank_offset_px` vector across it and a `max_contrast` based on nearby asphalt or the matched source frame. Add `rgb` and, when available, `source_rgb` to that view. The audit compares median absolute luminance differences on a 0–255 scale.

When a dark band crosses a source lane, use the saved driver view to locate its visible surface.

```bash
python -m scripts.scene.inspect_pavement_faces --log "$AV2_LOG" \
  --capture "$CAPTURE" --output review/pavement-faces.json
```

The tool estimates surface normals from optical depth in the lower driver image. It reports upright dark regions at least 0.5 m inside a source motor lane. With an AV2 ground-height raster, it also checks the wider drivable-area polygons, including parking shoulders and paved approaches. These candidates need two samples at least 0.5 m inside the measured area and within 0.35 m of its source ground height. Compare the indicated pixels with the original photograph, trace the visible face to its native triangle, and measure across it in the loaded map. Source imagery or survey can identify a genuine curb, a painted stripe or continuous asphalt. Use the actual wheel path when a vehicle crosses the feature. The geometry and driver-view checks above also cover edges beyond AV2 and along sidewalks.

For the single-vehicle comparison, set `paired_pavement_view` and `expected_ground_ids` in the profile. Register the second view with RGB, semantic IDs, depth, the same camera calibration and pose, `removed_actor` and a `control_evidence` path. The full scene supplies the original surface and depth check. Both contrasts are reported, and the exposed pavement supplies the appearance measurement.

At a mixed road and soil boundary, use `expected_samples` in place of the class list. For each profile `pixel`, give the `label`, camera-axis `depth_m` and `tolerance_m` from its source ray. This distinguishes an exposed bank from soil farther along the same line of sight.

When a cycling approach sees a different side of the street from the saved driver's view, use the rider's measured heading. After the ride, keep the same CARLA world open and run the capture from its existing clock owner.

```bash
python -m scripts.scene.capture_recorded_ride_surface --port "$PORT" \
  --ride drive/bicycle.json --targets survey/pavement-points.json --output review/rider-view
```

Supply the ride's saved body box and sampled ENU positions, CARLA rotations and speeds. The target file contains a `source` description and a `points` list. Each entry has the original `enu_m` position and a `section` label. Set `reported_point` to true to mark the reported point. The tool measures the current height at each bank and takes the first moving forward view containing the full section. It saves the original RGB frame, annotated points, same-frame depth, semantic classes, measured body pose and estimated rider eye height. Use the wheel trace for actual vehicle passage. Inspect `full_view_openings.regions` on the complete frame. A visible slit in a neighbouring traffic lane can have correctly rendered asphalt at every registered survey point. Revisit the affected lane in the same pose after repair.

## Review a small mesh opening

For a vehicle driver's recorded viewpoint, take all three images together during the planned camera capture. Use the recorded body pose `{"frame":123,"pose":[east,north,z,yaw,pitch,roll]}` and the camera offset from the corresponding vehicle. The default offset follows the project passenger-car driver view. The resulting `.view.json` indexes the images, original body pose, camera matrix, semantic IDs, depth key and full-frame candidate openings.

To revisit a photographed crack, identify the source by its full image path within the map revision and its camera frame. Different driving runs can produce identically named photographs. Reproject the finite-depth pixels on both sides using that observation's camera matrix before assigning the repair to a road. If the record preserves only the vehicle pose, report the original vehicle frame and the reconstructed camera position separately.

```bash
python -m scripts.scene.capture_recorded_driver_view --world-id "$WORLD" --port "$PORT" \
  --pose drive/driver-pose.json --eye-offset 0.40 -0.35 1.31 --output review/driver.png
```

Keep `geometry.json`, `native.json`, and the full `surface_continuity.json` generated by the audit. In the independent static review, set `surface_gap_review` to an evidence file under the workspace. A site record identifies an original finding and the driver frame, actual vehicle passage, and cross-section through that location on the same revision. Paths in a site record are relative to the evidence file or absolute. Document the source or neighbouring grade used for the expected rise. For a longer seam, inspect its visible extent and the passages across it.

```json
{
  "map": "ExampleTown",
  "revision": 3,
  "sites": [{
    "finding": "contact/r2/road_gap-12",
    "driver_view": {"file": "drive/front-0142.png", "visible_gap": false},
    "drive": {"file": "drive/wheel-trace.json", "crossed": true, "surface_affected_driving": false},
    "section": {"file": "survey/joint-12.json", "banks_enu_m": [[1.95, 4, 0.31], [2.05, 4, 0.312]], "expected_rise_m": 0.002},
    "observation": "At frame 142 the front tire crosses the two pavement pieces. Both banks follow the surveyed crossfall, the asphalt is continuous in the driver view, and all four wheels retain support."
  }]
}
```

One observation covers repeated records of the same physical contact and conditions. Register distinct sites separately; a drive or frame may support several sites if it covers each one. Keep a difference in surveyed elevation, a visible opening or an affected vehicle in the feedback for repair.

To measure coverage before the formal review, run the following against saved measurements.

```bash
python -m scripts.scene.review_surface_gaps --audit native/surface_continuity.json \
  --sites static/small-gap-observations.json --output static/reviewed-gap-ids.json
```

## Review a measured driving section

Use `review_surface_gaps --audit AUDIT --output coverage.json` to list the original
alerts. Supply the available `--sites`, `--outside-travel`, `--roadside-use`,
`--walking-impact`, `--outer-joints` and `--driving-surfaces` records together.
`remaining_ids` lists the alerts still missing coverage. The preview uses the
provided files on each run. Keep the original audit for submission.

Retain every original surface ID and coordinate. A static reviewer may reuse one drive on the continuous part of a single traffic use and road level. Check the actual driving approach, the visible surface and effects on other participants. End a segment at a change of use, a change of level, a junction, a conflict point or a gap in the observations. Record a junction or conflict as an individual site. Recheck missing coverage. Return a visible opening, abnormal wheel response or confirmed step to the builder.

Use the original cold-open world. Measure the surface beneath the vehicle as it moves, keeping the actual frame at each cross section. Take the two wheel lines and any additional interior samples in the same lateral order. Keep all constituent samples of a fold. When one corner extends beyond the measured strip, add the missing measurements or leave the finding open. A nominal route, its bounding box and a collision count alone leave the position of the wheels unknown.

Set `driving_surface_review` in the static report to the path of a JSON file. Include `map`, `revision`, `world_id`, and `segments`. For archives whose native audit predates the world ID field, include `world_receipt` pointing to the map's original cold-open record. Each segment contains

- `name`, `use`, `level`, `source_lanes`, the exact `findings` IDs, and the flags `junction` and `interaction_point`. Use `scope` equal to `segment` for ordinary runs and `site` for one individually checked alert.
- `source`, `surface`, `drive`, `driver_view` and `interaction`, each with a `file` and the reviewer's `observation`. Record `passed` for the four field checks and the first and final observed `frames` in `drive`. Use `supporting_frames` at the top level for additional image files.
- The surface file repeats the map, revision, world and the four segment identity fields. Include ascending `frames`, the sampling plan's `station_spacing_limit_m`, and `sections_enu_m` with one row of measured XYZ points per frame. Sampling must resolve each nearby discontinuity. The checker interpolates heights within adjacent stations, using the compiled step tolerance. The original surface report remains intact.

Preview the matched coordinates and remaining IDs before signing the review.

```bash
python -m scripts.scene.review_surface_gaps --audit measured/surface_continuity.json \
  --driving-surfaces static/driving-sections.json --output static/section-coverage.json
```

Keep surveyed curb heights, bridge levels, traffic controls and other separate checks in their own reviews.

## Measure exposed terrain across a road

When a terrain return sits above a buried road, measure the exposed surface on both sides before assigning a repair. In the graph's `terrain_clearance_probes`, add `bank_distances_m` such as `[0.04, 0.12]` to the original contact. The audit samples along the horizontal component of its face normal. Supply `section_direction_xy` in local ENU for a surveyed cross-section or a horizontal face. Each `exposed_terrain_section` records the first surface at the center and both banks. `center_above_bank_line_m` gives the signed height above the line between those banks. Compare it with the source road use, visible surface and actual travel at the same location.

## Review an inferred outer-street curb by traffic use

An OSM sidewalk side locates a walking route. A parking lane, bike lane or driveway can place the physical curb several metres from the traffic-lane edge. Divide the street where the side, permitted uses, level, access or physical form changes. Inspect the adjoining surfaces, the driver's view and actual use of each segment on the installed revision. Compare the appearance with a similar AV2 street. Keep the original alerts, coordinates, and assumed rise in the delivery evidence. Route confirmed pavement openings, obstructions, source-measured heights and visible defects back to construction.

The static review points `roadside_use_review` to a JSON file with `map`, `revision` and `segments`. Each segment records its ENU `footprint_enu` polygon and `z_range_m`, original `source_strips` or `source_ways`, and explicit original finding IDs. Save `height_basis: "inferred"`. In `source` record the original street side, `region: "osm_context"`, `local_height_observed: false` and `kerb_specified: false`, with the source file and the observation that establishes them. Where OSM maps the footway separately, identify its original way in `mapped_footway` and show the alignment. A frontage needs evidence along its full original edge. Older frontage records with only a midpoint require a current full-length measurement.

To check the outer boundary against the original AV2 logs, use the camera records with their calibration paths and the archive directories listed in `registered_logs`. The command projects the whole transverse test line at its installed elevation into each original city frame. It lists matched source drivable areas and traffic lanes by log and original ID. Use the source elevation and physical access to resolve stacked roads.

```sh
python -m scripts.scene.locate_roadside_av2_coverage --geometry native/geometry.json \
  --logs source/registered-logs.json --camera-records captures/records.json --output static/av2-coverage
```

One authorized drive can show several roadside segments. Register the actual collision-surface XYZ of each section under `points_enu_m`, ordered from the road, through the reported edge, to the outside bank. Use `null` for a missing point. Each row in `sections` carries its original `id`, `strip` and `station_m`. Give the enclosing document the observed CARLA `world`. Pass the same-world driver camera sidecars from that drive to the following command.

```sh
python -m scripts.scene.roadside_view_coverage --sections native/roadside-sections.json \
  --views drive/*.view.json --output static/roadside-view-coverage.json
```

The output traces observed station ranges back to the original frame, pixel, first surface depth and semantic label. It reports the two banks separately and together when the image resolves them at distinct pixels. The defaults select ground within 50 metres of the camera and a 15-centimetre three-dimensional registration tolerance. Both banks also require error below half their measured separation. The station range breaks at a missing observation or a gap over 2.5 metres. Use `--max-station-gap-m` for the actual spacing of a different survey. Review the linked RGB and driving record for appearance and traffic use.

Attach `file` and `observation` to `source`, `av2_style`, `joins`, `driver_view` and each of the four entries in `uses` (`motor`, `parking`, `cycling`, `walking`). Record `passed: true` for checked joins, driver views and each exercised use. For a mode outside the segment's actual use, give the source observation with `applies: false`. Reference the same drive or photograph for several findings when it covers each of them. List every inferred height accepted this way alongside the independent review.

```sh
python -m scripts.scene.review_surface_gaps --audit native/surface_continuity.json \
  --roadside-use static/roadside-use.json --output static/surface-status.json
```

## Decide what the driving task needs from a walking detail

Trace the observed difference to an actual vehicle path, a driver's view of an
edge, sign, entrance or occluder, or a traffic participant reaching a conflict
point. Split the mouth of a driveway from the walking surface beyond it. An
important distinction can be established from legal topology and source evidence
even when a recorded drive saw no pedestrian. Where the connection
is unclear, examine the affected legal approach or actor path. Keep independently
mapped levels and established rights of way when simplifying appearance.

Construction records the property in `walking_details` on a graph decision
through `information_graph revise`, or `decide --walking-details FILE`. Each item
has `id`, `source_id`, `aspect`, and `impacts` with `vehicle_path`, `driver_view`,
and `traffic_interaction`. The values describe the effect of the **difference**
and are `affects`, `uncertain` or `unaffected`. A positive effect retains the
property for repair. Uncertainty requests evidence. Three unaffected judgments
allow simplification of that property.

The static reviewer independently records current differences in a JSON file
with `map`, `revision` and `details`. Use the same item format, adding
`evidence: [{"file": "...", "observation": "..."}]`. Identify the current
driver observation and the source or traffic relation supporting the conclusion.
Evidence paths are relative to that file or absolute. Record its path as
`walking_impact_review` in the signed static report. The tool
`python -m scripts.scene.review_surface_gaps --audit AUDIT --walking-impact FILE --output REPORT`
reports the disposition for each detail. At delivery these records and referenced
files accompany the original measurements.

For a surveyed curb whose only residual is the fine lip profile, give its
original `raw_findings` (e.g. `["curb-388"]`), survey strip as `source_id`, and
original `station_m`. The current banks, overall rise and three measured face
intersections must still agree at that station. Each original reading remains
available. A service-lane step, missing support, altered ramp or road opening
keeps its own surface check. A purely qualitative walking discrepancy uses an
empty raw findings list.

## Check a stopped pedestrian at body height

When a pedestrian stops short on a source walkway, compare the last actual pose and eye frame with the source pavement, entrances and tree wells. `scripts.scene.walk_selected_interfaces` saves `stopped_walk.json` for stationary cases with a ground return. After removing its walker, it samples five heights from ankle to head across the approach. A vegetation hit at chest height and a canopy high above the walker have different implications. Geocoded tree inventories can confirm a planting location along the street; use a visible tree well or a surveyed stem to place the model trunk.

To repeat the rays on a repair, set `map` and `world_id` to the running candidate and copy the original `stop` records into a `stops` list. Each contains the recorded `position_enu_m`, travel direction `approach_xy` and original ground elevation `support_z_m`. Run `python -m scripts.scene.probe_stopped_walk --conditions stops.json --port PORT --output repeat.json`. This reads physical returns without advancing the simulator clock. Walk the repaired route from both permitted entrances to verify passage.

## Disclose a historical location outside travel

An older audit may have left a coordinate in a planting bed, behind a wall, or on a different vertical level. Inspect the original rights of way and the installed geometry for every relevant mode, including service vehicles, cyclists and pedestrians. Match the nearby drive and its normal forward view to the part of the street from which a driver would see the site. A missing navigation waypoint or a building footprint alone leaves the site's access unresolved.

For a verified place, supply `outside_travel_disclosures` in the independent static report. Each area records the positively identified footprint on its measured floor. List only the reviewed original finding IDs, with their exact original XYZ and the observations missing there. A site with two banks needs the whole section inside that area. A historical terrain probe includes the probe point followed by the road reference at the same XY. Multiple original IDs can share one site and evidence. The following abbreviated example uses local ENU metres.

```json
{
  "map": "ExampleTown", "revision": 3,
  "areas": [{
    "name": "Enclosed planting bed beside the service entrance",
    "footprint_enu": {"type": "Polygon", "coordinates": [[[2,1],[5,1],[5,3],[2,3],[2,1]]]},
    "z_range_m": [0.1, 0.6], "all_traffic_excluded": true,
    "source_access": {"file": "survey/bed.json", "observation": "The surveyed planter wall encloses this patch; the adjacent gate and footway pass to its north."},
    "installed_access": {"file": "native/bed-section.json", "observation": "The saved wall encloses the same patch at street level; the gate remains open on the north."},
    "nearby_drive": {"file": "drive/entrance-trace.json", "passed": true},
    "driver_view": {"file": "drive/entrance-front.png", "normal": true},
    "sites": [{"findings": ["contact/r1/road_gap-82"], "original_enu_m": [[3.1,2,0.32]],
               "missing_on_site": ["driver_view", "wheel_trace"]}]
  }]
}
```

Keep the driver's actual approach, frame and observed access in the supporting files. Record any uncertain location, traversable surface or visible anomaly in repair feedback. The command reports on-site acceptances and disclosed locations separately and packages the latter with relative links for delivery.

```sh
python -m scripts.scene.review_surface_gaps --audit native/surface_continuity.json \
  --outside-travel static/outside-travel.json --output static/surface-status.json \
  --bundle-dir delivery/outside-travel
```

Package the signed surface review with the original geometry and native results after acceptance. The map then carries its original warnings, inferred roadside heights, observations and disclosed locations with release-relative paths.

```sh
python -m scripts.build.package_surface_review --workspace . --static-review static/static_review.json \
  --surface-continuity native/surface_continuity.json --output delivery/validation
```

### Check pavement grades and terrain joints

The geometry audit measures short rises against the surrounding same-floor grade and tests the exposed road–terrain joint across its height. Inspect each reported site on the source and in a driving view. For a surveyed hump or ramp, supply its measured upper mesh and source under `measured_pavement_grades`. A gap through a bank needs a closing face even when both sides support a vertical ray.

For an unsupported fold, select the current `fold_ids`, `mesh` and `evidence` in `pavement_grade_repairs` for `repair_surface_gaps --surface-joins`. The fit follows the connected samples to a fixed perimeter. Limit the footprint with `polygon_xy_m` and `preserve_polygons_xy_m`. A surveyed polygon can also use `reference_z_m` and `source_height_profiles` with `profile_support_radius_m`.

If inferred ground protrudes, identify its source in `inferred_terrain.evidence`. This permits lowering buried vertices by at most 6 cm. To keep a correct road fixed, use `terrain_only: true` with the polygon and reference height. A larger conflict needs a fresh section through the road and ground. Use `surface_joins` to close an open bank.

For a narrow face along a lane marking, inspect both sides of the separator. Run

```bash
python -m scripts.scene.inspect_lane_boundary_terrain --audit surface_continuity.json --opendrive map.xodr --output lane_boundaries.json
```

Use the OpenDRIVE from the audited installation. The search checks driving lanes 35 cm on either side of steep terrain faces above the road step tolerance. It separates road levels, intersections and directions. A gap over two metres starts another search window. Each row retains its original face and position. A null `native_sidetrace` means there is no matching native record. Inspect the paint, source road rights, physical median, wheel paths and driver view. On a traversable boundary, measure actual pavement across the stripe even if the horizontal probe missed it. Preserve genuine dividers. Supply continuous measured sections for review separately.

Refit affected markings. Repeat the audit with `--previous` on the saved map. Check the deck, both approaches and the lower crossing separately. Compare the visible surface and driving waypoints with the same bridge profile.

Where neighbouring lanes share a directed bridge deck, trace the pavement between the two wheel paths. Use `python -m scripts.scene.measure_bridge_crossfall --scene scene.json --opendrive map.xodr --rise-m 0.20 --output crossfall.json` to locate stretches with a large difference in navigation height. Add `--port PORT --world-id ID` for physical traces in the corresponding stationary world. The example selects 20 cm of crossfall for inspection. A continuous banked surface can have that much rise. Inspect individual returns, shared boundaries, source levels and the approach view. Verify any abrupt step with the original vehicle moving across the seam where access permits, and repeat the straight run. Record unmatched samples and distinct levels separately.

Use the peak inside the declared region for each interval. A source lane can continue through the boundary onto a larger discontinuity. The report preserves separate interior, boundary and exterior peaks. Check any continued route and visible approaches across the boundary.

### Rejoin through lanes at a short junction

Check the incoming and receiving lane links, the level, the source paint and the actual surface across the divider. A ray can hit several roads. Compare the continuous upper pavement and the returns closest to the navigation height. Verify the surface the wheels actually encounter at both ends. Keep physical dividers, crossing movements and lower roads separate.

For parallel movements confirmed to share a pavement, keep the survey profile at each end and the original outside edges. The builder can use `map_generation.shared_connector.joined_boundaries(lanes, start, end)`. Order lanes from right to left. Each lane supplies its right and left ENU polylines in driving order. Each transverse profile contains one vertex per outer edge and divider. The helper fits one line per divider with the measured end elevations. Constrain longer curves with intermediate profiles from the same deck.

Pass `parallel_connections` in the selection for `scripts.scene.repair_surface_gaps --surface-joins`. Each entry gives `id`, `mesh`, `replace_faces` in the original component, `source_lane_ids` in right-to-left order, `evidence` and `right_to_left_enu_m` from the measured lines above. Select whole faces between intact transverse profiles. Process any other face-index edits on that component in a separate pass with the updated face IDs. The command writes the retained and replacement road meshes and a record of the original faces in `parallel_connections.json`.

Reproject the paint on the changed layer. Check the OpenDRIVE endpoint heights separately. Reopen the installed road, verify the shared line across the full vehicle width, and drive both paths beyond their ends. Check the driver approach, adjoining access and the clearance of any lower road.

An outer joint outside all travel can be disclosed when a source check and a native driving view establish that it is hidden from the relevant approaches and has no effect on vehicle or pedestrian interactions. Use `outer_joint_review` in the static report. Each entry in its `regions` gives the original `sites`, their enclosing `polygon_xy_m`, a `driving_impact` assessment and paths to the `source` and `driving_view` evidence. Include the native `map` and `revision` in the review. Repair a gap visible from a driving approach.
