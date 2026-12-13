# Road appearance

When a city has rebuilt a street, compare the original AV2 observations and
the mapped entrances with dated imagery of the same frontage. Use the
publisher's fixed-year archive where available. Record the service, edition,
image bounds and coordinate system with the image. A rolling imagery URL
can serve different surveys over time. Identify the local tile in a dated
archive before using the year to select a driveway, sidewalk or marking.
If only the order of two layouts is known, record which traffic features
belong together and leave their acquisition dates open.

A double yellow boundary can lose one stroke after paint tiling or a pavement repair. In an aligned source and native view, follow both strokes through their visible endpoints. To find intervals for closer inspection use

```bash
python -m scripts.scene.inspect_double_yellow --log "$AV2_LOG" \
  --capture "$SOURCE_PAIRED_VIEW" --output double-yellow.json
```

The capture contains `camera.json`, `real.jpg`, `sim.png`, `semantic_ids.png` and `depth.npz`. For each source double-solid yellow boundary the command samples transverse sections 30 cm apart, screens out foreground traffic and records stretches where the original photograph resolves both strokes. Open the indicated image pixels and check the saved paint and road triangles at the same height. This distinguishes missing paint, pavement covering a stroke and changes in lighting at a turn. A second shutter on the same approach can show how far the difference extends.

Read `paired_stroke_positions` for stretches where both images resolve the pair. Each row gives its signed lateral position relative to the source lane boundary. The source position uses the photographed pair on the AV2 boundary plane. The CARLA position uses the observed pavement depth between the strokes. If both strokes move together across a lane, check the same stations in another original shutter and locate the visible paint mesh. A neighbouring lane can have a different boundary even where the two photos show the same street.

For an AV2 single solid yellow boundary, add `--source-mark SOLID_YELLOW` to the same command. The output locates stretches where the original photo resolves one stroke and both native RGB and marking labels show two. At a painted traffic island, compare the interior as well as the outline. Trace a suspected extra stripe to the specific existing paint mesh using the driver depth and a second view or a registered aerial image. Removing that part of the old stripe keeps the surrounding turn arrows and diagonals intact.

At appearance, select registered driving views of each main road surface. Sample sun, shade and their transition in both splits where observed. Use `group` to compare roads of the same type from the same camera and lighting session. Choose bare pavement at a similar distance in each view, clear of paint, vehicles and curb edges. Where paint is visible, include a representative `marking` rectangle and sample the adjacent bare road under the same light. An optional `neutral` rectangle samples a neutral surface.

Describe the grain, color, seams and scale visible in the source. A physical material label is optional. In the material selection, use `surface_role: "road"` for the default paved surface. A different finish can list its exported road mesh names from `assets.json` under `road_meshes`. Assign adjoining OSM meshes the observed finish where the connected road continues. Existing selections named `asphalt` remain valid.

When the input OSM records a finish, follow the exact way and its lane or direction tags to the registered pavement. Check the AV2 photographs for changes in paving, shadow or exposure. A selected family can list the matched `source_way_ids`, for example `["osm:way:12345"]`. The graph carries those ways and their original surface tags into the family's generation conditions. Check the actual bound material on each affected road, including the ends of the selected section. A third street with a different finish provides a useful check when the roads share a native material or a weather setting.

For a local pavement mask, take a driver view inside the selected footprint and another on the same parent mesh outside it. Match their camera and exposure before and after the change. When using `render_source_views --connect`, pass the running world's game log with `--engine-log`. The capture writes any runtime material compilation failures and their Unreal diagnostics to `native-materials.json`. If Unreal substitutes its default material, correct the reported asset and recapture the views before tuning its color. Check the imported texture's virtual streaming setting against the texture sampler when masks are reimported.

Keep an accepted finish when it preserves the source road, its markings and edges at driving distance. Set the family’s `choice` to `retain` to keep its recipe or `simplify` to share a representative recipe across similar surfaces. Supply `reuse_material`, e.g. `{"manifest":"previous/bindings.json","family":"paved_road"}`, alongside the current source crop and mesh assignment. The manifest path is relative to the selection. Run Cosmos only for the new cases in `materials/cases.json`.

For a new finish (`enhance`), select a clear patch of bare road. Supply evenly lit `color_references` with `source_image`, `crop_xyxy` and a common `light` (`sunlit` or `diffuse`). Their median color supplies the starting base color when `linear_color_choice` is omitted. For a measured patch, supply `metric_patch.camera` (registered `camera.json`, relative to the selection) and `metric_patch.corners_city_xyz` (four corners of a road square in metres, clockwise around the intended tile starting at top left). The tool rectifies the patch and derives the world-space repeat from its width and tiling method. An explicit `period_m` overrides this value. Where the source supports a different surface response, the family may specify native `normal_texture`, `normal_strength` (0–1) and/or `roughness_texture`. Use texture assets available in the target project under `/Game` or `/Engine`.

Submit a JSON `road_appearance_plan`. Bounds are fractions of the full image in left, top, right, bottom order. Use the source log, camera and time to identify paired views. Reserve holdouts before comparing candidates. If there is only one usable pair, keep it for review. Include a driving view on the retained outer OSM road where present. Use `native` for other unpaired locations. Record sparse source coverage or the absence of outer roads in `coverage_note`.

```json
{
  "map_name": "ExampleMap",
  "views": [
    {"id": "sun-a", "split": "calibration", "source": "source/sun-a.jpg", "road": [0.22, 0.72, 0.45, 0.86]},
    {"id": "shade-a", "split": "calibration", "source": "source/shade-a.jpg", "road": [0.30, 0.75, 0.52, 0.90]},
    {"id": "sun-b", "split": "holdout", "source": "source/sun-b.jpg", "road": [0.28, 0.70, 0.46, 0.85], "light_pair": [[0.28, 0.72, 0.32, 0.76], [0.48, 0.72, 0.52, 0.76]]},
    {"id": "shade-b", "split": "holdout", "source": "source/shade-b.jpg", "road": [0.25, 0.74, 0.48, 0.89]},
    {"id": "outer-road", "split": "outer", "road": [0.26, 0.74, 0.49, 0.88]}
  ]
}
```

At compile, bind the selected material with `configure_city_surface_materials` and render the calibration views. For a local trial, pass an asset manifest listing the selected road meshes and `--road-variant NAME`. For a photographic alternative, run `materialize_materials --root DIR --photo-candidate FAMILY PERIOD_M`. The generated and photographic binding inputs are `materials.json` and `materials_photo.json`. If Cosmos returned no image for that family, use the photographic manifest. Compare a proposed change against the current finish with the same geometry, camera, weather and traffic. Keep a binding report and capture directory for each candidate.

For registered captures, supply the render directory or its remapped `sim.png`. The tool reads the camera and native render records. For other driving captures, supply the native RGB file and retain its pose and capture conditions. The capture manifest identifies the binding report, a file recording the weather, exposure, camera and relevant geometry or occluders, and each native view. Use `dependencies` for referenced lighting, canopy or native asset files that may change in place. Paths are relative to their manifest. If source and native resolution differ, set `width_px` to a common width at or below both.

Pass the registered CARLA weather JSON to `scripts.assets.render_source_views --weather` for matched material trials. The camera waits for those settings before exposure warm-up. Each `render_result.json` records the requested and measured values at its RGB frame in `weather_at_exposure`. Repeat a mismatched exposure before using its road or paint measurements.

```json
{
  "map_name": "ExampleMap",
  "revision": 1,
  "binding": "candidate/bindings.json",
  "conditions": "capture_conditions.json",
  "engine_log": "candidate/game.log",
  "views": {"sun-a": "candidate/sun-a", "shade-a": "candidate/shade-a"}
}
```

```bash
python run_tool.py run --run RUN --tool measure_road_appearance -- \
  --plan PLAN --capture CALIBRATION_CAPTURES --split calibration --output road_calibration.json
```

List other capture manifests under `alternatives` on the calibration split. Compare overall tone, surface continuity and marking contrast at driving distance. Use grain and color measurements to locate visible differences. If pavement and a neutral surface share a cast, check illumination and exposure. Record the chosen finish and repeat length. Set `runtime_manifest.road_appearance.binding` and `.conditions` to the adopted files, relative to the runtime manifest.

Where shadows are visible, use `light_pair` for two nearby patches of the same pavement at comparable distance. Keep their order and coordinates in both images. A registered render with `--gbuffers` supplies `GBufferC.png` (base color). A custom capture can supply `{"rgb": "view.png", "base_color": "base.png"}` for that view. Compare the signed brightness difference in the pair. If the base color is even but a shadow is missing, displaced or too strong, check the light direction and occluder against the source. Compare lighting candidates with a fixed material and camera on calibration frames, then repeat the selected setting on held-out views.

Once the repeat length matches, `materialize_materials --root DIR --detail-gain FAMILY GAIN` adjusts grain contrast around the base color using the existing sample. Check the result at the same driving distance.

For static review, run the same command with the adopted binding, conditions and review captures, `--split review` and `--output road_appearance.json`. Inspect the full registered views. Record in `static_review.road_appearance.driving_view` whether the road, lane limits, stop lines and access remain recognizable across light and shade. Grain, mild color shifts and displaced shadows can be accepted when these cues and the overall road appearance agree with the source. For each unpaired view, describe the visible continuation in `unpaired[VIEW_ID]`.

A single hidden marking, false divider, obscured road edge or misleading opening warrants feedback. Check each `marking_alerts` view at driving distance. If the marking is clearly visible, give the `reason` and image `evidence` paths in `visible_markings[VIEW_ID]`. A sustained, large shift in road brightness appears in `tone_alerts`. Compare the full views with the source. Return visibly implausible pavement for correction, or document the source-supported appearance once per finding in `surface_tone[FINDING]` with a reason and image evidence.

When a local material changes a continuous stripe, follow the source boundary past both ends of the edited section. A `marking_transition` in a registered view measures the stripe against the adjacent pavement on each side of an endpoint. Set `source_boundary` to the source lane and side. Give `before` and `after` lists of samples, each with normalized `paint` and `road` rectangles under the same local light. A sample may supply `source.paint` or `source.road` for the corresponding patch in the original camera. The report records the individual contrasts and their change across the endpoint. Inspect a flagged edge against nearby original exposures, lane permissions and the visible paint pattern. Use the same physical stations to verify a repair.

For a stripe whose color distinguishes opposing traffic, record `paint_samples` at visible stations on the original boundary. Each sample gives `source_boundary`, the source `mark_type` (for example `DOUBLE_SOLID_YELLOW`), a normalized `paint` rectangle inside the stripe, and one or more `adjacent_road` rectangles under the same light. Use `source.paint` and `source.adjacent_road` to follow a small image displacement at the same station. Exclude occluded paint and keep calibration and held-out exposures separate. The report gives paint and adjacent pavement RGB, their luminance contrast, and how much the red–green and red–blue differences change from pavement to paint. Within each paint type the summary weights each exposure equally. Use the images to distinguish a genuinely faded stripe from a material that turns yellow paint white.

Record confirmed conflicts in `driving_conflicts` and return the affected view to the stage that owns the cause. Check the tile for false paint, lighting or canopy for occlusion, and road or marking geometry for misplaced edges. Retest the original location after repair. Surface support and access are also checked in geometry and dynamic review.

After a revision, capture the selected views again when their material, illumination, exposure, pose or occluders change. For unchanged inputs, keep the binding and conditions files and reference the previous measurement under `reuse.calibration` or `reuse.review` in the current capture manifest. Supply new `views` entries for any revised samples. Retain failed holdouts for retesting and reserve fresh positions for independent review when further tuning uses them.
