# Inputs

## Data layout

Use the following directory layout for AV2 Sensor, OSM, and terrain data.

```text
data/
├── av2/
│   ├── sensor/
│   │   ├── train/<log_id>/
│   │   │   ├── city_SE3_egovehicle.feather
│   │   │   ├── annotations.feather
│   │   │   ├── calibration/
│   │   │   ├── map/log_map_archive_*.json
│   │   │   └── sensors/
│   │   │       ├── cameras/ring_*/<timestamp_ns>.jpg
│   │   │       └── lidar/<timestamp_ns>.feather
│   │   └── val/<log_id>/...
│   └── metadata/
├── osm/region.osm
└── terrain/region.tif
```

In `configs/build.local.json`, set `input.data_root` to the `data/` directory above. Select the region with `input.city` and either `input.bbox_city_xy` or `input.city_config`.

## Source catalog

An optional `input.catalog` is a JSON file with top-level `city` and `candidates`. Include `split`, `log_id`, `vector_map`, and `bbox_city_xy` in each candidate. Set `vector_map` relative to `input.data_root/av2`.

## Existing city configuration

To reuse an existing region, set `input.city_config` to a JSON file with the following fields.

| Field | Contents |
| --- | --- |
| `prototype_id` | Set to `map_name` from the build configuration |
| `city`, `log_id`, `split` | Primary source |
| `coordinates` | `origin_city_xyz`, units, and origin evidence |
| `bbox_city_xy` | Region bounds |
| `sources` | AV2 logs, OSM, and terrain paths relative to `input.data_root`, or absolute paths |
| `landmarks`, `coordinate_check_route` | Registration references |
| `coarse`, `fusion` | Reconstruction parameters |
| `areas` | Area IDs, centers, core and influence bounds, and source observations |

Include `log_id`, `split`, and `nearest_timestamp_ns` in each source observation. Preserve the measured vertical origin in `coordinates.origin_city_xyz`.

## Supporting sources

Provide OSM and DEM data covering the declared region and its road and visibility buffers.
Reference additional building footprints, point clouds, or assets in `instructions`, including their coordinate system and source information.
