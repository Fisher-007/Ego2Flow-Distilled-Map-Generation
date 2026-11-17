"""Cover retained source footprints with the same DEM, grid and vertical datum."""
import argparse
import json
import math
from pathlib import Path


def source_bounds(scene, spacing, margin):
    original = scene['terrain']['bounds_local_xy']
    points = [original[:2], original[2:]]
    for building in scene.get('buildings', []):
        points.extend(building['exterior'])
    for lane in scene['lanes']:
        for name in ('left_boundary', 'right_boundary', 'centerline'):
            points.extend(lane[name])
    for lane in scene['coarse_map']['lanes']:
        half_width = lane['width_m'] / 2
        for x, y, *_ in lane['centerline']:
            points.extend(((x-half_width, y-half_width), (x+half_width, y+half_width)))
    for junction in scene['coarse_map'].get('junctions', []):
        points.extend(junction['boundary'])
    xmin, ymin = (min(p[i] for p in points) for i in (0, 1))
    xmax, ymax = (max(p[i] for p in points) for i in (0, 1))
    return [math.floor((xmin-margin)/spacing)*spacing,
            math.floor((ymin-margin)/spacing)*spacing,
            math.ceil((xmax+margin)/spacing)*spacing,
            math.ceil((ymax+margin)/spacing)*spacing]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True, help='Unfused source/coarse SceneIR')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--margin-m', type=float, default=10.0)
    args = parser.parse_args()
    from map_generation.terrain import Terrain

    source_text = args.scene.read_text()
    source = json.loads(source_text)
    if 'fusion_map' in source:
        raise ValueError('Use the source/coarse scene before fusion or generated geometry.')
    config = json.loads(args.config.read_text())
    spacing = config['coarse']['terrain_spacing_m']
    bounds = source_bounds(source, spacing, args.margin_m)
    terrain = Terrain(source, config, args.data_root.resolve(), bounds=bounds, spacing=spacing)
    scene = dict(source, terrain=terrain.to_mesh())
    assert {k: v for k, v in scene.items() if k != 'terrain'} == {
        k: v for k, v in json.loads(source_text).items() if k != 'terrain'}
    report = dict(input_scene=str(args.scene.resolve()), bounds_before=source['terrain']['bounds_local_xy'],
                  bounds_after=bounds, spacing_m=spacing, margin_m=args.margin_m,
                  source_road_building_coordinates_permissions_unchanged=True,
                  source_selection_unchanged=True, dem=config['sources']['terrain_dem'],
                  vertical_alignment=scene['terrain']['alignment'],
                  requested_grid_dem_fraction=scene['terrain']['coverage']['requested_grid_dem_fraction'],
                  scope='Source input support only; no generated candidate or quality diagnostic selects the domain.')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'scene.json').write_text(json.dumps(scene, separators=(',', ':'), allow_nan=False)+'\n')
    (args.output/'source_support.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
