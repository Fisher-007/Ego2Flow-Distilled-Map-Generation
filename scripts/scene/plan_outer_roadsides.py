"""Plan missing street-side geometry along the fused road network."""
import argparse
import json
from pathlib import Path

import shapely
from map_generation.roadside_context import plan_frontages, registered_frontage
from map_generation.roadside_grading import contact_edges
from map_generation.surface_audit import TopSurface
from map_generation.access_fusion import restore_partition_boundaries
from scripts.scene.audit_surface_continuity import graph_conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scene', 'roads', 'terrain', 'conditions', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--existing', type=Path, help='Previously built pedestrian meshes')
    args = parser.parse_args()
    def read(path):
        return json.loads(path.read_text())
    existing = read(args.existing)['meshes'] if args.existing else []
    scene,roads,terrain = restore_partition_boundaries(read(args.scene)),read(args.roads)['meshes'],read(args.terrain)
    condition = graph_conditions(read(args.conditions))
    pavement,earth,walks = TopSurface(roads),TopSurface([terrain]),TopSurface(existing)
    strips, coverage = plan_frontages(scene,pavement,earth,walks,condition,installed=existing,terrain_mesh=terrain)
    sampling = condition.get('sampling',{})
    tolerance = sampling.get('ground_join_tolerance_m',.06)
    band = sampling.get('level_tolerance_m',1.)
    protected = registered_frontage(scene,condition,include_curb_faces=True)
    _,coverage['ground_contacts'] = contact_edges(scene,roads,existing,terrain,pavement,earth,walks,band,tolerance,protected_ground=protected)
    args.output.mkdir(parents=True, exist_ok=True)
    for name,value in [('roadside_coverage',coverage), ('curb_profiles',dict(strips=strips,
            asset_name='Sidewalk_StreetFrontages', prepared_terrain=True, fit_roadside_ground=bool(strips or coverage['ground_contacts']['failures']),
            level_tolerance_m=band, ground_join_tolerance_m=tolerance,
            terrain_protrusion_tolerance_m=sampling.get('terrain_protrusion_tolerance_m',.003),
            registered_ground_wkt=shapely.to_wkt(protected,rounding_precision=4),
            pavement_clearance_regions=condition.get('pavement_clearance_regions',[]),
            scope='Urban frontages along the fused pavement boundary'))]:
        (args.output/(name+'.json')).write_text(json.dumps(value,allow_nan=False)+'\n')
    print(json.dumps(dict(new_strips=len(strips),expected_m=coverage['expected_m'],
                          raised_m=coverage['raised_m'],missing_m=coverage['missing_m'])))


if __name__ == '__main__':
    main()
