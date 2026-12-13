"""Review coarse source branches even when another successor survives fusion."""
import argparse,json
from pathlib import Path
from map_generation.access_fusion import missing_source_branches,restore_access,same_way_dead_ends


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ports',type=Path,help='Agent-reviewed list of specific coarse_lane_id/incoming/source_branch_id records')
    p.add_argument('--minimum-transition',type=float,default=8.);p.add_argument('--alignment-distance',type=float,default=1.75)
    p.add_argument('--maximum-path',type=float,default=60.)
    a=p.parse_args();scene=json.loads(a.scene.read_text());a.output.mkdir(parents=True,exist_ok=True)
    branches=missing_source_branches(scene)
    report=dict(source_scene=str(a.scene),candidates=branches,same_way_dead_ends=same_way_dead_ends(scene,branches),
        scope='Source forks missing a direct retained counterpart. AV2 ownership, prior source matches and physical feasibility need Agent review before construction.')
    (a.output/'branch_inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    if a.ports:
        ports=json.loads(a.ports.read_text())
        result=restore_access(scene,dict(propose_only=True,source_ports=ports,
            minimum_transition_m=a.minimum_transition,alignment_distance_m=a.alignment_distance,max_path_m=a.maximum_path))
        (a.output/'branch_candidates.json').write_text(json.dumps(result,indent=2)+'\n')
    print(dict(review_candidates=len(report['candidates']),same_way_dead_ends=len(report['same_way_dead_ends']),
               scene_modified=False),flush=True)


if __name__=='__main__':main()
