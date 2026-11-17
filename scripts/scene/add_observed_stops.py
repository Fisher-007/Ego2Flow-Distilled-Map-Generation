"""Realize graph-reviewed stop approaches on the current native map."""
import argparse
import json
from pathlib import Path
from map_generation.observed_stops import compile_stops


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['scene', 'road-metadata', 'graph', 'evidence', 'xodr', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    report = compile_stops(*(json.loads(path.read_text()) for path in
        [a.scene, a.road_metadata, a.graph, a.evidence]), a.xodr, a.output)
    print({k: v for k, v in report.items() if k != 'bindings'}, flush=True)


if __name__ == '__main__': main()
