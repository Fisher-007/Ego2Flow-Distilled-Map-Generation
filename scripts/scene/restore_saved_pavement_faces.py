"""Restore measured road triangles lost when deriving audit geometry from a native LOD."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson
from shapely import Point, Polygon

from map_generation.av2_surfaces import plane_z


def restore_section(mesh, section, vertices, indices, normal_z, observations):
    if (section['kind'] != 'road' or not section['visible'] or not section['native_vehicle_bearing']
            or not section['section_collision'] or mesh['native_mesh'] != section['mesh']):
        raise ValueError('Select a visible, vehicle-bearing road section from the current native mesh')
    present = {tuple(sorted(face)) for face in mesh['faces']}
    prepared_vertices = np.asarray(mesh['vertices'])
    additions = []
    restored = []
    for observation in observations:
        number = observation['face']
        face = indices[number]
        triangle = vertices[face]
        if not np.array_equal(prepared_vertices[face], triangle):
            raise ValueError('The prepared mesh and the saved native section use different vertices')
        label, height = observation['first_surface']
        xy = observation['xy_enu_m']
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        if (normal[2] <= 1e-7 * np.linalg.norm(normal) or np.any(normal_z[face] != 0) or
                not Polygon(triangle[:, :2]).covers(Point(xy))):
            raise ValueError('The measured point must fall on an upward saved face with zero shading-normal Z')
        z = float(plane_z(triangle[None, :, :], np.asarray([xy]))[0])
        tolerance = observation['support_tolerance_m']
        if (label not in ('Roads','RoadLines','Bridge') or not observation.get('evidence')
                or not 0 <= abs(z-height) <= tolerance):
            raise ValueError('The measured first road return must agree with this saved face')
        key = tuple(sorted(face.tolist()))
        already = key in present
        if not already:
            additions.append(face.tolist())
            present.add(key)
        restored.append(dict(observation, native_mesh=section['mesh'], native_vertices=face.tolist(),
                             plane_height_m=z, already_in_input=already))
    if isinstance(mesh['faces'], np.ndarray) and additions:
        mesh['faces'] = np.vstack((mesh['faces'], additions))
    elif additions:
        mesh['faces'].extend(additions)
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True, help='Native parts index beside parts/*.xyz, .idx and .nz')
    parser.add_argument('--roads', type=Path, required=True, help='Prepared surface-audit mesh bundle')
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Directory for road.json and the restoration record')
    args = parser.parse_args()
    if (args.output/'road.json').resolve() == args.roads.resolve():
        parser.error('Use a separate output directory to retain the original audit geometry')
    snapshot = orjson.loads(args.snapshot.read_bytes())
    roads = orjson.loads(args.roads.read_bytes())
    sections = {(p['component'], p['section']):p for p in snapshot['parts']}
    meshes = {m['id']:m for m in roads['meshes']}
    grouped = defaultdict(list)
    for row in orjson.loads(args.observations.read_bytes())['faces']:
        grouped[row['component'], row['section']].append(row)
    records = []
    for (component, section_id), observations in grouped.items():
        section = sections[component, section_id]
        base = args.snapshot.parent/'parts'/section['stem']
        vertices = np.memmap(str(base)+'.xyz', dtype='f8', mode='r').reshape(-1, 3)
        indices = np.memmap(str(base)+'.idx', dtype='i4', mode='r').reshape(-1, 3)
        normal_z = np.memmap(str(base)+'.nz', dtype='f4', mode='r')
        mesh = meshes[f'{component}/{section_id}']
        records.extend(restore_section(mesh, section, vertices, indices, normal_z, observations))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'road.json').write_bytes(orjson.dumps(roads))
    evidence = dict(roads=str(args.roads), snapshot=str(args.snapshot), observations=str(args.observations), faces=records)
    (args.output/'restored_faces.json').write_bytes(orjson.dumps(evidence, option=orjson.OPT_INDENT_2))
    print(f"Restored {sum(not r['already_in_input'] for r in records)} saved pavement faces for the audit")


if __name__ == '__main__':
    main()
