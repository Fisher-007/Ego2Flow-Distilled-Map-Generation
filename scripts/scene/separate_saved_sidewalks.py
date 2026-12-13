"""Recover installed CARLA sidewalk sections from a surface export that grouped them with terrain."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def sidewalk_section(part):
    folders = part['mesh'].split('/')
    mode = part.get('collision', '').split(':', 1)[0].rsplit('.', 1)[-1]
    return (len(folders) > 4 and folders[4].casefold() == 'sidewalk'
            and mode in ('QUERY_AND_PHYSICS', 'QueryAndPhysics') and part.get('visible', True)
            and not part.get('hidden_in_game') and part.get('section_collision', True))


def ground_input_section(part):
    return part['kind'] == 'terrain' or sidewalk_section(part)


def sidewalks_in_road_ownership(ownership, candidates):
    sections = {f'{component}/section{section}' for component, section in candidates}
    misplaced = defaultdict(int)
    for road in ownership.get('road_components', {}).values():
        for section, count in road.items():
            if section in sections:
                misplaced[section] += count
    return dict(misplaced)


def separate(terrain, ownership, snapshot):
    candidates = {(p['component'], p['section']): p for p in snapshot['parts'] if sidewalk_section(p)}
    misplaced = sidewalks_in_road_ownership(ownership, candidates)
    if misplaced:
        raise ValueError(f'Rebuild native inputs with ground_input_section: {sum(misplaced.values())} '
                         f'sidewalk triangles were assigned to road meshes, including {min(misplaced)}')
    collected = defaultdict(list)
    source_ranges = defaultdict(list)
    new_ranges = {}
    ground = dict(terrain)
    for field, vertices in (('faces', 'vertices'), ('seam_faces', 'seam_vertices')):
        faces = np.asarray(terrain.get(field, []), dtype=np.int64).reshape(-1, 3)
        vertices = np.asarray(terrain.get(vertices, []), dtype=float).reshape(-1, 3)
        ranges = ownership['ground_face_ranges'].get(field, [])
        keep = np.ones(len(faces), dtype=bool)
        new_ranges[field] = []
        cursor = retained = 0
        for start, end, component, section in ranges:
            if start != cursor or end < start or end > len(faces):
                raise ValueError(f'{field} ownership is discontinuous at {start}')
            cursor = end
            identity = component, section
            if identity in candidates:
                keep[start:end] = False
                collected[identity].append(vertices[faces[start:end]])
                source_ranges[identity].append([field, start, end])
            else:
                next_index = retained + (end - start)
                new_ranges[field].append([retained, next_index, component, section])
                retained = next_index
        if cursor != len(faces):
            raise ValueError(f'{field} has {len(faces) - cursor} faces without native ownership')
        if field in terrain:
            ground[field] = faces[keep].tolist()

    meshes = []
    for identity, segments in collected.items():
        triangles = np.concatenate(segments)
        coords, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        part = candidates[identity]
        meshes.append(dict(id=f'{identity[0]}/{identity[1]}', kind='saved_sidewalk',
                           native_mesh=part['mesh'], source_face_ranges=source_ranges[identity],
                           vertices=coords.tolist(), faces=indices.reshape(-1, 3).tolist()))
    return ground, dict(ground_face_ranges=new_ranges), dict(map=snapshot['map'], meshes=meshes)


def main():
    import orjson

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terrain', type=Path, required=True)
    parser.add_argument('--ownership', type=Path, required=True, help='Half-open native component/section ranges for ground faces and seam_faces')
    parser.add_argument('--snapshot', type=Path, required=True, help='Current installed level and native parts index')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    terrain, ownership, snapshot = [orjson.loads(p.read_bytes()) for p in (args.terrain, args.ownership, args.snapshot)]
    if (args.output/'terrain.json').resolve() == args.terrain.resolve():
        parser.error('Choose a separate output directory for the recovered geometry')
    ground, ranges, walks = separate(terrain, ownership, snapshot)
    updated = dict(ownership, **ranges)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('terrain', ground), ('source_parent_sections', updated), ('sidewalks', walks)]:
        path = args.output/(name+'.json')
        tmp = path.with_suffix('.writing')
        tmp.write_bytes(orjson.dumps(data))
        tmp.replace(path)
    print(f"Recovered {len(walks['meshes'])} installed sidewalk sections and {sum(len(m['faces']) for m in walks['meshes'])} triangles")


if __name__ == '__main__':
    main()
