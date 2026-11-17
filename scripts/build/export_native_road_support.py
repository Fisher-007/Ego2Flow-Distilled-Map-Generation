"""Export native LOD0 road triangles using the configured Unreal editor.

The triangles preserve folds and overlapping road layers for paint draping.
"""
import json
from pathlib import Path


def export(map_uri, output, component_names=None, bounds_xy=None):
    import unreal
    level = unreal.EditorLevelLibrary
    if not level.load_level(map_uri):
        raise RuntimeError('Could not load ' + map_uri)
    meshes = []
    for actor in level.get_all_level_actors():
        for component in actor.get_components_by_class(unreal.StaticMeshComponent):
            mesh = component.get_editor_property('static_mesh')
            key = component.get_path_name().split(':PersistentLevel.', 1)[-1]
            selected = key in component_names if component_names is not None else (
                mesh is not None and '/Static/Road/' in mesh.get_path_name())
            if not selected or not mesh or not component.is_visible() or component.get_editor_property('hidden_in_game'):
                continue
            transform = component.get_world_transform()
            if bounds_xy:
                bounds = mesh.get_bounds()
                corners = [transform.transform_location(bounds.origin + unreal.Vector(
                    bounds.box_extent.x*x, bounds.box_extent.y*y, bounds.box_extent.z*z))
                    for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]
                x0, x1 = min(p.x for p in corners)/100., max(p.x for p in corners)/100.
                y0, y1 = -max(p.y for p in corners)/100., -min(p.y for p in corners)/100.
                if not any(x0 <= r[2] and x1 >= r[0] and y0 <= r[3] and y1 >= r[1] for r in bounds_xy):
                    continue
            vertices, faces = [], []
            for section in range(mesh.get_num_sections(0)):
                xyz, indices, *_ = unreal.ProceduralMeshLibrary.get_section_from_static_mesh(mesh, 0, section)
                start = len(vertices)
                for p in xyz:
                    q = transform.transform_location(p)
                    vertices.append([q.x/100., -q.y/100., q.z/100.])
                for i in range(0, len(indices), 3):
                    face = [start+int(j) for j in indices[i:i+3]]
                    a, b, c = [vertices[j] for j in face]
                    nz = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
                    if abs(nz) < 1e-10:
                        continue
                    faces.append(face if nz > 0 else face[::-1])
            if faces:
                meshes.append(dict(id=key, native_mesh=mesh.get_path_name(), vertices=vertices, faces=faces,
                                   support_kind='terrain' if '/Terrain/' in mesh.get_path_name() else 'road'))
    result = dict(map=map_uri, meshes=meshes, source='Visible native LOD0 road triangles in ENU metres',
                  native_map_modified=False, triangle_count=sum(len(m['faces']) for m in meshes))
    Path(output).write_text(json.dumps(result, separators=(',', ':')))
    print('NATIVE_ROAD_SUPPORT', len(meshes), result['triangle_count'], flush=True)


def export_selected(map_uri, selection_file, output):
    selection = json.loads(Path(selection_file).read_text()) if selection_file else {}
    export(map_uri, output, selection.get('component_names'), selection.get('bounds_xy'))


def main():
    import argparse
    from scripts.build.editor_command import run_function
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True)
    parser.add_argument('--selection', type=Path,
                        help='JSON with optional component_names and bounds_xy rectangles in ENU metres')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run_function('scripts.build.export_native_road_support', 'export_selected',
                 [args.map, str(args.selection.resolve()) if args.selection else None], args.output)


if __name__ == '__main__':
    main()
