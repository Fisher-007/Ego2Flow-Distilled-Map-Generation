"""Export closed source-supported partitions with connected outward-facing faces.

Run with Blender --background --python this_file -- --input partitions.json
--output directory. Objects use local ENU vertices, faces and an explicit
asset_origin_enu_m, as in the existing partition importer.
"""
import argparse
import json
from pathlib import Path
import sys


def export(source, output):
    import bpy
    import bmesh

    output.mkdir(parents=True, exist_ok=True)
    assets = json.loads(source.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    bpy.context.scene.unit_settings.scale_length = 1.
    reports = []
    for row in assets['objects']:
        mesh = bpy.data.meshes.new(row['id'])
        mesh.from_pydata(row['vertices'], [], row['faces'])
        mesh.update()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        # Reorienting disconnected triangle soup can flip individual top and
        # bottom faces independently. Join shared vertices before orientation.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        open_edges = sum(not edge.is_manifold for edge in bm.edges)
        if open_edges:
            raise ValueError(f"{row['id']}: {open_edges} edges do not form a closed solid")
        volume = bm.calc_volume(signed=True)
        if volume < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        if abs(volume) < 1e-10:
            raise ValueError('Empty solid: ' + row['id'])
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(row['id'], mesh)
        bpy.context.collection.objects.link(obj)
        reports.append(dict(id=row['id'], vertices=len(mesh.vertices),
                            faces=len(mesh.polygons), volume_m3=abs(volume),
                            nonmanifold_edges=open_edges,
                            asset_origin_enu_m=row['asset_origin_enu_m']))
    fbx = output/'partitions.fbx'
    bpy.ops.wm.save_as_mainfile(filepath=str(output/'partitions.blend'))
    bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=False,
        global_scale=1., apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS',
        axis_forward='-Y', axis_up='Z', use_space_transform=True,
        bake_space_transform=False, bake_anim=False, object_types={'MESH'})
    (output/'export.json').write_text(json.dumps(dict(
        fbx=str(fbx), source=str(source), objects=reports,
        source_positions_changed=False, shared_vertex_tolerance_m=1e-6), indent=2)+'\n')
    print('SOLID_PARTITIONS_EXPORTED', len(reports))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    export(args.input, args.output)
