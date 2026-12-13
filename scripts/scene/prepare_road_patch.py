"""Prepare a local native road replacement from a saved physical-contact review."""
import argparse,json
from pathlib import Path
import orjson
from map_generation.surface_patch import prepare_road_patch, previous_pavement_overlaps


def previous_owners(meshes, registration):
    import numpy as np
    import shapely
    from map_generation.surface_audit import TopSurface

    roads = TopSurface(meshes)
    sections = registration['sections']
    footprints = np.asarray([shapely.Polygon(s['xy_m']) for s in sections], dtype=object)
    indices, faces, areas = previous_pavement_overlaps(
        roads, footprints, [s['previous_z_m'] for s in sections], registration['height_tolerance_m'])
    parents = [{} for s in sections]
    for index, face, area in zip(indices, faces, areas):
        mesh_id = meshes[roads.mesh_index[face]]['id']
        part = parents[index].setdefault(mesh_id, dict(faces=0, face_overlap_m2=0.))
        part['faces'] += 1
        part['face_overlap_m2'] += float(area)
    return [dict(id=s['id'], previous_road_meshes=rows) for s,rows in zip(sections,parents)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('previous-roads','output'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('roads','assets','contact-review'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--locate-previous-owners',type=Path,
                   help='Find the installed road faces in the registered repair sections before editing')
    a=p.parse_args();read=lambda path:orjson.loads(path.read_bytes())
    if a.locate_previous_owners:
        reg=read(a.locate_previous_owners)
        located=previous_owners(read(a.previous_roads)['meshes'],reg)
        a.output.mkdir(parents=True,exist_ok=True)
        (a.output/'previous_road_owners.json').write_bytes(orjson.dumps(dict(
            previous_roads=str(a.previous_roads),registration=str(a.locate_previous_owners),sections=located)))
        return
    if not all((a.roads,a.assets,a.contact_review)):
        p.error('Patch preparation requires --roads, --assets and --contact-review')
    before,after,assets,review=map(read,(a.previous_roads,a.roads,a.assets,a.contact_review))
    touched={r['id']for r in review['patches']}|{key for r in review['patches']for key in r['original_mesh_ids']}
    result,report=prepare_road_patch(before,after,assets,touched)
    report.update(previous_roads=str(a.previous_roads),roads=str(a.roads),previous_assets=str(a.assets),contact_review=str(a.contact_review))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'road_meshes.json').write_bytes(orjson.dumps(result))
    (a.output/'patch.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.output/'scene.json').write_text(json.dumps(dict(buildings=[],source_scene=assets['scene']))+'\n')
    (a.output/'terrain_mesh.json').write_text(json.dumps(dict(vertices=[],faces=[],report=dict(scope='Road patch checked against the existing terrain.')))+'\n')
    print(dict(changed_meshes=len(report['changed_mesh_ids']),tiles=len(report['replace_surface_names']),triangles=report['triangles']),flush=True)


if __name__=='__main__':main()
