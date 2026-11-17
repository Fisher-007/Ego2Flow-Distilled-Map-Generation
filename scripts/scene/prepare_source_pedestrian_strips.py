"""Build pedestrian strips and curb ramps from selected source boundaries.

The condition file supplies boundary selections, widths, and ramp intervals.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import shapely
from scripts.scene.build_assets import prepare_terrain
from scripts.scene.repair_support_surface import close_surface_edges


def build_strip(spec):
    source = np.asarray(spec['polyline_local_xyz_m'], float)
    lengths = np.linalg.norm(np.diff(source[:, :2], axis=0), axis=1)
    stations = np.r_[0., np.cumsum(lengths)]
    line = shapely.LineString(source[:, :2])
    direction = -1. if spec.get('side', 'right') == 'right' else 1.
    # GEOS resolves the finite inside-corner offset; directly offsetting each
    # station folds whenever path width exceeds the observed corner radius.
    polygon = line.buffer(direction*spec['width_m'], single_sided=True, join_style='round')
    polygon = shapely.segmentize(polygon, .4)
    triangles = list(shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)))
    vertices=[];faces=[];edge_raises=[]
    def heights(xy):
        points=shapely.points(xy)
        st=shapely.line_locate_point(line, points)
        base=np.interp(st,stations,source[:,2])
        edge=np.full(len(xy),float(spec['curb_height_m']))
        for ramp in spec.get('ramps',[]):
            center=(float(shapely.line_locate_point(line,shapely.Point(ramp['center_local_xy_m'])))
                    if 'center_local_xy_m' in ramp else float(ramp['center_station_m']))
            distance=np.maximum(abs(st-center)-ramp['flush_half_length_m'],0.)
            edge=np.minimum(edge,spec['curb_height_m']*np.clip(distance/ramp['transition_m'],0.,1.))
        fraction=np.clip(shapely.distance(points,line)/spec['width_m'],0.,1.)
        return base, base+edge*(1-fraction)+spec['curb_height_m']*fraction, edge
    for triangle in triangles:
        xy=np.asarray(triangle.exterior.coords)[:3,:2]
        base,z,edge=heights(xy);k=len(vertices)
        vertices.extend(np.column_stack([xy,z]).tolist());edge_raises.extend(edge.tolist())
        cross=np.cross(xy[1]-xy[0],xy[2]-xy[0])
        faces.append([k,k+1,k+2] if cross>0 else [k,k+2,k+1])
    top_face_count=len(faces)
    # Explicit curb/side faces are solid only up to the selected ramp profile.
    for ring in [polygon.exterior,*polygon.interiors]:
        xy=np.asarray(ring.coords)[:,:2];base,z,_=heights(xy)
        for i in range(len(xy)-1):
            k=len(vertices);vertices.extend([[*xy[i],z[i]],[*xy[i+1],z[i+1]],
                [*xy[i+1],base[i+1]-.05],[*xy[i],base[i]-.05]])
            faces.extend([[k,k+1,k+2],[k,k+2,k+3]])
    return dict(id=spec['id'],kind='observed_pedestrian_strip',vertices=vertices,faces=faces,
                source_lane_ids=spec.get('source_lane_ids',[]),source_condition=spec,
                source_lane_id=spec['id'],top_face_count=top_face_count), dict(id=spec['id'],length_m=float(stations[-1]),
                    area_m2=float(polygon.area),valid_polygon=bool(polygon.is_valid),
                    width_m=spec['width_m'],curb_height_m=spec['curb_height_m'],
                    minimum_edge_raise_m=float(min(edge_raises)),maximum_edge_raise_m=float(max(edge_raises)),
                    method='Source polyline single-sided finite buffer with constrained triangulation; source edge and explicit flush ramp profile retained.',
                    ramps=spec.get('ramps',[]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['scene','roads','terrain','conditions','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();r=lambda f:json.loads(f.read_text())
    scene,roads,terrain,condition=r(a.scene),r(a.roads),r(a.terrain),r(a.conditions)
    a.output.mkdir(parents=True,exist_ok=True)
    strips=[];records=[]
    for spec in condition['strips']:
        mesh,report=build_strip(spec)
        if not report['valid_polygon']:raise ValueError('Selected pedestrian strip folds: '+spec['id'])
        strips.append(mesh);records.append(report)
    tops=[dict(m,faces=m['faces'][:m['top_face_count']]) for m in strips]
    combined=dict(roads,meshes=roads['meshes']+tops)
    scene=dict(scene,terrain=dict(scene['terrain'],vertices=terrain['vertices'],faces=terrain['faces']))
    (a.output/'carved').mkdir(exist_ok=True)
    prepare_terrain(scene,combined,a.output/'carved',close_edges=False)
    final=r(a.output/'carved/terrain_mesh.json')
    close_surface_edges(final,combined)
    # Export sidewalk triangles separately with the Sidewalks semantic class.
    origin=np.mean(np.concatenate([np.asarray(m['vertices']) for m in strips]),axis=0)
    vertices=np.concatenate([np.asarray(m['vertices']) for m in strips])
    dimensions=np.ptp(vertices-origin,axis=0)
    rigid=dict(asset_name=condition['asset_name'],materials={'concrete':dict(color=[.42,.41,.38],roughness=.96)},
        expected_dimensions_lwh_m=dimensions.tolist(),components=[dict(type='mesh',name=m['id'],
            vertices_m=(np.asarray(m['vertices'])-origin).tolist(),faces=m['faces'],material='concrete')for m in strips],
        placement_origin_local_xyz_m=origin.tolist(),scope=condition['scope'])
    outputs={'terrain_mesh.json':final,'pedestrian_meshes.json':dict(meshes=strips),
             'rigid_condition.json':rigid,'report.json':dict(source_condition=str(a.conditions),strips=records,
                source_road_geometry_unchanged=True,source_navigation_unchanged=True,
                terrain_method='Existing current terrain clipped only where selected road/sidewalk support exists; closures rebuilt against the final complete union.',
                placement_origin_local_xyz_m=origin.tolist(),scope=condition['scope'])}
    for name,value in outputs.items():(a.output/name).write_text(json.dumps(value)+'\n')
    print(json.dumps(outputs['report.json'],indent=2))


if __name__=='__main__':main()
