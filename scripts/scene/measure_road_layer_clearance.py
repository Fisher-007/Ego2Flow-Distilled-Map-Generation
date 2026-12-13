"""Measure source-owned road layer separation and probe vehicle headroom in CARLA."""
import argparse,json
from pathlib import Path
import numpy as np
import shapely
from map_generation.av2_surfaces import mesh_triangles
from map_generation.junction_surfaces import plane_z
from scripts.scene.rebase_physical_road_heights import source_ids


def measure_native_columns(world, selection, location):
    rows = []
    for column in selection['native_columns']:
        x, y, reference = column['floor_enu_m']
        tolerance = column.get('floor_tolerance_m', .25)
        height = float(column.get('vehicle_height_m', selection.get('clear_headroom_m', 0.)))
        bottom = float(column.get('vehicle_bottom_m', .02))
        if not column.get('source') or not 0 <= bottom < height or tolerance <= 0:
            raise ValueError('Supply the source, lower-floor search tolerance and required vehicle height')

        def cast(start_z, end_z):
            start, end = location(x, -y, start_z), location(x, -y, end_z)
            return [(str(hit.label).split('.')[-1], float(hit.location.z))
                    for hit in world.cast_ray(start, end)]

        ground = cast(reference + tolerance, reference - tolerance)
        road = [z for label, z in ground if label in ('Roads', 'RoadLines', 'Bridge')
                and abs(z - reference) <= tolerance]
        row = dict(id=column['id'], source=column['source'], floor_enu_m=column['floor_enu_m'],
                   vehicle_bottom_m=bottom, required_vehicle_height_m=height, floor_returns=ground)
        if road:
            floor = min(road, key=lambda z: abs(z - reference))
            start = floor + bottom
            up = cast(start, floor + height)
            down = cast(floor + height, start)
            inside = [(label, z - floor) for label, z in (*up, *down)
                      if z > floor and start <= z <= floor + height]
            row.update(floor_z_m=floor, interval_z_m=[start, floor + height],
                       upwards=up, downwards=down,
                       lowest_return_above_floor_m=min((h for _, h in inside), default=None),
                       status='return_inside_vehicle_height' if inside else 'clear_sample')
        else:
            row['status'] = 'lower_road_not_located'
        rows.append(row)
    return rows


def measure(roads,selection):
    upper=set(selection['clearance_source_lane_ids'])
    lower=set(selection['lower_source_lane_ids'])
    meshes=roads['meshes']
    top=[m for m in meshes if source_ids(m)&upper and m.get('kind')!='inferred_shared_road_ground' and m['faces']]
    bottom=[m for m in meshes if source_ids(m)&lower and m.get('kind')!='inferred_shared_road_ground' and m['faces']]
    a=np.concatenate([mesh_triangles(m)for m in top]);b=np.concatenate([mesh_triangles(m)for m in bottom])
    pa=shapely.polygons(a[:,:,:2]);pb=shapely.polygons(b[:,:,:2])
    pairs=shapely.STRtree(pb).query(pa,predicate='intersects')
    intersections=shapely.intersection(pa[pairs[0]],pb[pairs[1]])
    area=shapely.area(intersections);valid=area>1e-10
    pairs=pairs[:,valid];intersections=intersections[valid];area=area[valid]
    xy,owners=shapely.get_coordinates(intersections,return_index=True)
    top_z=plane_z(a[pairs[0,owners]],xy);bottom_z=plane_z(b[pairs[1,owners]],xy)
    headroom=top_z-bottom_z-selection['surface_thickness_allowance_m']
    minima=np.full(len(area),np.inf);np.minimum.at(minima,owners,headroom)
    worst=int(np.argmin(headroom));index=int(owners[worst])
    report=dict(method=__doc__,upper_mesh_ids=[m['id']for m in top],lower_mesh_ids=[m['id']for m in bottom],
        source_selection=selection,upper_triangles=len(a),lower_triangles=len(b),
        triangle_intersections=len(area),intersection_vertex_samples=len(xy),
        minimum_clear_headroom_m=float(headroom.min()),minimum_top_separation_m=float((top_z-bottom_z).min()),
        maximum_clear_headroom_m=float(headroom.max()),
        declared_headroom_m=selection['clear_headroom_m'],
        below_declared_envelope_intersection_area_m2=float(area[minima<selection['clear_headroom_m']-1e-4].sum()),
        worst_contact=dict(xy_m=xy[worst].tolist(),upper_z_m=float(top_z[worst]),lower_z_m=float(bottom_z[worst]),
                           upper_triangle=a[pairs[0,index]].tolist(),lower_triangle=b[pairs[1,index]].tolist()),
        scope='Geometric clearance between mesh triangles. Verify dimensions, collision, and driving separately.')
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roads', type=Path, help='Source-owned upper and lower physical meshes')
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-map', help='Measure registered columns in this installed CARLA map')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2000)
    args = parser.parse_args()
    if not (args.roads or args.native_map):
        parser.error('Supply physical roads, a loaded native map, or both')
    selection = json.loads(args.selection.read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.roads:
        report = measure(json.loads(args.roads.read_bytes()), selection)
        (args.output/'review.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k:v for k,v in report.items() if k not in (
            'method','upper_mesh_ids','lower_mesh_ids','source_selection')}, indent=2), flush=True)
    if args.native_map:
        import carla
        client = carla.Client(args.host, args.port, 1)
        client.set_timeout(90)
        world = client.get_world()
        loaded_name = world.get_map().name
        actual = loaded_name.removeprefix('/Game/')
        requested = args.native_map.removeprefix('/Game/')
        if (actual if '/' in requested else actual.rsplit('/', 1)[-1]) != requested:
            raise ValueError(f'Connected to {actual}, requested {requested}')
        columns = measure_native_columns(world, selection, carla.Location)
        measured = dict(world=world.id, map=loaded_name, columns=columns)
        if client.get_world().id != world.id:
            raise ValueError('The installed map changed during the clearance measurements')
        (args.output/'native_clearance.json').write_text(json.dumps(measured, indent=2) + '\n')
        print(f"Measured {len(measured['columns'])} lower-lane columns in {actual}", flush=True)

if __name__=='__main__':main()
