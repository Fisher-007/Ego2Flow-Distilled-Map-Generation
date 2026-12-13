"""Locate walking and cycling paths above OSM tunnels."""
import shapely


def path_tunnel_crossings(roads):
    paths = []
    tunnels = []
    for road in roads:
        tags = road['tags']
        if not tags.get('highway') or tags.get('area') == 'yes':
            continue
        tunnel = tags.get('tunnel') == 'yes'
        if not tunnel and tags.get('tunnel') not in (None, 'no'):
            continue
        if not tunnel and tags['highway'] not in {'footway', 'path', 'pedestrian', 'cycleway', 'steps', 'bridleway'}:
            continue
        points = [p[:2] for p in road['reference_line']]
        if len(points) < 2:
            continue
        try:
            level = float(tags.get('layer', -1 if tunnel else 0))
        except ValueError:
            continue
        entry = (road, shapely.LineString(points), level)
        (tunnels if tunnel else paths).append(entry)
    if not tunnels or not paths:
        return
    tree = shapely.STRtree([entry[1] for entry in tunnels])
    for path, surface, level in paths:
        for index in tree.query(surface, predicate='intersects'):
            tunnel, below, lower = tunnels[index]
            if not lower < level:
                continue
            shared = set(path['node_ids']).intersection(tunnel['node_ids'])
            joins = {tuple(p[:2]) for node, p in zip(path['node_ids'], path['reference_line']) if node in shared}
            locations = []
            for point in shapely.get_parts(surface.intersection(below)):
                if point.geom_type == 'Point' and point.coords[0] not in joins:
                    locations.append(dict(xy_m=list(point.coords[0]), upper_station_m=surface.project(point),
                                          lower_station_m=below.project(point)))
            if locations:
                yield path, tunnel, sorted(locations, key=lambda p: p['upper_station_m'])
