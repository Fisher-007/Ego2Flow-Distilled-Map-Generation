"""Source traffic-island footprints and their relation to measured and inferred lanes."""
import numpy as np
import shapely

from .roadside_profiles import lane_edges


def mapped_islands(osm, frame, region, source_file):
    ways = []
    for way in osm.iterfind("way"):
        tags = {tag.get("k"): tag.get("v") for tag in way.iterfind("tag")}
        if tags.get("traffic_calming") != "island" and tags.get("area:highway") != "traffic_island":
            continue
        refs = [node.get("ref") for node in way.iterfind("nd")]
        if len(refs) >= 4 and refs[0] == refs[-1]:
            ways.append((way.get("id"), refs, tags))
    if not ways:
        return []
    wanted = {ref for _, refs, _ in ways for ref in refs}
    coordinates = {n.get("id"): [float(n.get("lon")), float(n.get("lat"))]
                   for n in osm.iterfind("node") if n.get("id") in wanted}
    assets = []
    for way_id, refs, tags in ways:
        if any(ref not in coordinates for ref in refs):
            continue
        xy = frame.lonlat_to_local([coordinates[ref] for ref in refs])
        shape = shapely.make_valid(shapely.Polygon(xy))
        if shape.area and shape.intersects(region):
            assets.append(dict(id="osm:island:"+way_id, kind="traffic_island", source="osm",
                               osm_way_id=way_id, source_file=str(source_file), tags=tags,
                               boundary=[[float(x), float(y), None] for x,y in xy]))
    return assets


def surveyed_lane_relations(islands, lanes):
    shapes = [shapely.make_valid(shapely.Polygon([p[:2] for p in item["boundary"]])) for item in islands]
    if not shapes:
        return
    index = shapely.STRtree(shapes)
    for lane in lanes:
        if lane.get("source") != "av2" or not lane.get("left_boundary") or not lane.get("right_boundary"):
            continue
        xy = np.asarray(lane["left_boundary"] + lane["right_boundary"][::-1], dtype=float)[:, :2]
        sides = [shapely.LineString([p[:2] for p in lane[key]]) for key in ("left_boundary","right_boundary")]
        length = sum(side.length for side in sides)
        if not length:
            continue
        lane_area = shapely.make_valid(shapely.Polygon(xy))
        half_width = lane_area.area / length
        for i in index.query(lane_area, predicate="dwithin", distance=half_width):
            distance = shapes[i].distance(lane_area)
            yield islands[i]["id"], lane["id"], dict(distance_m=distance,
                overlap_m2=shapes[i].intersection(lane_area).area if distance == 0 else 0.,
                measured_half_width_m=half_width)


def inferred_movement_relations(islands, lanes):
    footprints = []
    for island in islands:
        outline = island.get("observed_outline")
        if outline:
            evidence = outline["evidence"]
            if not evidence:
                raise ValueError(f"An observed island outline needs its source: {island['id']}")
            boundary = outline["boundary_xy_m"]
            uncertainty = outline.get("uncertainty_m")
        else:
            boundary = island["boundary"]
            evidence = [island["source_file"]]
            uncertainty = None
        shape = shapely.make_valid(shapely.Polygon([p[:2] for p in boundary]))
        if not shape.area:
            raise ValueError(f"Island outline has no area: {island['id']}")
        if uncertainty is not None and uncertainty < 0:
            raise ValueError(f"Negative outline uncertainty: {island['id']}")
        interior = shape.buffer(-uncertainty) if uncertainty is not None else None
        footprints.append((island["id"], shape, interior, uncertainty, evidence))
    if not footprints:
        return
    index = shapely.STRtree([item[1] for item in footprints])
    for lane in lanes:
        if lane.get("source") != "osm_sumo" or not lane.get("internal"):
            continue
        center = lane.get("centerline", [])
        if len(center) < 2:
            continue
        axis = shapely.LineString([p[:2] for p in center])
        pavement = None
        if (lane.get("left_boundary") and lane.get("right_boundary")) or lane.get("width_m"):
            left, right = lane_edges(lane)
            if len(left) >= 2:
                pavement = shapely.make_valid(shapely.Polygon(np.r_[left[:, :2], right[::-1, :2]]))
        extent = axis if pavement is None else shapely.GeometryCollection([axis, pavement])
        for i in index.query(extent):
            key, shape, interior, uncertainty, evidence = footprints[i]
            center_length = axis.intersection(shape).difference(shape.boundary).length
            overlap = pavement.intersection(shape).area if pavement is not None else None
            if center_length <= 0 and not overlap:
                continue
            inset_length = None
            if interior is not None and not interior.is_empty:
                inset_length = axis.intersection(interior).difference(interior.boundary).length
            yield key, lane["id"], dict(centerline_inside_m=center_length,
                lane_footprint_overlap_m2=overlap, outline_uncertainty_m=uncertainty,
                centerline_inside_inset_m=inset_length, outline_evidence=list(evidence))
