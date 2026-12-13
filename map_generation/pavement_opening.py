"""Measure the plan dimensions of a connected opening in a road surface."""
import numpy as np
import shapely


def _chord(region, center, direction, reach):
    line = shapely.LineString([center - reach * direction, center + reach * direction])
    parts = shapely.get_parts(region.intersection(line))
    local = parts[shapely.distance(parts, shapely.Point(center)) <= 1e-8]
    return float(shapely.length(local).sum()) if len(local) else None


def opening_plan_measurements(region, scope, findings, probe_directions):
    corners = shapely.get_coordinates(region.minimum_rotated_rectangle)
    edges = np.diff(corners, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    longest = int(np.argmax(lengths))
    long_axis = edges[longest] / lengths[longest]
    normal = np.array([-long_axis[1], long_axis[0]])
    reach = float(np.hypot(lengths.max(), lengths.min()))
    probes = []
    for row, direction in zip(findings, probe_directions, strict=True):
        center = np.asarray(row['location_xy_m'], dtype=float)
        direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        cosine = np.clip(abs(long_axis @ direction), 0., 1.)
        probes.append(dict(
            id=row['id'], registered_transect_length_m=row['width_m'],
            reconstructed_transect_chord_m=_chord(region, center, direction, reach),
            perpendicular_chord_at_probe_m=_chord(region, center, normal, reach),
            transect_angle_to_long_axis_deg=float(np.degrees(np.arccos(cosine))),
        ))
    return dict(area_m2=float(region.area), envelope_length_m=float(lengths.max()),
                envelope_short_side_m=float(lengths.min()), long_axis_xy=long_axis.tolist(),
                touches_selection_boundary=bool(region.boundary.intersects(scope.boundary)), probes=probes)
