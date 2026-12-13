"""Constrain inferred OSM pavement to the space between same-level buildings."""
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString

from .building_passages import (BuildingVolumes, open_deck_evidence, passage_evidence,
                                tagged_lower_envelope, vehicle_sweep)
from .roadside_profiles import lane_edges


MOTOR_CLASSES = {'passenger', 'delivery', 'truck', 'bus', 'taxi', 'emergency', 'motorcycle'}


def _groups(scene, stage):
    groups = defaultdict(list)
    for lane in scene.get(stage, {}).get('lanes', []):
        if lane.get('internal') or not lane.get('edge_id'):
            continue
        if stage == 'fusion_map' and lane['source'] != 'osm_sumo':
            continue
        groups[lane['edge_id'].lstrip('+-')].append(lane)
    return groups


def _width_tag(tags):
    return any(k.split(':')[0] in ('width', 'est_width', 'maxwidth') for k in tags)


def _solid(building):
    if building.get('tags') and 'nominal_height_m' in building:
        lower = tagged_lower_envelope(building)
        if lower and not lower['nonstandard_fractional_level']:
            return dict(building, base_z_m=max(building['base_z_m'], lower['bottom_z_m']))
    return building


def _review_reason(lanes, tags, default_width):
    if _width_tag(tags) or any(_width_tag(l.get('source_tags', {})) for l in lanes):
        return 'source_width'
    if any(l.get('width_source') in ('observed', 'measured', 'surveyed', 'source_measured')
           or abs(l['width_m'] - default_width) > .001 or l.get('source_corridor_revision')
           or l.get('left_boundary') or l.get('right_boundary') or l.get('end_widths_m')
           or 'parametric_xy_segments' in l or 'boundary_shape' in l for l in lanes):
        return 'existing_cross_section'
    if len(lanes) > 2 or len({l['edge_id'].startswith('-') for l in lanes}) != len(lanes):
        return 'multiple_or_partitioned_lanes'
    if len({l.get('source_tags', {}).get('layer', '0') for l in lanes}) > 1:
        return 'separate_levels'
    if any(not MOTOR_CLASSES.intersection(l['allowed_classes']) for l in lanes):
        return 'separate_nonmotor_path'
    if any(l.get('source_interval_m') and
           (l['source_interval_m'][0] > .01 or l['source_interval_m'][1] < l['source_length_m'] - .01)
           for l in lanes):
        return 'source_transition'
    return None


def _normals(xy):
    d = np.diff(xy, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.column_stack((-d[:, 1], d[:, 0]))
    dot = (n[1:] * n[:-1]).sum(axis=1)
    if np.any(dot < -.9):
        raise ValueError('folded_reference')
    return np.vstack((n[0], (n[1:] + n[:-1]) / (1 + dot[:, None]), n[-1]))


def _stations(xy):
    return np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]


def _reference(lane, paired):
    points = np.asarray(lane['centerline'], dtype=float)
    points = points[np.r_[True, np.diff(_stations(points[:, :2])) > 1e-6]]
    xy = points[:, :2]
    if len(xy) < 2:
        raise ValueError('ambiguous_reference')
    if paired:
        xy = xy + _normals(xy) * lane['width_m'] / 2
    return points, xy


def _insets(axis, half, walls):
    from scripts.scene.fit_source_corridor_sections import smooth_offsets

    line = LineString(axis)
    stations = np.linspace(0., line.length, max(3, int(np.ceil(line.length / .5)) + 1))
    vertices = _stations(axis)[1:-1]
    directions = np.diff(axis, axis=0)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    turns = vertices[(directions[:-1] * directions[1:]).sum(axis=1) < np.cos(np.deg2rad(20.))]
    constant = np.zeros(len(stations)-1, dtype=bool)
    for turn in turns:
        constant |= (stations[:-1] < turn + 1.5 * half) & (stations[1:] > turn - 1.5 * half)
    nearest = np.rint(vertices / stations[1]).astype(int)
    knots = np.sort(np.r_[stations, vertices[abs(vertices - stations[nearest]) > 1e-6]])
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, knots))
    starts = xy[:-1]
    d = np.diff(xy, axis=0)
    normals = np.column_stack((-d[:, 1], d[:, 0])) / np.linalg.norm(d, axis=1)[:, None]
    cuts = []
    for side in (-1, 1):
        outward = side * normals
        shift = half * outward
        strips = shapely.polygons(np.stack((starts, xy[1:], xy[1:] + shift, starts + shift), axis=1))
        hits = shapely.intersection(strips, walls)
        pts, indices = shapely.get_coordinates(hits, return_index=True)
        losses = np.zeros(len(stations))
        if len(pts):
            distance = ((pts - starts[indices]) * outward[indices]).sum(axis=1)
            if np.min(distance) <= 0:
                raise ValueError('blocked_reference')
            bins = np.searchsorted(stations, knots[indices], side='right') - 1
            for i in (0, 1):
                np.maximum.at(losses, bins + i, half - distance)
            losses = smooth_offsets(losses, np.full_like(losses, losses.max()), stations[1] / 2, constant)
            losses[losses < .001] = 0.
        cuts.append(losses)
    return stations, *cuts


def _wall_section(line, stations, widths, walls, reach):
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    normal = _normals(xy)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    distances = []
    for side in (-1, 1):
        rays = shapely.linestrings(np.stack((xy, xy + side * reach * normal), axis=1))
        distances.append(shapely.distance(shapely.points(xy), shapely.intersection(rays, walls)))
    right, left = distances
    span = left + right
    i = np.nanargmin(span) if np.isfinite(span).any() else widths.argmin()
    return dict(xy_m=xy[i].tolist(), station_m=float(stations[i]), pavement_width_m=float(widths[i]),
                right_m=float(right[i]) if np.isfinite(right[i]) else None,
                left_m=float(left[i]) if np.isfinite(left[i]) else None,
                wall_span_m=float(span[i]) if np.isfinite(span[i]) else None)


def _cross_sections(lanes, walls):
    paired = len(lanes) == 2
    width = lanes[0]['width_m']
    refs = [_reference(lane, paired) for lane in lanes]
    axis = refs[0][1]
    line = LineString(axis)
    if not line.is_simple or line.length < .5 or np.any(np.diff(_stations(axis)) < 1e-6):
        raise ValueError('ambiguous_reference')
    stations, right, left = _insets(axis, width * len(lanes) / 2, walls.buffer(.02))
    widths = width - (left + right) / len(lanes)
    if widths.min() <= 0 or not np.any(left + right):
        raise ValueError('unresolved_cross_section')
    middle = (right - left) / 2
    taper = np.gradient(widths, stations) / 2
    slope = np.gradient(middle, stations)
    separation = widths / np.sqrt(1 + np.maximum(0., taper**2 - slope**2))
    result = []
    for i, (lane, (points, ref)) in enumerate(zip(lanes, refs)):
        along = _stations(ref)
        projected = shapely.line_locate_point(line, shapely.points(ref))
        if i:
            if np.any(np.diff(projected) > 1e-4) or np.max(shapely.distance(line, shapely.points(ref))) > .5:
                raise ValueError('separate_carriageways')
            projected = projected[::-1]
            ref, points = ref[::-1], points[::-1]
            along = _stations(ref)
        changes = np.maximum(abs(np.diff(left)), abs(np.diff(right))) > 1e-6
        varying = np.r_[False, changes] | np.r_[changes, False]
        samples = np.interp(stations[varying], projected, along)
        s = np.unique(np.r_[along, samples])
        s = s[np.r_[True, np.diff(s) > 1e-5]]
        t = np.interp(s, along, projected)
        p = np.column_stack([np.interp(s, along, v) for v in points.T])
        w = np.interp(t, stations, widths)
        shift = np.interp(t, stations, middle)
        if paired:
            shift += (1 if not i else -1) * (width - np.interp(t, stations, separation)) / 2
        normals = _normals(points[:, :2])
        p[:, :2] += np.column_stack([np.interp(s, along, v) for v in normals.T]) * shift[:, None]
        if i:
            p, w = p[::-1], w[::-1]
        arc = _stations(p[:, :2])
        if not LineString(p[:, :2]).is_simple or np.any(np.diff(arc) < 1e-6):
            raise ValueError('folded_fit')
        revision = dict(source_width_m=width, minimum_width_m=float(w.min()),
                        maximum_xy_change_m=float(abs(shift).max()), reason='same_level_buildings')
        fitted = dict(lane, centerline=p.tolist(), width_m=float(np.median(w)),
                      end_widths_m=[float(w[0]), float(w[-1])], source_corridor_revision=revision,
                      corridor_width_profile=np.column_stack((arc / arc[-1], w)).tolist())
        a, b = lane_edges(fitted)
        surface = shapely.make_valid(shapely.Polygon(np.vstack((a, b[::-1]))[:, :2]))
        if surface.intersection(walls).area > 1e-6:
            raise ValueError('residual_wall_overlap')
        result.append(fitted)
    return result, _wall_section(line, stations, widths * len(lanes), walls, width * len(lanes))


def _sweep_overlap(lane, walls, length, width):
    xy = LineString(np.asarray(lane['centerline'])[:, :2]).simplify(.01)
    if xy.distance(walls) >= np.hypot(length, width) / 2:
        return 0.
    return float(vehicle_sweep(xy.coords, length, width).intersection(walls).area)


def _connect(scene, proposals, records):
    from scripts.scene.propagate_source_corridor_ports import propagate

    fused = scene['fusion_map']
    before = {'fusion_map': {'lanes': fused['lanes']}}
    while proposals:
        candidate = [proposals.get(l['id'], l) for l in fused['lanes']]
        fitted, report = propagate(before, {'fusion_map': {'lanes': candidate}})
        failed = {s['lane_id'] for r in report['anchor_conflicts'] for s in r['sources']}
        failed.update(report['invalid_transition_sources'])
        for gap in report['increased_port_gaps'] + report['increased_width_steps']:
            failed.update((gap['before'], gap['after']))
        if not failed:
            fused['lanes'] = fitted['fusion_map']['lanes']
            return report['transition_updates']
        remove = {k for r in records if failed.intersection(r['lane_ids']) for k in r['lane_ids']} & proposals.keys()
        if not remove:
            remove = set(proposals)
        for r in records:
            if remove.intersection(r['lane_ids']):
                r.update(status='review', reason='connector_conflict')
                for key in ('minimum_pavement_width_m', 'fitted_vehicle_overlap_m2', 'vehicle_space'):
                    r.pop(key)
        proposals = {k: v for k, v in proposals.items() if k not in remove}
    return []


def assess_corridors(scene, config, stage='fusion_map'):
    buildings = scene.get('buildings', [])
    if not buildings:
        return {}
    coarse = config.get('coarse', {})
    nominal = coarse.get('default_lane_width_m', 3.2)
    length = coarse.get('vehicle_length_m', 4.8)
    width = coarse.get('vehicle_width_m', 2.2)
    height = coarse.get('vehicle_height_m', 2.2)
    volumes = BuildingVolumes([_solid(b) for b in buildings])
    sources = {r['id'].split(':')[-1]: r.get('tags', {}) for r in scene.get('roads', [])}
    groups = _groups(scene, stage)
    raw = _groups(scene, 'coarse_map')
    records, proposals = [], {}
    for edge, lanes in groups.items():
        lanes.sort(key=lambda l: l['edge_id'].startswith('-'))
        tags = sources.get(edge.split('#')[0], {})
        if not any(MOTOR_CLASSES.intersection(l['allowed_classes']) for l in lanes):
            continue
        levels = [dict(source_tags={**l.get('source_tags', {}), **tags}) for l in lanes]
        if any(passage_evidence(l) or open_deck_evidence(l) or
               l['source_tags'].get('bridge') not in (None, 'no') for l in levels):
            continue
        walls = shapely.union_all([volumes.obstacles(l['centerline'], max(l['width_m'], np.hypot(length, width)), height)
                                   for l in lanes])
        if walls.is_empty:
            continue
        overlap = sum(LineString(np.asarray(l['centerline'])[:, :2]).buffer(
            l['width_m']/2, cap_style='flat').intersection(walls).area for l in lanes)
        swept = sum(_sweep_overlap(l, walls, length, width) for l in lanes)
        if overlap < 1e-6 and swept < 1e-6:
            continue
        row = dict(edge_id=edge, lane_ids=[l['id'] for l in lanes], pavement_overlap_m2=float(overlap),
                   vehicle_overlap_m2=swept, status='review')
        records.append(row)
        reason = _review_reason(lanes, tags, nominal)
        if len(raw.get(edge, lanes)) != len(lanes):
            reason = 'source_transition'
        if reason or overlap < 1e-6:
            row['reason'] = reason or 'turn_clearance'
            continue
        if stage == 'coarse_map':
            row['status'] = 'check_after_ownership'
            continue
        try:
            fitted, section = _cross_sections(lanes, walls)
        except ValueError as error:
            row['reason'] = str(error)
            continue
        narrowest = min(l['source_corridor_revision']['minimum_width_m'] for l in fitted)
        sweep = sum(_sweep_overlap(l, walls, length, width) for l in fitted)
        row.update(status='fitted', wall_section=section, minimum_pavement_width_m=narrowest * len(lanes),
                   fitted_vehicle_overlap_m2=sweep,
                   vehicle_space='below_vehicle_width' if narrowest * len(lanes) < width else
                   'shared_width' if narrowest < width else 'check_turn' if sweep > 1e-6 else 'clear')
        proposals.update({l['id']: l for l in fitted})
    connected = _connect(scene, proposals, records) if proposals else []
    report = dict(vehicle_dimensions_m=dict(length=length, width=width, height=height),
                  sections=records, transitions=connected)
    scene[stage]['corridor_clearance'] = report
    return report
