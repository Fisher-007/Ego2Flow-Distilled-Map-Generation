"""Position shared sign poles relative to measured panel faces.

Solve translation along the mounting direction using pole radii and panel backs.
"""
from copy import deepcopy
import math


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(a):
    length = math.sqrt(dot(a, a))
    return [x/length for x in a]


def panel_front_extent(segment, panel):
    """Cylinder front extent over the panel's measured vertical span."""
    a = segment['from_local_xyz_m']
    b = segment['to_local_xyz_m']
    delta = [y-x for x, y in zip(a, b)]
    center = panel['center_local_xyz_m']
    up = unit(panel.get('up_xyz', [0., 0., 1.]))
    normal = unit(panel['front_normal_xyz'])
    first = dot([x-y for x, y in zip(a, center)], up)
    rate = dot(delta, up)
    ends = sorted(((-panel['height_m']/2-first)/rate,
                   (panel['height_m']/2-first)/rate))
    lo, hi = max(0., ends[0]), min(1., ends[1])
    if lo > hi:
        raise ValueError('Declared support does not span panel '+panel['id'])
    axis = unit(delta)
    radial = segment['diameter_m']/2*math.sqrt(max(0., 1-dot(normal, axis)**2))
    return max(dot([a[i]+t*delta[i]-center[i] for i in range(3)], normal)
               for t in (lo, hi)) + radial


def resolve_mounting(spec, all_specs):
    """Return pole segments and panel clearances accounting for pole radii."""
    segments = deepcopy(spec.get('support_segments', []))
    contract = spec.get('support_mounting')
    if contract is None:
        return segments, None
    direction = unit(contract['translation_direction_local_xyz'])
    by_id = {s['id']: s for s in all_specs}
    selected = next(s for s in segments if s['id'] == contract['segment_id'])
    constraints = []
    distance = 0.
    for reference in contract['panels']:
        panel = by_id[reference['source_id']]
        up = unit(panel.get('up_xyz', [0., 0., 1.]))
        if abs(dot(direction, up)) > 1e-6:
            raise ValueError('Mounting translation must preserve measured panel-height overlap')
        normal = unit(panel['front_normal_xyz'])
        retreat = -dot(direction, normal)
        if retreat <= 0:
            raise ValueError('Declared mounting direction must go behind each referenced panel')
        front = panel_front_extent(selected, panel)
        limit = -reference['back_depth_m']-contract['clearance_m']
        distance = max(distance, (front-limit)/retreat)
        constraints.append(dict(source_id=panel['id'], front_normal_xyz=normal,
            panel_back_depth_m=reference['back_depth_m'], front_limit_m=limit,
            before_front_extent_m=front))
    shift = [distance*x for x in direction]
    source = deepcopy(selected)
    for key in ('from_local_xyz_m', 'to_local_xyz_m'):
        selected[key] = [x+y for x, y in zip(selected[key], shift)]
    for row in constraints:
        row['after_front_extent_m'] = panel_front_extent(selected, by_id[row['source_id']])
        row['back_clearance_m'] = -row['panel_back_depth_m']-row['after_front_extent_m']
    return segments, dict(contract=contract, source_segment=source,
        resolved_segment=deepcopy(selected), translation_local_xyz_m=shift,
        translation_distance_m=distance, panels=constraints,
        scope='Minimum translation along the declared direction, preserving pole diameter/tilt and measured panels; actual source-view visibility requires independent review.')
