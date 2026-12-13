"""Position shared sign poles relative to measured panel faces."""
from copy import deepcopy
import math


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(a):
    length = math.sqrt(dot(a, a))
    return [x/length for x in a]


def segment_extent(segment, panel, *, footprint=False):
    a = segment['from_local_xyz_m']
    delta = [y-x for x, y in zip(a, segment['to_local_xyz_m'])]
    rel = [x-y for x, y in zip(a, panel['center_local_xyz_m'])]
    up = unit(panel.get('up_xyz', [0., 0., 1.]))
    normal = unit(panel['front_normal_xyz'])
    axis = unit(delta)
    radius = segment['diameter_m']/2
    def radial(direction):
        return radius*math.sqrt(max(0., 1-dot(direction, axis)**2))
    spans = [(up, panel['height_m']/2)]
    if footprint and 'width_m' in panel:
        tangent = panel.get('tangent_xyz') or [up[1]*normal[2]-up[2]*normal[1],
            up[2]*normal[0]-up[0]*normal[2], up[0]*normal[1]-up[1]*normal[0]]
        spans.append((unit(tangent), panel['width_m']/2))
    lo, hi = 0., 1.
    for direction, half in spans:
        start, rate = dot(rel, direction), dot(delta, direction)
        if footprint:
            half += radial(direction)
        if abs(rate) < 1e-10:
            if abs(start) > half:
                return None
        else:
            left, right = sorted(((-half-start)/rate, (half-start)/rate))
            lo, hi = max(lo, left), min(hi, right)
    if lo > hi:
        return None
    ends = [dot(rel, normal)+t*dot(delta, normal) for t in (lo, hi)]
    return min(ends)-radial(normal), max(ends)+radial(normal)


def panel_front_extent(segment, panel):
    extent = segment_extent(segment, panel)
    if extent is None:
        raise ValueError('Declared support does not span panel '+panel['id'])
    return extent[1]


def joined(first, second):
    def touches(a, b):
        start = b['from_local_xyz_m']
        delta = [y-x for x,y in zip(start,b['to_local_xyz_m'])]
        length = math.sqrt(dot(delta,delta))
        axis = unit(delta)
        other_axis = unit([y-x for x,y in zip(a['from_local_xyz_m'],a['to_local_xyz_m'])])
        radius = a['diameter_m']/2
        cap = radius*math.sqrt(max(0.,1-dot(axis,other_axis)**2))+.001
        for end in (a['from_local_xyz_m'],a['to_local_xyz_m']):
            rel = [x-y for x,y in zip(end,start)]
            along = dot(rel,axis)
            if not -cap <= along <= length+cap:
                continue
            radial = [x-along*y for x,y in zip(rel,axis)]
            gap = math.sqrt(dot(radial,radial))
            if gap <= b['diameter_m']/2 + .001:
                return True
            reach = radius*math.sqrt(max(0.,1-dot(unit(radial),other_axis)**2))
            if gap <= b['diameter_m']/2+reach+.001:
                return True
        return False
    return touches(first, second) or touches(second, first)


def assembly(segments, root):
    by_id = {s['id']:s for s in segments}
    connected, pending = {root}, [root]
    while pending:
        member = by_id[pending.pop()]
        for key, other in by_id.items():
            if key not in connected and joined(member,other):
                connected.add(key)
                pending.append(key)
    return connected


def panel_attachments(contract, segments, panels):
    by_id = {s['id']:s for s in segments}
    mast = by_id[contract['segment_id']]
    reference = contract.get('axis_reference')
    if reference:
        axis = unit([y-x for x,y in zip(mast['from_local_xyz_m'],mast['to_local_xyz_m'])])
        observed = unit(reference['direction_local_xyz'])
        angle = math.degrees(math.acos(min(1.,abs(dot(axis,observed)))))
        if not reference.get('evidence') or angle > reference['tolerance_deg']:
            raise ValueError(f"{mast['id']}: support axis differs from the source by {angle:.2f} degrees")
    connected = assembly(segments, contract['segment_id'])
    rows = []
    for ref in contract['panels']:
        panel = panels[ref['source_id']]
        member = ref.get('bracket_segment_id',contract['segment_id'])
        if member not in connected:
            raise ValueError(f"{panel['id']}: support {member} is disconnected from the mast")
        pole = segment_extent(mast,panel,footprint=True)
        if pole is not None and pole[1] > -ref['back_depth_m']+.001:
            raise ValueError(f"{panel['id']}: mast intersects the panel backing")
        extent = segment_extent(by_id[member], panel, footprint=True)
        if extent is None:
            raise ValueError(f"{panel['id']}: support {member} misses the panel footprint")
        gap = -ref['back_depth_m']-extent[1]
        if gap < -.001 or gap > .04 + .001:
            raise ValueError(f"{panel['id']}: {gap:.3f} m from panel back to {member}; refit the support or specify a connected bracket")
        rows.append(dict(source_id=panel['id'], member=member, attachment_gap_m=gap))
    return rows


def resolve_mounting(spec, all_specs):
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
    connected = assembly(segments, selected['id'])
    for member in segments:
        if member['id'] in connected:
            for key in ('from_local_xyz_m', 'to_local_xyz_m'):
                member[key] = [x+y for x, y in zip(member[key], shift)]
    attachments = panel_attachments(contract, segments, by_id)
    for row in constraints:
        row['after_front_extent_m'] = panel_front_extent(selected, by_id[row['source_id']])
        row['back_clearance_m'] = -row['panel_back_depth_m']-row['after_front_extent_m']
    return segments, dict(contract=contract, source_segment=source,
        resolved_segment=deepcopy(selected), translation_local_xyz_m=shift,
        translation_distance_m=distance, panels=constraints, attachments=attachments,
        scope='Minimum shift along the specified axis with pole diameter, tilt, and sign panels fixed. Check visibility in source views.')

def measured_attachments(contract, segments, panels, source_segments=()):
    if source_segments:
        root = contract['segment_id']
        separated = assembly(source_segments,root) - assembly(segments,root)
        if separated:
            raise ValueError('Disconnected source support members: '+', '.join(sorted(separated)))
    measured = dict(contract,panels=[dict(ref,back_depth_m=panels[ref['source_id']].get('back_depth_m',ref['back_depth_m']))
                                    for ref in contract['panels']])
    return panel_attachments(measured,segments,panels)


def mounting_contracts(conditions):
    objects = (r.get('native_construction') or {} for r in conditions.get('native_objects',[])
               if r.get('choice') in ('retain','enhance'))
    return {s['id']:s['support_mounting'] for obj in objects if obj.get('kind')=='source_sign_face'
            for s in [obj['settings']] if s.get('support_mounting')}


def verify_mounting_report(contracts, report, revision, level):
    if (report.get('map','').rsplit('/',1)[-1] != level.rsplit('/',1)[-1] or
            report.get('revision') != revision or not report.get('passed') or report.get('editor_returncode') != 0):
        raise ValueError('Verify the connected sign assembly after reopening the current native map')
    for owner,contract in contracts.items():
        measured_attachments(contract,report['support_members'][owner],report['panels'])
