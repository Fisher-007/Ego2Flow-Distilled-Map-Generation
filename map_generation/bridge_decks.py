"""Resolve OSM bridge heights from their approaches in the fused road network."""
from collections import defaultdict

import numpy as np
import shapely


def _bridge(lane):
    return (lane.get('source') == 'osm_sumo' and
            lane.get('source_tags', {}).get('bridge') not in (None, 'no', 'false', '0'))


def _unsupported_upper_deck(plan):
    if plan.get('preserve_source_height') or 'Terrain beyond the abutment' not in plan.get('bank_sources', ()):
        return False
    layer = str(plan.get('source_tags', {}).get('layer', '')).strip().lstrip('+')
    return layer.isdecimal() and int(layer) > 1


def _upper_deck_question(plan):
    return dict(osm_way=plan['osm_way'], lane_ids=plan['lane_ids'],
                reason='Verify the upper deck against its connected approaches or a same-level survey',
                crossing_lane_ids=plan['crossing_lane_ids'], source_tags=plan['source_tags'],
                bank_sources=plan['bank_sources'], provisional_banks=plan['bank_anchors_station_z_m'])


def _registered_plans(decks):
    held = [p for p in decks['profiles'] if _unsupported_upper_deck(p)]
    if not held:
        return decks
    result = dict(decks, profiles=[p for p in decks['profiles'] if not _unsupported_upper_deck(p)],
                  review=decks['review'] + [_upper_deck_question(p) for p in held])
    if 'mutable_height_lane_ids' in decks:
        excluded = {k for p in held for k in p['mutable_height_lane_ids']}
        result['mutable_height_lane_ids'] = sorted(set(decks['mutable_height_lane_ids']) - excluded)
    return result


def _approaches(members, lanes, neighbors, center, axis, limits, width, length):
    name = members[0]['source_tags'].get('name')
    layer = str(members[0]['source_tags'].get('layer', '1'))
    normal = np.array([-axis[1], axis[0]])
    seen = {lane['id'] for lane in members}
    pending = sorted(seen)
    while pending:
        key = pending.pop()
        for other in sorted(neighbors[key] - seen):
            seen.add(other)
            lane = lanes[other]
            tags = lane.get('source_tags', {})
            if (lane.get('source') != 'osm_sumo' or _bridge(lane)
                    or str(tags.get('layer', '0')) not in ('0', layer)
                    or tags.get('tunnel') not in (None, 'no', 'false', '0')
                    or (name and tags.get('name', name) != name)):
                continue
            points = np.asarray(lane['centerline'])
            offset = points[:, :2] - center
            stations = offset @ axis
            direction = points[-1, :2] - points[0, :2]
            if abs(direction @ axis) < .85 * np.linalg.norm(direction):
                continue
            near = ((stations >= limits[0] - length) & (stations <= limits[1] + length)
                    & (abs(offset @ normal) <= width + 2.))
            if not near.any():
                continue
            pending.append(other)
            yield lane, stations[near], points[near, 2]


def _junction_turns(approaches, lanes, neighbors, center, axis, lo, hi, width, length):
    normal = np.array([-axis[1], axis[0]])
    seen = {lane['id'] for lane, _, _ in approaches}
    pending = sorted(seen)
    while pending:
        for key in sorted(neighbors[pending.pop()] - seen):
            seen.add(key)
            lane = lanes[key]
            if (not lane.get('internal') or lane.get('source') != 'osm_sumo'
                    or lane.get('source_tags', {}).get('tunnel') not in (None, 'no', 'false', '0')
                    or _bridge(lane) or _fixed_height(lane)):
                continue
            points = np.asarray(lane['centerline'])
            offset = points[:, :2] - center
            s = offset @ axis
            near = ((s > lo-length) & (s < hi+length) & (abs(offset @ normal) < width+2.))
            if near.any():
                pending.append(key)
                yield lane, s[near], points[near, 2]


def _profile(key, members, lanes, neighbors, terrain, approach_m):
    points = np.concatenate([lane['centerline'] for lane in members])
    center = points[:, :2].mean(0)
    line = np.asarray(members[0]['centerline'], dtype=float)
    direction = line[-1, :2] - line[0, :2]
    if np.linalg.norm(direction) < .01:
        raise ValueError('Check the bridge alignment')
    axis = direction / np.linalg.norm(direction)
    normal = np.array([-axis[1], axis[0]])
    stations = (points[:, :2] - center) @ axis
    lo, hi = float(stations.min()), float(stations.max())
    width = float(abs((points[:, :2] - center) @ normal).max() + max(l['width_m'] for l in members)/2)
    approaches = list(_approaches(members, lanes, neighbors, center, axis, (lo, hi), width, approach_m))
    banks, sources = [], []
    supports = [np.column_stack((s, z)) for lane, s, z in approaches if not lane.get('internal')]
    samples = np.vstack(supports) if supports else np.empty((0, 2))
    for lower, upper in ((lo-approach_m, lo-3.), (hi+3., hi+approach_m)):
        bank = samples[(samples[:, 0] >= lower) & (samples[:, 0] <= upper)]
        source = 'Connected approach road'
        if len(bank) < 3:
            offset = terrain[:, :2] - center
            station = offset @ axis
            mask = (station >= lower) & (station <= upper) & (abs(offset @ normal) < width)
            bank = np.column_stack((station[mask], terrain[mask, 2]))
            source = 'Terrain beyond the abutment'
        if len(bank) < 3:
            raise ValueError('Missing bank observations')
        banks.append(np.median(bank, axis=0).tolist())
        sources.append(source)
    grade = (banks[1][1]-banks[0][1])/(banks[1][0]-banks[0][0])
    if abs(grade) > .12:
        raise ValueError('Review steep bridge approaches')
    turns = list(_junction_turns(approaches, lanes, neighbors, center, axis, lo, hi, width, approach_m))
    approaches.extend(turns)
    junctions = [s for lane, s, _ in approaches if lane.get('internal')]
    plateau = [0., 0.]
    if junctions:
        stations = np.concatenate(junctions)
        plateau = np.clip([lo-stations.min(), stations.max()-hi], 0., approach_m*2/3).tolist()
    selected = {l['id'] for l, _, _ in approaches if not _fixed_height(l)}
    selected.update(l['id'] for l in members)
    anchors = []
    for lane_id in sorted(selected):
        lane = lanes[lane_id]
        for adjoining in sorted(neighbors[lane_id] - selected):
            end = -1 if adjoining in lane.get('successors', ()) else 0
            xy = lane['centerline'][end][:2]
            station = (np.asarray(xy) - center) @ axis
            distance = max(lo-station, station-hi)
            if distance < approach_m:
                lateral = abs((np.asarray(xy) - center) @ normal)
                blend = lateral-width if lateral > width else distance
                anchors.append(dict(xy_m=xy, preserve_radius_m=0., blend_m=max(.1, min(blend, 6.))))
    return dict(osm_way=key, lane_ids=[l['id'] for l in members], mutable_height_lane_ids=sorted(selected),
                approach_lane_ids=sorted(l['id'] for l, _, _ in approaches),
                fixed_connection_heights=anchors, junction_extent_m=plateau,
                center_xy_m=center.tolist(), axis_xy=axis.tolist(), station_range_m=[lo, hi],
                half_width_m=width, approach_blend_m=approach_m, bank_anchors_station_z_m=banks,
                bank_sources=sources, grade=grade, intercept_z_m=banks[0][1]-grade*banks[0][0],
                source_tags=members[0]['source_tags'], scope='Shared deck inferred from two banks')


def profiles(scene, approach_m=18., *, review=None):
    lanes = {l['id']: l for l in scene['fusion_map']['lanes']}
    groups = defaultdict(list)
    for lane in lanes.values():
        if _bridge(lane):
            groups[lane['edge_id'].lstrip('-').split('#')[0]].append(lane)
    if not groups:
        return []
    neighbors = defaultdict(set)
    for key, lane in lanes.items():
        for target in lane.get('successors', ()):
            if target in lanes:
                neighbors[key].add(target)
                neighbors[target].add(key)
    terrain = np.asarray(scene.get('terrain', {}).get('vertices', []), dtype=float).reshape(-1, 3)
    lines = [shapely.LineString(np.asarray(lane['centerline'])[:, :2]) for lane in lanes.values()]
    tree = shapely.STRtree(lines)
    keys = list(lanes)
    indices = {key: i for i, key in enumerate(keys)}
    result = []
    for key, members in groups.items():
        try:
            if all(_fixed_height(lane) for lane in members):
                plan = dict(osm_way=key, lane_ids=[l['id'] for l in members],
                            approach_lane_ids=[], preserve_source_height=True)
            else:
                plan = _profile(key, members, lanes, neighbors, terrain, approach_m)
                if any(_fixed_height(lane) for lane in members):
                    plan['preserve_source_height'] = True
            crossings = {keys[i] for member in members
                         for i in tree.query(lines[indices[member['id']]], predicate='crosses')}
            plan['crossing_lane_ids'] = sorted(crossings.difference(plan['lane_ids'], plan['approach_lane_ids']))
            if _unsupported_upper_deck(plan):
                issue = _upper_deck_question(plan)
                if review is None:
                    raise ValueError(issue['reason'])
                review.append(issue)
                continue
            result.append(plan)
        except ValueError as exc:
            if review is None:
                raise ValueError(f'{key}: {exc}') from exc
            review.append(dict(osm_way=key, lane_ids=[l['id'] for l in members], reason=str(exc)))
    return result


def _fixed_height(lane):
    return (lane.get('height_source') in ('observed', 'surveyed', 'source_measured')
            or 'ele' in lane.get('source_tags', {})
            or lane.get('height_source', '').startswith('Source-supported upper bridge'))


def deck_conditions(scene):
    fused = scene['fusion_map']
    if 'bridge_decks' in fused:
        return _registered_plans(fused['bridge_decks'])
    review = []
    plans = profiles(scene, review=review)
    return dict(kind='bridge_decks', profiles=plans, review=review)


def resolve_bridge_decks(scene):
    fused = scene['fusion_map']
    if 'bridge_decks' in fused:
        fused['bridge_decks'] = deck_conditions(scene)
        return fused['bridge_decks']
    decks = deck_conditions(scene)
    if not decks['profiles'] and not decks['review']:
        return decks
    lanes = {l['id']: l for l in fused['lanes']}
    changed = set()
    for plan in decks['profiles']:
        if plan.get('preserve_source_height'):
            continue
        for key in plan['mutable_height_lane_ids']:
            lane = lanes[key]
            for field in ('centerline', 'left_boundary', 'right_boundary'):
                if not lane.get(field):
                    continue
                vertices = np.asarray(lane[field])
                revised = adjust(vertices, [plan])
                if np.any(abs(revised[:, 2] - vertices[:, 2]) > 1e-8):
                    lane[field] = revised.tolist()
                    changed.add(key)
    decks['mutable_height_lane_ids'] = sorted(changed)
    fused['bridge_decks'] = decks
    return decks


def bridge_sections(scene, pavement, bounds, band, tolerance, decks=None):
    lanes = {lane['id']: lane for lane in scene['fusion_map']['lanes']}
    decks = _registered_plans(scene['fusion_map'].get('bridge_decks') or decks or deck_conditions(scene))
    sections = []
    pending = [dict(issue, approach_lane_ids=[], preserve_source_height=True)
               for issue in decks['review'] if 'provisional_banks' in issue]
    for plan in decks['profiles'] + pending:
        for key in plan['lane_ids'] + plan.get('approach_lane_ids', []):
            lane = lanes.get(key)
            approach = key not in plan['lane_ids']
            section_id = ('bridge_approach/'+plan['osm_way']+'/' if approach else 'bridge/')+key
            if not lane:
                sections.append(dict(id=section_id, passed=False, reason='Missing bridge lane'))
                continue
            path = shapely.LineString(lane['centerline'])
            count = max(3, int(np.ceil(path.length)))
            stations = (np.arange(count)+.5)/count * path.length
            pts = shapely.line_interpolate_point(path, stations)
            inside = shapely.covers(bounds, pts)
            xyz = shapely.get_coordinates(pts[inside], include_z=True)
            stations = stations[inside]
            if approach:
                weight, _ = weights(xyz[:, :2], plan)
                xyz = xyz[weight > 0]
                stations = stations[weight > 0]
            if not len(xyz):
                continue
            fixed = approach or plan.get('preserve_source_height') or _fixed_height(lane)
            reference = xyz if fixed else adjust(xyz, [plan])
            expected = reference[:, 2]
            heights = pavement.heights(xyz[:, :2], expected, band, top=True)
            error = np.maximum(abs(heights-expected), abs(xyz[:, 2]-expected))
            samples = np.unique([0, len(xyz)//2, len(xyz)-1])
            motor = {'all','passenger','bus','delivery','truck','taxi','motorcycle'}
            classes = lane.get('allowed_classes', [])
            driving = not classes or bool(motor.intersection(classes))
            lane_type = 'Driving' if not classes or 'passenger' in classes else 'Restricted'
            sections.append(dict(id=section_id, osm_way=plan['osm_way'], passed=bool(np.all(error <= tolerance)),
                                 sample_count=len(xyz), tolerance_m=tolerance,
                                 missing_samples=int((~np.isfinite(heights)).sum()),
                                 max_deviation_m=float(error.max()) if np.isfinite(error).all() else None,
                                 driving=driving, source_lane_id=key, source_stations_m=stations[samples].tolist(),
                                 navigation_lane_type=lane_type if driving else None,
                                 profile_xy_m=xyz[samples, :2].tolist(), surface_z_m=expected[samples].tolist()))
    for issue in decks['review']:
        if any(key in lanes and bounds.intersects(shapely.LineString(lanes[key]['centerline']))
               for key in issue['lane_ids']):
            sections.append(dict(id='bridge/'+issue['osm_way'], passed=False, reason=issue['reason']))
    return sections


def weights(xy, profile):
    offset=np.asarray(xy)-profile['center_xy_m'];axis=np.array(profile['axis_xy'])
    station=offset@axis;lateral=abs(offset@np.array([-axis[1],axis[0]]));lo,hi=profile['station_range_m']
    distance=np.maximum(np.maximum(lo-station,station-hi),0)
    start,end=profile.get('junction_extent_m',(0.,0.))
    extent=np.where(station<lo,start,end)
    u=np.clip((distance-extent)/(profile['approach_blend_m']-extent),0,1)
    w=(1-3*u*u+2*u*u*u)*np.clip((profile['half_width_m']+2-lateral)/2,0,1)
    for anchor in profile.get('fixed_connection_heights',[]):
        distance=np.linalg.norm(np.asarray(xy)-anchor['xy_m'],axis=1)
        t=np.clip((distance-anchor['preserve_radius_m'])/anchor['blend_m'],0,1)
        w*=t*t*(3-2*t)
    return w,station


def adjust(vertices, plans):
    v=np.array(vertices,dtype=float)
    for plan in plans:
        if plan.get('preserve_source_height'):
            continue
        w,s=weights(v[:,:2],plan)
        if 'station_z_samples' in plan:
            samples=np.asarray(plan['station_z_samples']);target=np.interp(s,samples[:,0],samples[:,1])
        else:target=plan['intercept_z_m']+plan['grade']*s
        v[:,2]+=w*(target-v[:,2])
    return v


def shared_road_profiles(scene, way_ids, approach_m=3.):
    result=[]
    for way in way_ids:
        members=[l for l in scene['fusion_map']['lanes'] if l['source']=='osm_sumo'
                 and l.get('edge_id','').lstrip('-').split('#')[0]==str(way)]
        if len(members)<2:raise ValueError('Shared roadway needs adjacent source lanes: '+str(way))
        layers={str(l.get('source_tags',{}).get('layer','0')) for l in members}
        if len(layers)!=1 or any(l.get('source_tags',{}).get('bridge') not in (None,'no','false','0') for l in members):
            raise ValueError('Review separate-level or bridge surfaces independently')
        points=np.concatenate([l['centerline'] for l in members]);center=points[:,:2].mean(0)
        line=np.asarray(members[0]['centerline']);axis=line[-1,:2]-line[0,:2];axis/=np.linalg.norm(axis)
        normal=np.array([-axis[1],axis[0]]);s=(points[:,:2]-center)@axis;n=(points[:,:2]-center)@normal
        for lane in members:
            path=np.asarray(lane['centerline']);lateral=(path[:,:2]-center)@normal
            if np.ptp(lateral)>1.:raise ValueError('Curved roadway requires an arc-length profile, not this straight-section repair')
        lo,hi=float(s.min()),float(s.max());stations=np.linspace(lo,hi,max(2,int(np.ceil(hi-lo)) + 1))
        heights=[]
        for lane in members:
            path=np.asarray(lane['centerline']);st=(path[:,:2]-center)@axis;order=np.argsort(st)
            heights.append(np.interp(stations,st[order],path[order,2]))
        result.append({'osm_way':str(way),'lane_ids':[l['id'] for l in members],
            'center_xy_m':center.tolist(),'axis_xy':axis.tolist(),'station_range_m':[lo,hi],
            'half_width_m':float(abs(n).max()+max(l['width_m'] for l in members)/2),
            'approach_blend_m':approach_m,'station_z_samples':np.c_[stations,np.mean(heights,axis=0)].tolist(),
            'scope':'Reviewed same-level straight OSM roadway: shared inferred cross-section height across opposite lanes, with a short approach blend. Source XY/permissions retained.'})
    return result


def connected_bridge_profile(scene, bridge, approach_m=65.):
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    axis = np.asarray(bridge['axis_xy']); center = np.asarray(bridge['center_xy_m'])
    normal = np.array([-axis[1], axis[0]])
    lo, hi = bridge['station_range_m']; begin = lo - approach_m
    stations = np.arange(begin, hi + .5, .5)
    samples = []
    for lane in scene['fusion_map']['lanes']:
        if lane['source'] != 'osm_sumo' or lane.get('source_tags', {}).get('name') != bridge['source_tags'].get('name'):
            continue
        points = np.asarray(lane['centerline']); direction = points[-1, :2]-points[0, :2]
        if np.linalg.norm(direction) < .1 or abs(direction @ axis)/np.linalg.norm(direction) < .97:
            continue
        s = (points[:, :2]-center) @ axis
        if np.max(abs((points[:, :2]-center) @ normal)) > bridge['half_width_m']+3:
            continue
        order = np.argsort(s); z = np.interp(stations, s[order], points[order, 2])
        z[(stations < s.min()) | (stations > s.max())] = np.nan
        samples.append(z)
    values = np.asarray(samples); count = np.isfinite(values).sum(axis=0)
    known = count > 0
    z = np.nansum(values[:, known], axis=0)/count[known]
    target = PchipInterpolator(stations[known], z, extrapolate=True)(stations)
    target = gaussian_filter1d(target, 2, mode='nearest')
    deck = bridge['intercept_z_m'] + bridge['grade']*stations
    mix = np.clip((stations-(lo-8))/8, 0, 1); mix = mix*mix*(3-2*mix)
    target = target*(1-mix)+deck*mix
    lanes={lane['id']:lane for lane in scene['fusion_map']['lanes']};anchors=[]
    for key,lane in lanes.items():
        for next_key in lane['successors']:
            if next_key not in lanes:continue
            following=lanes[next_key]
            if (lane['source']=='osm_sumo')==(following['source']=='osm_sumo'):continue
            coarse=lane if lane['source']=='osm_sumo' else following
            point=np.asarray(lane['centerline'][-1]);next_point=np.asarray(following['centerline'][0])
            if np.linalg.norm(point[:2]-next_point[:2])>.1:continue
            anchors.append({'from':key,'to':next_key,'xy_m':point[:2].tolist(),
                'source_z_m':float(point[2]),'preserve_radius_m':max(4.,coarse['width_m']),
                'blend_m':8.,'scope':'Retain the existing coarse/fine connection height and its lane-width neighborhood while blending the inferred coarse profile.'})
    return dict(bridge, station_range_m=[float(begin), float(hi)],
                half_width_m=bridge['half_width_m']+7, approach_blend_m=6., junction_extent_m=[0., 0.],
                fixed_connection_heights=anchors,
                station_z_samples=np.c_[stations, target].tolist(),
                scope='Estimated cross section from road centerlines at the same level, with the bridge deck profile fixed.')
