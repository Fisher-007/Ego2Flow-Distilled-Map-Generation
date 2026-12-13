"""Road-edge profiles in the local ENU frame."""
import numpy as np
import shapely


CURB_TOE_DEPTH_M = .05


def curb_band_rise(offsets, heights):
    inner, edge, outer = offsets
    z_inner, z_edge, z_outer = heights
    if edge - inner <= .05 or outer <= edge or any(z is None for z in heights):
        return None
    slope = (z_edge - z_inner) / (edge - inner)
    return float(z_outer - z_edge - slope * (outer - edge))


def surveyed_face_transect(survey):
    middle, outer = survey['source_bands'][1:]
    road_xy, verge_xy = np.asarray(middle['xy']), np.asarray(outer['xy'])
    if 'source_face_axis' in survey:
        axis = survey['source_face_axis']
        origin, direction = np.asarray(axis['origin_xy']), np.asarray(axis['outward_xy'])
    else:
        direction = verge_xy - road_xy
    length = np.linalg.norm(direction)
    if not length > 0:
        raise ValueError('A measured curb face needs an outward transverse direction')
    outward = direction / length
    if 'source_face_axis' not in survey:
        origin = road_xy - middle['across_m'] * outward
    lo, hi = survey['source_face_interval_m']
    road_offset = float((road_xy - origin) @ outward)
    verge_offset = float((verge_xy - origin) @ outward)
    if not (road_offset <= lo < hi <= verge_offset and survey['source_face_rise_m'] > 0):
        raise ValueError('Measured curb face must rise between the road and outer survey bands')
    return origin, outward


def lane_edges(lane):
    center = np.asarray(lane['centerline'], dtype=float)
    if lane.get('left_boundary') and lane.get('right_boundary'):
        return [np.asarray(lane[side + '_boundary'], dtype=float) for side in ('left', 'right')]
    keep = np.r_[True, np.linalg.norm(np.diff(center[:, :2], axis=0), axis=1) > 1e-8]
    center = center[keep]
    if len(center) < 2:
        return [], []
    diffs = np.diff(center[:, :2], axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    normal = np.column_stack((-diffs[:, 1], diffs[:, 0])) / distances[:, None]
    middle = normal[:-1] + normal[1:]
    scale = 1 + np.sum(normal[:-1] * normal[1:], axis=1)
    middle /= np.maximum(scale[:, None], .25)
    direction = np.vstack((normal[0], middle, normal[-1]))
    stations = np.r_[0., distances.cumsum()]
    if 'corridor_width_profile' in lane:
        half = np.interp(stations / stations[-1], *np.asarray(lane['corridor_width_profile']).T) * .5
    else:
        widths = lane.get('end_widths_m') or [lane['width_m'], lane['width_m']]
        half = np.interp(stations, [0., stations[-1]], widths) * .5
    return [np.column_stack((center[:, :2] + sign * half[:, None] * direction, center[:, 2]))
            for sign in (1., -1.)]


def tagged_profile(lane, side):
    tags = lane.get('source_tags', {})
    way_side = side
    if str(lane.get('source_edge_id', lane.get('edge_id', ''))).startswith('-'):
        way_side = 'right' if side == 'left' else 'left'
    kerb = tags.get('kerb:' + way_side, tags.get('kerb'))
    if kerb in ('flush', 'lowered', 'no'):
        return 'flush', 'kerb=' + kerb
    if kerb in ('raised', 'yes'):
        return 'raised', 'kerb=' + kerb
    foot = tags.get('sidewalk:' + way_side, tags.get('sidewalk:both', tags.get('sidewalk')))
    if foot in ('yes', 'both', way_side):
        return 'raised', 'sidewalk=' + foot
    return 'unknown', None


def margin_shape_and_grade(region):
    shape = shapely.Polygon(region['polygon_xy_m'], region.get('holes_xy_m', []))
    grade = (shapely.LineString(region['reference_line_xyz_m']) if 'reference_line_xyz_m' in region
             else float(region['reference_z_m']))
    return shape, grade


def surveyed_paved_margins(regions):
    return [(region, margin_shape_and_grade(region)) for region in regions
            if region.get('inside_surface') in ('parking', 'paved_margin') and region.get('evidence')
            and region.get('source_lane_ids') and region.get('side') in ('left', 'right')]


def paved_margin_regions(strips, regions):
    by_id = {r['id']: r for r in regions}
    result = {}
    for strip in strips:
        key = strip.get('paved_margin_region_id')
        if key is None:
            continue
        region = by_id.get(key)
        if not region or not region.get('evidence') or not strip.get('evidence') or not strip.get('source_lane_ids'):
            raise ValueError('Link the observed curb, source lane and measured pavement region: ' + strip['id'])
        if strip.get('inside_surface') not in ('parking', 'paved_margin'):
            raise ValueError('Identify the surface between the travel lane and curb: ' + strip['id'])
        result[strip['id']] = margin_shape_and_grade(region)
    return result


def margin_grade_at(grade, points):
    if isinstance(grade, shapely.LineString):
        stations = shapely.line_locate_point(grade, points)
        return shapely.get_z(shapely.line_interpolate_point(grade, stations))
    return grade


def _stations(line, step):
    count = max(1, int(np.ceil(line.length / step)))
    return (np.arange(count) + .5) * line.length / count


def roadside_inventory(lanes, domains, bounds, step_m=3.):
    shapes = list(domains.values())
    owners = list(domains)
    by_id = {lane['id']:lane for lane in lanes}
    centerlines = {key:shapely.LineString(by_id[key]['centerline']) for key in owners}
    tree = shapely.STRtree(shapes)
    rows = []
    for lane in lanes:
        if lane['id'] not in domains or lane.get('internal') or lane.get('is_intersection'):
            continue
        left, right = lane_edges(lane)
        for side, coords in [('left', left), ('right', right)]:
            if len(coords) < 2 or lane.get(side + '_neighbor') in domains:
                continue
            line = shapely.LineString(coords)
            if not line.length:
                continue
            stations = _stations(line, step_m)
            outer = cross_section_xy(line, stations, side, .18)[:, 2, :]
            points = shapely.points(outer)
            external = shapely.covers(bounds, points)
            edge_heights = shapely.get_z(shapely.line_interpolate_point(line,stations))
            samples, matches = tree.query(points, predicate='intersects')
            for i,j in zip(samples, matches):
                key = owners[j]
                if key == lane['id']:
                    continue
                other = centerlines[key]
                same_layer = (lane.get('source_tags',{}).get('layer','0') ==
                              by_id[key].get('source_tags',{}).get('layer','0'))
                if same_layer and abs(other.interpolate(other.project(points[i])).z-edge_heights[i]) < 1.:
                    external[i] = False
            kind, evidence = tagged_profile(lane, side)
            groups = np.split(np.flatnonzero(external), np.flatnonzero(np.diff(np.flatnonzero(external)) != 1) + 1)
            half_step = line.length / (2 * len(stations))
            for group in groups:
                if not len(group):
                    continue
                lo = max(0., float(stations[group[0]] - half_step))
                hi = min(line.length, float(stations[group[-1]] + half_step))
                rows.append(dict(lane_id=lane['id'], side=side, station_m=[lo, hi],
                                 kind=kind, evidence=evidence, length_m=hi-lo))
    return rows


def cross_section_xy(line, stations, side, distance):
    before = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(0., stations - .025)))
    after = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(line.length, stations + .025)))
    tangent = after - before
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) * (1 if side == 'left' else -1)
    center = shapely.get_coordinates(shapely.line_interpolate_point(line, stations))
    return center[:, None, :] + np.array([-2., -1., 1.])[None, :, None] * distance * normal[:, None, :]


def ramp_intervals(strip, line):
    ramps = []
    for ramp in strip.get('ramps', []):
        center = (line.project(shapely.Point(ramp['center_local_xy_m'])) if 'center_local_xy_m' in ramp
                  else float(ramp['center_station_m']))
        flat, transition = ramp['flush_half_length_m'], ramp['transition_m']
        if flat < 0 or transition <= 0:
            raise ValueError('Curb ramp requires a positive transition length')
        ramps.append((center, flat, transition))
    return ramps


def profile_rise(strip, stations, ramps, offset):
    profile = strip.get('curb_height_profile_m')
    if profile:
        distance, rise = np.asarray(profile, dtype=float).T
        if not np.isfinite(profile).all() or np.any(np.diff(distance) <= 0) or np.any(rise < 0):
            raise ValueError('Measured curb rises need increasing stations and nonnegative heights: ' + strip['id'])
        height = np.interp(stations, distance, rise)
    else:
        height = np.full(np.shape(stations), float(strip['curb_height_m']))
    edge = height
    for center, flat, transition in ramps:
        edge = np.minimum(edge, height * np.clip((abs(stations-center)-flat)/transition, 0., 1.))
    return edge + (height-edge) * offset / strip['width_m']


def opening_intervals(strip,line):
    intervals = []
    for opening in strip.get('face_openings',[]):
        if 'start_local_xy_m' in opening:
            start,end = sorted(line.project(shapely.Point(opening[k+'_local_xy_m'])) for k in ('start','end'))
        else:
            start,end = opening['station_start_m'],opening['station_end_m']
        sill,height,recess = (float(opening[k]) for k in ('base_clearance_m','opening_height_m','recess_m'))
        if not (opening.get('evidence') and 0<=start<end<=line.length+1e-7 and sill>=0 and
                height>0 and 0<recess<strip['width_m']):
            raise ValueError('Supply the source extent and dimensions of the curb opening: '+strip['id'])
        intervals.append((start,end,sill,height,recess))
    return intervals


def joined_strip(strip):
    core = np.asarray(strip['polyline_local_xyz_m'],dtype=float)
    paths = {}
    for side,join in strip.get('end_joins',{}).items():
        if side not in ('start','end') or not join.get('evidence'):
            raise ValueError('Name the side and source of each sidewalk end connection')
        if join.get('path_local_xyz_m'):
            path = np.asarray(join['path_local_xyz_m'],dtype=float).copy()
            endpoint = core[0 if side=='start' else -1]
            if len(path)<2 or np.linalg.norm(path[0,:2]-endpoint[:2])>.02:
                raise ValueError('The sidewalk continuation must begin at the original curb endpoint: '+strip['id'])
            path[0] = endpoint
            paths[side] = path
        if 'receiving_top_z_m' in join:
            if side not in paths or not 0 < join.get('transition_m',0) <= shapely.LineString(paths[side]).length:
                raise ValueError('Fit the receiving sidewalk height within its supported continuation')
    prefix = paths['start'][:0:-1] if 'start' in paths else core[:0]
    suffix = paths['end'][1:] if 'end' in paths else core[:0]
    offset = shapely.LineString(paths['start']).length if len(prefix) else 0.
    ramps = [dict(r,center_station_m=r['center_station_m']+offset) if 'center_station_m' in r else r
             for r in strip.get('ramps',[])]
    openings = [dict(r,station_start_m=r['station_start_m']+offset,station_end_m=r['station_end_m']+offset)
                if 'station_start_m' in r else r for r in strip.get('face_openings',[])]
    full = dict(strip,polyline_local_xyz_m=np.vstack((prefix,core,suffix)).tolist(),ramps=ramps,
                face_openings=openings)
    if offset and strip.get('curb_height_profile_m'):
        full['curb_height_profile_m'] = [[s+offset,h] for s,h in strip['curb_height_profile_m']]
    return full,offset


def receiving_adjustment(strip, st, lengths, base, ramps, lateral_m=None):
    correction = np.zeros(np.shape(st))
    for side,join in strip.get('end_joins',{}).items():
        if 'receiving_top_z_m' not in join:
            continue
        index = 0 if side=='start' else -1
        distance = abs(st-lengths[index])
        w = np.clip(1-distance/join['transition_m'],0.,1.)
        rise = profile_rise(strip,lengths[index],ramps,strip['width_m']/2)
        correction += (join['receiving_top_z_m']-base[index]-rise)*w**2*(3.-2.*w)
    return correction if lateral_m is None else correction*2*np.clip(lateral_m/strip['width_m'],0.,1.)


def sidewalk_end_contacts(strip, bounds, grade=None):
    if not (strip.get('fit_road_edge') or strip.get('end_joins')) or strip.get('curb_height_m',0.)<=.03:
        return []
    full,offset = joined_strip(strip)
    xyz = np.asarray(full['polyline_local_xyz_m'])
    length = np.linalg.norm(np.diff(xyz[:,:2],axis=0),axis=1)
    stations = np.r_[0.,np.cumsum(length)]
    total = stations[-1]
    grade_s,grade_z = grade if grade is not None else (stations,xyz[:,2])
    source_length = shapely.LineString(strip['polyline_local_xyz_m']).length
    line = shapely.LineString(xyz)
    ramps = ramp_intervals(full,line)
    extension = .045
    padded = shapely.LineString(np.vstack((xyz[0,:2]+(xyz[0,:2]-xyz[1,:2])*extension/length[0],
                         xyz[:,:2],xyz[-1,:2]+(xyz[-1,:2]-xyz[-2,:2])*extension/length[-1])))
    contacts = []
    for side,station,tip,direction in [('start',offset,0.,-1.),('end',offset+source_length,total,1.)]:
        join = strip.get('end_joins',{}).get(side,{})
        samples = []
        if join.get('path_local_xyz_m'):
            samples.append(('observed',station))
        if join.get('kind') != 'terminal':
            samples.append(('join',tip))
        for label,s in samples:
            st = s+direction*np.array([-.025,.025])
            walk = cross_section_xy(padded,st+extension,strip['side'],strip['width_m']/2)[:,2]
            if not all(bounds.covers(shapely.Point(p)) for p in walk):
                continue
            clipped = np.clip(st,0.,total)
            z = np.interp(clipped,grade_s,grade_z)
            span = min(.05,total)
            z += np.minimum(st,0.)*(np.interp(span,grade_s,grade_z)-grade_z[0])/span
            z += np.maximum(st-total,0.)*(grade_z[-1]-np.interp(total-span,grade_s,grade_z))/span
            z += profile_rise(full,clipped,ramps,full['width_m']/2)
            z += receiving_adjustment(full,clipped,grade_s,grade_z,ramps)
            contact = dict(id='walkway/'+strip['id']+'/'+side+'/'+label,surface='walkway',
                points_enu_m=np.column_stack((walk,z)).tolist(),expected_rise_m=float(z[1]-z[0]),
                tolerance_m=float(strip.get('tolerance_m',.03)),evidence=join.get('evidence') or strip.get('evidence'))
            if label=='join' and join.get('receiving_surface')=='paved_access':
                contact['receiving_surface'] = 'paved_access'
            contacts.append(contact)
    return contacts


def curb_profile_line(strip):
    core = shapely.LineString(strip['polyline_local_xyz_m'])
    width = strip.get('width_m')
    if not core.length or width is None or width <= 0 or strip.get('side') not in ('left', 'right'):
        raise ValueError('Curb profile requires a directed edge, a side and a positive width_m: ' + strip['id'])
    if strip.get('curb_height_m') is None and not strip.get('curb_height_profile_m'):
        raise ValueError('Supply curb_height_m or a surveyed curb_height_profile_m for ' + strip['id'])
    return core


def curb_sections(strip, step_m=2., grade=None):
    core = curb_profile_line(strip)
    full,origin = joined_strip(strip)
    coords = np.asarray(full['polyline_local_xyz_m'],dtype=float)
    line = shapely.LineString(coords[:,:2])
    measured = [s for s,_ in strip.get('curb_height_profile_m',[])]
    surveys = strip.get('surveyed_curb_sections', [])
    stations = np.r_[_stations(core,step_m),strip.get('additional_stations_m',[]),measured,
                     [record['station_m'] for record in surveys]]
    for start,end in ((-origin,0.),(core.length,line.length-origin)):
        if end-start > 1e-7:
            count = int(np.ceil((end-start)/step_m))
            stations = np.r_[stations,start+(np.arange(count)+.5)*(end-start)/count]
    ramps = ramp_intervals(full,line)
    openings = opening_intervals(full,line)
    for start,end,*_ in openings:
        stations = np.r_[stations,start+(end-start)*np.array([.2,.5,.8])-origin]
    for center, flat, transition in ramps:
        center -= origin
        stations = np.r_[stations, center, center-flat, center+flat,
                         center-flat-transition/2, center+flat+transition/2]
    stations = np.sort(stations[(stations>=-origin-1e-8) & (stations<=line.length-origin+1e-8)])
    stations = stations[np.r_[True,np.diff(stations)>1e-8]]
    full_stations = np.clip(stations+origin,0.,line.length)
    offset = min(.08, strip['width_m']/4)
    xy = cross_section_xy(line,full_stations,strip['side'],offset)
    inside = (stations>=-1e-8) & (stations<=core.length+1e-8)
    xy[inside] = cross_section_xy(core,np.clip(stations[inside],0.,core.length),strip['side'],offset)
    source_s,source_z = grade if grade is not None else (
        np.r_[0.,np.linalg.norm(np.diff(coords[:,:2],axis=0),axis=1).cumsum()],coords[:,2])
    z = np.interp(full_stations,source_s,source_z)
    target = profile_rise(full,full_stations,ramps,offset)
    target += receiving_adjustment(full,full_stations,source_s,source_z,ramps,offset)
    sections = [dict(strip=strip['id'], station_m=float(s), xy=points.tolist(), reference_z_m=float(h),
                 inside_surface=strip.get('inside_surface','road'), edge_form=strip.get('edge_form','curb'),
                 expected_rise_m=float(dh), tolerance_m=float(strip.get('tolerance_m', .03)))
            for s, points, h, dh in zip(stations, xy, z, target)]
    for s,section in zip(full_stations,sections):
        if strip.get('fit_road_edge') and section['edge_form']=='curb':
            section['native_face_label'] = 'Sidewalks'
        for start,end,sill,height,recess in openings:
            if start+1e-5<s<end-1e-5:
                section['face_opening'] = dict(base_clearance_m=sill,opening_height_m=height,recess_m=recess)
    if not surveys:
        return sections
    by_index = {}
    for record in surveys:
        index = int(np.argmin(np.abs(stations - record['station_m'])))
        if abs(stations[index] - record['station_m']) > 1e-8:
            raise ValueError(f"Survey station outside curb {strip['id']}: {record['station_m']}")
        for survey in record['surveys']:
            bands = survey['source_bands']
            offsets = [b['across_m'] for b in bands]
            rise = curb_band_rise(offsets, [b['source_z'] for b in bands])
            if rise is None or not np.isfinite(rise) or not survey['source']:
                raise ValueError(f"Missing measured road or outer bank at {strip['id']} {record['station_m']}")
            base = sections[index]
            face = {}
            if record.get('edge_form') == 'slope':
                if 'face_opening' in base or not record.get('edge_form_evidence') or 'source_slope_profile' not in survey:
                    raise ValueError(f"Register the surveyed slope and its source at {strip['id']} {record['station_m']}")
                base = dict(base, nominal_edge_form=base['edge_form'], edge_form='slope',
                            edge_form_evidence=record['edge_form_evidence'],
                            source_slope_profile=survey['source_slope_profile'])
            if 'source_face_interval_m' in survey:
                if 'face_opening' in base or base['edge_form'] != 'curb':
                    raise ValueError(f"Register the actual opening profile at {strip['id']} {record['station_m']}")
                surveyed_face_transect(survey)
                face = {k: survey[k] for k in ('source_face_interval_m', 'source_face_rise_m', 'source_face_axis')
                        if k in survey}
            by_index.setdefault(index, []).append(dict(base, nominal_probe_xy=base['xy'],
                nominal_expected_rise_m=base['expected_rise_m'], xy=[b['xy'] for b in bands],
                source_bands=bands, source_survey=survey['source'], expected_rise_m=rise, **face))
    return [row for i, section in enumerate(sections) for row in by_index.get(i, [section])]


def measure_section(section, heights):
    if any(z is None for z in heights):
        return dict(section, heights_m=heights, rise_m=None, passed=False)
    if 'source_bands' in section:
        rise = curb_band_rise([band['across_m'] for band in section['source_bands']], heights)
    else:
        road = heights[1] if section.get('adjacent_edge') else 3*heights[1]-2*heights[0]
        rise = heights[2]-road
    low,high = section.get('rise_range_m') or [section['expected_rise_m']]*2
    return dict(section, heights_m=heights, rise_m=rise,
                passed=low-section['tolerance_m']<=rise<=high+section['tolerance_m'])


def fit_to_pavement(strip, roads, terrain, band, keep_reference_if_missing=False):
    line = shapely.LineString(strip['polyline_local_xyz_m'])
    stations = np.linspace(0.,line.length,max(2,int(np.ceil(line.length/.4))+1))
    knots = np.r_[0.,np.linalg.norm(np.diff(np.asarray(line.coords)[:,:2],axis=0),axis=1).cumsum()]
    stations = np.unique(np.r_[stations,knots])
    points = shapely.line_interpolate_point(line,stations)
    refs = shapely.get_z(points)
    xy = cross_section_xy(line,stations,strip['side'],min(.08,strip['width_m']/4))[:,:2].reshape(-1,2)
    z = roads.heights(xy,np.repeat(refs,2),band,top=True)
    if strip.get('inside_surface') in ('parking','paved_margin'):
        z = np.fmax(z,terrain.heights(xy,np.repeat(refs,2),band,top=True))
    z = z.reshape(-1,2)
    edge = 2*z[:,1]-z[:,0]
    if keep_reference_if_missing:
        edge = np.where(np.isfinite(edge),edge,refs)
    elif not np.isfinite(edge).all():
        raise ValueError('Missing adjoining pavement at a selected roadside station: '+strip['id'])
    fitted = np.column_stack((shapely.get_coordinates(points),edge))
    return dict(strip,polyline_local_xyz_m=fitted.tolist())
