"""Extend measured curb profiles along comparable urban street edges."""
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
import shapely
from shapely.ops import substring

from .mesh_geometry import spatial_union
from .av2_surfaces import mesh_triangles
from .curb_fronts import existing_terrain_curbs, terrain_curb_faces
from .roadside_profiles import (cross_section_xy, joined_strip, lane_edges, margin_grade_at,
                                paved_margin_regions, sidewalk_end_contacts, surveyed_paved_margins)


URBAN_STREETS = {'residential', 'tertiary', 'secondary', 'primary', 'unclassified'}
UNPAVED = {'unpaved', 'gravel', 'fine_gravel', 'dirt', 'earth', 'grass', 'sand', 'ground'}


def measured_profiles(strips):
    def observed(s):
        evidence = s.get('evidence')
        return (s.get('kind') == 'av2_lidar' or s.get('height_source') == 'observed'
                or isinstance(evidence, dict) and evidence.get('measured_samples', 0) > 0)
    return [s for s in strips if s.get('curb_height_m', 0) > .03 and observed(s)]


def street_styles(ways, references):
    lines = [shapely.LineString(np.asarray(w['reference_line'],float)[:,:2]) for w in ways]
    urban = [i for i,w in enumerate(ways) if w['tags'].get('highway') in URBAN_STREETS]
    by_name, by_class, by_side = defaultdict(list), defaultdict(list), defaultdict(list)
    tree = shapely.STRtree([lines[i] for i in urban])
    for profile in references:
        point = shapely.LineString(profile['polyline_local_xyz_m']).interpolate(.5, normalized=True)
        hits = tree.nearest(point)
        if hits is None or point.distance(lines[urban[hits]]) > 25.:
            continue
        line = lines[urban[hits]]
        station = line.project(point)
        offset = np.asarray(point.coords[0])[:2]-np.asarray(line.interpolate(station).coords[0])
        tags = ways[urban[hits]]['tags']
        if tags.get('name'):
            by_name[tags['name']].append(profile)
            outward = offset / max(np.linalg.norm(offset),1e-9)
            by_side[tags['name']].append((profile,outward))
        by_class[tags['highway']].append(profile)
    styles = []
    for w in ways:
        tags = w['tags']
        source = by_name.get(tags.get('name')) or by_class.get(tags.get('highway')) or references
        styles.append((source,by_side[tags.get('name')]))
    return lines, styles


def frontage_style(candidates, normal):
    fallback, same_street = candidates
    source = [s for s,n in same_street if n@normal>.7] or fallback
    return dict(curb_height_m=float(np.median([s['curb_height_m'] for s in source])),
                width_m=float(np.median([s['width_m'] for s in source])),
                source_profiles=[s['id'] for s in source])


def roadside_use(tags, side):
    def side_tag(key):
        return tags.get(key+':'+side, tags.get(key+':both', tags.get(key)))
    kind = tags.get('highway')
    if tags.get('bridge', 'no') != 'no' or tags.get('tunnel', 'no') != 'no' or str(tags.get('layer', '0')) != '0':
        return 'separate_level'
    if tags.get('embankment') == 'yes' or tags.get('cutting') == 'yes':
        return 'embankment'
    if side_tag('kerb') in ('flush','lowered','no'):
        return 'flush_shoulder'
    if kind in ('service','track','footway','path','cycleway','pedestrian','steps','living_street'):
        return 'access'
    if tags.get('surface') in UNPAVED:
        return 'unpaved'
    if side_tag('kerb') in ('raised','yes') or side_tag('sidewalk') in ('yes','both',side):
        return 'urban_frontage'
    if side_tag('sidewalk') in ('no','none','left','right'):
        return 'flush_shoulder'
    return 'urban_frontage' if kind in URBAN_STREETS else 'other_road'


def protected_frontage(scene, conditions):
    observed, openings = [], []
    for asset in scene.get('assets', []):
        if asset['kind'] == 'drivable_area' and asset.get('source') == 'av2':
            observed.append(shapely.make_valid(shapely.Polygon(np.asarray(asset['boundary'])[:,:2])))
        elif asset['kind'] == 'pedestrian_crossing':
            openings.append(shapely.make_valid(shapely.Polygon(np.vstack((asset['edge1'],asset['edge2'][::-1]))[:,:2])))
    openings.extend(shapely.Polygon(r['polygon_xy_m']) for r in conditions.get('open_ground', []))
    for strip in conditions.get('strips', []):
        if not strip.get('end_joins'):
            continue
        full,_ = joined_strip(strip)
        edge = shapely.LineString(np.asarray(full['polyline_local_xyz_m'])[:,:2])
        half_width = strip['width_m']/2
        for end,join in strip['end_joins'].items():
            if 'receiving_top_z_m' not in join and join.get('receiving_surface') != 'paved_access':
                continue
            center = join.get('receiver',{}).get('xy')
            if center is None:
                station = 0. if end == 'start' else edge.length
                center = cross_section_xy(edge,np.array([station]),strip['side'],half_width)[0,2]
            openings.append(shapely.Point(center).buffer(half_width))
    for way in scene.get('roads', []):
        tags = way['tags']
        if tags.get('service') in ('driveway','alley','parking_aisle') or tags.get('highway') == 'service':
            line = shapely.LineString(np.asarray(way['reference_line'],float)[:,:2])
            openings.append(line.buffer(2., cap_style='round'))
    for lane in scene.get('fusion_map',{}).get('lanes',[]):
        tags = lane.get('source_tags',{})
        if tags.get('highway') == 'service' and roadside_use(tags,'right') == 'access':
            left,right = lane_edges(lane)
            if len(left)>=2 and len(right)>=2:
                openings.append(shapely.make_valid(shapely.Polygon(np.vstack((left,right[::-1]))[:,:2])))
    buildings = [shapely.make_valid(shapely.Polygon(b['exterior'], b.get('holes',[])))
                 for b in scene.get('buildings', [])]
    return (shapely.union_all(observed), shapely.union_all(openings).buffer(.15),
            shapely.union_all(buildings))


def registered_frontage(scene, conditions, *, include_curb_faces=False):
    bounds = shapely.box(*np.asarray(scene['map_region_bbox_local_xy']).reshape(4))
    contacts = [c for c in conditions.get('contacts',[]) if c.get('source_revision') is None
                and (c.get('require_exposed') or c.get('surface') in ('ground','road_margin','walkway'))]
    spans = []
    for strip in conditions.get('strips',[]):
        if strip.get('kind')!='inferred_street_curb':
            contacts.extend(sidewalk_end_contacts(strip,bounds))
            if include_curb_faces and strip.get('fit_road_edge'):
                full,_ = joined_strip(strip)
                front = shapely.LineString(np.asarray(full['polyline_local_xyz_m'])[:,:2])
                spans.append(front.buffer(.08,cap_style='flat'))
    for c in contacts:
        xy = np.asarray(c['points_enu_m'])[:,:2]
        footprint = shapely.LineString(xy) if len(xy)>1 else shapely.Point(xy[0])
        spans.append(footprint.buffer(.20,quad_segs=6))
    spans.extend(shapely.MultiPoint(np.asarray(s['panel_enu'])[:,:2]).convex_hull
                 for s in conditions.get('retained_measured_landings',[]) if s.get('panel_enu'))
    return shapely.set_precision(shapely.simplify(shapely.union_all(spans),.001),.0001)


def street_owners(points, xy, normal, lines, tree):
    owner = tree.nearest(points)
    i,j = tree.query(points,predicate='dwithin',distance=20.)
    local = lines[j]
    along = shapely.line_locate_point(local,points[i])
    nearest = shapely.get_coordinates(shapely.line_interpolate_point(local,along))
    before = shapely.get_coordinates(shapely.line_interpolate_point(local,np.maximum(0.,along-.1)))
    after = shapely.get_coordinates(shapely.line_interpolate_point(local,along+.1))
    delta = after-before
    tangent = delta/np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-9)
    offset = xy[i]-nearest
    match = ((np.abs((tangent*normal[i]).sum(axis=1)) < .8) & ((offset*normal[i]).sum(axis=1) > .4)
             & (np.abs((offset*tangent).sum(axis=1)) < 2.))
    i,j,offset = i[match],j[match],offset[match]
    order = np.lexsort((j,np.linalg.norm(offset,axis=1),i))
    ix,first = np.unique(i[order],return_index=True)
    owner[ix] = j[order[first]]
    return owner


def partition_frontages(strips):
    def polygons(geometry):
        parts = shapely.get_parts(geometry)
        return shapely.union_all(parts[shapely.get_dimensions(parts)==2])
    footprints = np.array([shapely.from_wkt(s['footprint_wkt']) for s in strips],dtype=object)
    lines = [shapely.LineString(np.asarray(s['polyline_local_xyz_m'])[:,:2]) for s in strips]
    cuts = defaultdict(list)
    first,second = shapely.STRtree(footprints).query(footprints,predicate='intersects')
    for a,b in zip(first[first<second],second[first<second]):
        overlap = shapely.intersection(footprints[a],footprints[b],grid_size=.0001)
        common = polygons(overlap)
        if common.area < .0001:
            continue
        neighborhood = common.envelope.buffer(max(strips[a]['width_m'],strips[b]['width_m'])+1.)
        sites,owners = [],[]
        for index in (a,b):
            local = lines[index].intersection(neighborhood)
            xy = shapely.get_coordinates(shapely.segmentize(local,.35))
            sites.extend(xy)
            owners.extend([index]*len(xy))
        points,unique = np.unique(sites,axis=0,return_index=True)
        cells = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(points),
                                      extend_to=common.envelope,ordered=True))
        near_a = shapely.union_all(cells[np.asarray(owners)[unique]==a])
        keep_a = polygons(shapely.intersection(common,near_a,grid_size=.0001))
        cuts[b].append(keep_a)
        cuts[a].append(shapely.difference(common,keep_a,grid_size=.0001))
    for index,pieces in cuts.items():
        f = shapely.difference(footprints[index],polygons(shapely.union_all(pieces)),grid_size=.0001)
        strips[index]['footprint_wkt'] = shapely.to_wkt(polygons(f),rounding_precision=4)


def pavement_outline(pavement):
    outline = spatial_union(pavement.polys, grid_size=.0001)
    joined = outline.buffer(.005,join_style='mitre').buffer(-.005,join_style='mitre')
    return shapely.orient_polygons(shapely.normalize(shapely.set_precision(joined.simplify(.0005),.0001)))


def curb_encroachments(outline, pavement, meshes):
    interior = outline.buffer(-.03)
    shapely.prepare(interior)
    findings = []
    for mesh in meshes:
        if mesh.get('kind') != 'inferred_street_curb':
            continue
        top = np.asarray(mesh['faces'][:mesh['top_face_count']],dtype=int)
        vertices = np.asarray(mesh['vertices'])[np.unique(top)]
        vertices = vertices[shapely.contains_xy(interior,vertices[:,0],vertices[:,1])]
        if not len(vertices):
            continue
        offsets = np.array([[0,0],[.012,0],[-.012,0],[0,.012],[0,-.012]])
        xy = vertices[:,None,:2] + offsets
        ground = pavement.heights(xy.reshape(-1,2),np.repeat(vertices[:,2],len(offsets)),
                                  .6,top=True).reshape(-1,len(offsets))
        hits = vertices[np.any(np.isfinite(ground) & (vertices[:,2,None]-ground > .03),axis=1)]
        if len(hits):
            depths = shapely.distance(shapely.points(hits[:,:2]),outline.boundary)
            k = np.argmax(depths)
            findings.append(dict(strip=mesh['id'],distance_into_road_m=float(depths[k]),xy=hits[k,:2].tolist()))
    return findings


def plan_frontages(scene, pavement, ground, sidewalks, conditions, *, propose=True, installed=(), terrain_mesh=None):
    references = measured_profiles(conditions.get('strips', []))
    ways = [w for w in scene.get('roads', []) if len(w.get('reference_line', [])) >= 2
            and w.get('tags', {}).get('highway')]
    summary = dict(reference_profiles=[s['id'] for s in references], expected_m=0., raised_m=0.,
                   missing_m=0., exceptions_m={}, streets={}, by_region={}, missing_intervals=[], sections=[], encroachments=[])
    observed_region = any(a['kind'] == 'drivable_area' and a.get('source') == 'av2' for a in scene.get('assets',[]))
    if not ways or not observed_region:
        summary['reference_status'] = 'outside_scope'
        return [], summary
    if not references:
        style = conditions.get('roadside_style',{})
        summary['reference_status'] = ('observed_flush' if style.get('observed_form') == 'flush' and
                                       style.get('evidence') else 'needs_observed_profile')
        return [], summary
    summary['reference_status'] = 'measured'
    walls = terrain_curb_faces(terrain_mesh) if terrain_mesh is not None else None
    summary['existing_terrain_curb_m'] = 0.
    lines, styles = street_styles(ways, references)
    lines = np.asarray(lines,dtype=object)
    street_tree = shapely.STRtree(lines)
    observed, openings, buildings = protected_frontage(scene, conditions)
    bounds = shapely.box(*np.asarray(scene['map_region_bbox_local_xy']).reshape(4))
    outline = pavement_outline(pavement)
    summary['encroachments'] = curb_encroachments(outline,pavement,installed)
    retained = []
    meshes = {m['id']:m for m in installed}
    for s in conditions.get('strips', []):
        if s.get('kind') == 'inferred_street_curb':
            continue
        if s['id'] in meshes:
            mesh = meshes[s['id']]
            top = mesh_triangles(mesh)[:mesh.get('top_face_count')]
            top = top[np.cross(top[:,1]-top[:,0],top[:,2]-top[:,0])[:,2]>1e-12]
            retained.append(spatial_union(shapely.polygons(top[:,:,:2]),grid_size=.0001))
            continue
        full,_ = joined_strip(s)
        line = shapely.LineString(np.asarray(full['polyline_local_xyz_m'])[:,:2])
        retained.append(line.buffer(s['width_m'] * (1 if s['side']=='left' else -1), single_sided=True))
    protected = shapely.union_all(retained)
    measured_ground = registered_frontage(scene,conditions)
    regions = conditions.get('pavement_regions', [])
    margins = list(paved_margin_regions(conditions.get('strips', []), regions).values())
    margins.extend(surface for _, surface in surveyed_paved_margins(regions))
    margin_tree = shapely.STRtree([shape for shape, _ in margins]) if margins else None
    level_band = conditions.get('sampling', {}).get('level_tolerance_m', 1.)
    observed_neighborhood = observed.buffer(1.)
    occupied = shapely.union_all([openings,buildings,outline,protected,observed,measured_ground]) if propose else None
    for poly in (observed, observed_neighborhood, openings, buildings, outline, protected,measured_ground):
        shapely.prepare(poly)
    proposals, exceptions, examples, terrain_examples = [], Counter(), {}, {}
    for part in shapely.get_parts(outline):
        if part.geom_type != 'Polygon':
            continue
        for rim in (part.exterior, *part.interiors):
            line = shapely.LineString(rim.coords)
            if line.length < 4. or shapely.Polygon(rim).area < 4.:
                continue
            count = int(np.ceil(line.length))
            spacing = line.length/count
            stations = (np.arange(count)+.5)*spacing
            offset_m = .025
            sample = cross_section_xy(line, stations, 'right', offset_m)
            xy = (sample[:,1]+sample[:,2])*.5
            points = shapely.points(xy)
            normal = (sample[:,2]-xy)/offset_m
            owner = street_owners(points,xy,normal,lines,street_tree)
            local_lines = lines[owner]
            along = shapely.line_locate_point(local_lines,points)
            before = shapely.get_coordinates(shapely.line_interpolate_point(local_lines,np.maximum(0.,along-.1)))
            after = shapely.get_coordinates(shapely.line_interpolate_point(local_lines,along+.1))
            vectors = after-before
            direction = vectors / np.maximum(np.linalg.norm(vectors,axis=1)[:,None],1e-9)
            nearest = shapely.get_coordinates(shapely.line_interpolate_point(local_lines,along))
            left = direction[:,0]*(xy[:,1]-nearest[:,1]) - direction[:,1]*(xy[:,0]-nearest[:,0]) > 0
            status = np.asarray([roadside_use(ways[j]['tags'], 'left' if l else 'right')
                                 for j,l in zip(owner,left)],dtype=object)
            local_styles = [frontage_style(styles[j],n) for j,n in zip(owner,normal)]
            width = np.asarray([s['width_m'] for s in local_styles])
            rise = np.asarray([s['curb_height_m'] for s in local_styles])
            outer = shapely.points(xy+normal*width[:,None]*.85)
            status[(abs(np.sum(direction*normal,axis=1)) > .8) |
                   (np.linalg.norm(xy-nearest,axis=1) > 20.)] = 'road_end_or_junction'
            in_hd = shapely.intersects(observed_neighborhood,points)
            status[shapely.covers(observed,shapely.points(sample[:,2]))] = 'source_drivable_margin'
            outside = shapely.points(sample[:,2])
            status[shapely.intersects(openings,points) | shapely.intersects(openings,outer) |
                   shapely.intersects(openings,outside)] = 'access'
            status[shapely.intersects(buildings,outer)] = 'building'
            status[shapely.intersects(outline,outer) | shapely.intersects(outline,outside)] = 'adjoining_pavement'
            status[~shapely.covers(bounds,outer) | (shapely.distance(bounds.boundary,points) < width)] = 'region_edge'
            inner = pavement.heights(sample[:,:2].reshape(-1,2), 0., np.inf, top=True).reshape(-1,2)
            z = inner[:,1]
            verge = ground.heights(sample[:,2], z, 1., top=True)
            walk = sidewalks.heights(sample[:,2],z,1.,top=True)
            eligible = status == 'urban_frontage'
            status[eligible & (~np.isfinite(inner).all(axis=1) | (~np.isfinite(verge) & ~np.isfinite(walk)))] = 'grade_separation'
            retained_here = shapely.intersects(protected,shapely.points(sample[:,2]))
            status[(status == 'urban_frontage') & retained_here] = 'registered_profile'
            status[(status=='urban_frontage') & shapely.intersects(measured_ground,outside)] = 'registered_margin'
            if margin_tree is not None:
                samples, matches = margin_tree.query(outside, predicate='intersects')
                for k in np.unique(matches):
                    ix = samples[matches == k]
                    grade = margin_grade_at(margins[k][1], outside[ix])
                    used = ix[(status[ix] == 'urban_frontage') & (np.abs(z[ix] - grade) <= level_band)]
                    status[used] = 'registered_paved_margin'
            target = rise.copy()
            ramp = np.zeros(count,dtype=bool)
            keys = list(zip(owner,status,left))
            representative = {}
            for (j,kind,_), group in groupby(range(count),key=keys.__getitem__):
                ix = list(group)
                if kind != 'urban_frontage':
                    continue
                if len(ix)*spacing < max(2.,np.median(width[ix])*1.5):
                    status[ix] = 'short_transition'
                    continue
                lo,hi = ix[0]*spacing,(ix[-1]+1)*spacing
                transition = min(np.median(width[ix])*.65,(hi-lo)/3)
                for end in (lo, hi):
                    if openings.distance(line.interpolate(end)) <= spacing:
                        near = abs(stations[ix]-end)/transition
                        ramp[ix] |= near < 1.
                        target[ix] = np.minimum(target[ix], rise[ix]*np.minimum(1.,near))
                street = ways[j]['tags'].get('name', str(ways[j]['id']))
                for hd,part_ix in groupby(ix,key=in_hd.__getitem__):
                    chunk = list(part_ix)
                    region = 'av2_boundary' if hd else 'osm_context'
                    if len(chunk)*spacing <= examples.get((street,region),(0,None))[0]:
                        continue
                    i = chunk[len(chunk)//2]
                    control = dict(strip='street/'+region+'/'+street,station_m=float(stations[i]),
                        xy=sample[i].tolist(),reference_z_m=float(z[i]),inside_surface='road',edge_form='curb',
                        expected_rise_m=float(target[i]),tolerance_m=.05,adjacent_edge=True,
                        rise_range_m=[0.,float(rise[i])] if ramp[i] else None)
                    examples[(street,region)] = (len(chunk)*spacing,control)
                    representative[i] = control
            eligible = status == 'urban_frontage'
            status[eligible] = 'missing'
            relative = walk-z
            tolerance = np.maximum(.05, .35*target)
            matches = (abs(relative-target)<=tolerance) | (ramp & (relative>=-.02) & (relative<=rise+tolerance))
            status[eligible & np.isfinite(walk) & matches] = 'raised'
            look = np.flatnonzero((status=='missing') & ~np.isfinite(walk) & ~in_hd & ~ramp)
            if walls is not None and len(look):
                found, sections, measured = existing_terrain_curbs(walls,pavement,ground,xy[look],normal[look],
                                                       z[look],target[look],np.minimum(tolerance[look],.05))
                indices = look[found]
                status[indices] = 'raised'
                relative[indices] = measured
                summary['existing_terrain_curb_m'] += len(indices)*spacing
                for _, group in groupby(range(len(indices)),key=lambda n:(indices[n]-n,owner[indices[n]])):
                    run = list(group)
                    key = run[len(run)//2]
                    i = indices[key]
                    street = ways[owner[i]]['tags'].get('name',str(ways[owner[i]]['id']))
                    if len(run)*spacing > terrain_examples.get(street,(0,None))[0]:
                        terrain_examples[street] = (len(run)*spacing,dict(strip='terrain curb/'+street,
                            station_m=float(stations[i]),xy=sections[key].tolist(),reference_z_m=float(z[i]),
                            inside_surface='road',outer_surface='existing_terrain_curb',edge_form='curb',adjacent_edge=True,
                            expected_rise_m=float(target[i]),tolerance_m=.05))
                for n,i in enumerate(indices):
                    if i in representative:
                        representative[i].update(xy=sections[n].tolist(),outer_surface='existing_terrain_curb')
            keys = list(zip(owner,status,left))
            for (j, kind, _), group in groupby(range(count),key=keys.__getitem__):
                indices = list(group)
                lo, hi = indices[0]*spacing, (indices[-1]+1)*spacing
                length = hi-lo
                if kind not in ('missing','raised'):
                    exceptions[kind] += length
                    continue
                way = ways[j]
                street = way['tags'].get('name', str(way['id']))
                lengths = summary['streets'].setdefault(street,dict(raised_m=0.,missing_m=0.))
                lengths[kind+'_m'] += length
                for hd,region in ((True,'av2_boundary'),(False,'osm_context')):
                    metres = np.count_nonzero(in_hd[indices]==hd)*spacing
                    if metres:
                        summary['by_region'].setdefault(region,dict(raised_m=0.,missing_m=0.))[kind+'_m'] += metres
                if kind == 'raised':
                    continue
                start_xy = shapely.get_coordinates(line.interpolate(lo))[0]
                key = f"frontage_{way['id']}_{start_xy[0]:.2f}_{start_xy[1]:.2f}"
                mid = indices[len(indices)//2]
                region = 'av2_boundary' if in_hd[mid] else 'osm_context'
                style = local_styles[mid]
                sub = substring(line, lo, hi)
                side = 'left' if left[mid] else 'right'
                summary['missing_intervals'].append(dict(id=key,street=street,region=region,length_m=length,
                    midpoint_xy_m=xy[mid].tolist(),section_xy_m=sample[mid].tolist(),expected_rise_m=float(target[mid]),
                    source_way=way['id'], source_side=side, osm_context_only=not bool(in_hd[indices].any()),
                    source_tags={k:v for k,v in way['tags'].items() if k.startswith(('kerb','sidewalk'))},
                    edge_xy_m=list(map(list, sub.coords)), reference_z_range_m=[float(min(z[indices])),float(max(z[indices]))],
                    includes_ramp=bool(ramp[indices].any()),
                    measured_rise_m=float(relative[mid]) if np.isfinite(relative[mid]) else None))
                if not propose:
                    continue
                vertices = np.asarray(shapely.segmentize(sub,.4).coords)[:,:2]
                distance = np.unique(np.minimum(sub.length,np.r_[0.,np.cumsum(np.linalg.norm(np.diff(vertices,axis=0),axis=1)),stations[indices]-lo]))
                distance = distance[np.r_[True,np.diff(distance)>1e-7]]
                knot = shapely.get_coordinates(shapely.line_interpolate_point(sub,distance))
                local = cross_section_xy(line,np.minimum(lo+distance,line.length),'right',.0125)
                ref = np.interp(distance,stations[indices]-lo,z[indices])
                level = pavement.heights(local[:,1],ref,1.,top=True)
                edge_z = np.where(np.isfinite(level),level,ref)
                footprint = sub.buffer(-style['width_m'],single_sided=True).difference(occupied).intersection(bounds)
                if margin_tree is not None:
                    for k in margin_tree.query(footprint, predicate='intersects'):
                        parking, grade = margins[k]
                        overlap = footprint.intersection(parking)
                        if overlap.area > 0.:
                            point = overlap.representative_point()
                            height = np.interp(sub.project(point), distance, edge_z)
                            if abs(height - margin_grade_at(grade, point)) <= level_band:
                                footprint = footprint.difference(parking)
                footprint = shapely.set_precision(footprint,.0001)
                footprint = shapely.union_all([p for p in shapely.get_parts(footprint)
                                               if p.geom_type == 'Polygon' and p.area > .0001])
                if footprint.area < 1e-5:
                    continue
                ramps = []
                for point, station in [(knot[0],0.),(knot[-1],sub.length)]:
                    if openings.distance(shapely.Point(point)) <= spacing:
                        ramps.append(dict(center_station_m=station,flush_half_length_m=0.,
                                          transition_m=min(style['width_m']*.65,sub.length/3)))
                proposals.append(dict(id=key,kind='inferred_street_curb',side='right',
                    polyline_local_xyz_m=np.column_stack((knot,edge_z)).tolist(),ramps=ramps,
                    curb_height_m=style['curb_height_m'],width_m=style['width_m'],
                    fit_roadside_ground=True,
                    footprint_wkt=shapely.to_wkt(footprint,rounding_precision=4),
                    evidence=dict(osm_way=way['id'],street=street,source_profiles=style['source_profiles'])))
    summary['exceptions_m'] = dict(exceptions)
    summary['sections'] = [control for _,control in examples.values()]
    sites = {tuple(s['xy'][1]) for s in summary['sections'] if s.get('outer_surface')=='existing_terrain_curb'}
    summary['sections'].extend(s for _,s in terrain_examples.values() if tuple(s['xy'][1]) not in sites)
    for lengths in summary['streets'].values():
        for key,value in lengths.items():
            summary[key] += value
    summary['expected_m'] = summary['raised_m']+summary['missing_m']
    if proposals:
        partition_frontages(proposals)
    return proposals, summary
