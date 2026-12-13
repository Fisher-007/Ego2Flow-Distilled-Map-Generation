"""Join registered surface edges using the elevations of their two physical layers."""
from collections import defaultdict
from graphlib import TopologicalSorter

import numpy as np
import shapely
from shapely.affinity import affine_transform
from shapely.ops import substring

from .av2_surfaces import plane_z
from .curb_fronts import curb_fronts
from .mesh_geometry import boundary_segments, spatial_union
from .pavement_intrusions import clear_intrusions, patch_intrusions, terrain_intrusions
from .pavement_profiles import cross_section_faces, wall_hits
from .roadside_profiles import joined_strip
from .surface_audit import TopSurface, closest_planes
from .surface_repair import clear_curb_fronts, subtract_face_regions
from .surface_edge_nodes import conform_fitted_edges


MATCH_M = 2e-5
GRID_M = 1e-8


def line_parts(shape):
    if shape.geom_type == 'LineString':
        return [shape] if shape.length > GRID_M else []
    return [line for part in getattr(shape,'geoms',()) for line in line_parts(part)]


def local_domain(surface, scope, low, high):
    ids = surface.tree.query(scope.envelope,predicate='intersects')
    tri = surface.tri[ids]
    ids = ids[(tri[:,:,2].min(1)<=high) & (tri[:,:,2].max(1)>=low)]
    return shapely.union_all(surface.polys[ids],grid_size=GRID_M)


def contact_lines(domains, scope, bank):
    a,b = domains
    pairs = [(b,a)] if bank else [(a,b),(b,a)]
    parts = []
    for owner,neighbor in pairs:
        match = owner.boundary.intersection(scope).intersection(neighbor.buffer(MATCH_M,join_style='mitre'))
        parts.extend(line_parts(match))
    return shapely.union_all(parts,grid_size=GRID_M)


def _bank_intervals(line, pavement, earth):
    segments = boundary_segments(line)
    ends = shapely.get_coordinates(segments).reshape(-1,2,2)
    vec = ends[:,1]-ends[:,0]
    lengths = np.sum(vec**2,axis=1)
    divisions = [np.c_[np.arange(len(ends)),np.zeros(len(ends))],np.c_[np.arange(len(ends)),np.ones(len(ends))]]
    for surface in (pavement,earth):
        which,faces = surface.tree.query(segments,predicate='dwithin',distance=MATCH_M)
        crossings,parts = shapely.get_coordinates(shapely.intersection(segments[which],surface.polys[faces]),return_index=True)
        vertices = surface.tri[faces,:,:2].reshape(-1,2)
        parent = np.repeat(which,3)
        near = shapely.distance(shapely.points(vertices),segments[parent])<=MATCH_M
        positions = np.r_[crossings,vertices[near]]
        parent = np.r_[which[parts],parent[near]]
        fraction = np.sum((positions-ends[parent,0])*vec[parent],axis=1)/lengths[parent]
        divisions.append(np.c_[parent,np.clip(fraction,0,1)])
    knots = np.unique(np.concatenate(divisions),axis=0)
    l,r = knots[:-1],knots[1:]
    valid = (l[:,0]==r[:,0]) & ((r[:,1]-l[:,1])*np.sqrt(lengths[l[:,0].astype(int)])>1e-7)
    ids = l[valid,0].astype(int)
    return ends[ids,:1]+vec[ids,None]*np.stack((l[valid,1],r[valid,1]),axis=1)[:,:,None]


def _edge_z(surface, ids, xy):
    return plane_z(np.repeat(surface.tri[ids],2,axis=0),xy.reshape(-1,2)).reshape(-1,2)


def bank_sections(line, pavement, earth, reference):
    xy = _bank_intervals(line,pavement,earth)
    middle = xy.mean(1)
    ground = closest_planes(earth,middle,reference,2*MATCH_M)
    floor = closest_planes(pavement,middle,reference,2*MATCH_M)
    both = (ground>=0) & (floor>=0)
    xy = xy[both]
    return xy,_edge_z(pavement,floor[both],xy),_edge_z(earth,ground[both],xy)


def bank_faces(line, pavement, earth, earth_domain, reference, band):
    if line.is_empty:
        return np.empty((0,3,3))
    xy,z0,z1 = bank_sections(line,pavement,earth,reference)
    valid = (np.max(abs(z1-z0),axis=1)<=band) & (np.max(abs(z1-z0),axis=1)>1e-6)
    xy,z0,z1 = xy[valid],z0[valid],z1[valid]
    v = xy[:,1]-xy[:,0]
    left = np.column_stack((-v[:,1],v[:,0]))/np.linalg.norm(v,axis=1)[:,None]
    inside = shapely.covers(earth_domain,shapely.points(xy.mean(1)+left*MATCH_M))
    return _bank_triangles(xy,z0,z1,np.where(inside[:,None],-left,left))


def _bank_triangles(xy,z0,z1,toward_pavement):
    result = []
    for (a,b),(za,zb),(ua,ub),n in zip(xy,z0,z1,toward_pavement):
        ends = [np.r_[a,za,ua],np.r_[b,zb,ub]]
        da,db = ua-za,ub-zb
        if da*db<0:
            ends.insert(1,ends[0]+(ends[1]-ends[0])*(da/(da-db)))
        for s,e in zip(ends,ends[1:]):
            points = np.array([s[:3],e[:3],np.r_[e[:2],e[3]],np.r_[s[:2],s[3]]])
            wall = points[[[0,1,2],[0,2,3]]]
            normals = np.cross(wall[:,1]-wall[:,0],wall[:,2]-wall[:,0])
            outward = n*(1 if s[3]+e[3]>s[2]+e[2] else -1)
            flip = normals[:,:2]@outward<0
            wall[flip] = wall[flip,::-1]
            result.extend(wall[np.linalg.norm(normals,axis=1)>1e-10])
    return np.asarray(result,dtype=float).reshape(-1,3,3)


def _cut_banks(mesh, removed, earth, street, band, clearance):
    top = TopSurface([mesh])
    if not len(top.tri):
        return np.empty((0,3,3))
    domain = shapely.orient_polygons(spatial_union(top.polys, grid_size=GRID_M))
    xy = _bank_intervals(domain.boundary,top,earth)
    middle = xy.mean(1)
    v = xy[:,1]-xy[:,0]
    inward = np.column_stack((-v[:,1],v[:,0]))/np.linalg.norm(v,axis=1)[:,None]
    inside = middle + inward*MATCH_M
    outside = middle - inward*MATCH_M
    valid,floor,_ = top._hits(inside,0.,np.inf,True)
    xy,inside,outside,inward = xy[valid],inside[valid],outside[valid],inward[valid]
    paved = _edge_z(top,floor,xy)
    rows,faces,_ = earth._hits(outside,paved.mean(1),band,True)
    soil = _edge_z(earth,faces,xy[rows])
    prior = removed.heights(inside[rows],soil.mean(1),band)
    height = np.max(abs(soil-paved[rows]),axis=1)
    remaining = earth.heights(inside[rows],soil.mean(1),clearance)
    join = (abs(prior-soil.mean(1))<clearance) & ~np.isfinite(remaining) & (height<=band) & (height>1e-6)
    level = paved[rows].mean(1)
    street_in = street.heights(inside[rows],level,clearance)
    street_out = street.heights(outside[rows],level,clearance)
    join &= ~(np.isfinite(street_in) & np.isfinite(street_out))
    return _bank_triangles(xy[rows[join]],paved[rows[join]],soil[join],inward[rows[join]])


def close_cut_banks(terrain, original, affected, meshes, roads, sidewalks, band, clearance):
    patches = [m for m in meshes if 'top_face_count' not in m]
    adjoining = dict(meshes=[*roads,*patches])
    street = TopSurface(adjoining['meshes'])
    report = dict(added_faces=0, open_faces=0)
    if roads:
        added = TopSurface(patches)
        conflicts = patch_intrusions(terrain,original,street,added,band,clearance)
        if conflicts:
            terrain = clear_intrusions(terrain,street,conflicts,band,clearance)
            remaining = patch_intrusions(terrain,original,street,added,band,clearance)
            if remaining:
                raise ValueError(f"Terrain still enters the repaired pavement at {remaining[0]['point_enu_m']}")
        report['cleared_intrusions'] = len(conflicts)
    if not affected:
        return terrain,report
    earth = TopSurface([terrain])
    previous = TopSurface([dict(vertices=original['vertices'],faces=affected)])
    walls = np.concatenate([_cut_banks(m,previous,earth,street,band,clearance) for m in meshes])
    if not len(walls):
        return terrain,report
    centers = walls.mean(1)
    normal = np.cross(walls[:,1]-walls[:,0],walls[:,2]-walls[:,0])
    offset = normal/np.linalg.norm(normal,axis=1)[:,None]*.001
    existing = cross_section_faces([terrain,*meshes,*sidewalks])
    covered = wall_hits(*existing,centers-offset,centers+offset)
    walls,centers,offset = walls[~covered],centers[~covered],offset[~covered]
    before = len(terrain.get('seam_faces',()))
    if len(walls):
        terrain = append_bank_faces(terrain,walls,adjoining,sidewalks,band,clearance,pavement=street)
    added = terrain.get('seam_faces',[])[before:]
    new = dict(vertices=terrain.get('seam_vertices',[]),faces=added)
    offset[:,2] = .0002
    missing = ~wall_hits(*cross_section_faces([new]),centers-offset,centers+offset)
    report.update(added_faces=len(added), open_faces=int(missing.sum()))
    if missing.any():
        report['first_open_xyz_m'] = centers[missing][0].tolist()
    return terrain,report


def cap_terrain_banks(terrain, roads, selections, band):
    earth = TopSurface([terrain])
    meshes = {m['id']:m for m in roads['meshes']}
    vertices,faces = terrain['seam_vertices'],terrain['seam_faces']
    original = np.asarray(vertices)[faces]
    cuts = defaultdict(list)
    reports = []
    for row in selections:
        a,b = np.asarray(row['edge_xy_m'],dtype=float)
        length = np.linalg.norm(b-a)
        if length <= MATCH_M or not row.get('evidence'):
            raise ValueError('A terrain bank needs a measured edge and its source')
        unit = (b-a)/length
        pavement = TopSurface([meshes[k] for k in row['pavement_mesh_ids']])
        reference = row['reference_z_m']
        xy,paved,soil = bank_sections(shapely.LineString([a,b]),pavement,earth,reference)
        ceiling = reference+band
        panels = []
        for ends,road_z,earth_z in zip((xy-a)@unit,paved,soil):
            if max(abs(road_z-reference).max(),abs(earth_z-reference).max())>band:
                continue
            diff = road_z-earth_z
            knots = [0.,float(diff[0]/(diff[0]-diff[1])),1.] if diff[0]*diff[1]<0 else [0.,1.]
            t = ends[0]+np.asarray(knots)*np.diff(ends)[0]
            z = np.maximum(np.interp(knots,[0.,1.],road_z),np.interp(knots,[0.,1.],earth_z))
            panels.append(shapely.Polygon([*zip(t,z),(t[-1],ceiling),(t[0],ceiling)]))
        if not panels:
            raise ValueError('No adjoining road and terrain at the selected bank: '+row['id'])
        excess = shapely.union_all(panels)
        area = 0.
        for i in row['face_indices']:
            tri = original[i]
            if np.max(np.abs((tri[:,:2]-a)@np.array([-unit[1],unit[0]])))>MATCH_M:
                raise ValueError('The selected bank face is outside its measured edge: '+str(i))
            section = np.column_stack(((tri[:,:2]-a)@unit,tri[:,2]))
            part = shapely.intersection(shapely.Polygon(section),excess)
            if part.area <= 1e-12:
                continue
            area += part.area
            inverse = np.linalg.inv((section[1:]-section[0]).T)
            cuts[i].append(affine_transform(part,[*inverse.ravel(),*(-inverse@section[0])]))
        reports.append(dict(id=row['id'],face_indices=row['face_indices'],removed_area_m2=float(area)))
    xyz,ids,parents = subtract_face_regions(vertices,faces,cuts)
    kept,first = np.unique(parents,return_index=True)
    order = np.r_[first,np.flatnonzero(~np.isin(np.arange(len(ids)),first))]
    source = parents[order]
    for row in reports:
        row['replacement_faces'] = {str(i):np.flatnonzero(source==i).tolist() for i in row['face_indices']}
    return dict(terrain,seam_vertices=xyz,seam_faces=[ids[i] for i in order]),dict(
        banks=reports,removed_source_faces=np.setdiff1d(np.arange(len(faces)),kept).tolist())


def fit_shared_edge(mesh, fixed, line, width, band, adjoining, grade_sections=()):
    if mesh.get('kind') in ('av2_boundary_surface','av2_grounded_junction'):
        raise ValueError('Use the measured surface as the fixed side of the join: '+mesh['id'])
    xyz = np.asarray(mesh['vertices'])
    faces = np.asarray(mesh['faces'])
    triangles = xyz[faces]
    moving = TopSurface([mesh])
    edges = shapely.get_coordinates(boundary_segments(line)).reshape(-1,2,2)
    stations = np.concatenate((edges.reshape(-1,2),edges.mean(1)))
    fixed_face = fixed.tree.nearest(shapely.points(stations))
    target_z = plane_z(fixed.tri[fixed_face],stations)
    moving_face = closest_planes(moving,stations,target_z,3*MATCH_M)
    supported = moving_face>=0
    gap = abs(plane_z(moving.tri[moving_face[supported]],stations[supported])-target_z[supported])
    if not np.any((gap>1e-6)&(gap<=band)):
        return mesh,dict(changed_faces=0,new_faces=0,max_change_m=0.)
    polygons = shapely.polygons(triangles[:,:,:2])
    outer = line.buffer(width,quad_segs=4)
    near = np.flatnonzero(shapely.intersects(polygons,outer))
    inner = min(.02,width/8)
    constraints = [line,outer.boundary,line.buffer(width/2,quad_segs=4).boundary,
                   line.buffer(inner,quad_segs=4).boundary]
    constraints.extend(grade_sections)
    if not adjoining.is_empty:
        constraints.extend([adjoining,adjoining.buffer(inner,quad_segs=4).boundary])
    fixed_ids = fixed.tree.query(line,predicate='dwithin',distance=inner)
    constraints.extend(shapely.intersection(shapely.boundary(fixed.polys[fixed_ids]),outer))
    segments = [s for part in constraints for s in line_parts(part)]
    tree = shapely.STRtree(segments)
    new = []
    removed = []
    origins = []
    max_change = 0.
    for i in near:
        poly = polygons[i]
        if poly.area < 1e-13:
            continue
        idx = tree.query(poly,predicate='intersects')
        cuts = shapely.intersection(tree.geometries.take(idx),poly)
        edges = [poly.boundary,*[s for c in cuts for s in line_parts(c)]]
        network = shapely.union_all(edges,grid_size=GRID_M)
        parts = shapely.get_parts(shapely.polygonize(shapely.get_parts(network)))
        parts = parts[shapely.covers(poly.buffer(GRID_M),shapely.point_on_surface(parts))]
        tiles = shapely.get_parts(shapely.constrained_delaunay_triangles(parts))
        tiles = tiles[shapely.area(tiles)>1e-14]
        if not len(tiles):
            continue
        xy = shapely.get_coordinates(shapely.orient_polygons(tiles)).reshape(-1,4,2)[:,:3].reshape(-1,2)
        points = shapely.points(xy)
        foot = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(line,points),0))
        d = np.linalg.norm(xy-foot,axis=1)
        old = plane_z(np.repeat(triangles[i:i+1],len(xy),axis=0),xy)
        other_face = closest_planes(moving,foot,old,3*MATCH_M)
        ref_face = closest_planes(fixed,foot,old,3*MATCH_M)
        valid = (ref_face>=0) & (other_face>=0) & (d<width)
        correction = np.zeros(len(xy))
        fixed_z = plane_z(fixed.tri[ref_face[valid]],foot[valid])
        near_z = plane_z(moving.tri[other_face[valid]],foot[valid])
        correction[valid] = fixed_z-near_z
        valid &= abs(correction)<=band
        correction[~valid] = 0.
        use = valid & (d < 2*inner)
        alpha = np.clip((d[use]-inner)/inner,0.,1.)
        alpha = alpha*alpha*(3.-2.*alpha)
        planes = fixed.tri[ref_face[use]]
        edge_z = plane_z(planes,foot[use])
        extended_z = plane_z(planes,xy[use])
        on_plane = extended_z-old[use]
        unsupported = (abs(extended_z-edge_z)>np.ptp(planes[:,:,2],axis=1)+1e-6) | (abs(on_plane)>band)
        if unsupported.any():
            edge = foot[use][unsupported]
            inward_z = fixed.heights(2*edge-xy[use][unsupported],edge_z[unsupported],band)
            measured = 2*edge_z[unsupported]-inward_z-old[use][unsupported]
            on_plane[unsupported] = np.where(np.isfinite(measured) & (abs(measured)<=band),
                                             measured,correction[use][unsupported])
        correction[use] = on_plane+(correction[use]-on_plane)*alpha
        w = np.clip((width-d)/(width-inner),0,1)
        dz = correction*w*w*(3.-2.*w)
        if not adjoining.is_empty:
            other = shapely.distance(adjoining,points)
            local_inner = np.minimum(inner,(d+other)/4.)
            own_distance = np.maximum(d-local_inner,0.)
            other_distance = np.maximum(other-local_inner,0.)
            scale = np.divide(other_distance,own_distance+other_distance,out=(d<=other).astype(float),
                              where=own_distance+other_distance>0)
            dz *= scale*scale*(3.-2.*scale)
        if abs(dz).max()<=1e-9:
            continue
        max_change = max(max_change,float(abs(dz).max()))
        removed.append(i)
        new.extend(np.column_stack((xy,old+dz)).reshape(-1,3,3))
        origins.extend([i]*len(tiles))
    if not removed:
        return mesh,dict(changed_faces=0,new_faces=0,max_change_m=0.)
    keep = np.ones(len(faces),dtype=bool)
    keep[removed] = False
    points = np.asarray(new).reshape(-1,3)
    result = dict(mesh,vertices=mesh['vertices']+points.tolist(),
                  faces=faces[keep].tolist()+(len(xyz)+np.arange(len(points)).reshape(-1,3)).tolist())
    parents = np.r_[np.flatnonzero(keep),np.asarray(origins,dtype=int)]
    result,extra = conform_fitted_edges(result,triangles,parents,int(keep.sum()))
    return result,dict(changed_faces=len(removed),new_faces=len(new)+extra,max_change_m=max_change)


def fit_grade_vertices(roads, selections):
    meshes = {m['id']:m for m in roads['meshes']}
    updated = {}
    reports = []
    for rule in selections:
        mesh = meshes[rule['mesh']]
        if mesh.get('kind') in ('av2_boundary_surface','av2_grounded_junction') or not rule.get('evidence'):
            raise ValueError('Select an inferred pavement vertex and its source grade')
        original = np.asarray(mesh['vertices'], dtype=float)
        if mesh['id'] not in updated:
            updated[mesh['id']] = original.copy()
        point = np.asarray(rule['vertex_enu_m'])
        ids = np.flatnonzero(np.linalg.norm(original-point, axis=1) < MATCH_M)
        face = original[mesh['faces'][rule['reference_face']]]
        polygon = shapely.Polygon(face[:,:2])
        if not len(ids) or polygon.area <= GRID_M**2 or polygon.distance(shapely.Point(point[:2])) > rule.get('max_extrapolation_m',.01):
            raise ValueError('The selected vertex must adjoin its reference road face: '+rule['id'])
        target = plane_z(np.repeat(face[None], len(ids), axis=0), original[ids,:2])
        delta = target - original[ids,2]
        if np.max(abs(delta)) > rule['max_change_m']:
            raise ValueError('The local grade exceeds the selected height adjustment: '+rule['id'])
        updated[mesh['id']][ids,2] = target
        reports.append(dict(id=rule['id'], mesh=mesh['id'], vertex_indices=ids.tolist(),
                            old_z_m=original[ids,2].tolist(), fitted_z_m=target.tolist()))
    return dict(roads, meshes=[dict(m, vertices=updated[m['id']].tolist()) if m['id'] in updated else m
                               for m in roads['meshes']]), reports


def repair_internal_seams(roads, selections, level_m):
    roads = dict(roads, meshes=list(roads['meshes']))
    by_mesh = defaultdict(list)
    for row in selections:
        by_mesh[row['mesh']].append(row)
    indices = {mesh['id']:i for i, mesh in enumerate(roads['meshes'])}
    reports = []
    for name, rows in by_mesh.items():
        mesh = roads['meshes'][indices[name]]
        faces = np.asarray(mesh['faces'], dtype=int)
        original_count = len(mesh['vertices'])
        vertices = list(mesh['vertices'])
        retained = np.ones(len(faces), dtype=bool)
        replacements = []
        for row in rows:
            fixed_ids = np.unique(row['fixed_faces'])
            moving_ids = np.unique(row['moving_faces'])
            if not row.get('evidence') or not len(fixed_ids) or not len(moving_ids):
                raise ValueError('Register both sides of an observed internal pavement seam')
            named = np.r_[fixed_ids, moving_ids]
            if named.min() < 0 or named.max() >= len(faces) or np.intersect1d(fixed_ids, moving_ids).size:
                raise ValueError('Select distinct fixed and moving source faces from the road mesh')
            if not retained[moving_ids].all():
                raise ValueError('Group observations of the same moving pavement in one entry')
            reference = TopSurface([dict(mesh, faces=faces[fixed_ids].tolist())])
            piece = dict(mesh, faces=faces[moving_ids].tolist())
            moving = TopSurface([piece])
            points = shapely.points(row['seeds_xy_m'])
            reach = float(row.get('reach_m', 20.))
            width = float(row.get('blend_m', 1.))
            band = float(row.get('height_band_m', level_m))
            if not len(points) or min(reach, width, band) <= 0:
                raise ValueError('Provide measured seam positions and positive fit distances')
            scope = shapely.union_all(shapely.buffer(points, reach))
            fixed_domain, moving_domain = (shapely.union_all(s.polys, grid_size=GRID_M) for s in (reference, moving))
            line = contact_lines([fixed_domain, moving_domain], scope, False)
            if line.is_empty or np.any(shapely.distance(line, points) > .05):
                raise ValueError('The two selected pavement pieces do not meet at '+row['id'])
            remainder = np.ones(len(faces), dtype=bool)
            remainder[named] = False
            protected = [shapely.LineString(edge) for edge in row.get('preserve_edges_xy_m', [])]
            if remainder.any():
                other = TopSurface([dict(mesh, faces=faces[remainder].tolist())])
                grade = float(row.get('reference_z_m', np.median(reference.tri[:,:,2])))
                neighboring = local_domain(other, scope.buffer(width), grade-band, grade+band)
                adjoining = moving_domain.boundary.intersection(neighboring.buffer(MATCH_M))
                protected.append(adjoining.difference(line.buffer(MATCH_M)))
            perimeter = shapely.union_all(protected)
            fitted, stats = fit_shared_edge(piece, reference, line, width, band, perimeter)
            if stats['changed_faces']:
                revised = np.asarray(fitted['faces'], dtype=int)
                revised[revised >= original_count] += len(vertices)-original_count
                vertices.extend(fitted['vertices'][original_count:])
                retained[moving_ids] = False
                replacements.extend(revised.tolist())
            reports.append(dict(id=row['id'], mesh=name, fixed_faces=len(fixed_ids), moving_faces=len(moving_ids),
                                length_m=float(line.length), **stats))
        roads['meshes'][indices[name]] = dict(mesh, vertices=vertices, faces=faces[retained].tolist()+replacements)
    return roads, reports


def connector_part_edge(line, part):
    corners = shapely.points(shapely.get_coordinates(part.boundary))
    near = corners[shapely.distance(corners,line)<=2e-6]
    distances = shapely.line_locate_point(line,near)
    if not len(distances) or np.ptp(distances)<=GRID_M:
        raise ValueError('The connector part must reach both named road ends')
    return substring(line,float(distances.min()),float(distances.max()))


def fit_connector_part(footprint, lines, refs, reference, band, grade_from=None):
    stations = [0.,1.]
    for line,surface in zip(lines,refs):
        verts = shapely.points(surface.tri.reshape(-1,3)[:,:2])
        near = verts[shapely.distance(verts,line)<=2e-6]
        sample = np.r_[near,shapely.points(shapely.get_coordinates(line))]
        stations.extend(shapely.line_locate_point(line,sample,normalized=True))
    stations = np.unique(np.round(stations,12))
    sides = [shapely.get_coordinates(shapely.line_interpolate_point(line,stations,normalized=True)) for line in lines]
    rim = footprint.boundary.buffer(MATCH_M)
    if any(line.difference(rim).length>MATCH_M for line in lines):
        raise ValueError('Use the two measured edges of this connector footprint')
    cross = sides[1]-sides[0]
    width = np.linalg.norm(cross,axis=1)
    interior = (width>GRID_M) & (stations>0) & (stations<1)
    normal = cross[interior]/width[interior,None]
    cuts = shapely.linestrings(np.stack((sides[0][interior]-MATCH_M*normal,sides[1][interior]+MATCH_M*normal),axis=1))
    network = shapely.union_all([footprint.boundary,*cuts],grid_size=1e-11)
    parts = shapely.get_parts(shapely.polygonize(shapely.get_parts(network)))
    parts = parts[shapely.covers(footprint,shapely.point_on_surface(parts))]
    tiles = shapely.get_parts(shapely.constrained_delaunay_triangles(parts))
    corners = shapely.get_coordinates(shapely.orient_polygons(tiles)).reshape(-1,4,2)[:,:3]
    xy,faces = np.unique(corners.reshape(-1,2),axis=0,return_inverse=True)
    points = shapely.points(xy)
    distance,heights = [],[]
    for side,(line,surface) in enumerate(zip(lines,refs)):
        along = shapely.line_locate_point(line,points,normalized=True)
        foot = shapely.line_interpolate_point(line,along,normalized=True)
        coords = shapely.get_coordinates(foot)
        inner = stations[(stations*line.length>2e-6) & ((1-stations)*line.length>2e-6)]
        probe = along.copy()
        probe[along*line.length<GRID_M] = (inner[0] if len(inner) else 1.)/2
        probe[(1-along)*line.length<GRID_M] = ((inner[-1] if len(inner) else 0.)+1)/2
        support = shapely.get_coordinates(shapely.line_interpolate_point(line,probe,normalized=True))
        ids = closest_planes(surface,support,reference,MATCH_M)
        if np.any(ids<0):
            raise ValueError('The named source pavement must support the full connector edge')
        distance.append(shapely.distance(foot,points))
        planes = surface.tri[ids]
        edge_z = plane_z(planes,coords)
        heights.append(edge_z)
        if grade_from == side:
            projected = plane_z(planes,xy)
            unsupported = abs(projected-edge_z)>np.minimum(band,np.ptp(planes[:,:,2],axis=1)+1e-6)
            if unsupported.any():
                inside = surface.heights(2*coords[unsupported]-xy[unsupported],edge_z[unsupported],band)
                projected[unsupported] = np.where(np.isfinite(inside),2*edge_z[unsupported]-inside,edge_z[unsupported])
    d0,d1 = distance
    fraction = np.divide(d0,d0+d1,out=np.full_like(d0,.5),where=d0+d1>1e-11)
    z = heights[0]+fraction*(heights[1]-heights[0]) if grade_from is None else projected
    if np.any(abs(heights[0]-heights[1])>band):
        raise ValueError('The two source road ends must belong to the selected physical layer')
    return np.column_stack((xy,z)),faces.reshape(-1,3),len(stations)


def approach_grade(surface, region, direction, reference, band):
    faces = surface.tree.query(region, predicate='intersects')
    patches = shapely.intersection(surface.polys[faces], region)
    area = shapely.area(patches)
    occupied = area > GRID_M**2
    faces, patches, area = faces[occupied], patches[occupied], area[occupied]
    xy = shapely.get_coordinates(shapely.point_on_surface(patches))
    floor = abs(plane_z(surface.tri[faces], xy) - reference) <= band
    tri, area = surface.tri[faces[floor]], area[floor]
    if not len(tri):
        return dict(area_m2=0., p95_deg=None, max_deg=None)
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    angles = np.degrees(np.arctan2(abs(normal[:, :2] @ direction), normal[:, 2]))
    order = np.argsort(angles)
    rank = np.searchsorted(np.cumsum(area[order]), .95*area.sum())
    return dict(area_m2=float(area.sum()), p95_deg=float(angles[order[rank]]), max_deg=float(angles.max()))


def repair_connection_closures(roads, selections, level_m):
    roads = dict(roads,meshes=list(roads['meshes']))
    indices = {mesh['id']:i for i,mesh in enumerate(roads['meshes'])}
    reports = []
    for row in selections:
        index = indices[row['mesh']]
        mesh = roads['meshes'][index]
        if mesh.get('kind')!='connection_closure' or not row.get('evidence'):
            raise ValueError('Select a source-supported road connection and both of its end sections')
        ends = [mesh['from_mesh_id'],mesh['to_mesh_id']]
        lines = [shapely.LineString(row[key]) for key in ('from_edge_xy_m','to_edge_xy_m')]
        if min(line.length for line in lines)<=GRID_M:
            raise ValueError('Provide the full edge at each road end')
        start = np.asarray(lines[0].coords[0])
        far = np.asarray(lines[1].coords)
        if np.linalg.norm(far[-1]-start)<np.linalg.norm(far[0]-start):
            lines[1] = shapely.reverse(lines[1])
        refs = [TopSurface([roads['meshes'][indices[end]]]) for end in ends]
        footprint = shapely.union_all(TopSurface([mesh]).polys,grid_size=1e-11)
        pieces = shapely.get_parts(footprint)
        parts = [(piece,[connector_part_edge(line,piece) for line in lines]) for piece in pieces]
        band = row.get('height_band_m',level_m)
        reference = row['reference_z_m']
        approach = row.get('blend_parent')
        blend = {}
        if approach:
            moving = ends.index(approach)
            width = float(row['blend_m'])
            if width<=0:
                raise ValueError('Provide a positive approach length for the selected pavement')
            guides, sections = [], []
            for piece,edges in parts:
                xyz,triangles,_ = fit_connector_part(piece,edges,refs,reference,band,grade_from=1-moving)
                guides.append(dict(vertices=xyz,faces=triangles))
                cap = edges[moving]
                along = np.diff(np.asarray(cap.coords)[[0,-1],:2],axis=0)[0]
                transverse = np.array([-along[1],along[0]])/np.linalg.norm(along)*(width+MATCH_M)
                knots = shapely.points(xyz[:,:2])
                knots = knots[shapely.distance(knots,cap)<=2e-6]
                centers = shapely.get_coordinates(shapely.line_interpolate_point(cap,shapely.line_locate_point(cap,knots)))
                sections.extend(shapely.linestrings(np.stack((centers-transverse,centers+transverse),axis=1)))
            fixed = TopSurface([roads['meshes'][indices[ends[1-moving]]],*guides])
            line = shapely.union_all([edges[moving] for _,edges in parts])
            adjoining = shapely.union_all([shapely.LineString(xy) for xy in row.get('preserve_edges_xy_m',[])])
            fitted,stats = fit_shared_edge(roads['meshes'][indices[approach]],fixed,line,width,band,adjoining,sections)
            roads['meshes'][indices[approach]] = fitted
            cross = np.diff(np.asarray(lines[moving].coords)[[0,-1], :2], axis=0)[0]
            direction = np.array([-cross[1], cross[0]]) / np.linalg.norm(cross)
            region = line.buffer(width, quad_segs=4)
            before = approach_grade(refs[moving],region,direction,reference,band)
            refs[moving] = TopSurface([fitted])
            after = approach_grade(refs[moving],region,direction,reference,band)
            blend = dict(blend_parent=approach,blend_m=width,approach_fit=stats,
                         approach_grade=dict(before=before,after=after))
        vertices,faces = [],[]
        station_count = 0
        for piece,edges in parts:
            xyz,part_faces,count = fit_connector_part(piece,edges,refs,reference,band)
            faces.extend((part_faces+len(vertices)).tolist())
            vertices.extend(xyz.tolist())
            station_count += count
        roads['meshes'][index] = dict(mesh,vertices=vertices,faces=faces)
        reports.append(dict(id=row['id'],mesh=mesh['id'],road_ends=ends,source_stations=station_count,
                            area_m2=float(footprint.area),parts=len(pieces),triangles=len(faces),**blend))
    return roads,reports


def preserve_curb_faces(additions, sidewalks):
    profiles = [m['source_condition'] for m in sidewalks if m.get('source_condition',{}).get('fit_road_edge')]
    _,hits = curb_fronts(additions,sidewalks,profiles)
    reach = {}
    for hit in hits:
        key = hit['strip']
        reach[key] = max(reach.get(key,0.),hit['obstruction_offset_m']+2*MATCH_M)
    panels = []
    for mesh in sidewalks:
        if mesh['id'] not in reach:
            continue
        profile,_ = joined_strip(mesh['source_condition'])
        line = shapely.LineString(profile['polyline_local_xyz_m'])
        xyz = np.asarray(mesh['vertices'])
        sides = mesh['faces'][mesh['top_face_count']:]
        for first,second in zip(sides[::2],sides[1::2]):
            a,b,c = xyz[first]
            d = xyz[second[-1]]
            if (np.linalg.norm(a[:2]-d[:2])>GRID_M or np.linalg.norm(b[:2]-c[:2])>GRID_M or
                    max(line.distance(shapely.Point(v[:2])) for v in (a,b))>.00015):
                continue
            edge = b[:2]-a[:2]
            length = np.linalg.norm(edge)
            if length<=GRID_M:
                continue
            normal = np.array([-edge[1],edge[0]])*reach[mesh['id']]/length
            xy = np.array([a[:2]-normal,b[:2]-normal,b[:2]+normal,a[:2]+normal])
            upper = np.maximum([a[2],b[2]],[d[2],c[2]])[[0,1,1,0]]+.0005
            lower = np.minimum([a[2],b[2]],[d[2],c[2]])[[0,1,1,0]]-.0005
            ids = [[0,1,2],[0,2,3]]
            panels.append((np.column_stack((xy,upper))[ids],np.column_stack((xy,lower))[ids]))
    return clear_curb_fronts(additions,panels)


def append_bank_faces(terrain, faces, roads, sidewalks, band, clearance, *, pavement=None):
    old = np.asarray(terrain.get('seam_vertices',[]),dtype=float).reshape(-1,3)
    indices = np.asarray(terrain.get('seam_faces',[]),dtype=int).reshape(-1,3)
    new = np.asarray(faces,dtype=float).reshape(-1,3,3)
    additions = dict(vertices=[],faces=[],seam_vertices=new.reshape(-1,3).tolist(),
                     seam_faces=np.arange(new.size//3).reshape(-1,3).tolist())
    additions = preserve_curb_faces(additions,sidewalks)
    retained = list(terrain.get('observed_bank_faces_enu_m',[]))
    if roads['meshes']:
        if pavement is None:
            pavement = TopSurface(roads['meshes'])
        inspected = set()
        overlaps = terrain_intrusions(additions,pavement,band,clearance,inspected_banks=inspected)
        if inspected:
            xyz = np.asarray(additions['seam_vertices'])[np.asarray(additions['seam_faces'])[sorted(inspected)]]
            additions['observed_bank_faces_enu_m'] = xyz.tolist()
            retained = np.unique(np.asarray(retained+xyz.tolist()),axis=0).tolist()
        if overlaps:
            additions = clear_intrusions(additions,pavement,overlaps,band,clearance)
    new = np.asarray(additions['seam_vertices'])[np.asarray(additions['seam_faces'],dtype=int).reshape(-1,3)]
    triangles = np.concatenate((old[indices],new))
    start = np.lexsort((triangles[:,:,2],triangles[:,:,1],triangles[:,:,0]),axis=1)[:,0]
    order = (start[:,None]+np.arange(3))%3
    ordered = np.take_along_axis(triangles,order[:,:,None],axis=1)
    _,first = np.unique(np.round(ordered,9).reshape(-1,9),axis=0,return_index=True)
    added = new[np.sort(first[first>=len(indices)])-len(indices)].reshape(-1,3)
    if retained:
        terrain = dict(terrain,observed_bank_faces_enu_m=retained)
    if not len(added):
        return terrain
    if 'seam_face_parents' in terrain:
        parents = np.r_[terrain['seam_face_parents'],np.full(len(added)//3,-1,dtype=int)]
        terrain = dict(terrain,seam_face_parents=parents)
    return dict(terrain,seam_vertices=terrain.get('seam_vertices',[])+added.tolist(),
                seam_faces=terrain.get('seam_faces',[])+(len(old)+np.arange(len(added)).reshape(-1,3)).tolist())


def repair_surface_joins(roads, terrain, sidewalks, selections, level_m, clearance_m=.003):
    roads = dict(roads,meshes=list(roads['meshes']))
    meshes = {m['id']:m for m in [*roads['meshes'],*sidewalks]}
    by_id = {m['id']:i for i,m in enumerate(roads['meshes'])}
    meshes['terrain'] = terrain
    surfaces = {}
    groups = defaultdict(list)
    for row in selections:
        fixed,moving = row['surfaces']
        mode = row['mode']
        if not row.get('evidence') or mode not in ('bank','smooth') or fixed==moving:
            raise ValueError('A join needs two distinct surface IDs, its source evidence and a repair mode')
        if mode=='bank' and moving!='terrain':
            raise ValueError('Use the adjoining terrain as the second surface of a bank')
        groups[(mode,fixed,moving,float(row.get('blend_m',1.)),float(row.get('height_band_m',level_m)))].append(row)
    records = []
    walls = []
    joins = {}
    for key, rows in groups.items():
        mode,fixed,moving,width,band = key
        if width<=0 or band<=0:
            raise ValueError('Join height band and pavement blend must be positive')
        for surface in (fixed,moving):
            if surface not in surfaces:
                surfaces[surface] = TopSurface([meshes[surface]])
        a,b = surfaces[fixed],surfaces[moving]
        points = [shapely.Point(r['seed_xy_m']) for r in rows]
        regions = [shapely.Polygon(r['polygon_xy_m']) if r.get('polygon_xy_m') else p.buffer(r.get('reach_m',20.))
                   for r,p in zip(rows,points)]
        strip = meshes[fixed].get('source_condition')
        if mode=='bank' and strip and strip.get('fit_road_edge'):
            profile,_ = joined_strip(strip)
            front = shapely.LineString(profile['polyline_local_xyz_m'])
            half_width = profile['width_m']/2
            curb = front.buffer(half_width)
            regions = [scope.difference(curb) if front.distance(p)>half_width else scope
                       for scope,p in zip(regions,points)]
        scope = shapely.union_all(regions)
        z = np.array([r['reference_z_m'] for r in rows])
        domains = [local_domain(s,scope,z.min()-max(1.,band),z.max()+max(1.,band)) for s in (a,b)]
        line = contact_lines(domains,scope,mode=='bank')
        if line.is_empty or any(line.distance(p)>max(.05,4*MATCH_M) for p in points):
            raise ValueError('The indicated meshes do not meet at the registered join: '+rows[0]['id'])
        joins[key] = line,domains[1],float(np.median(z))
    order = TopologicalSorter()
    for mode,fixed,moving,width,band in groups:
        if mode=='smooth':
            order.add(moving,fixed)
    rank = {value:i for i,value in enumerate(order.static_order())}
    for key in sorted(groups,key=lambda k:(k[0]=='bank',rank.get(k[2],0))):
        mode,fixed,moving,width,band = key
        line,outer,z = joins[key]
        a,b = surfaces[fixed],surfaces[moving]
        if mode=='bank':
            fresh = bank_faces(line,a,b,outer,z,band)
            walls.extend(fresh)
            stats = dict(new_faces=len(fresh))
        else:
            adjoining = shapely.union_all([v[0] for k,v in joins.items() if k!=key and k[0]=='smooth' and k[2]==moving])
            meshes[moving],stats = fit_shared_edge(meshes[moving],a,line,width,band,adjoining)
            roads['meshes'][by_id[moving]] = meshes[moving]
            surfaces[moving] = TopSurface([meshes[moving]])
        records.append(dict(surfaces=[fixed,moving],mode=mode,selected=[r['id'] for r in groups[key]],
                            length_m=float(line.length),**stats))
    if walls:
        terrain = append_bank_faces(terrain,walls,roads,sidewalks,level_m,clearance_m)
    return roads,terrain,records
