"""Select native vehicle appearance and fit replay assets to support surfaces."""
import json,math
from collections import Counter
from pathlib import Path
import numpy as np
import shapely
from scripts.scene.build_assets import plane_heights


def wheel_bottoms(hubs, radii, rotation, axle_in_box):
    axle = rotation@axle_in_box
    radial = np.array([0.,0.,1.])-axle*axle[2]
    radial /= max(np.linalg.norm(radial),1e-12)
    return hubs@rotation.T-radii[:,None]*radial,radial[2]


def surface_directory(scene, explicit=None):
    if explicit is not None:
        return Path(explicit)
    root = Path(scene).parent
    if (root/'road_meshes.json').is_file() and (root/'terrain_mesh.json').is_file():
        return root
    return None


class Surface:
    def __init__(self,root):
        root = Path(root)
        roads = json.loads((root/'road_meshes.json').read_text())['meshes']
        surfaces = [('parking' if m.get('surface_role') == 'source_tagged_parking' else 'road', m) for m in roads]
        surfaces.append(('terrain', json.loads((root/'terrain_mesh.json').read_text())))
        walk = root/'pedestrian_meshes.json'
        if walk.is_file():
            surfaces.extend(('walkway', m) for m in json.loads(walk.read_text())['meshes'])
        triangles, kinds = [], []
        for kind, mesh in surfaces:
            faces = mesh['faces'][:mesh.get('top_face_count')]
            if faces:
                tri = np.asarray(mesh['vertices'])[faces]
                normal_z = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])[:,2]
                top = tri[normal_z > 1e-12]
                triangles.append(top)
                kinds.extend([kind]*len(top))
        self.triangles = np.concatenate(triangles)
        self.kinds = np.asarray(kinds)
        self.tree=shapely.STRtree(shapely.polygons(self.triangles[:,:,:2]))
        self.wheel_mounts = {}
        self.wheel_axles = {}

    def register_vehicle(self, actor, spawn_pose):
        import carla
        if actor.type_id in self.wheel_mounts or not actor.type_id.startswith('vehicle.'):
            return
        wheels = actor.get_physics_control().wheels
        if len(wheels) < 4:
            return
        raw = np.array([[w.position.x,w.position.y,w.position.z] for w in wheels])/100.
        radii = np.array([w.radius for w in wheels])/100.
        spawn = np.asarray(spawn_pose.get_matrix())
        local = (raw-spawn[:3,3])@spawn[:3,:3]
        box = actor.bounding_box
        relative = np.asarray(carla.Transform(box.location,box.rotation).get_matrix())
        hubs = (local-relative[:3,3])@relative[:3,:3]
        self.wheel_mounts[actor.type_id] = hubs,radii
        self.wheel_axles[actor.type_id] = relative[1,:3]
        self.world = actor.get_world()

    def contacts(self, xy, reference_z_m=None):
        xy = np.asarray(xy)
        point, face = self.tree.query(shapely.points(xy), predicate='dwithin', distance=1e-7)
        z = plane_heights(self.triangles[face], xy[point])
        heights = np.full(len(xy), -np.inf)
        kinds = np.full(len(xy), 'missing', dtype=object)
        if reference_z_m is not None:
            reference = np.broadcast_to(reference_z_m, (len(xy),))
            order = np.lexsort((abs(z-reference[point]), point))
            unique, first = np.unique(point[order], return_index=True)
            nearest = heights.copy()
            nearest[unique] = z[order[first]]
            level = np.abs(z-nearest[point]) <= .25
            point, face, z = point[level], face[level], z[level]
        order = np.lexsort((face, -z, point))
        unique, first = np.unique(point[order], return_index=True)
        hit = order[first]
        heights[unique], kinds[unique] = z[hit], self.kinds[face[hit]]
        return heights, kinds.tolist()

    def heights(self,xy,reference_z_m=None):
        return self.contacts(xy,reference_z_m)[0]

    def _native_wheel_contact(self, xy, height):
        import carla
        x,y = xy
        labels = {'Roads':'road','RoadLines':'road','Sidewalks':'walkway',
                  'Terrain':'terrain','Ground':'terrain','Bridge':'road'}
        hits = self.world.cast_ray(carla.Location(x,-y,height+.25),carla.Location(x,-y,height-.25))
        surfaces = [(hit.location.z,labels[name]) for hit in hits
                    if (name:=str(hit.label).rsplit('.',1)[-1]) in labels]
        return max(surfaces,default=None)

    def native_wheel_clearances(self, blueprint, box_matrix):
        hubs,radii = self.wheel_mounts[blueprint]
        offsets,_ = wheel_bottoms(hubs,radii,box_matrix[:3,:3],self.wheel_axles[blueprint])
        gaps = []
        for x,y,z in offsets+box_matrix[:3,3]:
            hit = self._native_wheel_contact((x,-y),z)
            gaps.append(float(z-hit[0]) if hit is not None else None)
        return gaps

    def wheel_contacts(self, xy, reference, native_contact):
        if native_contact is None:
            heights,kinds = self.contacts(xy,reference)
            return heights,kinds,[]
        offsets = np.array([[0.,0.],[.02,0.],[-.02,0.],[0.,.02],[0.,-.02]])
        points = xy[:,None]+offsets
        levels = np.repeat(np.broadcast_to(reference,(len(xy),)),len(offsets))
        sampled,kinds = self.contacts(points.reshape(-1,2),levels)
        sampled = sampled.reshape(len(xy),len(offsets))
        heights = sampled[:,0].copy()
        kinds = kinds[::len(offsets)]
        close = np.isfinite(sampled[:,1:]) & np.isfinite(heights[:,None])
        delta = abs(np.subtract(sampled[:,1:],heights[:,None],where=close,out=np.zeros_like(sampled[:,1:])))
        at_edge = np.flatnonzero(np.any((delta>.02)&(delta<=.25),axis=1))
        for i in at_edge:
            hit = native_contact(xy[i],heights[i])
            heights[i],kinds[i] = hit if hit is not None else (-np.inf,'missing')
        return heights,kinds,at_edge.tolist()

    def failed_fit(self, row, xy, kinds, reason):
        box = row['carla_box_pose']
        center = np.asarray(box['center_xyz_m'])
        on_map = any(k != 'missing' for k in kinds) or np.isfinite(
            self.heights([center[:2]*[1.,-1.]],center[2])[0])
        return box, dict(applied=False,reason=reason,
            in_mapped_area=bool(on_map),support_surface_kinds=kinds,support_xy_enu_m=(xy*[1.,-1.]).tolist())

    def fit(self,row,actor):
        from scripts.scene.render_dynamic_av2_view import actor_pose
        extent = actor.bounding_box.extent
        if actor.type_id in self.wheel_mounts:
            box, result = self.fit_wheels(row,*self.wheel_mounts[actor.type_id],
                axle_in_box=self.wheel_axles[actor.type_id],native_contact=self._native_wheel_contact)
        else:
            box, result = self.fit_box(row, np.array([extent.x,extent.y,extent.z]))
        return actor_pose(box,actor.bounding_box),box,result

    def fit_wheels(self, row, hubs, radii, *, axle_in_box=(0.,1.,0.), native_contact=None):
        box = row['carla_box_pose']
        position = np.asarray(box['center_xyz_m'],dtype=float)
        source_rotation = np.asarray(box['rotation_matrix'],dtype=float)
        rotation = source_rotation
        heading = rotation[:2,0]/np.linalg.norm(rotation[:2,0])
        source_bottom = position[2]-abs(rotation[2])@np.asarray(row['dimensions_lwh_m'])/2
        reference = source_bottom
        spans = np.linalg.norm(hubs[:,None,:2]-hubs[None,:,:2],axis=2)
        best = None
        incomplete_trials = 0
        for _ in range(6):
            offset = hubs@rotation.T
            feet,radial_z = wheel_bottoms(hubs,radii,rotation,axle_in_box)
            xy = position[:2]+feet[:,:2]
            enu = xy*[1.,-1.]
            z,kinds,checked = self.wheel_contacts(enu,reference,native_contact)
            missing = ~np.isfinite(z)
            if missing.any():
                incomplete_trials += 1
                z[missing] = self.heights(enu[missing],np.broadcast_to(reference,z.shape)[missing])
                if not np.isfinite(z).all():
                    break
            if np.any(abs(z[:,None]-z[None,:]) > .25+.5*spans):
                if best is None:
                    return self.failed_fit(row,xy,kinds,'Wheel supports lie on different road levels')
                break
            if not missing.any():
                height = float(np.max(z-feet[:,2]))+.003
                gaps = height+feet[:,2]-z
                clearance = float(gaps.max())
                if best is None or clearance < best[0]:
                    best = clearance,height,rotation,xy,kinds,gaps,checked
            slope = np.linalg.lstsq(np.c_[offset[:,:2],np.ones(len(xy))],
                z+radii*radial_z-hubs[:,2]/rotation[2,2],rcond=None)[0][:2]
            normal = np.r_[-slope,1.]
            normal /= np.linalg.norm(normal)
            forward = np.r_[heading,slope@heading]
            forward /= np.linalg.norm(forward)
            fitted = np.column_stack((forward,np.cross(normal,forward),normal))
            if np.max(abs(fitted-rotation)) < .0001:
                break
            rotation,reference = fitted,z
        if best is None:
            return self.failed_fit(row,xy,kinds,'Surface coverage missing')
        _,height,rotation,xy,kinds,gaps,checked = best
        target = position.copy()
        target[2] = height
        center_surface = self.heights([position[:2]*[1.,-1.]],source_bottom)[0]
        result = dict(applied=True,method='native_wheels',source_center_delta_z_m=height-position[2],
            source_bottom_minus_ground_m=float(source_bottom-center_surface) if np.isfinite(center_surface) else None,
            source_rotation_change_max=float(np.max(abs(rotation-source_rotation))),
            support_gaps_m=gaps.tolist(),support_surface_kinds=kinds,support_xy_enu_m=(xy*[1.,-1.]).tolist(),
            wheel_radii_m=radii.tolist(),native_edge_wheels=checked)
        if incomplete_trials:
            result['incomplete_support_trials'] = incomplete_trials
        return dict(center_xyz_m=target.tolist(),rotation_matrix=rotation.tolist()),result

    def fit_box(self,row,ext):
        box = row['carla_box_pose']
        position = np.asarray(box['center_xyz_m'],dtype=float)
        R = np.asarray(box['rotation_matrix'],dtype=float)
        yaw=math.atan2(R[1,0],R[0,0]);forward=np.array([math.cos(yaw),math.sin(yaw)]);side=np.array([-forward[1],forward[0]])
        if row.get('category') == 'PEDESTRIAN':
            source_bottom=position[2]-abs(R[2])@np.asarray(row['dimensions_lwh_m'])/2
            z=float(self.heights((position[:2]*[1.,-1.])[None],source_bottom)[0])
            if not np.isfinite(z):return box,{'applied':False,'reason':'Pedestrian centre support missing; source pose retained'}
            target=position.copy();target[2]=z+abs(R[2])@ext+.005
            target_box={'center_xyz_m':target.tolist(),'rotation_matrix':R.tolist()}
            corners=np.array([[sx*ext[0],sy*ext[1],-ext[2]] for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]])
            support=target+corners@R.T
            ground=self.heights(support[:,:2]*[1.,-1.],support[:,2])
            gaps=[float(q) if np.isfinite(q) else None for q in support[:,2]-ground]
            return target_box,{'applied':True,
                'method':'pedestrian_source_orientation_with_centre_support',
                'source_center_delta_z_m':float(target[2]-position[2]),
                'source_bottom_minus_ground_m':float(source_bottom-z),
                'source_rotation_change_max':0.,'support_gaps_m':gaps,
                'surface_layer_selection':'Nearest exported surface under source XY to original source cuboid bottom',
                'scope':'Pedestrian model translation with the source pose recorded separately. Footprint corners estimate support.'}
        offsets=np.array([sx*ext[0]*.65*forward+sy*ext[1]*.8*side for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]])
        source_bottom=position[2]-abs(R[2])@np.asarray(row['dimensions_lwh_m'])/2
        feet = np.c_[offsets@np.c_[forward,side], np.full(4,-ext[2])]
        xy = position[:2]+offsets
        middle = self.heights([position[:2]*[1.,-1.]],source_bottom)[0]
        reference = middle if np.isfinite(middle) else source_bottom
        wheel_span = np.linalg.norm(offsets[:,None,:]-offsets[None,:,:],axis=2)
        target = position.copy()
        for _ in range(4):
            z, kinds = self.contacts(xy*[1.,-1.], reference)
            if not np.isfinite(z).all():
                return self.failed_fit(row,xy,kinds,'Surface coverage missing')
            if np.any(abs(z[:,None]-z[None,:]) > .25+.5*wheel_span):
                return self.failed_fit(row,xy,kinds,'Wheel supports lie on different road levels')
            coef = np.linalg.lstsq(np.c_[xy-position[:2],np.ones(4)],z,rcond=None)[0]
            normal = np.array([-coef[0],-coef[1],1.]);normal /= np.linalg.norm(normal)
            f = np.r_[forward,coef[:2]@forward];f /= np.linalg.norm(f)
            rotation = np.column_stack([f,np.cross(normal,f),normal])
            target[2] = coef[2]+ext[2]/normal[2]+.005
            support = target+feet@rotation.T
            shift = np.max(np.linalg.norm(support[:,:2]-xy,axis=1))
            xy,reference = support[:,:2],support[:,2]
            if shift < .001:
                break
        actual_ground,kinds = self.contacts(xy*[1.,-1.],reference)
        if not np.isfinite(actual_ground).all():
            return self.failed_fit(row,xy,kinds,'Surface coverage missing')
        gaps=support[:,2]-actual_ground
        lift=max(0.,-float(gaps.min()))
        target[2]+=lift
        gaps+=lift
        target_box={'center_xyz_m':target.tolist(),'rotation_matrix':rotation.tolist()}
        return target_box,{'applied':True,'source_center_delta_z_m':float(target[2]-position[2]),
            'source_bottom_minus_ground_m':float(source_bottom-coef[2]),
            'source_rotation_change_max':float(abs(rotation-R).max()),'support_gaps_m':gaps.tolist(),
            'support_surface_kinds':kinds,'support_xy_enu_m':(xy*[1.,-1.]).tolist(),
            'surface_layer_selection':'Exposed top at the source vehicle level, sampled at the rotated wheel footprint',
            'scope':'Native asset fit at the source XY and yaw, using approximate wheel positions.'}


DIMENSION_MATCHED_CATEGORIES = ('REGULAR_VEHICLE', 'BOX_TRUCK', 'TRUCK', 'LARGE_VEHICLE')


def contact_summary(samples):
    gaps, adjustments, missing, outside = [], [], Counter(), Counter()
    penetration_tolerance_m = .03
    native_gaps, penetrations, no_hit = [], Counter(), Counter()
    worst = {}
    fitted = 0
    for track,fit in samples:
        if not fit:
            continue
        if fit['applied']:
            fitted += 1
            contact = [abs(g) for g in fit['support_gaps_m'] if g is not None]
            gaps.extend(contact)
            if contact:
                worst[track] = max(worst.get(track,0.),max(contact))
            adjustments.append(abs(fit['source_center_delta_z_m']))
            for gap in fit.get('native_wheel_clearances_m',[]):
                if gap is None:
                    no_hit[track] += 1
                else:
                    native_gaps.append(gap)
                    if gap < -penetration_tolerance_m:
                        penetrations[track] += 1
        elif 'in_mapped_area' in fit:
            (missing if fit['in_mapped_area'] else outside)[track] += 1
    def quantiles(values):
        return np.quantile(values,[.5,.95,1]).tolist() if values else []
    return dict(fitted_object_frames=fitted, abs_support_gap_m_quantiles=quantiles(gaps),
                source_z_adjustment_abs_m_quantiles=quantiles(adjustments),
                missing_support_by_track=dict(missing), outside_surface_by_track=dict(outside),
                max_support_gap_m_by_track=worst,
                native_wheel_samples=len(native_gaps)+sum(no_hit.values()),
                minimum_native_wheel_clearance_m=min(native_gaps,default=None),
                penetration_tolerance_m=penetration_tolerance_m,
                penetrating_wheels_by_track=dict(penetrations),missing_native_wheels_by_track=dict(no_hit))


def catalog(world):
    import carla
    result=[]
    for bp in world.get_blueprint_library().filter('vehicle.*'):
        if not bp.has_attribute('number_of_wheels') or bp.get_attribute('number_of_wheels').as_int()<4:continue
        if bp.has_attribute('base_type') and bp.get_attribute('base_type').as_str().lower() not in ('car','van','truck','suv'):continue
        actor=world.try_spawn_actor(bp,carla.Transform(carla.Location(z=1500)))
        if actor is None:continue
        try:
            actor.set_simulate_physics(False);box=actor.bounding_box
            result.append({'blueprint':bp.id,'dimensions_lwh_m':[2*box.extent.x,2*box.extent.y,2*box.extent.z],
                           'base_type':bp.get_attribute('base_type').as_str() if bp.has_attribute('base_type') else None})
        finally:actor.destroy()
    return result


def choose(dimensions,assets,appearance=None,category='REGULAR_VEHICLE'):
    profiles=json.loads((Path(__file__).resolve().parents[2]/'configs/scene/native_vehicle_profiles.json').read_text())
    style=(appearance or {}).get('asset_family') or (appearance or {}).get('body_style')
    required=set((appearance or {}).get('required_body_features',[]))
    if category=='BOX_TRUCK':required.add('enclosed_cargo')
    if category in ('BOX_TRUCK', 'TRUCK', 'LARGE_VEHICLE'):
        style='box_truck' if category=='BOX_TRUCK' else 'large_vehicle'
    candidates=[a for a in assets if a['blueprint'] not in profiles['special_livery']
                and required.issubset(profiles.get('body_features',{}).get(a['blueprint'],[]))
                and (a['base_type']=='car' or a['blueprint'] in profiles.get(style or '',[]))]
    if style in profiles:
        styled=[a for a in candidates if a['blueprint'] in profiles[style]]
        if styled:candidates=styled
    target=np.array(dimensions)
    return min(candidates,key=lambda a:float(np.sum(np.log(np.array(a['dimensions_lwh_m'])/target)**2*[1.,1.,.35])))['blueprint']
