"""Compare pavement markings before and after mesh import."""
import numpy as np,shapely,trimesh
from scipy.spatial import cKDTree
from map_generation.road_markings import plane_heights

def assess_saved_paint_surface(expected,saved):
    e,a=np.asarray(expected,dtype=float),np.asarray(saved,dtype=float)
    eu=shapely.union_all(shapely.polygons(e[:,:,:2]),grid_size=1e-7)
    au=shapely.union_all(shapely.polygons(a[:,:,:2]),grid_size=1e-7)
    lost,added=eu.difference(au),au.difference(eu)
    lost_far,added_far=eu.difference(au.buffer(.001)),au.difference(eu.buffer(.001))
    vd=cKDTree(a.reshape(-1,3)).query(e.reshape(-1,3))[0].reshape(-1,3)
    affected=np.flatnonzero((vd>.001).any(1))
    area=np.linalg.norm(np.cross(e[:,1]-e[:,0],e[:,2]-e[:,0]),axis=1)/2
    longest=np.linalg.norm(e-np.roll(e,1,axis=1),axis=2).max(1)
    altitude=np.divide(2*area,longest,out=np.zeros(len(e)),where=longest>0)
    def samples(t):return np.concatenate([t.reshape(-1,3),t.mean(1),((t+np.roll(t,1,axis=1))*.5).reshape(-1,3)])
    def surface_distances(t,points):
        mesh=trimesh.Trimesh(vertices=t.reshape(-1,3),faces=np.arange(t.size//3).reshape(-1,3),process=False)
        distances=[];height=[]
        for start in range(0,len(points),1024):
            q=points[start:start+1024];closest,d,_=trimesh.proximity.closest_point(mesh,q)
            distances.extend(d);height.extend(abs(closest[:,2]-q[:,2]))
        values=np.asarray(distances)
        return dict(samples=len(points),finite=bool(np.isfinite(values).all()),maximum_distance_m=float(values.max()),over1mm=int((values>.001).sum()),maximum_closest_point_z_difference_m=float(max(height)))
    def vertical_comparison(t,points):
        normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);t=t[abs(normal[:,2])>0]
        tree=shapely.STRtree(shapely.polygons(t[:,:,:2]));pairs=tree.query(shapely.points(points[:,:2]),predicate='covered_by')
        differences=np.full(len(points),np.inf)
        if len(pairs[0]):
            dz=abs(plane_heights(t[pairs[1]],points[pairs[0],:2])-points[pairs[0],2])
            np.minimum.at(differences,pairs[0],dz)
        valid=np.isfinite(differences)
        return dict(samples=len(points),exact_xy_supported=int(valid.sum()),outside_other_exact_xy=int((~valid).sum()),maximum_height_difference_m=float(differences[valid].max())if valid.any()else None)
    es,as_=samples(e),samples(a)
    return dict(expected_triangles=len(e),saved_triangles=len(a),expected_footprint_m2=float(eu.area),saved_footprint_m2=float(au.area),
        lost_footprint_m2=float(lost.area),added_footprint_m2=float(added.area),lost_beyond_1mm_footprint_m2=float(lost_far.area),added_beyond_1mm_footprint_m2=float(added_far.area),
        lost_footprint_geometry=shapely.to_geojson(lost),added_footprint_geometry=shapely.to_geojson(added),
        affected_source_faces=len(affected),affected_source_total_area_m2=float(area[affected].sum()),maximum_affected_source_altitude_m=float(altitude[affected].max())if len(affected)else 0.,
        affected_source_faces_details=[dict(face=int(i),vertices=e[i].tolist(),area_m2=float(area[i]),altitude_m=float(altitude[i]),vertex_to_saved_vertex_m=vd[i].tolist())for i in affected],
        expected_samples_to_saved_surface=surface_distances(a,es),saved_samples_to_expected_surface=surface_distances(e,as_),
        expected_to_saved_vertical=vertical_comparison(a,es),saved_to_expected_vertical=vertical_comparison(e,as_),
        scope='Compare triangle vertices, edge midpoints, centroids, XY footprints, surface distances, and heights at '
              'shared XY. The 1 mm buffer is diagnostic.')
