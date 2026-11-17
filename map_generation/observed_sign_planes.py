"""Fit selected sign pixels to their measured LiDAR plane."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def fit_lidar_rectangle(poses, intrinsics, observations, depth_support, reference_face=None):
    """Recover a rigid rectangular face, including observed pitch and roll.

    Fit the selected LiDAR face points and calibrated image corners jointly.
    """
    points = np.asarray(depth_support['local_points_m'], float)
    plane_center = points.mean(0)
    _, singular_values, axes = np.linalg.svd(points-plane_center, full_matrices=False)
    normal = axes[-1]
    if normal @ (poses[0][0]-plane_center) < 0:
        normal = -normal
    target = np.asarray([o['corners_uv'] for o in observations], float)
    position, rotation = poses[0]
    rays = (rotation @ np.linalg.solve(intrinsics, np.c_[target[0], np.ones(4)].T)).T
    lengths = ((plane_center-position) @ normal) / (rays @ normal)
    raw = position + rays*lengths[:, None]
    right = (raw[1]+raw[2]-raw[0]-raw[3])/2
    up = (raw[0]+raw[1]-raw[2]-raw[3])/2
    width, height = np.linalg.norm(right), np.linalg.norm(up)
    right = right/width
    up = up - right*np.dot(up, right)
    up = up/np.linalg.norm(up)
    normal = np.cross(right, up)
    basis = np.column_stack([right, up, normal])
    signs = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float)
    sigma = float(depth_support.get('plane_uncertainty_m', depth_support['depth_uncertainty_m']))
    if reference_face is None:
        start = np.r_[raw.mean(0), Rotation.from_matrix(basis).as_rotvec(), np.log([width, height])]
        scales = np.r_[10., 10., 10., 1., 1., 1., 1., 1.]
    else:
        anchor = np.asarray(reference_face['center_local_xyz_m'])
        right = np.asarray(reference_face['tangent_xyz'])
        up = np.asarray(reference_face.get('up_xyz', [0, 0, 1.]))
        fixed = np.column_stack([right, up, np.cross(right, up)])
        delta = raw.mean(0)-anchor
        start = np.r_[delta@right, delta@up, np.log([width, height])]
        scales = np.array([10., 10., 1., 1.])

    def frame(parameters):
        if reference_face is None:
            center, basis = parameters[:3], Rotation.from_rotvec(parameters[3:6]).as_matrix()
            w, h = np.exp(parameters[6:])
        else:
            basis = fixed
            center = anchor + basis[:, 0]*parameters[0] + basis[:, 1]*parameters[1]
            w, h = np.exp(parameters[2:])
        corners = center + signs[:, 0, None]*basis[:, 0]*w/2 + signs[:, 1, None]*basis[:, 1]*h/2
        return center, basis, corners

    def residual(parameters):
        center, basis, corners = frame(parameters)
        errors = []
        for (position, rotation), uv in zip(poses, target):
            projected = (corners-position) @ rotation @ intrinsics.T
            errors.extend((projected[:, :2]/projected[:, 2:] - uv).ravel())
        errors.extend(((points-center) @ basis[:, 2])/sigma)
        return np.asarray(errors)

    fitted = least_squares(residual, start, x_scale=scales, max_nfev=1500)
    if not fitted.success:
        raise ValueError('Source LiDAR face fit did not converge: '+fitted.message)
    center, basis, corners = frame(fitted.x)
    ray_errors = []
    for (position, rotation), uv in zip(poses, target):
        directions = (rotation @ np.linalg.solve(intrinsics, np.c_[uv, np.ones(4)].T)).T
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        delta = corners-position
        ray_errors.extend(np.linalg.norm(delta-directions*np.sum(delta*directions, axis=1)[:, None], axis=1).tolist())
    plane_errors = (points-center) @ basis[:, 2]
    return corners, ray_errors, dict(
        model='lidar_planar_rectangle', optimizer='scipy.optimize.least_squares',
        successful=bool(fitted.success), evaluations=int(fitted.nfev),
        source_evidence=depth_support['source_evidence'], source_point_count=len(points),
        plane_uncertainty_m=sigma, initial_plane_singular_values_m=singular_values.tolist(),
        plane_residual_rms_m=float(np.sqrt(np.mean(plane_errors**2))),
        plane_residual_max_abs_m=float(np.max(np.abs(plane_errors))),
        squared_pixel_error=float(np.sum(residual(fitted.x)[:len(poses)*8]**2)),
        joint_weighted_squared_residual=float(2*fitted.cost),
        shared_plane_sign_id=reference_face['id'] if reference_face else None,
        raw_ray_plane_corners_xyz_m=raw.tolist(), up_xyz=basis[:, 1].tolist(),
        scope='Selected source LiDAR plane and calibrated face corners determine metric pose and size, including tilt. Sparse scans, manual pixel corners and source timing remain measurement uncertainty; native installation/view validation required.')


def fit_vertical_lidar_plane(points, *, max_tilt_deg):
    """Fit a vertical face within the supplied tilt tolerance.

    Check the measured plane against max_tilt_deg before fitting its XY normal.
    """
    points = np.asarray(points, float)
    center = points.mean(0)
    _, singular_values, axes = np.linalg.svd(points-center, full_matrices=False)
    normal = axes[-1]
    tilt_deg = float(np.degrees(np.arcsin(abs(normal[2]))))
    evidence = dict(center_local_xyz_m=center.tolist(),
                    unconstrained_normal_xyz=normal.tolist(),
                    singular_values_m=singular_values.tolist(),
                    measured_tilt_from_vertical_deg=tilt_deg,
                    max_tilt_deg=float(max_tilt_deg), source_point_count=len(points))
    if tilt_deg > max_tilt_deg:
        error = ValueError('Source points do not support this vertical face; '
                           'retain the estimate and obtain independent source geometry.')
        error.source_plane_evidence = evidence
        raise error
    _, _, axes_xy = np.linalg.svd(points[:, :2]-center[:2], full_matrices=False)
    normal = np.r_[axes_xy[-1], 0.]
    evidence['normal_xyz'] = normal.tolist()
    evidence['plane_residual_rms_m'] = float(np.sqrt(np.mean(((points-center)@normal)**2)))
    return center, normal, evidence
