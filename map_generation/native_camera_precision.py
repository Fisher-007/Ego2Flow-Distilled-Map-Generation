"""Measure projection errors in CARLA camera transforms."""
from itertools import product
import numpy as np

CV_FROM_CARLA_CAMERA = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)


def pixel_geometry_error(calibration, expected, actual):
    k = np.asarray(calibration['K'])
    uv = np.array([[u, v] for u in [0., (calibration['width']-1)/2, calibration['width']-1]
                   for v in [0., (calibration['height']-1)/2, calibration['height']-1]])
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T
    errors = []
    for depth in [2., 20.]:
        world = (rays*depth) @ CV_FROM_CARLA_CAMERA @ expected[:3, :3].T + expected[:3, 3]
        camera = (world-actual[:3, 3]) @ actual[:3, :3] @ CV_FROM_CARLA_CAMERA.T
        pixels = camera @ k.T
        errors.extend(np.linalg.norm(pixels[:, :2]/pixels[:, 2:3]-uv, axis=1).tolist())
    return float(max(errors))


CAMERA_GEOMETRY_CRITERION = (
    'Translation <1mm; raw calibrated border/centre rays at 2m and20m <0.5px; '
    'residual after the commanded float32 metre-to-centimetre-to-metre translation roundtrip <0.1px. '
    'Original poses and raw ray discrepancies remain recorded; images are unchanged.')


def camera_location_command(calibration, expected):
    base = expected[:3, 3].astype(np.float32)

    def projected_error(command):
        rendered = expected.copy()
        rendered[:3, 3] = command * np.float32(100.) * np.float32(.01)
        return pixel_geometry_error(calibration, expected, rendered)

    if projected_error(base) < .5:
        return base
    choices = [[np.nextafter(v, np.float32(-np.inf)), v,
                np.nextafter(v, np.float32(np.inf))] for v in base]
    candidates = [np.asarray(values, dtype=np.float32) for values in product(*choices)]
    return min(candidates, key=projected_error)


def camera_geometry_error(calibration, expected, actual, command_translation=None):
    serialized = expected.copy()
    commanded = expected[:3, 3] if command_translation is None else np.asarray(command_translation)
    serialized[:3, 3] = commanded.astype(np.float32) * np.float32(100.) * np.float32(.01)
    return dict(
        translation_m=float(np.max(np.abs(actual[:3, 3]-expected[:3, 3]))),
        rotation=float(np.max(np.abs(actual[:3, :3]-expected[:3, :3]))),
        calibrated_ray_max_px=pixel_geometry_error(calibration, expected, actual),
        ue_translation_residual_m=float(np.max(np.abs(actual[:3, 3]-serialized[:3, 3]))),
        ue_roundtrip_residual_ray_max_px=pixel_geometry_error(calibration, serialized, actual))


def camera_geometry_passed(error):
    return (error['translation_m'] < .001
            and error['calibrated_ray_max_px'] < .5
            and error['ue_roundtrip_residual_ray_max_px'] < .1)
