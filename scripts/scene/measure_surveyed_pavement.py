"""Measure the two sides of a registered pavement boundary in a local ground survey."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def fit_bank(along, across, z, offset):
    if len(z) < 6 or np.ptp(along) < .7 or np.ptp(across) < .25:
        return None
    design = np.column_stack((np.ones(len(z)), along, across))
    initial = np.linalg.lstsq(design, z, rcond=None)[0]
    residual = z - design @ initial
    deviations = np.abs(residual - np.median(residual))
    keep = deviations <= max(.035, 4 * np.median(deviations))
    design, z = design[keep], z[keep]
    if len(z) < 6:
        return None
    coefficients, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    if rank != 3:
        return None
    residual = z - design @ coefficients
    covariance = (residual @ residual / (len(z) - 3)) * np.linalg.pinv(design.T @ design)
    probe = np.array([1., 0., offset])
    return dict(points=len(z), edge_z_m=float(coefficients[0]), across_grade=float(coefficients[2]),
                probe_z_m=float(probe @ coefficients), edge_se_m=float(np.sqrt(max(0., covariance[0, 0]))),
                probe_se_m=float(np.sqrt(max(0., probe @ covariance @ probe))),
                along_range_m=[float(design[:, 1].min()), float(design[:, 1].max())],
                across_range_m=[float(design[:, 2].min()), float(design[:, 2].max())])


def measure_section(site, points, tree, along_limit, inner, outer):
    center = np.asarray(site['xy_m'], dtype=float)
    normal = np.asarray(site['normal_xy'], dtype=float)
    length = np.linalg.norm(normal)
    offsets = site['offsets_m']
    if length == 0 or not -outer <= offsets[0] <= 0 <= offsets[1] <= outer:
        raise ValueError(f"Check the normal and signed probe offsets at {site['id']}")
    normal = normal / length
    local = points[tree.query_ball_point(center, np.hypot(along_limit, outer))]
    xy = local[:, :2] - center
    along, across = xy @ [-normal[1], normal[0]], xy @ normal
    banks = []
    for side, offset in zip((-1, 1), offsets, strict=True):
        selected = (np.abs(along) <= along_limit) & (side*across >= inner) & (side*across <= outer)
        banks.append(fit_bank(along[selected], across[selected], local[selected, 2], offset))
    bracketed = []
    for bank in banks:
        height = None
        if bank is not None:
            start, end = bank['along_range_m']
            if start <= 0 <= end:
                height = bank['probe_z_m']
        bracketed.append(height)
    result = dict(section=site, banks=banks, bracketed_probe_heights_m=bracketed,
                  edge_difference_m=None, probe_difference_m=None,
                  edge_ci95_half_m=None, probe_ci95_half_m=None)
    if all(b is not None for b in banks):
        a, b = banks
        for key in ('edge', 'probe'):
            result[key+'_difference_m'] = b[key+'_z_m'] - a[key+'_z_m']
            result[key+'_ci95_half_m'] = float(1.96*np.hypot(a[key+'_se_m'], b[key+'_se_m']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sections', required=True, type=Path, help='JSON with sections in map-local XY metres')
    parser.add_argument('--survey', action='append', nargs=2, required=True, metavar=('NPZ', 'ARRAY'),
                        help='Registered ground XYZ in metres. Repeat for adjoining tiles from the same survey.')
    parser.add_argument('--along-m', default=1.6, type=float, help='Half length on each side of the station')
    parser.add_argument('--bank-limits-m', nargs=2, type=float, default=(.12, 1.3), metavar=('INNER', 'OUTER'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    inner, outer = args.bank_limits_m
    if not (args.along_m > 0 and 0 <= inner < outer):
        parser.error('Supply a positive survey window with the inner bank limit below the outer limit')
    tiles = []
    for path, key in args.survey:
        with np.load(path) as data:
            tile = np.asarray(data[key][:, :3], dtype=float)
        tiles.append(tile[np.isfinite(tile).all(axis=1)])
    points = np.unique(np.concatenate(tiles), axis=0)
    tree = cKDTree(points[:, :2])
    sections = json.loads(args.sections.read_bytes())['sections']
    rows = [measure_section(s, points, tree, args.along_m, inner, outer) for s in sections]
    report = dict(sections=str(args.sections), survey_tiles=args.survey, ground_points=len(points),
                  along_m=args.along_m, bank_limits_m=[inner, outer], rows=rows,
                  measured_pairs=sum(r['probe_difference_m'] is not None for r in rows),
                  bracketed_pairs=sum(None not in r['bracketed_probe_heights_m'] for r in rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + '\n')
    print(f"{report['measured_pairs']}/{len(rows)} sections with two fitted banks, "
          f"{report['bracketed_pairs']} with returns spanning the station on both sides", flush=True)


if __name__ == '__main__':
    main()
