"""Convert material samples into tileable base color textures."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def overlap_periodic(tile, fraction=.125):
    for axis in (0, 1):
        data = np.moveaxis(tile, axis, 0)
        overlap = max(2, int(round(len(data) * fraction)))
        weight = (.5 - .5 * np.cos(np.linspace(0, np.pi, overlap))).reshape((-1,) + (1,) * (data.ndim - 1))
        blend = data[-overlap:] * (1 - weight) + data[:overlap] * weight
        tile = np.moveaxis(np.concatenate([blend, data[overlap:-overlap]], axis=0), 0, axis)
    return tile


def make_tile(image_path, target, material, crop=None):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read material sample: {image_path}")
    if crop:
        x0, y0, x1, y1 = crop
        image = image[y0:y1, x0:x1]
    h, w = image.shape[:2]
    side = min(h, w)
    if side < 4:
        raise ValueError(f"Material crop is too small: {image_path}")
    raw = image[(h-side)//2:(h+side)//2, (w-side)//2:(w+side)//2].astype(np.float32) / 255
    linear = np.where(raw <= .04045, raw / 12.92, ((raw + .055) / 1.055) ** 2.4)
    luminance = linear @ np.array([.0722, .7152, .2126], np.float32)
    broad = cv2.GaussianBlur(luminance, (0, 0), max(side / 12, 1))
    detail = np.clip(luminance / np.maximum(broad, 1e-5), .65, 1.4)
    if 'detail_gain' in material:
        gain = float(material['detail_gain'])
        if not math.isfinite(gain) or gain < 0:
            raise ValueError('Expected a finite nonnegative material detail gain')
        detail = 1 + gain * (detail - 1)
    tile = np.clip(detail[..., None] * np.array(material['linear_color_choice'][::-1]), 0, 1)
    tile = np.where(tile <= .0031308, tile * 12.92, 1.055 * tile ** (1/2.4) - .055)
    periodic = material.get('periodic_method', 'mirror')
    if periodic == 'overlap':
        tile = overlap_periodic(tile)
    elif periodic == 'mirror':
        tile = np.concatenate([tile, tile[:, ::-1]], axis=1)
        tile = np.concatenate([tile, tile[::-1]], axis=0)
    elif periodic != 'repeat':
        raise ValueError('Unknown periodic_method: ' + periodic)
    if not cv2.imwrite(str(target), np.rint(tile * 255).astype(np.uint8)):
        raise OSError(f"Cannot save material tile: {target}")
    return dict(texture=str(target.resolve()), periodic_method=periodic, sample_size_px=side,
                processing=f'Central square, low-frequency illumination normalization, explicit linear color choice, {periodic} periodic tile.')


def materialize(root, photo_periods, detail_gains=None):
    detail_gains = detail_gains or {}
    retained = root / 'reused_materials.json'
    materials = json.loads(retained.read_text()) if retained.is_file() else {}
    changed = materials.keys() & (photo_periods.keys() | detail_gains.keys())
    if changed:
        raise ValueError(f"Select enhance to change the finish of {sorted(changed)}")
    photos = {}
    photo_only = set()
    index = root / 'cases.json'
    paths = ([root / Path(item).parent.name / 'case.json' for item in json.loads(index.read_text())]
             if index.is_file() else sorted(root.glob('*/case.json')))
    for path in paths:
        spec = json.loads(path.read_text())
        family, material = path.parent.name, spec['material']
        if family in detail_gains:
            material = dict(material, detail_gain=detail_gains[family])
        generated = path.parent / 'generated/generated_000.png'
        receipt = generated.parent / 'result.json'
        if receipt.is_file() and json.loads(receipt.read_text()).get('generated_frames') == 0:
            if family not in photo_periods:
                raise ValueError(f"No generated image for {family}; select a new crop or a photographic candidate")
            photo_only.add(family)
        else:
            tile = make_tile(generated, path.parent / 'basecolor.png', material, material.get('generated_crop_xyxy'))
            materials[family] = {**material, **tile, 'generated': str(generated.resolve()), 'source': spec['source']}
        if family in photo_periods:
            period = photo_periods[family]
            if not math.isfinite(period) or period <= 0:
                raise ValueError(f"Expected a positive photo repeat length in metres for {family}")
            sample = path.parent / 'av2_reference.png'
            tile = make_tile(sample, path.parent / 'basecolor_photo.png', material)
            photos[family] = {**material, **tile, 'period_m': period, 'photo': str(sample.resolve()), 'source': spec['source']}
    unknown = (photo_periods.keys() | detail_gains.keys()) - (materials.keys() | photo_only)
    if unknown:
        raise ValueError(f"No material case for {sorted(unknown)}")
    if photo_only:
        (root / 'materials.json').unlink(missing_ok=True)
    else:
        (root / 'materials.json').write_text(json.dumps({'materials': materials}, indent=2) + '\n')
    if photos:
        (root / 'materials_photo.json').write_text(json.dumps({'materials': {**materials, **photos}}, indent=2) + '\n')
    else:
        (root / 'materials_photo.json').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--photo-candidate', nargs=2, metavar=('FAMILY', 'PERIOD_M'), action='append', default=[],
                        help='Also tile the selected source crop at this world-space repeat length')
    parser.add_argument('--detail-gain', nargs=2, metavar=('FAMILY', 'GAIN'), action='append', default=[],
                        help='Scale grain contrast around the base color of a selected family')
    args = parser.parse_args()
    materialize(args.root, {family: float(period) for family, period in args.photo_candidate},
                {family: float(gain) for family, gain in args.detail_gain})


if __name__ == '__main__':
    main()
