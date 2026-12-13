"""Prepare AV2 image crops for Cosmos material generation."""
import argparse,json,shutil
from pathlib import Path
import cv2,numpy as np
from map_generation.observation_views import source_frame


def observed_color(references):
    colors = []
    light = references[0]['light']
    for ref in references:
        if light not in ('sunlit', 'diffuse') or ref['light'] != light:
            raise ValueError('Choose color references under the same sunlit or diffuse light')
        image = cv2.imread(ref['source_image'])
        x0, y0, x1, y1 = ref['crop_xyxy']
        if image is None or not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
            raise ValueError('Invalid material color crop: ' + ref['source_image'])
        colors.append(np.median(image[y0:y1,x0:x1].reshape(-1, 3), axis=0))
    return np.median(colors, axis=0).astype(np.float32) / 255


def metric_sample(image, crop, patch, selection_dir, source_image):
    camera_path = (selection_dir / patch['camera']).resolve()
    camera = json.loads(camera_path.read_text())
    identity = source_frame(Path(source_image))
    if identity and identity != (camera['log_id'], camera['camera'], camera['timestamp_ns']):
        raise ValueError('Ground patch camera differs from the selected source frame')
    corners = np.asarray(patch['corners_city_xyz'], dtype=float)
    if corners.shape != (4, 3) or not np.isfinite(corners).all():
        raise ValueError('Supply the four ordered city XYZ corners of a ground square')
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    width = float(sides.mean())
    diagonals = np.linalg.norm(corners[:2] - corners[2:], axis=1)
    if width <= 0 or not (np.allclose(sides, width, rtol=.05) and
                          np.allclose(diagonals, width * np.sqrt(2), rtol=.05)):
        raise ValueError('Select a square measured in metres on the road surface')
    pose = np.asarray(camera['city_SE3_camera_cv'])
    cv = (corners - pose[:3, 3]) @ pose[:3, :3]
    if np.any(cv[:, 2] <= 0):
        raise ValueError('The ground sample must be visible in the registered view')
    pixels = cv @ np.asarray(camera['K_av2']).T
    wh = np.array([image.shape[1], image.shape[0]])
    uv = (pixels[:, :2] / pixels[:, 2:] * wh / camera['target_width_height']).astype(np.float32)
    x0, y0, x1, y1 = crop
    if np.any(uv < [x0, y0]) or np.any(uv >= [x1, y1]) or not cv2.isContourConvex(uv):
        raise ValueError('The projected ground square must lie inside the selected crop')
    size = int(round(min(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1))))
    if size < 4:
        raise ValueError('Select a ground sample covering at least four pixels per side')
    target = np.float32([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]])
    raw = cv2.warpPerspective(image, cv2.getPerspectiveTransform(uv, target), (size, size))
    return raw, dict(camera=str(camera_path), corners_city_xyz=corners.tolist(),
                     corners_source_px=uv.tolist(), width_m=width)


def retained_recipe(spec, selection_dir, output):
    ref = spec['reuse_material']
    manifest = (selection_dir / ref['manifest']).resolve()
    data = json.loads(manifest.read_text())
    family = ref.get('family', spec['name'])
    recipe = dict(data.get('source_materials', data['materials'])[family])
    settings = ('period_m', 'periodic_method', 'linear_color_choice', 'native_basecolor_gain',
                'detail_gain', 'normal_texture', 'normal_strength', 'roughness_texture')
    for key in settings:
        if key in spec and spec[key] != recipe.get(key):
            raise ValueError(f"Select enhance to change {key} on a retained material")
    if not recipe.get('unreal_texture'):
        source = (manifest.parent / recipe['texture']).resolve(strict=True)
        tile = (output / ('retained_basecolor' + source.suffix)).resolve()
        if tile != source:
            shutil.copy2(source, tile)
        recipe['texture'] = str(tile)
    for key in ('surface_role', 'road_meshes'):
        recipe.pop(key, None)
        if key in spec:
            recipe[key] = spec[key]
    recipe.update(family=spec['name'], reused_from=dict(manifest=str(manifest), family=family))
    return recipe


def control_extent(sample, metric):
    if metric:
        square = cv2.resize(sample, (768, 768), interpolation=cv2.INTER_CUBIC)
        return cv2.copyMakeBorder(square, 0, 0, 128, 128, cv2.BORDER_WRAP)
    return cv2.resize(sample, (1024, 768), interpolation=cv2.INTER_CUBIC)


def road_control(raw, bgr, metric=False):
    light = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    broad = cv2.GaussianBlur(light, (0, 0), max(1., min(light.shape) / 12))
    grain = np.clip(light / np.maximum(broad, 1.), .75, 1.25)
    even = np.uint8(np.clip(grain[..., None] * bgr * 255, 0, 255).round())
    return control_extent(even, metric)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True,help='Reviewed source crops, descriptions and material colors')
    p.add_argument('--straight-boards',action='store_true',help='Native-style review feedback: constrain timber to continuous vertical boards')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    frame=json.loads(a.history.read_text())['frames'][-1] if a.history else {}
    selection=json.loads(a.selection.read_text());specs=selection['families']
    material_context=selection.get('material_context','the observed streetscape')
    cases=[]; reused={}
    for index,spec in enumerate(specs):
        name=spec['name']; out=a.output/name;out.mkdir(exist_ok=True)
        choice = spec.get('choice', 'enhance')
        if choice in ('retain', 'simplify'):
            reused[name] = retained_recipe(spec, a.selection.parent, out)
            continue
        if choice != 'enhance' or 'reuse_material' in spec:
            raise ValueError('Select enhance for a new material, or retain/simplify with a reuse_material recipe')
        crop,description=spec['crop_xyxy'],spec['description']
        source_image=spec.get('source_image',frame.get('source_image'))
        if source_image is None:p.error('Each material needs source_image when --history is absent')
        source=cv2.imread(source_image)
        if source is None:raise ValueError('Cannot read material reference: '+source_image)
        x0,y0,x1,y1=crop;raw=source[y0:y1,x0:x1]
        if not (0 <= x0 < x1 <= source.shape[1] and 0 <= y0 < y1 <= source.shape[0]):
            raise ValueError('Invalid material reference bounds: '+source_image)
        metric = None
        if 'metric_patch' in spec:
            raw, metric = metric_sample(source, crop, spec['metric_patch'], a.selection.parent, source_image)
            if 'generated_crop_xyxy' in spec and 'period_m' not in spec:
                raise ValueError('Specify period_m for a custom crop of a metric material sample')
        cv2.imwrite(str(out/'av2_reference.png'),raw)
        refs = spec.get('color_references')
        if refs:
            bgr = observed_color(refs)
            rgb = bgr[::-1]
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            color = spec.get('linear_color_choice', linear.tolist())
            control = road_control(raw, bgr, metric is not None)
        else:
            color = spec['linear_color_choice']
            control=cv2.GaussianBlur(control_extent(raw, metric is not None),(0,0),5)
        cv2.imwrite(str(out/'control.png'),control)
        case={'prompt':{'description':description+' Fill the full frame with the same material. Neutral uniform studio illumination, no cast shadows, physically plausible microtexture for '+spec.get('material_context',material_context)+'.'},
              'negative_prompt':{'description':'windows, doors, building silhouette, street, sky, trees, people, vehicles, signs, lettering, logos, perspective, deep shadows, bright lighting gradient, facade grid'},
              'control_images':{'blur':[str((out/'control.png').resolve())]},
              'width':1024,'height':768,'steps':50,'seed':selection.get('seed',0)+index,'control_guidance':1.5,
              'source':{'image':source_image,'crop_xyxy':crop,'selection':str(a.selection),'area_id':spec.get('area_id'),'material_context':spec.get('material_context',material_context),'kind':'AV2 reviewed material reference; low-frequency condition only'},
              'material':{'family':name,'period_m':spec.get('period_m',2.0),'linear_color_choice':color,
                          'scope':'Estimated facade colors for building geometry derived from OSM.'}}
        if refs:
            case['source'].update(kind='Reviewed grain and evenly lit color references',
                                  color_references=refs, observed_srgb=rgb.tolist())
        if metric:
            case['source']['metric_patch'] = metric
            factor = {'mirror': 2., 'repeat': 1., 'overlap': .875}[spec.get('periodic_method', 'mirror')]
            case['material']['period_m'] = spec.get('period_m', factor * metric['width_m'])
        for key in ('periodic_method', 'generated_crop_xyxy', 'native_basecolor_gain', 'road_meshes', 'surface_role',
                    'normal_texture', 'normal_strength', 'roughness_texture'):
            if key in spec:
                case['material'][key] = spec[key]
        layout=spec.get('layout')
        if layout and layout['kind']=='horizontal_brick':
            edges=np.zeros((768,1024,3),np.uint8)
            bw,bh=layout['brick_width_px'],layout['brick_height_px']
            for row,y in enumerate(range(0,768,bh)):
                cv2.line(edges,(0,y),(1023,y),(255,255,255),2)
                for x in range(-bw,1024,bw):
                    xx=x+(bw//2 if row%2 else 0)
                    cv2.line(edges,(xx,y),(xx,min(y+bh,767)),(255,255,255),2)
            cv2.imwrite(str(out/'brick_edges.png'),edges)
            control[:]=np.median(raw.reshape(-1,3),axis=0).astype(np.uint8)
            cv2.imwrite(str(out/'control.png'),control)
            case['control_images']['edge']=[str((out/'brick_edges.png').resolve())]
            case['feedback']=layout['reason']
        if name=='timber_siding' and a.straight_boards:
            edges=np.zeros((768,1024,3),np.uint8)
            for x in range(48,1024,96):cv2.line(edges,(x,0),(x,767),(255,255,255),2)
            cv2.imwrite(str(out/'board_edges.png'),edges)
            case['control_images']['edge']=[str((out/'board_edges.png').resolve())]
            case['prompt']['description']='Continuous narrow vertical wooden boards, each board running from the very top to the very bottom of the frame, muted brown painted wood grain, soft uniform illumination, flat orthographic material sample.'
            case['negative_prompt']['description']+=', horizontal seams, checkerboard pattern, square panels, parquet, bricks, woven blocks'
            case['feedback']='Prior timber proposal invented alternating square panels. Add a vertical-board layout condition; this is an inferred material layout, not surveyed architecture.'
        (out/'case.json').write_text(json.dumps(case,indent=2)+'\n');cases.append(str(out/'case.json'))
    (a.output/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    retained = a.output/'reused_materials.json'
    if reused:
        retained.write_text(json.dumps(reused, indent=2)+'\n')
    else:
        retained.unlink(missing_ok=True)


if __name__=='__main__':main()
