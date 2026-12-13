"""Compare road appearance in registered source and native views."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from map_generation.city_workflow import read_json, write_json
from map_generation.observation_views import source_frame
from scripts.assets.surface_materials import road_families
from scripts.env.native_material_log import inspect_material_log, require_compiled_materials


PAIRED = {'calibration', 'holdout'}
LUMA = np.array([.2126, .7152, .0722])
PAINT_CONTRAST_CHANNELS = ('red_green_vs_road', 'red_blue_vs_road', 'luma_vs_road')


def file_at(directory, value):
    path = (directory / value).resolve()
    if not path.is_file():
        raise ValueError(f"Missing appearance evidence: {path}")
    return path


def load_plan(path, map_name):
    path = Path(path)
    plan = read_json(path)
    if plan['map_name'] != map_name or not plan['views']:
        raise ValueError('Select road views for the requested map')
    width = plan.get('width_px')
    if width is not None and (not isinstance(width, int) or width <= 0):
        raise ValueError('width_px must be a positive image width')
    ids, sources, group_splits = set(), {}, defaultdict(list)
    for view in plan['views']:
        name, split = view['id'], view['split']
        group = view.setdefault('group', 'road')
        if name in ids or split not in PAIRED | {'outer', 'native'}:
            raise ValueError(f"Duplicate road view or unknown split: {name}")
        ids.add(name)
        group_splits[group].append(split)
        bounds = [view['road']] + [view[k] for k in ('marking', 'neutral') if k in view]
        if 'light_pair' in view:
            a, b = view['light_pair']
            if a == b:
                raise ValueError(f"Select two distinct pavement patches for {name}")
            bounds.extend((a, b))
        transition = view.get('marking_transition')
        if transition is not None:
            if not transition['source_boundary'] or not transition['before'] or not transition['after']:
                raise ValueError(f"Select both sides of a registered stripe for {name}")
            for sample in transition['before'] + transition['after']:
                bounds.extend((sample['paint'], sample['road']))
                bounds.extend(sample.get('source', {}).values())
        for sample in view.get('paint_samples', []):
            if not sample.get('source_boundary') or not sample.get('mark_type'):
                raise ValueError(f"Identify the observed boundary and paint type for {name}")
            if 'source_element' in sample and 'visible_paint_elements' in view:
                visible = view.get('visible_paint_elements', {}).get(sample['source_boundary'], [])
                if sample['source_element'] not in visible:
                    raise ValueError(f"Paint element {sample['source_element']} is absent from the source view {name}")
            for boxes in (sample, {**sample, **sample.get('source', {})}):
                if not boxes['adjacent_road']:
                    raise ValueError(f"Select pavement beside the paint for {name}")
                bounds.extend([boxes['paint'], *boxes['adjacent_road']])
        for x0, y0, x1, y1 in bounds:
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError(f"Expected normalized sampling bounds for {name}")
        if split in PAIRED:
            source = file_at(path.parent, view['source'])
            frame = source_frame(source) or str(source)
            if frame in sources and (sources[frame][0] != split or group in sources[frame][1]):
                raise ValueError(f"Source frame repeated in the road view selection: {source}")
            sources.setdefault(frame, (split, set()))[1].add(group)
            view['source'] = str(source)
        elif view.get('source'):
            raise ValueError(f"Assign a paired split to source view {name}")
    limited = not any('outer' in roles for roles in group_splits.values())
    for group, roles in group_splits.items():
        fit, held = roles.count('calibration'), roles.count('holdout')
        limited |= min(fit, held) < 2
        if fit + held == 1 and not held:
            raise ValueError(f"Keep the only paired frame in {group} for independent review")
        if fit + held > 1 and not min(fit, held):
            raise ValueError(f"Reserve a separate source frame for calibration and review in {group}")
        if fit + held >= 4 and min(fit, held) < 2:
            raise ValueError(f"Use multiple views for both calibration and review in {group}")
    if limited and not plan.get('coverage_note', '').strip():
        raise ValueError('Describe the available calibration, holdout and outer road coverage in coverage_note')
    return plan


def check_outer_coverage(plan, fused_scene):
    if any(v['split'] == 'outer' for v in plan['views']):
        return
    path = Path(fused_scene)
    if path.is_dir():
        path = path / 'scene.json'
    if path.is_file() and path.suffix == '.json':
        lanes = read_json(path).get('fusion_map', {}).get('lanes', [])
        if any(lane['source'] == 'osm_sumo' and not lane.get('internal')
               and 'passenger' in lane.get('allowed_classes', ()) for lane in lanes):
            raise ValueError('Select an outer road view on the retained OSM driving network')


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read road view: {path}")
    return image


def region(image, bounds):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (round(v * scale) for v, scale in zip(bounds, (w, h, w, h)))
    patch = image[y0:y1, x0:x1]
    if not patch.size:
        raise ValueError('Empty road appearance sample at the comparison resolution')
    return patch.astype(np.float32)


def patch_light(image, pair):
    return [round(float(np.median(region(image, box).reshape(-1, 3), axis=0) @ LUMA[::-1]), 4)
            for box in pair]


def marking_transition_values(image, transition, side):
    result = {}
    for end in ('before', 'after'):
        contrasts = []
        for sample in transition[end]:
            boxes = {**sample, **sample.get('source', {})} if side == 'source' else sample
            paint, pavement = patch_light(image, (boxes['paint'], boxes['road']))
            contrasts.append(round(paint - pavement, 4))
        result[end] = dict(samples=contrasts, median=round(float(np.median(contrasts)), 4))
    result['change'] = round(result['after']['median'] - result['before']['median'], 4)
    return result


def paint_sample_values(image, sample, side):
    boxes = {**sample, **sample.get('source', {})} if side == 'source' else sample
    paint = region(image, boxes['paint']).reshape(-1, 3)
    road = np.concatenate([region(image, box).reshape(-1, 3) for box in boxes['adjacent_road']])
    paint_rgb, road_rgb = (np.median(p, axis=0)[::-1] for p in (paint, road))
    r, g, b = paint_rgb - road_rgb
    return dict(source_boundary=sample['source_boundary'], mark_type=sample['mark_type'],
                paint_rgb=paint_rgb.tolist(), adjacent_road_rgb=road_rgb.tolist(),
                red_green_vs_road=float(r-g), red_blue_vs_road=float(r-b),
                luma_vs_road=round(float((paint_rgb-road_rgb) @ LUMA), 4))


def paint_element_contrasts(row):
    view = row['view']
    by_element = defaultdict(list)
    for spec, source, native in zip(view.get('paint_samples', []),
                                    row['source'].get('paint_samples', []), row['native'].get('paint_samples', [])):
        if 'source_element' in spec:
            by_element[spec['source_boundary'], spec['source_element']].append((source, native))
    report = {}
    for feature, visible in view['visible_paint_elements'].items():
        measured, unmeasured = {}, []
        for element in visible:
            pairs = by_element[feature, element]
            if not pairs:
                unmeasured.append(element)
                continue
            values = {'sample_count': len(pairs)}
            for i, side in enumerate(('source', 'native')):
                values[side] = {k: round(float(np.median([pair[i][k] for pair in pairs])), 4)
                                for k in PAINT_CONTRAST_CHANNELS}
            measured[element] = values
        report[feature] = dict(measured=measured, visible_without_samples=unmeasured)
    return report


def road_values(image, view, side='native'):
    road = region(image, view['road'])
    if min(road.shape[:2]) <= 18:
        raise ValueError(f"Select a wider patch of bare pavement for {view['id']}")
    rgb = np.median(road.reshape(-1, 3), axis=0)[::-1]
    y = road @ LUMA[::-1].astype(np.float32)
    fine = cv2.GaussianBlur(y, (0, 0), .65) - cv2.GaussianBlur(y, (0, 0), 2.5)
    local = cv2.GaussianBlur(y, (0, 0), 8.)
    band = (100 * fine / np.maximum(local, 16))[9:-9, 9:-9]
    result = dict(luma=float(rgb @ LUMA), red_minus_blue=float(rgb[0] - rgb[2]),
                  green_minus_rb=float(rgb[1] - (rgb[0] + rgb[2]) / 2),
                  detail_pct=float(np.percentile(band, 90) - np.percentile(band, 10)))
    if 'marking' in view:
        paint = np.median(region(image, view['marking']).reshape(-1, 3), axis=0)[::-1]
        result['marking_minus_road'] = float(paint @ LUMA) - result['luma']
    if 'neutral' in view:
        neutral = np.median(region(image, view['neutral']).reshape(-1, 3), axis=0)
        if 'light_pair' in view:
            result['neutral_luma'] = float(neutral @ LUMA[::-1])
        result['neutral_red_minus_blue'] = float(neutral[2] - neutral[0])
        result['neutral_green_minus_rb'] = float(neutral[1] - (neutral[0] + neutral[2]) / 2)
    result = {k: round(v, 4) for k, v in result.items()}
    if 'light_pair' in view:
        result['light_pair_luma'] = patch_light(image, view['light_pair'])
    if 'marking_transition' in view:
        result['marking_transition'] = marking_transition_values(image, view['marking_transition'], side)
    if view.get('paint_samples'):
        result['paint_samples'] = [paint_sample_values(image, s, side) for s in view['paint_samples']]
    return result


def measure_view(view, native_path, width, base_color=None):
    native = read_image(native_path)
    source = read_image(view['source']) if view['split'] in PAIRED else None
    reference = source if source is not None else native
    h, w = reference.shape[:2]
    width = width or w
    height = round(h * width / w)
    row = dict(view=view, native_image=str(native_path), grid_px=[width, height])
    for name, image in [('native', native), ('source', source)]:
        if image is None:
            continue
        ih, iw = image.shape[:2]
        if abs(ih - h * iw / w) > 1 or width > iw:
            raise ValueError(f"Use registered frames at the same aspect ratio and a common width_px for {view['id']}")
        if (iw, ih) != (width, height):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        row[name] = road_values(image, view, name)
    if base_color is not None and 'light_pair' in view:
        base = read_image(base_color)
        if base.shape[:2] != native.shape[:2]:
            raise ValueError(f"Base color and RGB must share a registered grid for {view['id']}")
        if (base.shape[1], base.shape[0]) != (width, height):
            base = cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)
        row['base_color_image'] = str(base_color)
        row['base_color_pair'] = patch_light(base, view['light_pair'])
    return row


def weak_marking(row):
    source = row.get('source', {}).get('marking_minus_road')
    return (source is not None and abs(source) > 15
            and np.sign(source) * row['native']['marking_minus_road'] < .5 * abs(source))


def summarize(rows, tone_alerts=None):
    groups, findings = {}, {}
    paired = defaultdict(list)
    for row in rows:
        if 'source' in row:
            paired[row['view']['group']].append(row)
    for group, samples in paired.items():
        ids = np.array([row['view']['id'] for row in samples])
        def values(side, key):
            return np.array([row[side][key] for row in samples])

        def recurring(code, mask, view_ids=ids, target=findings):
            if mask.sum() >= 2 and 2 * mask.sum() > len(mask):
                target[f'{group}/{code}'] = view_ids[mask].tolist()

        real, sim = values('source', 'luma'), values('native', 'luma')
        tolerance = np.maximum(10., .15 * real)
        recurring('dark', real - sim > tolerance)
        recurring('bright', sim - real > tolerance)
        if tone_alerts is not None:
            recurring('dark', real - sim > 3 * tolerance, target=tone_alerts)
            recurring('bright', sim - real > 3 * tolerance, target=tone_alerts)
        cast = values('native', 'red_minus_blue') - values('source', 'red_minus_blue')
        recurring('warm', cast > tolerance)
        recurring('cool', -cast > tolerance)
        green = values('native', 'green_minus_rb') - values('source', 'green_minus_rb')
        recurring('green', green > tolerance)
        recurring('magenta', -green > tolerance)
        fine, native_fine = values('source', 'detail_pct'), values('native', 'detail_pct')
        recurring('smooth', (fine > 1) & (native_fine < .5 * fine))
        recurring('strong_detail', native_fine > 2 * np.maximum(fine, 1))
        marked = [row for row in samples if 'marking' in row['view']]
        if marked:
            weak = np.array([weak_marking(row) for row in marked])
            recurring('weak_marking', weak, np.array([row['view']['id'] for row in marked]))
        low, high = int(np.argmin(real)), int(np.argmax(real))
        source_span, native_span = real[high] - real[low], sim[high] - sim[low]
        if source_span > max(15., .15 * np.median(real)) and native_span < .5 * source_span:
            findings[f'{group}/lighting_range'] = [str(ids[low]), str(ids[high])]
        groups[group] = dict(paired_views=len(samples), luma_mae=round(float(np.mean(np.abs(sim-real))), 4),
                             median_red_minus_blue_error=round(float(np.median(cast)), 4),
                             source_detail_pct=float(np.median(fine)), native_detail_pct=float(np.median(native_fine)),
                             source_luma_span=round(float(source_span), 4) if len(samples) > 1 else None,
                             native_luma_at_source_span=round(float(native_span), 4) if len(samples) > 1 else None)
        paint_frames = defaultdict(list)
        for row in samples:
            paired_paint = defaultdict(list)
            for ref, rendered in zip(row['source'].get('paint_samples', []), row['native'].get('paint_samples', [])):
                paired_paint[ref['mark_type']].append([rendered[k] - ref[k] for k in PAINT_CONTRAST_CHANNELS])
            for kind, errors in paired_paint.items():
                paint_frames[kind].append(np.median(errors, axis=0))
        if paint_frames:
            groups[group]['paint_native_minus_source'] = {
                kind: dict(views=len(frames), **dict(zip(PAINT_CONTRAST_CHANNELS, np.median(frames, axis=0).round(4).tolist())))
                for kind, frames in paint_frames.items()}
        by_view = {row['view']['id']: paint_element_contrasts(row) for row in samples
                   if row['view'].get('visible_paint_elements')}
        if by_view:
            groups[group]['paint_elements_by_view'] = by_view
        contrast_errors = []
        for row in samples:
            if 'marking_transition' in row['view']:
                source_change = row['source']['marking_transition']['change']
                native_change = row['native']['marking_transition']['change']
                if abs(native_change) > abs(source_change) + 30:
                    findings.setdefault(f'{group}/extra_marking_transition', []).append(row['view']['id'])
            if 'light_pair' not in row['view']:
                continue
            def contrast(side):
                a, b = row[side]['light_pair_luma']
                return a - b
            ref, rendered = contrast('source'), contrast('native')
            error = abs(ref - rendered)
            contrast_errors.append(error)
            if error < max(18., .5 * max(abs(ref), abs(rendered))):
                continue
            if ref * rendered < 0 and min(abs(ref), abs(rendered)) >= 18:
                code = 'reversed_light_contrast'
            elif abs(rendered) < abs(ref):
                code = 'missing_light_contrast'
            else:
                code = 'extra_light_contrast'
            findings.setdefault(f'{group}/{code}', []).append(row['view']['id'])
            if 'base_color_pair' in row:
                a, b = row['base_color_pair']
                check = 'light direction and occluders' if abs(a-b) <= 3 else 'base color and lighting'
            else:
                check = 'registered base color and lighting'
            groups[group].setdefault('inspect_light_pairs', {})[row['view']['id']] = check
        if contrast_errors:
            groups[group]['light_pair_views'] = len(contrast_errors)
            groups[group]['light_contrast_mae'] = round(float(np.mean(contrast_errors)), 4)
    return groups, findings


def file_record(path):
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, modified_ns=stat.st_mtime_ns)


def native_capture(directory, entry, view, binding):
    path = directory / entry
    path = path / 'sim.png' if path.is_dir() else path
    image = file_at(path.parent, path.name)
    if image.name != 'sim.png':
        return image, {}, None
    result = read_json(file_at(image.parent, 'render_result.json'))
    camera = read_json(file_at(image.parent, 'camera.json'))
    frame = camera['log_id'], camera['camera'], camera['timestamp_ns']
    expected = source_frame(Path(view['source'])) if 'source' in view else None
    level = binding.get('map')
    if (not result['passed'] or result['source_timestamp_ns'] != frame[2] or
            (expected and expected != frame) or
            (level and level.removeprefix('/Game/') != result['map'].removeprefix('/Game/'))):
        raise ValueError(f"Native render does not match the selected map and source frame for {view['id']}")
    exposure = {k: v for k, v in result['camera_attributes'].items()
                if k.startswith('exposure_') or k in ('gamma', 'iso', 'shutter_speed', 'fstop')}
    registration = dict(frame=list(frame), lighting=dict(weather=result['world_weather'], exposure=exposure))
    buffer = result.get('gbuffers', {}).get('GBufferC') if 'light_pair' in view else None
    if buffer and buffer['frame'] != result['frame']:
        raise ValueError(f"Base color and RGB were captured on different frames for {view['id']}")
    return image, registration, file_at(image.parent, buffer['file']) if buffer else None


def measure_candidate(plan, capture_path, capture, split):
    if capture['map_name'] != plan['map_name']:
        raise ValueError('The captured map differs from the road view plan')
    runtime_materials = None
    if capture.get('engine_log'):
        runtime_materials = inspect_material_log(file_at(capture_path.parent, capture['engine_log']))
        require_compiled_materials(runtime_materials)
    inputs = {k: file_record(file_at(capture_path.parent, capture[k])) for k in ('binding', 'conditions')}
    binding_path = Path(inputs['binding']['path'])
    binding = read_json(binding_path)
    dependencies = {file_at(capture_path.parent, item) for item in capture.get('dependencies', [])}
    specs = binding.get('source_materials', {})
    if specs:
        default, overrides = road_families(specs)
        for key in {default, *overrides.values()}:
            spec = specs[key]
            if spec.get('texture') and not spec.get('unreal_texture'):
                dependencies.add(file_at(binding_path.parent, spec['texture']))
    for item in binding.get('road_surface', {}).get('detail_files', []):
        dependencies.add(file_at(binding_path.parent, item))
    inputs['dependencies'] = [file_record(path) for path in sorted(dependencies)]
    views = [v for v in plan['views'] if (v['split'] == 'calibration') == (split == 'calibration')]
    prior = {}
    if split in capture.get('reuse', {}):
        previous = read_json(file_at(capture_path.parent, capture['reuse'][split]))
        if (previous['map_name'] != plan['map_name'] or previous['split'] != split or
                previous['revision'] >= capture['revision'] or previous['inputs'] != inputs or
                previous['width_px'] != plan.get('width_px')):
            raise ValueError('Road appearance inputs changed; capture the selected views again')
        prior = {row['view']['id']: row for row in previous['views']}
    rows, used_images = [], {}
    for view in views:
        name = view['id']
        if name in capture['views']:
            entry = capture['views'][name]
        elif name in prior and prior[name]['view'] == view:
            entry = dict(rgb=prior[name]['native_image'], base_color=prior[name].get('base_color_image'))
        else:
            raise ValueError(f"Missing native road view: {name}")
        rgb_path = entry['rgb'] if isinstance(entry, dict) else entry
        native, registration, base = native_capture(capture_path.parent, rgb_path, view, binding)
        base_path = entry.get('base_color') if isinstance(entry, dict) else None
        if base_path and 'light_pair' in view:
            supplied = file_at(capture_path.parent, base_path)
            if registration and supplied != base:
                raise ValueError(f"Base color must match the registered render for {name}")
            base = supplied
        key = (str(native), view['group'])
        if key in used_images or str(native) == view.get('source'):
            raise ValueError(f"Expected a distinct native capture for {name}")
        used_images[key] = name
        row = measure_view(view, native, plan.get('width_px'), base)
        row.update(registration)
        if name not in capture['views']:
            if row != {k: v for k, v in prior[name].items() if k != 'reused_from_revision'}:
                raise ValueError(f"Road appearance evidence changed for {name}; capture it again")
            row['reused_from_revision'] = prior[name].get('reused_from_revision', previous['revision'])
        rows.append(row)
    tones = {}
    groups, findings = summarize(rows, tones)
    report = dict(map_name=plan['map_name'], revision=capture['revision'], split=split, capture=str(capture_path),
                  inputs=inputs, width_px=plan.get('width_px'), views=rows, groups=groups, findings=findings)
    if runtime_materials is not None:
        report['runtime_materials'] = runtime_materials
    alerts = [row['view']['id'] for row in rows if weak_marking(row)]
    if alerts:
        report['marking_alerts'] = alerts
    if tones:
        report['tone_alerts'] = tones
    return report


def measure(plan, capture_path, split):
    capture_path = Path(capture_path).resolve()
    capture = read_json(capture_path)
    report = measure_candidate(plan, capture_path, capture, split)
    if split == 'calibration' and capture.get('alternatives'):
        report['alternatives'] = []
        for entry in capture['alternatives']:
            path = file_at(capture_path.parent, entry)
            other = measure_candidate(plan, path, read_json(path), split)
            if (other['revision'] != report['revision'] or
                    other['inputs']['conditions'] != report['inputs']['conditions'] or
                    any(a.get('lighting') != b.get('lighting') or a['grid_px'] != b['grid_px']
                        for a, b in zip(report['views'], other['views']))):
                raise ValueError('Compare material candidates at the same revision, lighting and camera sampling')
            fields = ('capture', 'inputs', 'groups', 'findings', 'marking_alerts', 'tone_alerts', 'runtime_materials')
            report['alternatives'].append({k: other[k] for k in fields if k in other})
    return report


def check_adopted_inputs(calibration, manifest_path):
    manifest_path = Path(manifest_path)
    adopted = read_json(manifest_path).get('road_appearance', {})
    for key in ('binding', 'conditions'):
        if key not in adopted or file_record(file_at(manifest_path.parent, adopted[key])) != calibration['inputs'][key]:
            raise ValueError(f"The runtime_manifest must identify the calibrated road {key}")


def validate_report(path, plan, revision, split):
    report = read_json(path)
    if report.get('revision') != revision or report.get('split') != split:
        raise ValueError(f"Road appearance {split} must refer to the current revision")
    measured = measure(plan, report['capture'], split)
    def recorded_fields(current, saved):
        return {k: v for k, v in current.items() if k not in ('marking_alerts', 'tone_alerts') or k in saved}

    recorded = recorded_fields(measured, report)
    if 'alternatives' in recorded and 'alternatives' in report and len(recorded['alternatives']) == len(report['alternatives']):
        recorded['alternatives'] = [recorded_fields(a, b) for a, b in zip(recorded['alternatives'], report['alternatives'])]
    if report != recorded:
        raise ValueError(f"Road appearance {split} does not match the current plan, inputs or measurements")
    return measured


def validate_review(calibration, review, notes, workspace):
    if calibration['inputs'] != review['inputs']:
        raise ValueError('Calibrate and review the same saved material and capture conditions')
    fitted = {row['native_image'] for row in calibration['views']}
    fit_frames = {tuple(row['frame']) for row in calibration['views'] if 'frame' in row}
    lighting = {}
    for row in calibration['views'] + review['views']:
        if 'lighting' in row and row['view']['split'] in PAIRED:
            group = row['view']['group']
            if row['lighting'] != lighting.setdefault(group, row['lighting']):
                raise ValueError(f"Use matching native weather and camera exposure for road group {group}")
    if notes.get('driving_conflicts'):
        raise ValueError('Return feedback for the observed road visibility or access conflict')
    explanations = notes.get('explained', {})
    def supported(note):
        if not note.get('reason', '').strip() or not note.get('evidence'):
            return False
        for item in note['evidence']:
            file_at(workspace, item)
        return True

    for row in review['views']:
        view = row['view']
        if row['native_image'] in fitted or tuple(row.get('frame', ())) in fit_frames:
            raise ValueError(f"Calibration capture reused for independent review: {view['id']}")
        if view['split'] not in PAIRED and not notes.get('unpaired', {}).get(view['id'], '').strip():
            raise ValueError(f"Record a visual road appearance observation for {view['id']}")

    for report in (calibration, review):
        for row in report['views']:
            if not weak_marking(row):
                continue
            view = row['view']
            finding = view['group'] + '/weak_marking'
            note = notes.get('visible_markings', {}).get(view['id'], {})
            legacy = not notes.get('driving_view') and finding in report['findings'] and supported(explanations.get(finding, {}))
            if not (supported(note) or legacy):
                raise ValueError(f"Unresolved marking contrast in {view['id']}; verify the marking in the driving view or return feedback")

    for report in (calibration, review):
        for finding, views in report.get('tone_alerts', {}).items():
            note = notes.get('surface_tone', {}).get(finding, {})
            if not (supported(note) or supported(explanations.get(finding, {}))):
                raise ValueError(f"Check the overall road tone in {', '.join(views)} against the source or return feedback")

    appearance = [key for key in review['findings'] if not key.endswith('/weak_marking')]
    if appearance and not notes.get('driving_view', '').strip():
        if not all(supported(explanations.get(key, {})) for key in appearance):
            raise ValueError('Unresolved road appearance findings: describe driving visibility in the matched views')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--split', choices=['calibration', 'review'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = load_plan(args.plan, read_json(args.capture)['map_name'])
    report = measure(plan, args.capture, args.split)
    write_json(args.output, report)
    print(f"{args.output}: {len(report['views'])} views, findings {list(report['findings'])}, "
          f"marking alerts {report.get('marking_alerts', [])}, overall tone {list(report.get('tone_alerts', {}))}")


if __name__ == '__main__':
    main()
