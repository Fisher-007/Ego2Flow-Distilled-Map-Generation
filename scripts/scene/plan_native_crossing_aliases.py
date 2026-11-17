"""Find source-log crossing aliases that occupy one surface in the native map."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely

from map_generation.crossing_markings import boundary_bar_direction


def plan(scan, inspection, state, map_uri, axis_selection=None, paint_import=None,
         allow_close_epoch_aliases=False):
    active = {v['mesh']: dict(v, component=k) for k, v in state['components'].items()
              if v['visible'] and not v['hidden_in_game']}
    selections = axis_selection if isinstance(axis_selection, list) else [axis_selection or {}]
    imports = paint_import if isinstance(paint_import, list) else [paint_import or {}]
    axes = {r['source_id']: r for selection in selections for r in selection.get('records', [])}
    imported = [r for entry in imports for r in entry.get('paint', [])]
    replacement = {}
    for key, row in axes.items():
        matches = [v for v in imported
                   if v['mesh'].rsplit('.', 1)[-1] == 'markings_'+row['mesh_id']]
        if len(matches) == 1:
            replacement[key] = matches[0]['mesh']
    records, heights = {}, {}
    for row in scan['records']:
        mesh = replacement.get(row['source_id'], row['native']['mesh'])
        if mesh not in active:
            continue
        key = active[mesh]['component'].split(':PersistentLevel.', 1)[-1]
        if key not in inspection['components']:
            # A paint-only replacement can reuse the inspected support layer;
            # a fresh inspection instead supplies the replacement's bounds.
            key = row['native']['component'].split(':PersistentLevel.', 1)[-1]
        heights[row['source_id']] = float(np.mean(inspection['components'][key]['bounds_enu_m'], axis=0)[2])
        records[row['source_id']] = dict(row, current=active[mesh])
    ids = list(records)
    polygons = [shapely.Polygon(records[k]['points']).convex_hull for k in ids]
    tree = shapely.STRtree(polygons)
    pairs, adjacency = [], {}
    for i, polygon in enumerate(polygons):
        for j in tree.query(polygon, predicate='intersects'):
            if j <= i:
                continue
            j = int(j)
            fraction = polygon.intersection(polygons[j]).area/min(polygon.area, polygons[j].area)
            dz = abs(heights[ids[i]]-heights[ids[j]])
            distance = polygon.centroid.distance(polygons[j].centroid)
            a, b = records[ids[i]], records[ids[j]]
            first, second = np.asarray(a['points'])[:, :2], np.asarray(b['points'])[:, :2]
            direction_agreement = abs(float(boundary_bar_direction([first[:2], first[2:]]) @
                                            boundary_bar_direction([second[:2], second[2:]])))
            close_epoch = (allow_close_epoch_aliases and fraction >= .7 and distance <= 1.5
                           and direction_agreement >= .97
                           and set(a['source_logs']).isdisjoint(b['source_logs']))
            if dz > .3 or (fraction < .85 and not close_epoch):
                continue
            pairs.append(dict(a=ids[i], b=ids[j], overlap_fraction=fraction,
                              centroid_distance_m=distance, boundary_direction_agreement=direction_agreement,
                              match='close_aligned_recordings' if fraction < .85 else 'extent_overlap',
                              native_height_difference_m=dz,
                              source_height_difference_m=abs(records[ids[i]]['z']-records[ids[j]]['z'])))
            adjacency.setdefault(ids[i], set()).add(ids[j])
            adjacency.setdefault(ids[j], set()).add(ids[i])
    paired = {frozenset([r['a'], r['b']]) for r in pairs}
    polys = dict(zip(ids, polygons))
    source_settings = {r['source_id']: r for r in json.loads(Path(scan['source_report']).read_text())['records']}
    groups, retire, extra, previous, seen = [], [], [], [], set()
    for key in adjacency:
        if key in seen:
            continue
        stack, group = [key], set()
        while stack:
            current = stack.pop()
            if current in group:
                continue
            group.add(current)
            stack.extend(adjacency[current]-group)
        seen.update(group)
        keep = max(sorted(group), key=lambda k: polys[k].area)
        removed = [k for k in sorted(group-{keep})
                   if frozenset([k, keep]) in paired]
        if not removed:
            continue
        for key in removed:
            retire.append(dict(records[key]['current'], source_id=key, source_logs=records[key]['source_logs'],
                               kept_source_id=keep, reason='Source extents overlap on the same saved native road layer; retain the larger source extent.'))
        # A corrected alias can supply the shared physical road direction to
        # the more complete retained observation without shrinking its extent.
        donors = [axes[k] for k in [keep, *removed] if k in axes]
        if keep not in axes and donors:
            donor = max(donors, key=lambda r: polys[r['source_id']].area)
            direction = np.asarray(donor['settings']['bar_direction_xy'])
            pts = np.asarray(records[keep]['points'])
            a, b = pts[:2, :2], pts[2:, :2]
            if np.linalg.norm(a[0]-b[0])+np.linalg.norm(a[1]-b[1]) > np.linalg.norm(a[0]-b[1])+np.linalg.norm(a[1]-b[0]):
                b = b[::-1]
            tangent = a[1]-a[0]+b[1]-b[0]
            normal = np.array([-tangent[1], tangent[0]])/np.linalg.norm(tangent)
            consistent = all(abs(np.asarray(r['settings']['bar_direction_xy'])@direction) > .95 for r in donors)
            if abs(normal@direction) > .9 and consistent:
                settings = dict(source_settings[keep]['settings'], bar_direction_xy=direction.tolist(),
                                axis_method='Same-native-layer source alias of '+donor['source_id'])
                extra.append(dict(source_id=keep, source_logs=records[keep]['source_logs'],
                                  mesh_id=source_settings[keep]['mesh_id']+'_native_alias_parallel',
                                  settings=settings, native_vertical_offset_m=heights[keep]-float(pts[:, 2].mean()),
                                  fan_deg=donor['fan_deg'], axis_donor=donor['source_id']))
                previous.append(dict(mesh=records[keep]['current']['mesh']))
        center = np.mean(records[keep]['points'], axis=0)
        center[2] = heights[keep]
        groups.append(dict(kept_source_id=keep, retired_source_ids=removed, center_enu_m=center.tolist(),
                           kept_area_m2=polys[keep].area))
    conditions = dict(map_uri=map_uri, revision='native_layer_aliases',
                      retire_displays=retire, materials=[], crossing_groups=groups, pairs=pairs)
    return conditions, dict(map=map_uri, records=extra, skipped=[]), dict(paint=previous)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['scan', 'inspection', 'state', 'output']:
        p.add_argument('--'+key, type=Path, required=True)
    for key in ['axis-selection', 'paint-import']:
        p.add_argument('--'+key, type=Path, action='append')
    p.add_argument('--allow-close-epoch-aliases', action='store_true',
                   help='Also join distinct recordings with nearby centres and aligned source boundaries')
    p.add_argument('--map', required=True)
    a = p.parse_args()
    result = plan(*[json.loads(f.read_text()) for f in [a.scan, a.inspection, a.state]], a.map,
                  [json.loads(f.read_text()) for f in a.axis_selection] if a.axis_selection else None,
                  [json.loads(f.read_text()) for f in a.paint_import] if a.paint_import else None,
                  a.allow_close_epoch_aliases)
    a.output.mkdir(parents=True, exist_ok=True)
    for name, value in zip(['conditions.json', 'axis_selection.json', 'previous_paint.json'], result):
        (a.output/name).write_text(json.dumps(value, indent=2))
    print(dict(physical_crossings=len(result[0]['crossing_groups']),
               retired_displays=len(result[0]['retire_displays']), extra_axes=len(result[1]['records'])))


if __name__ == '__main__':
    main()
