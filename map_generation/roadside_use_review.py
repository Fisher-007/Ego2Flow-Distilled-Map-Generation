"""Bind a use-based review of an inferred roadside height to its original sections."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, shape


def _has_kerb_tag(tags, side):
    for key in tags:
        parts = key.split(':')
        tagged_sides = {'left', 'right'}.intersection(parts)
        if 'kerb' in parts and (not tagged_sides or side in tagged_sides):
            return True
    return False


def reviewed_roadside_sections(path, geometry, native, failures):
    path = Path(path)
    review = json.loads(path.read_bytes())
    if (review['revision'] != native['revision'] or geometry['revision'] != native['revision'] or
            review['map'].rsplit('/', 1)[-1] != native['map'].rsplit('/', 1)[-1]):
        raise ValueError('Use roadside observations from this installed map and revision')
    strips = {s['id']: s for s in geometry['strips']}
    frontages = {'street curb/'+r['id']: r for r in geometry.get('roadside_context', {}).get('missing_intervals', [])}
    covered = {}
    for segment in review['segments']:
        name = segment['name']
        source = segment['source']
        if (segment['height_basis'] != 'inferred' or source.get('region') != 'osm_context' or
                source.get('local_height_observed') is not False or source.get('kerb_specified') is not False):
            raise ValueError(f'{name} requires an outer segment with a locally unmeasured curb')
        uses = segment['uses']
        if set(uses) != {'motor', 'parking', 'cycling', 'walking'}:
            raise ValueError(f'Identify the actual traffic uses of {name}')
        if not any(item.get('passed') is True and item.get('applies') is not False for item in uses.values()):
            raise ValueError(f'{name} needs evidence of actual travel')
        for key, item in [('source', source), ('av2_style', segment['av2_style']),
                          ('joins', segment['joins']), ('driver_view', segment['driver_view']), *uses.items()]:
            evidence = path.parent / item['file']
            if not item.get('observation') or not evidence.is_file() or not evidence.stat().st_size:
                raise ValueError(f'{name} needs the recorded {key} evidence')
            if key in ('joins', 'driver_view') or (key in uses and item.get('applies') is not False):
                if item.get('passed') is not True:
                    raise ValueError(f'{name} needs a successful {key} observation')
        footprint = shape(segment['footprint_enu'])
        levels = segment['z_range_m']
        if (footprint.geom_type != 'Polygon' or footprint.is_empty or not footprint.is_valid or
                len(levels) != 2 or not np.isfinite(levels).all() or levels[0] > levels[1]):
            raise ValueError(f'Define the reviewed footprint and level for {name}')
        for finding in segment['findings']:
            if finding not in failures or finding in covered:
                raise ValueError(f'Use each original failing roadside ID once: {finding}')
            if finding.startswith('curb-') and finding[5:].isdigit():
                idx = int(finding[5:])
                row = geometry['curb_sections'][idx]
                strip = strips.get(row['strip'], {})
                if (strip.get('id') not in segment.get('source_strips', []) or
                        strip.get('height_source') != 'inferred from OSM roadside class' or
                        not str(strip.get('evidence', '')).startswith('sidewalk=') or
                        _has_kerb_tag(strip.get('roadside_tags', {}), strip.get('osm_side')) or
                        any(row.get(k) for k in ('source_survey','source_bands','nominal_edge_form','face_opening')) or
                        row.get('edge_form') != 'curb' or strip.get('ramps') or
                        row['expected_rise_m'] <= 0 or strip.get('curb_height_m') != row['expected_rise_m']):
                    raise ValueError(f'{finding} needs a matching OSM side-only section')
                outlines = [row['xy']]
                elevations = [row['reference_z_m']]
                original = dict(strip=row['strip'], station_m=row['station_m'], section_xy_m=row['xy'])
            elif finding in frontages:
                row = frontages[finding]
                side = row.get('source_side')
                tags = row.get('source_tags', {})
                foot = tags.get('sidewalk:'+str(side), tags.get('sidewalk:both', tags.get('sidewalk')))
                mapped_footway = source.get('mapped_footway')
                separate = (foot in (None, 'separate') and bool(mapped_footway) and
                            str(mapped_footway).rsplit(':', 1)[-1] != str(row.get('source_way')).rsplit(':', 1)[-1])
                if (not row.get('osm_context_only') or row.get('includes_ramp') is not False or
                        row.get('source_way') not in segment.get('source_ways', []) or side != source.get('side') or
                        side not in ('left', 'right') or
                        _has_kerb_tag(tags, side) or not row.get('edge_xy_m') or
                        not (foot in ('both', 'yes', side) or separate)):
                    raise ValueError(f'{finding} needs a complete, side-bound OSM frontage without local kerb evidence')
                outlines = [row['edge_xy_m'], row['section_xy_m']]
                elevations = row['reference_z_range_m']
                original = dict(source_way=row['source_way'], side=side, edge_xy_m=row['edge_xy_m'],
                                length_m=row['length_m'], section_xy_m=row['section_xy_m'])
            else:
                raise ValueError(f'{finding} is outside the inferred roadside height review')
            if (not all(footprint.covers(LineString(points)) for points in outlines) or
                    not all(levels[0] <= h <= levels[1] for h in elevations)):
                raise ValueError(f'{finding} extends outside the reviewed segment or level')
            covered[finding] = dict(segment=name, expected_rise_m=row['expected_rise_m'],
                                    reference_z_m=elevations, **original)
    return covered
