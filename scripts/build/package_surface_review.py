"""Collect the accepted surface observations and the original audit for a map release."""
import json
from pathlib import Path
import shutil

from map_generation.city_workflow import write_json
from map_generation.outside_travel_review import package_disclosures


def package_observations(path, destination, field):
    review = json.loads(path.read_bytes())
    evidence = destination / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    copied = {}

    def copy(reference):
        source = (path.parent / reference).resolve()
        if source not in copied:
            target = evidence / f'{len(copied) + 1:03d}-{source.name}'
            shutil.copyfile(source, target)
            copied[source] = str(target.relative_to(destination))
        return copied[source]

    if field == 'outer_joint_review':
        for region in review['regions']:
            for key in ('source', 'driving_view'):
                region[key] = copy(region[key])
    elif field == 'driving_surface_review':
        if review.get('world_receipt'):
            review['world_receipt'] = copy(review['world_receipt'])
        for segment in review['segments']:
            for key in ('source', 'surface', 'drive', 'driver_view', 'interaction'):
                segment[key]['file'] = copy(segment[key]['file'])
    elif field == 'walking_impact_review':
        for detail in review['details']:
            for item in detail['evidence']:
                item['file'] = copy(item['file'])
    elif field == 'roadside_use_review':
        for segment in review['segments']:
            items = [segment[k] for k in ('source', 'av2_style', 'joins', 'driver_view')]
            for item in items + list(segment['uses'].values()):
                item['file'] = copy(item['file'])
    else:
        for site in review['sites']:
            for key in ('driver_view', 'drive', 'section'):
                site[key]['file'] = copy(site[key]['file'])
    if 'supporting_frames' in review:
        review['supporting_frames'] = [copy(frame) for frame in review['supporting_frames']]
    for key, value in review.items():
        if isinstance(value, str) and Path(value).is_absolute() and Path(value).is_file():
            review[key] = copy(value)
    index = destination / 'index.json'
    write_json(index, review)
    return index


def package_surface_review(workspace, static_path, audit_path, destination):
    destination = Path(destination)
    raw_dir = destination / 'surface_measurements'
    raw_dir.mkdir(parents=True, exist_ok=True)
    audit_path = Path(audit_path)
    audit = json.loads(audit_path.read_bytes())
    for key in ('geometry', 'native'):
        source = audit_path.parent / audit[key]
        target = raw_dir / (key + '.json')
        shutil.copyfile(source, target)
        audit[key] = str(target.relative_to(destination))
    write_json(destination / 'surface_continuity.json', audit)

    static = json.loads(Path(static_path).read_bytes())
    links = {}
    for field, folder in (('outside_travel_disclosures', 'outside_travel'),
                          ('outer_joint_review', 'outer_joints'),
                          ('driving_surface_review', 'driving_surfaces'),
                          ('walking_impact_review', 'walking_impact'),
                          ('roadside_use_review', 'roadside_use'), ('surface_gap_review', 'surface_gaps')):
        if isinstance(static.get(field), str) and static[field]:
            source = Path(workspace) / static[field]
            if field == 'outside_travel_disclosures':
                index = package_disclosures(source, destination / folder)
            else:
                index = package_observations(source, destination / folder, field)
            links[field] = str(index.relative_to(destination))
    if static.get('sign_mount_verification'):
        target = destination / 'sign_mount_verification.json'
        shutil.copyfile(Path(workspace) / static['sign_mount_verification'], target)
        links['sign_mount_verification'] = target.name
    static.update(links)
    write_json(destination / 'static_review.json', static)
    return links


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--static-review', type=Path, required=True)
    parser.add_argument('--surface-continuity', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package_surface_review(args.workspace, args.static_review, args.surface_continuity, args.output)
