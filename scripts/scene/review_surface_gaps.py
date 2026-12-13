"""Report which original surface alerts are covered by current, site-specific driving evidence."""
import argparse
from pathlib import Path

from map_generation.outside_travel_review import disclosed_findings, package_disclosures
from map_generation.review_tasks import register_surface_report
from map_generation.roadside_use_review import reviewed_roadside_sections
from map_generation.surface_gap_review import reviewed_gap_findings
from scripts.scene.audit_surface_continuity import decisions, read, reviewed_outer_joints, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True, type=Path, help='Current native surface_continuity.json')
    parser.add_argument('--sites', type=Path, help='Static reviewer observations at actual wheel crossings')
    parser.add_argument('--outside-travel', type=Path, help='Disclosed historical locations outside traffic access')
    parser.add_argument('--roadside-use', type=Path, help='Reviewed outer street segments with unmeasured curb heights')
    parser.add_argument('--walking-impact', type=Path, help='Walking details assessed from the driving approaches and traffic uses')
    parser.add_argument('--outer-joints', type=Path, help='Surveyed terrain joints outside travel')
    parser.add_argument('--driving-surfaces', type=Path, help='Road and terrain findings on measured driving sections')
    parser.add_argument('--bundle-dir', type=Path, help='Collect the disclosed coordinates and evidence for delivery')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.bundle_dir and not args.outside_travel:
        parser.error('--bundle-dir takes its evidence from --outside-travel')
    report = read(args.audit)
    geometry = read(args.audit.parent / report['geometry'])
    native = read(args.audit.parent / report['native'])
    failures = set(decisions(geometry, native)[0])
    if set(report.get('unresolved', [])) != failures or report['revision'] != native['revision'] or geometry['revision'] != native['revision']:
        raise ValueError('Use the complete original geometry and native audit for this revision')
    accepted = reviewed_gap_findings(args.sites, geometry, native, failures) if args.sites else set()
    disclosed = (disclosed_findings(args.outside_travel, geometry, native, failures - accepted)
                 if args.outside_travel else set())
    remaining = failures - accepted - disclosed
    result = dict(map=native['map'], revision=native['revision'], audit=str(args.audit.resolve()),
                  sites=str(args.sites.resolve()) if args.sites else None, original_alerts=len(failures),
                  accepted_at_review=sorted(accepted))
    if args.roadside_use:
        sections = reviewed_roadside_sections(args.roadside_use, geometry, native, remaining)
        remaining.difference_update(sections)
        result.update(roadside_use_review=str(args.roadside_use.resolve()), roadside_by_use=sections)
    if args.outside_travel:
        result.update(outside_travel_disclosures=str(args.outside_travel.resolve()),
                      disclosed_without_on_site_evidence=sorted(disclosed))
        if args.bundle_dir:
            result['portable_disclosure_index'] = str(package_disclosures(args.outside_travel, args.bundle_dir))
    if args.walking_impact:
        from map_generation.walking_impact import read_walking_review, reviewed_walking_findings
        details = read_walking_review(args.walking_impact, native['map'], native['revision'])
        covered = reviewed_walking_findings(details, geometry, native, remaining)
        remaining.difference_update(covered)
        result.update(walking_impact_review=str(args.walking_impact.resolve()),
                      walking_dispositions={key: row['disposition'] for key, row in details.items()},
                      disclosed_walking_alerts=sorted(covered))
    if args.outer_joints:
        covered = reviewed_outer_joints(args.outer_joints, geometry, native) & remaining
        remaining.difference_update(covered)
        result.update(outer_joint_review=str(args.outer_joints.resolve()), outer_joint_alerts=sorted(covered))
    if args.driving_surfaces:
        from map_generation.driving_surface_review import reviewed_driving_sections
        sections = reviewed_driving_sections(args.driving_surfaces, geometry, native, remaining)
        remaining.difference_update(sections)
        result.update(driving_surface_review=str(args.driving_surfaces.resolve()), driving_sections=sections)
    result.update(remaining_alerts=len(remaining), remaining_ids=sorted(remaining))
    save(args.output, result)
    register_surface_report(args.output)
    print(f"{len(accepted)} verified at the site, {len(disclosed)} disclosed outside travel, "
          f"{len(result.get('roadside_by_use', {}))} reviewed by roadside use, "
          f"{len(result.get('disclosed_walking_alerts', []))} disclosed walking details, "
          f"{len(result.get('outer_joint_alerts', []))} disclosed outer joints, "
          f"{len(result.get('driving_sections', {}))} reviewed on measured driving sections, "
          f"{result['remaining_alerts']} of {len(failures)} original alerts remain")


if __name__ == '__main__':
    main()
