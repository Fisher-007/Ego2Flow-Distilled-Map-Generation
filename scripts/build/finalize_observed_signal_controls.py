"""Persist source-selected native entry volumes and paired signal callbacks."""
import json
import os
import shutil
from pathlib import Path


def configure(source_map, target_map, conditions_file, output):
    """Save signal entry volumes and callbacks from source-derived box conditions."""
    from scripts.build.configure_saved_signal_events import configure as events
    from scripts.build.configure_saved_signal_volumes import configure as volumes
    conditions = json.loads(Path(conditions_file).read_text(encoding='utf-8'))
    signal_ids = [row['signal_id'] for row in conditions['signals']]
    event_map = target_map + '_Events'
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = Path(os.environ['CARLA_ROOT']) / 'Unreal/CarlaUE4/Content'
    def navigation(name):
        package = content / (name[6:] if name.startswith('/Game/') else name)
        return package.parent / 'OpenDrive' / (package.name + '.xodr')
    for name in (event_map, target_map):
        destination = navigation(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(navigation(source_map), destination)
    event_report = str(output.with_name(output.stem + '_events.json'))
    volume_report = str(output.with_name(output.stem + '_volumes.json'))
    events(source_map, event_map, signal_ids, event_report)
    volumes(event_map, target_map, conditions_file, volume_report)
    report = dict(source_map=source_map, map=target_map, event_map=event_map,
                  signal_ids=signal_ids, conditions=str(conditions_file),
                  event_report=event_report, volume_report=volume_report,
                  scope='Saved native entry volumes and Begin/End callbacks; cold native '
                        'registration, natural cycle state and full-body exit remain required.')
    output.write_text(json.dumps(report, indent=2) + '\n')
    return report
