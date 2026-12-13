"""Isolate the Unreal editor's plugin and platform registries."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from map_generation.unreal_module_view import prepare_module_view, linux_editor_registry, align_registry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True,
                   help='Private Unreal root containing Engine; stop its editor first')
    p.add_argument('--align-existing-binaries', action='store_true',
                   help='Use only after verifying unchanged plugin binaries previously loaded with this editor')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    engine = a.engine.resolve() / 'Engine'
    core = json.loads((engine / 'Binaries/Linux/UE4Editor.modules').read_text())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    candidates = [engine / 'Plugins']
    candidates += [p for p in (engine / 'Binaries/Linux').iterdir()
                   if p.is_dir()
                   and any(p.resolve().rglob('*.modules'))]
    records = []
    for original in candidates:
        if not original.is_symlink():
            registries = [p for p in original.rglob('*.modules')
                          if p.resolve().is_relative_to(engine)]
            aligned = []
            if a.align_existing_binaries:
                aligned = [str(p.relative_to(original)) for p in registries
                           if linux_editor_registry(p) and align_registry(p, core['BuildId'])]
            records.append(dict(private_directory=str(original), already_private=True,
                                private_registries=[str(p.relative_to(original)) for p in registries],
                                aligned_editor_registries=aligned, libraries_modified=False))
            continue
        temporary = Path(tempfile.mkdtemp(prefix='.map-modules-', dir=original.parent))
        row = prepare_module_view(original, temporary,
            editor_identity=core['BuildId'] if a.align_existing_binaries else None)
        relative = str(original.relative_to(engine)).replace('/', '-')
        backup = a.output.parent / ('previous-' + relative + '-link')
        if backup.exists() or backup.is_symlink():
            raise ValueError('An earlier registry-link backup exists: ' + str(backup))
        shutil.move(str(original), str(backup))
        temporary.rename(original)
        row.update(private_directory=str(original), original_link=str(backup))
        records.append(row)
    report = dict(engine=str(engine), records=records, editor_startup_verified=False,
                  libraries_modified=False)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'private_registries': sum(len(r['private_registries']) for r in records),
                      'aligned_editor_registries': sum(len(r['aligned_editor_registries']) for r in records),
                      'libraries_modified': False}))


if __name__ == '__main__':
    main()
