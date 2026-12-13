"""Isolate Unreal module registries for the map editor."""
import json
from pathlib import Path
import shutil


def linux_editor_registry(path):
    parts = Path(path).parts
    return (Path(path).name == 'UE4Editor.modules'
            and any(parts[i:i + 2] == ('Binaries', 'Linux')
                    for i in range(len(parts) - 1)))


def align_registry(path, editor_identity):
    path = Path(path)
    data = json.loads(path.read_text())
    if data['BuildId'] == editor_identity:
        return False
    data['BuildId'] = editor_identity
    path.write_text(json.dumps(data, indent=2) + '\n')
    return True


def prepare_module_view(source, target, *, editor_identity=None):
    source, target = Path(source).resolve(), Path(target)
    manifests = {p.relative_to(source) for p in source.rglob('*.modules')}
    directories = {Path('.')}
    for path in manifests:
        directories.update(path.parents)
    copied = []
    aligned = []

    def populate(relative):
        destination = target / relative
        destination.mkdir(parents=True, exist_ok=True)
        for item in (source / relative).iterdir():
            key = item.relative_to(source)
            output = target / key
            if item.is_dir() and key in directories:
                populate(key)
            elif key in manifests:
                shutil.copy2(item, output)
                copied.append(str(key))
                if (editor_identity is not None and linux_editor_registry(item)
                        and align_registry(output, editor_identity)):
                    aligned.append(str(key))
            else:
                output.symlink_to(item.resolve(), target_is_directory=item.is_dir())

    populate(Path('.'))
    return {'source': str(source), 'private_registries': copied,
            'aligned_editor_registries': aligned,
            'libraries_modified': False}
