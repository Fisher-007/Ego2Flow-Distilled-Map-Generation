"""Create a separate CARLA asset project using shared engine and stock resources."""
import argparse
import json
from pathlib import Path
import shutil


def install_editor_tools_package(project, package):
    """Select a plugin package for the asset project while retaining stock links."""
    package = Path(package).resolve()
    if not (package / 'MapBuilderEditorTools.uplugin').is_file():
        raise ValueError('Expected a packaged MapBuilderEditorTools plugin: ' + str(package))
    plugins = Path(project) / 'Plugins'
    if plugins.is_symlink():
        original = plugins.resolve()
        plugins.unlink()
        plugins.mkdir()
        for item in original.iterdir():
            (plugins / item.name).symlink_to(item, target_is_directory=item.is_dir())
    selected = plugins / 'MapBuilderEditorTools'
    if selected.is_symlink():
        selected.unlink()
    elif selected.exists():
        raise ValueError('Existing private plugin must be preserved before selecting another package: ' + str(selected))
    selected.symlink_to(package, target_is_directory=True)
    return str(selected.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-carla', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--editor-tools-package', type=Path,
                   help='Select an independently compiled editor plugin for this private project.')
    a = p.parse_args()
    source, target = a.source_carla.resolve(), a.output.absolute()
    target.mkdir(parents=True, exist_ok=False)
    project = target/'Unreal/CarlaUE4'
    original = source/'Unreal/CarlaUE4'
    project.mkdir(parents=True)
    shutil.copy2(original/'CarlaUE4.uproject', project/'CarlaUE4.uproject')
    shutil.copytree(original/'Config', project/'Config')
    for name in ('Binaries', 'Plugins', 'Source'):
        (project/name).symlink_to(original/name, target_is_directory=True)
    if a.editor_tools_package:
        editor_tools = install_editor_tools_package(project, a.editor_tools_package)
    (project/'Content').mkdir()
    (project/'Content/Carla').symlink_to(original/'Content/Carla', target_is_directory=True)
    for name in ('Content/Python', 'Saved', 'Intermediate', 'DerivedDataCache'):
        (project/name).mkdir(parents=True, exist_ok=True)
    (target/'PythonAPI').symlink_to(source/'PythonAPI', target_is_directory=True)
    (target/'Import').mkdir()
    # Import.py resolves the project root from its own location. Copy the
    # helper scripts so package manifests are written to the target project.
    helpers = target/'Util/BuildTools'
    helpers.mkdir(parents=True)
    for path in (source/'Util/BuildTools').glob('*.py'):
        shutil.copy2(path, helpers/path.name)
    report = dict(source_carla=str(source), carla_root=str(target),
                  private=['Config', 'Content/generated packages', 'Saved', 'Intermediate', 'Import'],
                  read_only_shared=['Content/Carla', 'Binaries', 'Plugins', 'Source', 'PythonAPI'],
                  scope='Import and render own new packages using unchanged installed engine/stock; no module rebuild or stock mutation.')
    if a.editor_tools_package:
        report['editor_tools_package'] = editor_tools
        report['private'].append('Plugins directory and MapBuilderEditorTools package selection')
        report['read_only_shared'].remove('Plugins')
        report['read_only_shared'].append('Other installed plugins')
    (target/'native_view.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
