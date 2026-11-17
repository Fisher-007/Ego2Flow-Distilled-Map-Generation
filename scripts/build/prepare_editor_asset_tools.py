"""Build the Unreal editor plugin for asset, mesh, and Blueprint operations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel-actions", type=int, default=4)
    parser.add_argument("--package-only", action="store_true",
                        help="Build an isolated plugin package; do not change CARLA_ROOT or shared plugins.")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "native/MapBuilderEditorTools"
    if args.package_only:
        prepare_package(source, args.output)
        return
    project = (Path(os.environ["CARLA_ROOT"]) / "Unreal/CarlaUE4").resolve()
    destination = project / "Plugins/MapBuilderEditorTools"
    shutil.copytree(source, destination, dirs_exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    command = ["taskset", "-c", os.environ["MAP_CPUSET"],
               str((Path(os.environ["UE4_ROOT"]) / "Engine/Build/BatchFiles/Linux/Build.sh").resolve()),
               "CarlaUE4Editor", "Linux", "Development", str(project / "CarlaUE4.uproject"),
               "-NoHotReloadFromIDE",
               "-MaxParallelActions=" + str(args.parallel_actions)]
    with (args.output / "build.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    report = dict(source=str(source), installed_plugin=str(destination), command=command,
                  returncode=result.returncode,
                  scope="Editor-only wrapper around the installed engine asset copier. City assets and map state are unchanged by plugin preparation.")
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


def prepare_package(source, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    private_source = output / "source/MapBuilderEditorTools"
    shutil.copytree(source, private_source)
    package = output / "package"
    command = ["taskset", "-c", os.environ["MAP_CPUSET"], "bash",
               str(Path(os.environ["UE4_ROOT"]) / "Engine/Build/BatchFiles/RunUAT.sh"),
               "BuildPlugin", "-Plugin=" + str(private_source / "MapBuilderEditorTools.uplugin"),
               "-Package=" + str(package), "-TargetPlatforms=Linux"]
    started = time.monotonic()
    with (output / "build.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    report = dict(source=str(source), private_source=str(private_source), package=str(package),
                  command=command, returncode=result.returncode,
                  elapsed_s=time.monotonic() - started,
                  scope="Isolated editor software package. No CARLA project, shared plugin, city asset or map state is changed.")
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
