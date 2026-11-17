"""Apply reviewed ground material patches to retained native components.

The binding report identifies the ground material to replace.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess


def geometry(component):
    transform = component.get_world_transform()
    values = []
    for field, axes in (("translation", "xyz"), ("rotation", "xyzw"), ("scale3d", "xyz")):
        value = transform.get_editor_property(field)
        values.extend(float(value.get_editor_property(axis)) for axis in axes)
    return dict(mesh=component.get_editor_property("static_mesh").get_path_name(),
                transform=values, collision=str(component.get_collision_profile_name()))


def configure(map_path, ground_root, source_bindings, output):
    import unreal
    from scripts.assets.surface_materials import configure_ground
    level, lib = unreal.EditorLevelLibrary, unreal.EditorAssetLibrary
    if not level.load_level(map_path):
        raise RuntimeError("Cannot open selected ground appearance map")
    prior = json.loads(Path(source_bindings).read_text())
    selected = prior["materials"]["terrain"]
    components = []
    before = {}
    for actor in level.get_all_level_actors():
        for component in actor.get_components_by_class(unreal.StaticMeshComponent):
            mesh, material = component.get_editor_property("static_mesh"), component.get_material(0)
            if mesh and material and component.is_visible() and material.get_path_name() == selected:
                components.append(component)
                before[component.get_path_name()] = geometry(component)
    if not components:
        raise RuntimeError("No visible component uses the recorded source ground material")
    folder = prior["materials"]["road"].rsplit("/", 1)[0]
    def texture(key):
        name = key+"_basecolor"
        path = specs[key].get("native_texture", folder+"/"+name+"."+name)
        if not lib.does_asset_exist(path):
            raise RuntimeError("Recorded native source texture missing: "+path)
        return path
    specs = prior["source_materials"]
    result = configure_ground(unreal, components[0], map_path.rsplit("/Maps/", 1)[0],
        Path(ground_root), grass_texture=texture("dormant_grass"),
        grass_gain=specs["dormant_grass"].get("native_basecolor_gain", 1.),
        grass_period_m=specs["dormant_grass"]["period_m"],
        concrete_texture=texture("sidewalk_concrete"),
        concrete_gain=specs["sidewalk_concrete"].get("native_basecolor_gain", 1.),
        concrete_period_m=specs["sidewalk_concrete"]["period_m"],
        asphalt_texture=texture("asphalt"), asphalt_period_m=specs["asphalt"]["period_m"],
        asphalt_gain=specs["asphalt"].get("native_basecolor_gain", 1.),
        asphalt_desaturate=False)
    material = components[0].get_material(0)
    rows = []
    for component in components:
        component.set_material(0, material)
        state = geometry(component)
        if state != before[component.get_path_name()]:
            raise RuntimeError("Ground appearance changed geometry or collision")
        rows.append(dict(component=component.get_path_name(), **state))
    if not level.save_current_level():
        raise RuntimeError("Cannot save ground appearance")
    Path(output).write_text(json.dumps(dict(map=map_path, source_bindings=source_bindings,
        source_material=selected, material=material.get_path_name(), ground=result,
        components=rows, geometry_and_collision_unchanged=True,
        native_view="pending", scope=__doc__), indent=2)+"\n")


def verify(map_path, installation, output):
    import unreal
    level = unreal.EditorLevelLibrary
    prior = json.loads(Path(installation).read_text())
    if prior["map"] != map_path or not level.load_level(map_path):
        raise RuntimeError("Cannot reopen the recorded ground appearance map")
    expected = {row["component"]:row for row in prior["components"]}
    found = {}
    errors = []
    for actor in level.get_all_level_actors():
        for component in actor.get_components_by_class(unreal.StaticMeshComponent):
            key = component.get_path_name()
            if key not in expected:
                continue
            state = geometry(component)
            material = component.get_material(0)
            wanted = {k:v for k,v in expected[key].items() if k != "component"}
            passed = (state == wanted and material is not None
                      and material.get_path_name() == prior["material"] and component.is_visible())
            found[key] = passed
            if not passed:
                errors.append(dict(component=key, actual=state,
                    material=material.get_path_name() if material else None))
    missing = sorted(set(expected)-set(found))
    report = dict(map=map_path, installation=installation, expected=len(expected),
        found=len(found), errors=errors, missing=missing, passed=not missing and not errors,
        native_view="pending", scope="Independent saved ground material, geometry, transform and collision binding verification.")
    Path(output).write_text(json.dumps(report, indent=2)+"\n")
    if not report["passed"]:
        raise RuntimeError("Persisted ground appearance differs from recorded bindings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True)
    parser.add_argument("--ground-root", type=Path)
    parser.add_argument("--source-bindings", type=Path)
    parser.add_argument("--verify-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    entry = "verify" if args.verify_report else "configure"
    report = out/("verification.json" if args.verify_report else "bindings.json")
    parameters = ([args.map, str(args.verify_report.resolve()), str(report)]
                  if args.verify_report else [args.map, str(args.ground_root.resolve()),
                     str(args.source_bindings.resolve()), str(report)])
    script = out/"editor.py"
    script.write_text("import sys\nsys.path.insert(0,%r)\nfrom scripts.build.apply_ground_material_patches import %s\n%s(*%r)\n" %
        (str(Path.cwd()), entry, entry, parameters))
    command = ["taskset", "-c", os.environ["MAP_CPUSET"],
        str(Path(os.environ["UE4_ROOT"])/"Engine/Binaries/Linux/UE4Editor"),
        str(Path(os.environ["CARLA_ROOT"])/"Unreal/CarlaUE4/CarlaUE4.uproject"),
        "-run=pythonscript", "-script="+str(script), "-nullrhi", "-unattended",
        "-nosourcecontrol", "-nosound", "-nocrashreports"]
    with (out/"editor.log").open("w") as log:
        result = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2"),
            stdout=log, stderr=subprocess.STDOUT)
    print(dict(editor_exit=result.returncode, report_exists=report.exists()), flush=True)
    if result.returncode or not report.exists():
        raise RuntimeError("Ground appearance editor failed; retain actual log and any save report")


if __name__ == "__main__":
    main()
