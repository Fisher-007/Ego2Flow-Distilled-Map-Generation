"""Read Unreal's runtime material diagnostics for an actual CARLA capture."""
from pathlib import Path


def inspect_material_log(path):
    path = Path(path)
    failures = []
    engine_output = False
    current = None
    with path.open(errors="replace") as source:
        for number, line in enumerate(source, 1):
            if "LogMaterial:" not in line and "Failed to compile Material" not in line:
                if not engine_output and ("LogInit:" in line or "LogVulkanRHI:" in line):
                    engine_output = True
                current = None
                continue
            engine_output = True
            message = line.split("LogMaterial:", 1)[-1].strip()
            if "Failed to compile Material" in message:
                current = {"line": number, "message": message, "diagnostics": []}
                failures.append(current)
            elif current is not None and "(Node " in message:
                current["diagnostics"].append(message)
            else:
                current = None
    return {"log": str(path.resolve()), "engine_output": engine_output, "failures": failures}


def require_compiled_materials(report, *, expect_engine_output=True):
    if expect_engine_output and not report["engine_output"]:
        raise ValueError(f"No Unreal engine diagnostics found in {report['log']}")
    if report["failures"]:
        first = report["failures"][0]
        detail = " ".join([first["message"], *first["diagnostics"]])
        raise ValueError(f"Material compilation failed in {report['log']}:{first['line']}. {detail}")
