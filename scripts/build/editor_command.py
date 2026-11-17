"""Run a construction or inspection function in the configured Unreal editor."""
import json
import os
from pathlib import Path
import subprocess


def run_function(module, function, arguments, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = output / 'result.json'
    project = Path(os.environ['CARLA_ROOT']) / 'Unreal/CarlaUE4/CarlaUE4.uproject'
    root = Path(__file__).resolve().parents[2]
    script = output / 'editor_task.py'
    values = [*arguments, str(result)]
    script.write_text('import sys\nsys.path.insert(0, %r)\nfrom %s import %s\n%s(%s)\n' %
                      (str(root), module, function, function, ', '.join(map(repr, values))))
    command = ['taskset', '-c', os.environ['MAP_CPUSET'],
               str(Path(os.environ['UE4_ROOT']) / 'Engine/Binaries/Linux/UE4Editor'),
               str(project), '-run=pythonscript', '-script=' + str(script),
               '-nullrhi', '-unattended', '-nosourcecontrol', '-nosound', '-nocrashreports',
               '-abslog=' + str(output / 'editor.log')]
    with (output / 'editor.stdout.log').open('w') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    (output / 'execution.json').write_text(json.dumps(dict(command=command,
        returncode=process.returncode, result=str(result)), indent=2) + '\n')
    if process.returncode:
        raise SystemExit(process.returncode)
    if not result.is_file():
        raise RuntimeError('Editor result missing; inspect ' + str(output / 'editor.stdout.log'))
    print(result)
