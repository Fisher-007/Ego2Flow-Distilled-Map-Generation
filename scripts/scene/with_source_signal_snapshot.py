"""Apply observed signal states during capture, then restore the previous states.

The manifest supplies one state per signal program. Pass --module to run a
capture; omitting it checks signal bindings and state application.
"""
import argparse,json,runpy,sys
from pathlib import Path

def main():
 import carla
 from map_generation.traffic_signals import SignalProgramRunner,check_runtime_signal_bindings
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bindings',type=Path,required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--expected-map',required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--module');p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args();manifest=json.loads(a.bindings.read_text())
 if any(len(row['phases'])!=1 for row in manifest['source_programs']):raise ValueError('This wrapper applies single observed snapshots only; phased traffic needs per-tick program updates')
 client=carla.Client('127.0.0.1',a.port);client.set_timeout(60.);world=client.get_world()
 if world.get_map().name.rsplit('/',1)[-1]!=a.expected_map:raise ValueError('Connected map differs from explicit capture target')
 binding=check_runtime_signal_bindings(world,manifest);report=dict(map=world.get_map().name,bindings=str(a.bindings),binding_check=binding,scope=__doc__)
 a.report.parent.mkdir(parents=True,exist_ok=True)
 if not binding['passed']:
  a.report.write_text(json.dumps(report,indent=2)+'\n');raise RuntimeError('Native source control bindings do not match')
 program=SignalProgramRunner(world,manifest)
 try:
  if world.get_settings().synchronous_mode:world.tick()
  else:world.wait_for_tick(30.)
  report['applied_states']=[dict(signal_id=k,state=str(actor.get_state()),frozen=actor.is_frozen(),expected=program.last_states[k]) for k,actor in program.actors.items()];report['states_applied']=all(x['state'].rsplit('.',1)[-1]==x['expected'] and x['frozen'] for x in report['applied_states']);a.report.write_text(json.dumps(report,indent=2)+'\n')
  if not report['states_applied']:raise RuntimeError('Observed state did not apply to native controls')
  if a.module:
   old=sys.argv;sys.argv=[a.module]+(a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments)
   try:runpy.run_module(a.module,run_name='__main__')
   finally:sys.argv=old
 finally:
  program.close();report['previous_states_restored']=True;a.report.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(binding_passed=binding['passed'],states_applied=report['states_applied'],signals=len(program.actors),report=str(a.report))),flush=True)
if __name__=='__main__':main()
