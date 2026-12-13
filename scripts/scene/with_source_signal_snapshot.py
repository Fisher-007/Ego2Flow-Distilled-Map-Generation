"""Apply observed signal states during capture, then restore the previous states."""
import argparse,json,runpy,sys,time
from pathlib import Path

def wait_for_applied_states(world, program, timeout_seconds=30.):
 observations=[];consecutive=0;started=time.monotonic()
 while consecutive<2 and time.monotonic()-started<timeout_seconds:
  if world.get_settings().synchronous_mode:frame=world.tick()
  else:frame=world.wait_for_tick(timeout_seconds).frame
  states=[dict(signal_id=k,state=str(actor.get_state()),frozen=actor.is_frozen(),expected=program.last_states[k]) for k,actor in program.actors.items()]
  matching=all(x['state'].rsplit('.',1)[-1]==x['expected'] and x['frozen'] for x in states)
  observations.append(dict(frame=frame,states=states,matching=matching))
  consecutive=consecutive+1 if matching else 0
 return dict(states_applied=consecutive>=2,observations=observations)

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
  settled=wait_for_applied_states(world,program)
  report['state_observations']=settled['observations'];report['applied_states']=settled['observations'][-1]['states'] if settled['observations'] else [];report['states_applied']=settled['states_applied'];a.report.write_text(json.dumps(report,indent=2)+'\n')
  if not report['states_applied']:raise RuntimeError('Observed state did not apply to native controls')
  if a.module:
   old=sys.argv;sys.argv=[a.module]+(a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments)
   try:runpy.run_module(a.module,run_name='__main__')
   finally:sys.argv=old
 finally:
  program.close();report['previous_states_restored']=True;a.report.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(binding_passed=binding['passed'],states_applied=report['states_applied'],signals=len(program.actors),report=str(a.report))),flush=True)
if __name__=='__main__':main()
