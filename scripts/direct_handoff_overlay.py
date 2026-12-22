"""Run the qualified controller with a narrow operator-side handoff reconciliation."""
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import time

from d3_mopd.pbs import active, check, event, lock, read, sha, write
from direct_verl import priority_control as pc, dual_gate, reserved_policy

release='f53e79dca5a765ceec4eabfd8af5e49a9c6295e6'
cert='076d7a6f3ae321809b3713e2294034a503ab50d4a15ad7ba1449ac89c4c2b636'
controller_sha='a1c2e944ba0a0c2fa1d746259a94dc7165190d924cb64e4bc7189b31d0e5fe69'
conflict='Conflicting Reserved phase failure'
unknown_writer_exit='Unexpected exit during Reserved retirement: UNCLASSIFIED'


def guarded(current, original, reconcile):
    def advance(root, client, job, successor, base):
        result=original(root,client,job,successor,base)
        if (not successor or result.get('decision')!='BLOCKED'
                or result.get('reason') not in (conflict, unknown_writer_exit)
                or not current.hand.retirement_path(base,job).is_file()):
            return result
        rs=read(base/'reserved.json')
        check(rs.get('job')==job and base==current.BASE/root.name and root==current.ROOT/root.name,
              'handoff ledger changed')
        resolved=reconcile(current,root.name,rs,client,successor)
        check(resolved['decision'] in ('WAIT','BLOCKED','READY'), 'unknown handoff decision')
        if resolved['decision']=='BLOCKED':
            intent=read(current.hand.retirement_path(base,job))
            if (intent.get('mode')=='writer' and intent.get('successor')==successor['id']
                    and 0 <= time.time()-datetime.fromisoformat(intent['utc']).timestamp() < 210):
                resolved=dict(resolved,decision='WAIT')
        if resolved['decision']=='READY':
            check(resolved.get('reason')=='retired_for_spot' and str(resolved['exit_status'])=='271'
                  and resolved['checkpoint']==result['checkpoint']==current.latest(root.name),
                  'inconsistent handoff boundary')
        event(base/'priority_handoff.jsonl','CHECKED_RAY_HANDOFF',source=job['id'],
              successor=successor['id'],**resolved)
        return resolved
    return advance


def start(mode,folder,digests):
    import importlib.util
    folder=Path(folder)
    check(folder.parent==pc.EXEC/'operators' and folder.resolve(strict=True)==folder
          and pc.REV==release and pc.OP==controller_sha and Path.cwd()==pc.cw.RELEASE
          and not pc.stopped() and dual_gate.require()==cert and len(digests)==4, 'operator binding')
    for name,digest in zip(('direct_handoff_overlay','ab_planned_ray_exit','direct_handoff_switch','ab_socket_exit'),digests):
        path=folder/(name+'.py')
        check(not path.is_symlink() and sha(path)==digest,'operator drift')
    h=folder/'ab_planned_ray_exit.py'
    spec=importlib.util.spec_from_file_location('_direct_post_signal',h)
    fix=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fix)
    spec=importlib.util.spec_from_file_location('_direct_external_signal',folder/'ab_socket_exit.py')
    external=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(external)
    reserved_policy.socket_exit=external
    old=pc.previous()
    for module in (old,pc):
        module.hand.advance=guarded(module,module.hand.advance,fix.reconcile_handoff)
    metadata=pc.metadata
    pc.metadata=lambda:dict(metadata(),handoff_revision=folder.name,handoff_sources=digests)
    if mode=='check':
        print('Verified overlay',pc.metadata(),flush=True)
        return
    if mode=='watch':
        return pc.watch()
    check(mode=='supervise','mode')
    args=argv('watch',folder,digests)
    with lock(pc.BASE/'supervisor.lock'):
        while not pc.stopped():
            if not active(pc.BASE/'watch.lock'):
                event(pc.LOG,'START_WATCH',argv=args,revision=pc.REV,handoff_revision=folder.name)
                with (pc.BASE/'watch.log').open('ab') as out:
                    child=subprocess.Popen(args,cwd=pc.cw.RELEASE,stdout=out,stderr=out)
                    while child.poll() is None:
                        write(pc.BASE/'supervisor.json',dict(child=child.pid,**pc.metadata()))
                        time.sleep(16)
                event(pc.LOG,'WATCH_EXIT',pid=child.pid,returncode=child.returncode,revision=pc.REV,
                      handoff_revision=folder.name)
                if child.returncode==0:return
            time.sleep(20)


def argv(mode,folder,digests):
    code=('import sys,runpy,hashlib,pathlib; p=pathlib.Path(sys.argv[2])/"direct_handoff_overlay.py"; '
          'assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[3]; '
          'runpy.run_path(str(p))["start"](sys.argv[1],sys.argv[2],sys.argv[3:])')
    return [sys.executable,'-B','-E','-s','-u','-c',code,mode,str(folder),*digests]
