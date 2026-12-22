"""Hand over the existing A/B idle supervisor pair. No qsub, qdel or grants here."""
import os
from pathlib import Path
import pwd
import re
import select
import signal
import socket
import subprocess
import sys
import time

from d3_mopd.pbs import ACCOUNT, PBS, active, check, event, lock, nodes_for, read, sha, stamp, validate, write
from direct_verl import priority_control as pc, priority_worker as pw

base, root, exe = pw.BASE, pw.ROOT, pw.EXEC / 'a'
new = old = pw.cw.RELEASE
import runpy
operator=Path(__file__).resolve().parent
overlay=runpy.run_path(str(operator/'direct_handoff_overlay.py'))
digests=sys.argv[2:]
sup, watcher = 3483915, 3483935
ticks = {sup: 165541195, watcher: 165541255}
roles = {sup: ('supervise', 1), watcher: ('watch', sup)}
slots = {'a': '3270788.pbs1', 'b': '3277331.pbs1'}
old_overlay='4550bc31610c92d5a34f5043269db51a40700b59'
old_dir=pc.EXEC/'operators'/old_overlay
old_sources=['b3342c7a4a243dafbf445d6a901f689bff58de8b699ed90964bbb01307f9c900', '4dace98f7e83df59b18ffc3b287bffef26436c9e266c1d66c353b07b30d7d3fe', 'd65dc7d4697f06fdf4401ad700964bcb600ab997890f88373099b1aca8e77a15', '6b0311eb0bb91365f932d72a6db723f5feaea4f27801e9f890b46d67ddda9389']
def command(role):
    return overlay['argv'](role,old_dir,old_sources)
oldsha = 'a1c2e944ba0a0c2fa1d746259a94dc7165190d924cb64e4bc7189b31d0e5fe69'
locks = [base / 'supervisor.lock', base / 'watch.lock']
log = exe / 'planned_ray_handoff_switch.jsonl'
fds = {}


def status(state, **fields):
    row = dict(state=state, host='login5', pid=os.getpid(), revision=pw.REV, prior=pc.REV, overlay=operator.name,
               **stamp(), **fields)
    event(log, 'SWITCH_STATUS', report=row)
    write(exe / 'planned_ray_handoff_switch.json', row)
    print(row, flush=True)


def process(pid, orphan=False):
    role, parent = roles[pid]
    here = Path('/proc') / str(pid)
    stat = (here / 'stat').read_text().split()
    check(here.stat().st_uid == os.getuid() and int(stat[3]) == (1 if orphan else parent)
          and (here / 'cwd').resolve(strict=True) == old and (here / 'exe').samefile(sys.executable)
          and (here / 'cmdline').read_bytes().decode().split(chr(0))[:-1] == command(role)
          and int(stat[21]) == ticks[pid], 'Old controller identity changed: ' + str(pid))


def previous():
    v = pw.original()
    check(sha(old / 'direct_verl/priority_control.py') == oldsha
          and sha(new / 'direct_verl/priority_control.py') == pc.OP
          and sha(base / 'admission.json') == pw.APPROVAL and not pc.stopped()
          and all(v.allowed(a) for a in slots) and pc.policy.policy(base) == 'current',
          'Admission, storage policy or operator changed')
    for pid in roles:
        process(pid)
    s, h = [read(base / name) for name in ('supervisor.json', 'heartbeat.json')]
    check(s['pid'] == sup and s['child'] == h['pid'] == watcher
          and all(r['revision'] == pc.REV and r.get('handoff_revision')==old_overlay and r.get('handoff_sources')==old_sources and r['host'] == 'login5' and r['operator_sha'] == oldsha
                  and r['admission_sha'] == pw.APPROVAL and v.fresh(r, 240) for r in (s, h))
          and all(active(path) for path in locks), 'Unrecognized controller or stale heartbeat')
    return h


def idle(h):
    p = Path('/proc') / str(watcher)
    return (pw.original().fresh(h, 8) and set(h['arms']) == set(slots)
            and (p / 'wchan').read_text().strip() in ('hrtimer_nanosleep', 'do_nanosleep')
            and not (p / 'task' / str(watcher) / 'children').read_text().strip())


def ledgers():
    return {a: (read(base / a / 'state.json'), read(base / a / 'reserved.json')) for a in slots}


def verify(client):
    prior = pc.previous()
    states = ledgers()
    evidence = {}
    for a, (spot, reserved) in states.items():
        prior.pw.authorized(a)
        check(spot['job']['id'] == slots[a] and spot['status'] in ('STANDBY', 'GRANTED', 'TRAINING')
              and reserved['status'] in ('STANDBY', 'GRANTED', 'TRAINING', 'PAUSED', 'RETIRED', 'YIELDING')
              and (not reserved.get('handoff') or reserved['handoff']['decision']=='WAIT') and prior.hand._fenced(root / a, base / a),
              'Unsettled ledger or submission ' + a)
        if not reserved.get('job'):
            check(reserved['status'] in ('PAUSED', 'RETIRED') and not reserved.get('folder'),
                  'Unresolved Reserved intent')
        grants = 0
        for queue, state in [('spot', spot), ('reserved', reserved)]:
            job = state.get('job')
            if not job:
                continue
            check(job['arm'] == a and job['queue'] == queue and not job.get('dual_training'),
                  'Unexpected arm or queue')
            f = prior.pw.bound(a, job)
            row = client.observe(job)
            check(row['job_state'] in ('Q', 'R') and nodes_for(row) == 3
                  and not any((f / name).exists() for name in
                              ('revoked.json', 'worker_error.json', 'outcome.json', 'terminal.json', 'standby_exit.json'))
                  and not prior.hand.retirement_path(base / a, job).exists(), 'Worker changing state')
            grant, owner = read(f / 'grant.json'), read(f / 'owner.json')
            if grant:
                grants += 1
                check(row['job_state'] == 'R' and state['status'] in ('GRANTED', 'TRAINING','YIELDING')
                      and grant['id'] == job['id'] and grant['request_sha'] == sha(f / 'request.json')
                      and (not owner or (owner['id'] == job['id'] and owner['request_sha'] == grant['request_sha'])),
                      'Mismatched grant or owner')
                if queue == 'reserved':
                    prior.hand._request(root / a, job, f)
                else:
                    req = read(f / 'training_request.json')
                    check(read(f / 'training_binding.json') == prior.pw.binding(job, req),
                          'SPOT training binding changed')
            else:
                check(state['status'] == 'STANDBY' and not owner and not any(
                      (f / p).exists() for p in ('request.json', 'training_binding.json', 'training_request.json')),
                      'Partial grant or handoff')
            evidence[job['id']] = dict(arm=a, queue=queue, pbs=row['job_state'], granted=bool(grant),
                                       qtime=row.get('qtime'), script_sha=job['script_sha'])
        check(grants <= 1 and (not reserved.get('job') or spot['status'] == 'STANDBY'),
              'Overlapping grants')
    live = client.live()
    names = {'0390_di_a3', '0390_di_b3', '0390_di_a3r', '0390_di_b3r', '0390_di_a2r'}
    check({k for k, row in live.items() if row['Job_Name'] in names} == set(evidence),
          'Unaccounted formal ticket or missing job')
    for pair in states.values():
        for item in pair:
            if item.get('job'):
                j = item['job']
                check(validate(j, live[j['id']])['job_state'] == evidence[j['id']]['pbs'],
                      'PBS changed during inspection')
    return states, evidence


def agrees(h, states, evidence):
    if not idle(h) or states != ledgers():
        return False
    for a, (spot, reserved) in states.items():
        arm = h['arms'][a]
        priority = arm.get('priority', {})
        rid = (reserved.get('job') or {}).get('id')
        if (arm != dict(spot, priority=priority) or priority.get('spot') != spot['job']['id']
                or priority.get('reserved') != rid or priority.get('reserved_status') != reserved['status']
                or priority.get('handoff') != reserved.get('handoff') or priority != read(base / a / 'priority.json')):
            return False
        for item in (spot, reserved):
            if item.get('job'):
                j = item['job']
                f = Path(j['folder'])
                ev = evidence[j['id']]
                if ((item.get('handoff') or {}).get('decision') not in (None,'WAIT') or item.get('pbs') != ev['pbs'] or (f / 'grant.json').exists() != ev['granted']
                        or (ev['pbs'] == 'Q' and (f / 'boot.json').exists())
                        or any((f / name).exists() for name in ('outcome.json', 'worker_error.json', 'revoked.json'))):
                    return False
    return True


def retire(pid):
    process(pid, orphan=(pid == watcher))
    poller = select.poll()
    poller.register(fds[pid], select.POLLIN)
    event(log, 'RETIRE_IDLE_CONTROLLER', pid=pid, start_tick=ticks[pid], host='login5',
          signal='SIGTERM', argv=command(roles[pid][0]), revision=pc.REV)
    signal.pidfd_send_signal(fds[pid], signal.SIGTERM)
    check(poller.poll(5000), 'Previous process still active')
    event(log, 'CONTROLLER_EXIT', pid=pid)


def launch(cwd, original=False):
    argv = command('supervise') if original else overlay['argv']('supervise',operator,digests)
    event(log, 'LAUNCH', argv=argv, cwd=str(cwd), revision=cwd.name)
    with (base / 'priority_supervision.log').open('ab') as out:
        child = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    event(log, 'LAUNCHED', pid=child.pid, revision=cwd.name)
    return child


def verify_new(child):
    status('LAUNCHED', supervisor=child.pid)
    for _ in range(240):
        time.sleep(1)
        check(child.poll() is None, 'Supervisor exited')
        s, h = read(base / 'supervisor.json'), read(base / 'heartbeat.json')
        if (s['pid'] == child.pid and s.get('child') == h['pid'] and set(h['arms']) == set(slots)
                and all(r.get('revision') == pw.REV and r.get('handoff_revision')==operator.name and r.get('operator_sha') == pc.OP
                        and r.get('admission_sha') == pw.APPROVAL and r.get('three_node_revision') == pc.PRIOR
                        and r['host'] == 'login5' and pw.original().fresh(r, 180) for r in (s, h))
                and all(active(path) for path in locks)):
            check(not any(r.get('error') or r.get('status') in ('OBSERVATION_ERROR', 'BLOCKED')
                          for r in h['arms'].values()), 'Review new controller heartbeat')
            status('ACTIVE', supervisor=child.pid, watcher=h['pid'],
                   states={a: r.get('status') for a, r in h['arms'].items()})
            return
    raise RuntimeError('Inspect supervisor and both leases before retry')


def main(mode):
    if socket.gethostname().split('.')[0] != 'login5':
        print('SKIP wrong login host')
        return
    check(mode in ('check', 'switch') and pwd.getpwuid(os.getuid()).pw_name == ACCOUNT
          and new == Path.cwd() and new.resolve(strict=True) == new
          and re.fullmatch('[0-9a-f]{40}', pw.REV)
          and (new / 'RELEASE_SHA').read_text().strip() == pw.REV
          and pc.PRIOR == '50b238dbcf56033def2f60dce27c4d0c5b88bedd'
          and pw.REV==overlay['release'], 'Wrong host, account or release')
    with lock(base / 'launch.lock'):
        check([sha(old_dir/(s+'.py')) for s in ('direct_handoff_overlay','ab_planned_ray_exit','direct_handoff_switch','ab_socket_exit')]==old_sources, 'prior operator changed')
        overlay['start']('check',operator,digests)
        for pid in roles:
            fds[pid] = os.pidfd_open(pid)
        previous()
        client = PBS(base / 'observation.jsonl')
        event(log, 'PREFLIGHT', mode=mode, revision=pw.REV, argv=sys.argv)
        check(pc.previous().REV==pc.PRIOR, 'prior revision lost')
        event(log, 'PREFLIGHT_PASS', revision=pw.REV)
        deadline = time.monotonic() + 155
        states, evidence = verify(client)
        while time.monotonic() < deadline:
            h = previous()
            current=ledgers()
            if states!=current:
                if any(
                    prev.get('job')!=cur.get('job') or prev.get('status')!=cur.get('status')
                    or prev.get('pbs')!=cur.get('pbs')
                    for arm in slots for prev,cur in zip(states[arm],current[arm])
                ):
                    states, evidence = verify(client)
                else:
                    states=current
            if agrees(h, states, evidence) and previous() == h and idle(h):
                break
            time.sleep(1)
        else:
            raise RuntimeError('No idle window. Original pair retained')
        if mode == 'check':
            print('PRECHECK PASS', ticks, evidence, flush=True)
            return
        check(not any(pr.get('job') and pc.previous().hand.retirement_path(base / a,pr['job']).exists() for a,(_,pr) in states.items()),'Retirement started')
        status('SWITCHING', old_ticks=ticks, slots=evidence)
        check(previous() == h and agrees(h, states, evidence) and idle(h), 'Tick changed')
        retire(sup)
        check(idle(h), 'Watcher left idle window. Inspect both processes')
        retire(watcher)
        check(not any(active(path) for path in locks), 'Controller leases still held')
        try:
            child = launch(new)
        except OSError:
            # Roll back a failed exec only if nothing could have changed ownership.
            if not any(active(p) for p in locks) and states == ledgers() and not pc.stopped():
                status('ROLLBACK', supervisor=launch(old,True).pid)
            raise
        verify_new(child)


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except BaseException as exc:
        event(log, 'INSPECT_BEFORE_RETRY', failure=repr(exc), revision=pw.REV)
        raise
