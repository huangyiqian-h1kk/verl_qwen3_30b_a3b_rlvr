"""ABCI operator. Only hand over the two identified idle scheduler processes after A55 PASS."""
import os
from pathlib import Path
import pwd
import select
import signal
import socket
import subprocess
import sys
import time

from direct_verl import priority_control as pc, priority_worker as pw, dual_gate as gate
from d3_mopd.pbs import ACCOUNT, PBS, Unknown, active, check, event, lock, read, sha, stamp, validate, write

base, root, exe = pw.BASE, pw.ROOT, pw.EXEC / 'a'
new = pw.cw.RELEASE
old = new.parent / pc.PRIOR
v = pw.original()
client = PBS(base / 'observation.jsonl')
log = exe / 'transition.jsonl'
sup, watcher = 1412390, 1412408
command = [sys.executable, '-B', '-E', '-s', '-u', '-m', 'direct_verl.priority_control']
oldsha = '225fac1f975c53407f53d818192fafc58dd4fe89bd466a98a8cb526a9192b23a'
locks = [base / 'supervisor.lock', base / 'watch.lock']
expected = {sup: ('supervise', 1), watcher: ('watch', sup)}
fds = {}
ticks = {sup: 164279918, watcher: 164279940}


def status(state, **data):
    row = dict(state=state, host=socket.gethostname(), pid=os.getpid(), revision=pw.REV,
               diagnostic=gate.TEST_JOB, **stamp(), **data)
    print(row, flush=True)
    write(exe / 'transition.json', row)
    event(log, 'TRANSITION', report=row)


def process(pid, orphan=False):
    role, parent = expected[pid]
    p = Path('/proc') / str(pid)
    stat = (p / 'stat').read_text().split()
    check(p.stat().st_uid == os.getuid() and int(stat[3]) == (1 if orphan else parent)
          and (p / 'cwd').resolve(strict=True) == old and (p / 'exe').samefile(sys.executable)
          and (p / 'cmdline').read_bytes().decode().split(chr(0))[:-1] == command + [role]
          and int(stat[21]) == ticks[pid], 'Old controller identity changed')


def previous():
    check(sha(old / 'direct_verl/priority_control.py') == oldsha
          and sha(base / 'admission.json') == pw.APPROVAL and not pc.stopped()
          and v.allowed('a') and pc.policy.policy(base) == 'current', 'Admission or operator changed')
    for pid in expected:
        process(pid)
    s, h = [read(base / name) for name in ('supervisor.json', 'heartbeat.json')]
    check(s['pid'] == sup and s['child'] == h['pid'] == watcher
          and all(r['revision'] == pc.PRIOR and r['host'] == 'login5' and r['operator_sha'] == oldsha
                  and r['admission_sha'] == pw.APPROVAL and v.fresh(r, 240) for r in (s, h))
          and all(active(path) for path in locks), 'Unrecognized controller or stale heartbeat')
    return h


def idle(h):
    p = Path('/proc') / str(watcher)
    return (v.fresh(h, 22) and set(h['arms']) == {'a', 'b'}
            and (p / 'wchan').read_text().strip() in ('hrtimer_nanosleep', 'do_nanosleep')
            and not (p / 'task' / str(watcher) / 'children').read_text().strip())


def slot():
    st, rs = read(base / 'a/state.json'), read(base / 'a/reserved.json')
    job = st.get('job') or {}
    check(st['status'] == 'STANDBY' and job.get('id') == '3270788.pbs1'
          and rs['status'] == 'PAUSED' and rs['last']['id'] == '3275638.pbs1'
          and rs['last']['reason'] == 'EXTERNAL_ROOT' and rs['consecutive'] == 4
          and not rs.get('job') and pc.latest('a') == 55, 'A advanced or changed')
    f = pw.bound('a', job)
    check(not any((f / p).exists() for p in ('boot.json', 'grant.json', 'training_binding.json',
          'standby.json', 'owner.json', 'revoked.json', 'worker_error.json', 'request.json'))
          and not any(active(root / 'a' / p) for p in ('guardian/writer.lock', 'writer.lock')), 'A started')
    live = client.live()
    check(validate(job, live[job['id']])['job_state'] == 'Q'
          and not any(r['Job_Name'] in ('0390_di_a3r', '0390_di_a2r') for r in live.values()),
          'Protect existing formal jobs')
    return st


def retire(pid):
    process(pid, orphan=(pid == watcher))
    poller = select.poll()
    poller.register(fds[pid], select.POLLIN)
    event(log, 'RETIRE_IDLE_CONTROLLER', pid=pid, start_tick=ticks[pid], host='login5', signal='SIGTERM',
          role=expected[pid][0], revision=pc.PRIOR)
    signal.pidfd_send_signal(fds[pid], signal.SIGTERM)
    check(poller.poll(5000), 'Previous process still active')
    event(log, 'CONTROLLER_EXIT', pid=pid)


def launch():
    argv = command + ['supervise']
    event(log, 'LAUNCH', argv=argv, cwd=str(new), revision=pw.REV, admission_sha=gate.require())
    with (base / 'priority_supervision.log').open('ab') as out:
        child = subprocess.Popen(argv, cwd=new, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    status('LAUNCHED', supervisor=child.pid)
    for _ in range(240):
        time.sleep(1)
        check(child.poll() is None, 'Supervisor exited')
        s, h = read(base / 'supervisor.json'), read(base / 'heartbeat.json')
        if (s['pid'] == child.pid and s.get('child') == h['pid'] and set(h['arms']) == {'a', 'b'}
                and all(r.get('revision') == pw.REV and r.get('operator_sha') == pc.OP
                        and r['host'] == 'login5' and v.fresh(r, 160) for r in (s, h))
                and all(active(path) for path in locks)):
            status('ACTIVE', supervisor=child.pid, watcher=h['pid'],
                   states={a: r.get('status') for a,r in h['arms'].items()})
            return
    raise RuntimeError('Check new heartbeat before any retry')


def main(mode):
    check(mode in ('check', 'wait') and socket.gethostname().split('.')[0] == 'login5'
          and pwd.getpwuid(os.getuid()).pw_name == ACCOUNT and new == Path.cwd()
          and (new / 'RELEASE_SHA').read_text().strip() == pw.REV, 'Wrong environment')
    for pid in expected:
        fds[pid] = os.pidfd_open(pid)
    previous()
    pc.check_release(client)
    slot()
    trial = gate.job_info()
    if mode == 'check':
        print('PRECHECK PASS', ticks, client.observe(trial)['job_state'])
        return
    while True:
        previous()
        state = read(base / 'a/state.json') or {}
        if (state.get('job') or {}).get('id') != '3270788.pbs1' or state.get('status') != 'STANDBY':
            status('PROTECT_SPOT')
            return
        try:
            row = client.observe(trial)
        except Unknown as exc:
            status('WAIT_OBSERVATION', error=str(exc)[:200])
            time.sleep(90)
            continue
        if (exe/'CANCEL_TRANSITION').exists():
            status('CANCELLED')
            return
        if row['job_state'] in ('C', 'F'):
            if row['job_state'] != 'F' or str(row.get('Exit_status')) != '0':
                status('TEST_FAILED', exit_status=row.get('Exit_status'))
                return
            break
        status('WAIT_GPU', pbs=row['job_state'])
        time.sleep(90)
    status('VERIFY_GPU')
    gate.qualify(client)
    with lock(base / 'launch.lock'):
        pc.check_release(client)
        gate.require()
        st = slot()
        start = time.monotonic()
        while time.monotonic() - start < 130:
            h = previous()
            if idle(h):
                if (pw.bound('a', st['job']) / 'boot.json').exists():
                    status('PROTECT_SPOT')
                    return
                if h == previous() and idle(h) and all(
                    h['arms'][a].get('job') == read(base / a / 'state.json').get('job') for a in 'ab'
                ) and st == read(base / 'a/state.json'):
                    break
            time.sleep(1)
        else:
            raise RuntimeError('No safe window. Existing controller retained')
        status('SWITCHING', admission_sha=gate.require(), old_controller=pc.PRIOR)
        check(previous() == h and idle(h) and not (exe/'CANCEL_TRANSITION').exists(), 'Tick changed')
        check(not (pw.bound('a', st['job']) / 'boot.json').exists() and idle(h), 'A advanced')
        retire(sup)
        retire(watcher)
        check(not any(active(p) for p in locks), 'Overlapping controllers')
        launch()


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        main('check')
    else:
        with lock(exe / 'transition.lock'):
            try:
                main(sys.argv[1])
            except BaseException as e:
                status('REVIEW', error=repr(e))
                raise
