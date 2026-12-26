"""Reconcile an isolated, already BLOCKED optimized SPOT exit with a reviewed classifier.

Use only from the signed-off training checkout with an explicit arm, terminal ID,
checkpoint and sampler digest. The running controller alone submits successors.
"""
import re
import time
from d3_mopd import pbs
from d3_mopd.pbs import active, check, read, write, stamp, sha, event, lock
from direct_verl import spot_control as sc

TRAIN = 'e5566ac948dcd563802b2ede30133b3d9cafb051'
REASON = 'BLOCKED: No attributed Reserved root exit'


def watch_ready(a, jid):
    for name, role in [('heartbeat', 'watch'), ('supervisor', 'supervisor')]:
        h = read(sc.BASE / (name + '.json'))
        check(active(sc.BASE / (role + '.lock')) and sc.hand.vh._fresh(h, 90)
              and h['revision'] == TRAIN and h['operator_sha'] == sc.OP
              and h['mode'] == sc.MODE, 'Unrecognized supervisor or watch')
        if name == 'heartbeat':
            status = h['arms'][a]
            check(status['status'] == 'BLOCKED' and status['id'] == jid
                  and status['reason'] == REASON, 'Watcher changed')


def verify_boundary(a, jid, state, step, digest):
    watch_ready(a, jid)
    rs = read(sc.rs_path(a))
    check(sc.allowed(a) and state == read(sc.path(a)) and rs['status'] == 'RETIRED'
          and not rs.get('job') and sc.pc.latest(a) == step, 'Changed controller or checkpoint')
    history = sc.route.verify_history(a, step)
    check(history['sampler'] == digest and history['cursor'] == 2048 * step
          and history['history'] == read(sc.EXEC / a / 'preserved_validation.json'),
          'Changed sampler or validation')
    return history


def reconcile(retry, operator, a, jid, step, digest, apply=False):
    check(a in ('a','b') and sc.REV == TRAIN and re.fullmatch('[0-9a-f]{40}', operator)
          and 0 < step < 200 and pbs.ID.fullmatch(jid), 'Invalid repair target')
    root, path = sc.ROOT / a, sc.path(a)
    state = read(path)
    job = state['job']
    check(job['arm'] == a and job['id'] == jid and job['revision'] == TRAIN
          and job['optimized_dual'] and job['queue'] == 'spot' and state['status'] == 'BLOCKED'
          and state['reason'] == REASON and state['start'] <= step, 'Unexpected blocked attempt')
    f = sc.pw.bound(a, job)
    check(not any(active(root / k) for k in sc.LEASES) and not (f / 'terminal.json').exists(),
          'Existing owner or receipt')
    history = verify_boundary(a, jid, state, step, digest)
    client = pbs.PBS(sc.EXEC / 'spot_review_commands.jsonl')
    row = client.observe(job)
    check(str(row['Exit_status']) == '-29' and row['job_state'] == 'F', 'Not a walltime exit')
    decision = retry.terminal(a, job, row, client=client)
    check(decision == 'EXTERNAL_WALLTIME', 'Non-retriable exit: ' + decision)
    hashes = {k:sha(f/k) for k in ('stage.pbs','request.json','grant.json','owner.json',
              'outcome.json','phase_events.jsonl','result.json','pbs.log')}
    check(not sc.live_spots(a, client.live()), 'Existing SPOT ticket')
    print('VERIFIED', a, jid, decision, step, digest, operator, stamp(), flush=True)
    if not apply:
        return
    # run_watch writes the B state, then the heartbeat, then sleeps for 18 s.
    # Wait for a new, completed poll so our atomic write cannot be overwritten
    # by a stale BLOCKED read. Fail closed on latency or an unexpected watcher.
    heartbeat = sc.BASE / 'heartbeat.json'
    old = read(heartbeat)
    limit = time.monotonic() + 75
    while True:
        h = read(heartbeat)
        if h['utc'] != old['utc'] and h['pid'] == old['pid'] and sc.hand.vh._fresh(h, 3):
            break
        check(time.monotonic() < limit, 'No fresh watcher cycle')
        time.sleep(0.3)
    with lock(sc.BASE/'dual_switch.lock'), lock(root/sc.LEASES[0]), lock(root/sc.LEASES[1]):
        check(verify_boundary(a, jid, state, step, digest) == history
              and all(sha(f/k) == v for k,v in hashes.items())
              and not (f/'terminal.json').exists(), 'Exit evidence changed')
        record = dict(id=jid, reason=decision, checkpoint=step, revision=TRAIN,
                      exit_status=row['Exit_status'], operator=operator, **stamp())
        check(sc.hand.vh._fresh(h, 10) and read(heartbeat) == h and read(path) == state,
              'Outside watcher sleep interval')
        write(f/'spot_walltime_review.json', dict(previous=state, evidence=hashes,
              history=history, terminal=record, accounting=row['resources_used'], comment=row['comment']))
        write(f/'terminal.json',record)
        event(sc.JOURNAL, 'SPOT_EXIT', arm=a, terminal=record)
        check(sc.hand.vh._fresh(h, 14) and read(heartbeat) == h and read(path) == state,
              'Watcher changed during journaling')
        write(path, dict(status='PENDING',last=record))
        print('RECONCILED', record, flush=True)
