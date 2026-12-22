"""Only the two private one-step A55 diagnostic tickets. Never submits a job."""
from datetime import datetime
import os
from pathlib import Path
import socket
import time

from d3_mopd.pbs import PBS, active, check, lock, read, sha, stamp, write, event, nodes_for, TERMINAL
from direct_verl import priority_worker as pw
from a55_race_policy import choose

ROOT = pw.FOLDER / 'diagnostics'
BASE = ROOT / 'a55_dual_race'
LOG = BASE / 'watch.jsonl'
SPEC = {
    'spot': ('3275991.pbs1', '01bbe33a805f3f210cf4936121a67876e64b9b4a',
             'bb2ce7d9cd99203358929d95ef02b58dd502c33b05e9514771011b0a289ba3bf',
             '0390_di_a2test', 'direct_a55_recovery.json'),
    'reserved': ('3276173.pbs1', '3b0a65a5b09ff755909aa1166e88b4a3e191688a',
                 'a78022f149654577d0c357de7b23838ad8c39786ecbd389f280051266fceada0',
                 '0390_di_a2tr', 'direct_a55_reserved.json'),
}
SAMPLER = 'f196ecb094675d4b8b26d5b2d418c651361ab4fbca0a6a7abc73a1926a4250b5'


def job(key):
    jid, rev, digest, name, ledger = SPEC[key]
    folder = ROOT / ('dual_recovery_' + rev) / 'a/attempts' / ('restore_' + rev[:12])
    j = read(ROOT / ledger)['job']
    check(folder.resolve(strict=True) == folder and j['folder'] == str(folder)
          and j['queue'] == key and j['name'] == name and j['revision'] == rev
          and sha(folder / 'request.json') == j['request_sha'] == digest
          and sha(folder / 'stage.pbs') == j['script_sha']
          and read(folder / 'submitted.json')['id'] == jid and read(folder / 'intent.json')['job'] == j,
          'Unexpected diagnostic identity')
    return dict(j, id=jid)


def progress(j, row):
    check(nodes_for(row) == 2, 'Foreign allocation')
    f = Path(j['folder'])
    state = row['job_state']
    boot, owner = [read(f / p) or {} for p in ('boot.json','owner.json')]
    result = read(f / 'result.json') or {}
    good = (read(f / 'accepted.json') or {}).get('status') == 'PASS'
    ready = (state == 'R' and boot.get('id') == j['id'] and all(owner.get(k) == v for k, v in j.items())
             and active(f.parents[1] / 'mpi.lock') and not (f / 'worker_error.json').exists()
             and not (f / 'outcome.json').exists() and result.get('status') in (None, 'RUNNING')
             and not (f.parents[1] / 'STOP').exists())
    val, sync, resumed, curr = [read(f / p) or {} for p in (
        'validation_55.json','sync_55.json','resume.json','curriculum_resume.json')]
    halfway = (all(x.get('identity') == j['identity'] and x.get('step') == 55 for x in (val,sync,resumed,curr))
               and val.get('status') == sync.get('status') == 'PASS' and val.get('dual_recovery') is True
               and val.get('sampler') == curr.get('sampler') == SAMPLER and sync.get('replicas') == 4
               and resumed.get('model_optimizer_scheduler_rng_and_loader') is True)
    return dict(id=j['id'], pbs=state, start=row.get('stime'), ready=ready, halfway=halfway,
                accepted=good, code=row.get('Exit_status'), updated=(f / 'update_56.json').exists())


def observe(client):
    jobs = {q:job(q) for q in SPEC}
    check(jobs['spot']['identity'] == jobs['reserved']['identity'], 'Different arms')
    obs = {q:progress(j,client.observe(j)) for q,j in jobs.items()}
    r, s = obs['reserved'], obs['spot']
    first = None
    if r['start'] and s['start']:
        def start(p):
            return datetime.strptime(p['start'], '%a %b %d %H:%M:%S %Y')
        first = 'reserved' if start(r) < start(s) else 'spot'
    action = choose(r['pbs'],s['pbs'],reserved_ready=r['ready'],spot_ready=s['ready'],
                    halfway=r['halfway'],first=first, repeated_admin=False)
    for key, other in (('reserved','spot'), ('spot','reserved')):
        winner, loser = obs[key], obs[other]
        if (winner['accepted'] and winner['pbs']=='F' and str(winner['code'])=='0'
                and loser['pbs'] in ('Q','R') and not loser['updated']):
            action = 'cancel_' + other
    if action.startswith('cancel_'):
        loser = obs[action[7:]]
        if loser['updated'] or loser['accepted'] or loser['pbs'] not in ('Q','R'):
            action = 'wait'
    return jobs, obs, action


def record(state, **kw):
    data = dict(state=state, pid=os.getpid(),host=socket.gethostname(),**kw,**stamp())
    write(BASE / 'state.json', data)
    event(LOG, 'CHECK', observation=data)


def step(client):
    jobs, obs, action = observe(client)
    intent = read(BASE / 'retirement.json')
    if intent:
        target = intent['target']
        check(jobs[target] == intent['job'], 'Retired job changed')
        if obs[target]['pbs'] in TERMINAL:
            record('RETIRED',target=target,jobs=obs)
            return True
        record('VERIFY_RETIREMENT',target=target,jobs=obs)
        return False
    if any(p['pbs'] in TERMINAL for p in obs.values()) and action == 'wait':
        record('NO_OVERLAP', jobs=obs)
        return True
    record(action.upper(),jobs=obs)
    if not action.startswith('cancel_'):
        return action == 'both_terminal'
    checked, latest, again = observe(client)
    if jobs != checked or again != action or (BASE/'STOP').exists():
        return False
    target = action[7:]
    ticket = jobs[target]
    # qdel can only address the two pinned diagnostics after two consistent observations.
    if any(obs[key]['pbs'] != latest[key]['pbs'] for key in jobs):
        return False
    if latest[target]['pbs'] == 'Q' and (Path(ticket['folder'])/'boot.json').exists():
        return False
    write(BASE / 'retirement.json',dict(target=target,job=ticket,observations=latest,**stamp()))
    client.command(['qdel',ticket['id']])
    record('VERIFY_RETIREMENT',target=target,jobs=latest)
    return False


def main():
    client=PBS(BASE / 'commands.jsonl')
    with lock(BASE/'watch.lock'):
        while not (BASE/'STOP').exists():
            try:
                if step(client):
                    return
            except Exception as e:
                record('REVIEW',error=repr(e)[:550])
            time.sleep(30)
    record('STOPPED')


if __name__ == '__main__':
    main()
