"""Reserved-only, one-shot Direct A recovery diagnostic. No production controller."""
import argparse
import json
import os
from pathlib import Path
import pwd
import re
import socket
import sys

from d3_mopd import pbs
from d3_mopd.pbs import check, lock, read, sha, stamp, write
from . import control_worker as cw, plan, receipts, val_execution as ve

SCHEMA = 'direct-isolated-dual-recovery-v1'
NAME = '0390_di_a2tr'
SPACE = 50_000_000_000
SPOT_REV = '01bbe33a805f3f210cf4936121a67876e64b9b4a'
SPOT_ID = '3275991.pbs1'
SPOT_REQUEST = 'bb2ce7d9cd99203358929d95ef02b58dd502c33b05e9514771011b0a289ba3bf'


def paths():
    release = cw.RELEASE
    check(release.is_absolute() and re.fullmatch('[a-f0-9]{40}', release.name)
          and release.parent.name == 'releases' and release.resolve() == release,
          'Unbound diagnostic release')
    direct = release.parents[1]
    src = direct / 'campaigns' / (cw.THREE_PREFIX + ve.SOURCE) / 'a'
    root = direct / 'diagnostics' / ('dual_recovery_' + release.name) / 'a'
    folder = root / 'attempts' / ('restore_' + release.name[:12])
    check(folder.resolve() == folder and src.resolve() == src, 'Diagnostic path alias')
    return src, root, folder


def build(p):
    _, root, folder = paths()
    r = {k: p[k] for k in ('identity', 'sampler_identity', 'manifest', 'manifest_id',
                           'manifest_sha', 'python', 'upstream', 'verl_src', 'tau', 'probe_result_sha')}
    return dict(r, schema=SCHEMA, revision=cw.RELEASE.name, release=str(cw.RELEASE),
                sources=plan.sources(), arm='a', stage='recovery', start=55, limit=56,
                folder=str(folder), root=str(root), nodes=2, hours=3, queue='reserved',
                fast_validation=True, dual_recovery=True, reserve_bytes=SPACE, job_name=NAME)


def check_request(req):
    _, root, folder = paths()
    check(req.get('schema') == SCHEMA and req.get('root') == str(root)
          and req.get('folder') == str(folder) and req.get('revision') == cw.RELEASE.name
          and req.get('release') == str(cw.RELEASE) and req.get('python') == sys.executable
          and req.get('arm') == 'a' and req.get('stage') == 'recovery'
          and all(type(req.get(k)) is int and req[k] == v for k, v in
                  dict(start=55, limit=56, nodes=2, hours=3, reserve_bytes=SPACE).items())
          and req.get('queue') == 'reserved' and req.get('job_name') == NAME
          and req.get('dual_recovery') is True and req.get('fast_validation') is True
          and not any(req.get(k) for k in ('validation_only', 'three_spot', 'flex', 'preflight_race')),
          'Only the isolated Reserved A55 to 56 recovery is allowed')


def preview(m, req):
    from d3_verl.preflight import _rows
    from d3_mopd.curriculum import digest
    from .sampler import DirectSampler
    rows = _rows(m, 'train')
    s = DirectSampler(rows, m['spec'], req['upstream'], arm='a', tau=req['tau'])
    proof = receipts.boundary(req['root'], req, 55)
    s.load_state_dict(proof['sampler'])
    before = s.state_dict()
    indices = s._draw()
    check(s.identity == req['sampler_identity'] and len(indices) == len(s.pending_ids) == 2048 and
          s.pending_ids == [rows[i]['sample_id'] for i in indices], 'Incorrect A56 CPU replay')
    return dict(cursor=before['cursor'], sampler=before['sha256'], ratios=s.ratios,
                counts=s.counts, ordered_ids=digest(s.pending_ids))


def prepare():
    from . import dual_snapshot, scale_topology
    from d4_mopd import assets, preflight
    from d4_mopd.cpu_replay import compiler_runtime
    from omegaconf import OmegaConf
    src, root, folder = paths()
    with lock(root.parent / 'prepare.lock'):
        check((cw.RELEASE / 'RELEASE_SHA').read_text().strip() == cw.RELEASE.name
              and not (root / 'ready.json').exists() and not folder.exists(), 'Already prepared or wrong release')
        p, cpu = ve._original(src, cw.RELEASE.parents[1] / 'campaigns' /
                              ('fast_validation_' + cw.RELEASE.name) / 'a')
        req = build(p)
        check_request(req)
        compiler_runtime()
        m = assets.verify(req['manifest'])
        check(m['identity'] == req['manifest_id'] and m['python'] == sys.executable
              and m['verl_src'] == req['verl_src'], 'Changed environment')
        versions = preflight.environment(gpu_packages=True)
        check(versions == cpu['versions'], 'Previous CPU environment drifted')
        preflight.require_native_abi(preflight.native_abi())
        sys.path.insert(1, req['verl_src'])
        from .trainer import Runner
        if not (root / 'dual_snapshot.json').exists():
            dual_snapshot.prepare(src, root)
        dual_snapshot.verify(root, req)
        check(receipts.latest(root, req) == 55 and not (root / 'validation').exists(),
              'Need exactly one A55 restore with fresh validation')
        replay = preview(m, req)
        with scale_topology.install():
            cfg = plan.compose(m, req)
            native = preflight.validate_native_config(cfg)
            old = cpu['configs']['3n_200']
            check(all(old[k] == v for k, v in native.items())
                  and scale_topology.validate_config(cfg) == 2 and not cfg.trainer.val_only
                  and cfg.trainer.val_before_train and not cfg.trainer.del_local_ckpt_after_load
                  and cfg.trainer.default_local_dir == str(root / 'checkpoints')
                  and cfg.mopd.run_dir == cfg.mopd.control_root == str(root)
                  and cfg.data.val_batch_size == 1024 and cfg.data.dataloader_num_workers == 0
                  and len(scale_topology._resume_means(cfg.mopd)) == 4, 'Invalid native recovery config')
            old_cfg = OmegaConf.load(src / 'cpu_config_3n_200.yaml')
            for path in ('actor_rollout_ref.actor', 'actor_rollout_ref.model', 'distillation', 'data'):
                def values(config):
                    return OmegaConf.to_container(OmegaConf.select(config, path), resolve=True)
                before = values(old_cfg)
                if path == 'data':
                    before['val_batch_size'] = 1024
                check(before == values(cfg), 'Changed training recipe ' + path)
        write(folder / 'request.json', req)
        OmegaConf.save(cfg, folder / 'cpu_config.yaml')
        write(folder / 'stage.pbs', cw.render(req))
        report = dict(status='PASS', request_sha=sha(folder / 'request.json'), revision=req['revision'],
                      script_sha=sha(folder / 'stage.pbs'), snapshot_sha=sha(root / 'dual_snapshot.json'),
                      cpu_sha=sha(root / 'cpu_preflight.json'), preview=replay, native=native, **stamp())
        write(root / 'ready.json', report)
        print('CPU recovery PASS', json.dumps(report), flush=True)


def inputs():
    from . import dual_snapshot
    src, root, folder = paths()
    proof = read(root / 'ready.json')
    req = read(folder / 'request.json')
    check_request(req)
    check(proof['status'] == 'PASS' and proof['request_sha'] == sha(folder / 'request.json')
          and proof['script_sha'] == sha(folder / 'stage.pbs')
          and proof['revision'] == req['revision'] == (cw.RELEASE / 'RELEASE_SHA').read_text().strip()
          and proof['snapshot_sha'] == sha(root / 'dual_snapshot.json')
          and proof['cpu_sha'] == sha(root / 'cpu_preflight.json')
          and sha(src / 'plan.json') == ve.PLAN_SHA['a'] and req == build(read(src / 'plan.json'))
          and sha(req['manifest']) == req['manifest_sha'] and cw.render(req) == (folder / 'stage.pbs').read_text()
          and not (root / 'STOP').exists(), 'Unverified diagnostic release, source or request')
    dual_snapshot.verify(root, req)
    job = dict(name=NAME, queue='reserved', folder=str(folder), request_sha=proof['request_sha'],
               script_sha=proof['script_sha'], revision=req['revision'], identity=req['identity'])
    return job, req


def check_spot(client, diagnostics, req):
    """Observe the original slot without rewriting its script, ledger or place in queue."""
    old = read(diagnostics / 'direct_a55_recovery.json') or {}
    job = old.get('job') or {}
    f = diagnostics / ('dual_recovery_' + SPOT_REV) / 'a' / 'attempts' / ('restore_' + SPOT_REV[:12])
    check(f.resolve() == f and job.get('folder') == str(f) and job.get('revision') == SPOT_REV
          and job.get('queue') == 'spot' and job.get('name') == '0390_di_a2test'
          and job.get('identity') == req['identity'] and job.get('request_sha') == SPOT_REQUEST
          and not (f / 'stage.pbs').is_symlink() and sha(f / 'stage.pbs') == job['script_sha']
          and sha(f / 'request.json') == SPOT_REQUEST and read(f / 'intent.json')['job'] == job
          and read(f / 'submitted.json')['id'] == SPOT_ID, 'Unbound original SPOT test')
    row = client.observe(dict(job, id=SPOT_ID))
    check(row['job_state'] == 'Q' and pbs.nodes_for(row) == 2
          and not any((f / name).exists() for name in
                      ('boot.json', 'owner.json', 'accepted.json', 'result.json', 'worker_error.json')),
          'Original SPOT test has advanced')
    return True


def check_enabled(client):
    name = pbs.QUEUES['reserved']
    reply = client.command(['qstat', '-Qf', name])
    check(re.search(r'^Queue:\s*' + re.escape(name) + r'\s*$', reply, re.M)
          and re.search(r'^\s*enabled\s*=\s*True\s*$', reply, re.M | re.I),
          'Reserved queue is not enabled')


def submit():
    _, root, folder = paths()
    client = pbs.PBS(root / 'commands.jsonl')
    with lock(root.parent.parent / 'direct_a55_reserved.lock', wait=True):
        job, req = inputs()
        ledger = root.parent.parent / 'direct_a55_reserved.json'
        old = read(ledger)
        check(old is None or old['job'] == job, 'Previous Reserved recovery needs review')
        if not (folder / 'intent.json').exists():
            live = client.live()
            check(not any(row['Job_Name'] == NAME for row in live.values()), 'Another recovery test is active')
            check_enabled(client)
            disk = client.storage()
            write(folder / 'storage_admission.json', dict(disk, **stamp()))
            check(disk['headroom'] >= SPACE, 'Insufficient diagnostic space')
            write(ledger, dict(job=job, **stamp()))
        check(read(ledger)['job'] == job, 'Unbound test submission')
        jid = client.submit(job, continuation=lambda j: j == job and inputs() == (job, req)
                            and check_spot(client, root.parent.parent, req))
        print('SUBMITTED', jid, json.dumps(job), flush=True)
    row = client.observe(dict(job, id=jid))
    check(pbs.nodes_for(row) == 2, 'Unexpected node count')
    print('Verified PBS', jid, row['queue'], row['job_state'], row['qtime'], flush=True)


def verify_worker(req):
    job, expected = inputs()
    folder = Path(req['folder'])
    jid = os.environ['PBS_JOBID']
    owner = read(folder / 'owner.json')
    check(req == expected and read(folder / 'intent.json')['job'] == job and
          owner['id'] == read(folder / 'submitted.json')['id'] == jid and
          all(owner[k] == v for k, v in job.items()), 'Unrecognized MPI recovery worker')
    plan.pins(req['verl_src'])


def worker():
    _, root, folder = paths()
    client = pbs.PBS(folder / 'commands.jsonl')
    jid = os.environ['PBS_JOBID']
    check(pbs.ID.fullmatch(jid) and os.environ['PBS_JOBNAME'] == NAME
          and os.environ['PBS_QUEUE'] == pbs.QUEUES['reserved']
          and pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
          and os.environ.get('PBS_O_LOGNAME', pbs.ACCOUNT) == pbs.ACCOUNT, 'Wrong owner or queue')
    hosts = list(dict.fromkeys(Path(os.environ['PBS_NODEFILE']).read_text().split()))
    physical = {h.split('.')[0] for h in hosts}
    check(len(hosts) == len(physical) == 2 and socket.gethostname().split('.')[0] in physical,
          'Need two exclusive physical nodes')
    write(folder / 'boot.json', dict(id=jid, **cw.process()))
    with lock(root / 'mpi.lock') as lease:
        with lock(root.parent.parent / 'direct_a55_reserved.lock', wait=True):
            job, req = inputs()
            check(read(folder / 'intent.json')['job'] == job and client.reconcile(job) == jid
                  and read(root.parent.parent / 'direct_a55_reserved.json')['job'] == job
                  and not (folder / 'owner.json').exists(), 'Wrong or repeated diagnostic owner')
            write(folder / 'hosts', ''.join(h + '\n' for h in hosts))
            write(folder / 'python.txt', req['python'] + '\n')
            write(folder / 'owner.json', dict(job, id=jid, **cw.process()))
        try:
            rc = cw.run_mpi(folder, req, lease, client)
            if rc == 0:
                verify_worker(req)
                receipts.verify_pass(req)
                obs = read(folder / 'update_56.json')['curriculum']
                expected = read(root / 'ready.json')['preview']
                check(all(obs[k] == expected[k] for k in ('ordered_ids', 'counts', 'ratios')),
                      'A56 curriculum diverged from CPU replay')
                write(folder / 'accepted.json', dict(id=jid, status='PASS', step=56, revision=req['revision'],
                      result_sha=sha(folder / 'result.json'), sampler_match=True, **stamp()))
            return rc
        except BaseException as exc:
            write(folder / 'worker_error.json', dict(id=jid, error=repr(exc), **stamp()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'submit', 'worker'])
    raise SystemExit(globals()[parser.parse_args().action]())
