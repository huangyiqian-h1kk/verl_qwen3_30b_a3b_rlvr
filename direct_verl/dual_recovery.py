"""SPOT-only, one-shot Direct A recovery diagnostic. No production controller."""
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

SCHEMA = 'direct-isolated-dual-efficiency-v1'
NAME = '0390_di_2fast'
TRIPLE_NAME = '0390_di_3fast'
TRIPLE_SCHEMA = 'direct-isolated-three-efficiency-v1'
SPACE = 50_000_000_000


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


def build(p, *, triple=False):
    _, root, folder = paths()
    r = {k: p[k] for k in ('identity', 'sampler_identity', 'manifest', 'manifest_id',
                           'manifest_sha', 'python', 'upstream', 'verl_src', 'tau', 'probe_result_sha')}
    return dict(r, schema=TRIPLE_SCHEMA if triple else SCHEMA, revision=cw.RELEASE.name, release=str(cw.RELEASE),
                sources=plan.sources(), arm='a', stage='recovery', start=55, limit=56,
                folder=str(folder), root=str(root), nodes=3 if triple else 2, hours=3, queue='spot',
                fast_validation=True, reserve_bytes=SPACE, job_name=TRIPLE_NAME if triple else NAME,
                **({'triple_probe': True} if triple else {'dual_recovery': True}))


def check_request(req):
    _, root, folder = paths()
    triple = 'triple_probe' in req
    check(req.get('schema') == (TRIPLE_SCHEMA if triple else SCHEMA) and req.get('root') == str(root)
          and req.get('folder') == str(folder) and req.get('revision') == cw.RELEASE.name
          and req.get('release') == str(cw.RELEASE) and req.get('python') == sys.executable
          and req.get('arm') == 'a' and req.get('stage') == 'recovery'
          and all(type(req.get(k)) is int and req[k] == v for k, v in
                  dict(start=55, limit=56, nodes=3 if triple else 2, hours=3, reserve_bytes=SPACE).items())
          and req.get('queue') == 'spot' and req.get('job_name') == (TRIPLE_NAME if triple else NAME)
          and 'dual_training' not in req
          and (req.get('triple_probe') is True and 'dual_recovery' not in req if triple
               else req.get('dual_recovery') is True) and req.get('fast_validation') is True
          and not any(req.get(k) for k in ('validation_only', 'three_spot', 'flex', 'preflight_race')),
          'Only the isolated SPOT A55 to 56 recovery is allowed')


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


def prepare3():
    prepare(triple=True)


def prepare(*, triple=False):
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
        req = build(p, triple=triple)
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
            dual_snapshot.prepare_pinned(src, root)
        dual_snapshot.verify(root, req)
        check(receipts.latest(root, req) == 55 and not (root / 'validation').exists(),
              'Need exactly one A55 restore with fresh validation')
        from .dual_performance import check_draw
        replay = preview(m, req)
        check_draw(replay)
        with scale_topology.install():
            cfg = plan.compose(m, req)
            native = preflight.validate_native_config(cfg)
            old = cpu['configs']['3n_200']
            check(all(old[k] == v for k, v in native.items())
                  and scale_topology.validate_config(cfg) == req['nodes'] and not cfg.trainer.val_only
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
          and sha(src / 'plan.json') == ve.PLAN_SHA['a'] and req == build(read(src / 'plan.json'), triple=req.get('triple_probe', False))
          and sha(req['manifest']) == req['manifest_sha'] and cw.render(req) == (folder / 'stage.pbs').read_text()
          and not (root / 'STOP').exists(), 'Unverified diagnostic release, source or request')
    check(dual_snapshot.verify(root, req).get("origin_sha") == dual_snapshot.PIN_SHA, "Wrong snapshot")
    job = dict(name=req['job_name'], queue='spot', folder=str(folder), request_sha=proof['request_sha'],
               script_sha=proof['script_sha'], revision=req['revision'], identity=req['identity'])
    return job, req


def _ledger(req):
    # Distinct global claims for each profile, even across Git revisions.
    return 'direct_fast3_probe' if req.get('triple_probe') else 'direct_fast2_probe'


def submit():
    _, root, folder = paths()
    client = pbs.PBS(root / 'commands.jsonl')
    job, req = inputs()
    with lock(root.parent.parent / (_ledger(req) + '.lock'), wait=True):
        ledger = root.parent.parent / (_ledger(req) + '.json')
        old = read(ledger)
        if old and old['job'] != job:
            prev = old['job']
            check(Path(prev['folder']).resolve().parents[3] == root.parent.parent and
                  prev['name'] == req['job_name'] and prev['queue'] == 'spot', 'Unexpected earlier test')
            prior = client.observe(dict(prev, id=client.reconcile(prev)))
            check(prior['job_state'] in pbs.TERMINAL and str(prior.get('Exit_status')) not in ('0','None')
                  and not (Path(prev['folder']) / 'update_56.json').exists(), 'Previous test needs review')
        if not (folder / 'intent.json').exists():
            live = client.live()
            check(not any(row['Job_Name'] == req['job_name'] for row in live.values()), 'Another recovery test is active')
            from d3_mopd.guardian import wall_hours
            used, group = client.points()
            pending = sum(wall_hours(v) * pbs.nodes_for(v) * pbs.RATE for v in live.values()
                          if v['queue'] == pbs.QUEUES['spot'] and v['job_state'] not in ('R','E','S','F','C'))
            ceiling = req['hours'] * req['nodes'] * pbs.RATE
            write(folder / 'budget.json', dict(used=str(used), group_left=str(group),
                  pending=str(pending), ceiling=str(ceiling), **stamp()))
            check(min(pbs.POINT_LIMIT - used, group) >= pending + ceiling, 'Insufficient SPOT headroom')
            disk = client.storage()
            write(folder / 'storage_admission.json', dict(disk, **stamp()))
            check(disk['headroom'] >= SPACE, 'Insufficient diagnostic space')
            write(ledger, dict(job=job, **stamp()))
        check(read(ledger)['job'] == job, 'Unbound test submission')
        jid = client.submit(job, continuation=lambda j: j == job and inputs() == (job, req))
        print('SUBMITTED', jid, json.dumps(job), flush=True)
    row = client.observe(dict(job, id=jid))
    check(pbs.nodes_for(row) == req['nodes'], 'Unexpected node count')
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
    pending = read(folder / 'request.json')
    check_request(pending)
    check(pbs.ID.fullmatch(jid) and os.environ['PBS_JOBNAME'] == pending['job_name']
          and os.environ['PBS_QUEUE'] == pbs.QUEUES['spot']
          and pwd.getpwuid(os.getuid()).pw_name == pbs.ACCOUNT
          and os.environ.get('PBS_O_LOGNAME', pbs.ACCOUNT) == pbs.ACCOUNT, 'Wrong owner or queue')
    hosts = list(dict.fromkeys(Path(os.environ['PBS_NODEFILE']).read_text().split()))
    physical = {h.split('.')[0] for h in hosts}
    check(len(hosts) == len(physical) == pending['nodes'] and socket.gethostname().split('.')[0] in physical,
          'Need requested exclusive physical nodes')
    write(folder / 'boot.json', dict(id=jid, **cw.process()))
    with lock(root / 'mpi.lock') as lease:
        with lock(root.parent.parent / (_ledger(pending) + '.lock'), wait=True):
            job, req = inputs()
            check(req == pending and read(folder / 'intent.json')['job'] == job and client.reconcile(job) == jid
                  and read(root.parent.parent / (_ledger(req) + '.json'))['job'] == job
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
                if req.get('triple_probe'):
                    from .triple_performance import report
                else:
                    from .dual_performance import report
                write(folder / 'performance.json', report(folder, obs))
                write(folder / 'accepted.json', dict(id=jid, status='PASS', step=56, revision=req['revision'],
                      result_sha=sha(folder / 'result.json'), sampler_match=True, **stamp()))
            return rc
        except BaseException as exc:
            write(folder / 'worker_error.json', dict(id=jid, error=repr(exc), **stamp()))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'prepare3', 'submit', 'worker'])
    raise SystemExit(globals()[parser.parse_args().action]())
