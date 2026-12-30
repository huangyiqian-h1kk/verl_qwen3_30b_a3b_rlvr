"""Isolated, single-update Direct diagnostics. No production controller operations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pwd
import re
import socket
import subprocess
import sys
import time
import traceback
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import check, lock, read, sha, stamp, write, active, event
from . import h35_control, zero_control, pack22_math, control_worker as cw, plan, receipts, val_execution as ve

SCHEMA = "direct-p01-two-node-v1"
SPACE = 80_000_000_000
CASES = ('a10','a55','b50')
FOLLOWUPS = ('a55','b50')
PREDECESSOR = '5c6c6a809ed3ca11c6eb1d93867ca31dff19ae7f'
PINS = \
{
  "a0": {
    "next_ids": "7cac1bf5d8150c19acba77ac1895964db3a3c51081b6192d5cc666ae9c961776",
    "sample_ids_sha256": "cd84b89a1a3ce291d60881ba97beef6bb16b4879f971cc90de32063a049ab985",
    "sampler": "30c92032bcad01d73653f08e51039351fc5fd62804e052c4f295962a9b3d8bb0"
  },
  "a10": {
    "path": "val1024_a10_20261221_r3/replay/checkpoints/global_step_10",
    "marker": "7bb3f66fcc5bc931558c77b2eebf93c3a5060c81941c0554934acb5a2f01aa8f",
    "next_ids": "03c744d0866f38300c04c348f988eff7a98e17dd121bc32e78889dae675911b0",
    "source_update": "ca517c7c1b0ffdc94531b45f0dd18b7b0a28b82c70d1d6be7f6dbce16a1e9336"
  },
  "a55": {
    "path": "dual_recovery_3b0a65a5b09ff755909aa1166e88b4a3e191688a/a/checkpoints/global_step_55",
    "marker": "b47c673a9b8dcae938a51ece9e3e2e27f7c36d85db142b0380c3a0647dfcd442",
    "next_ids": "080d13499e1d5016ad268b489633fb5c30cb4d16fc024d36054e115c0eaccb1f",
    "source_update": "912c911c90e85c15aa6e8badf79204465bd70f27e6ad16d936013c41688f76b9"
  },
  "b50": {
    "path": "dual_recovery_fdf3a67aebb6fb917c5966250e7945e0275a8d39/b/checkpoints/global_step_50",
    "marker": "e56a99a5ac38e289c0c99c2c4251073a36aaeb8a7750424695155be50d2b9f0b",
    "next_ids": "9da61567b7ad6e8098cce2fb3d597b6444ae404e06524c8222d85ddde47628a3",
    "source_update": "6f4c7d9e7c39986bb8e458fd8d4044471c11ac297b49dcf02cb6a2268781e285"
  }
}
REV = cw.RELEASE.name
DI = cw.RELEASE.parents[1]
BASE = DI / 'diagnostics' / ('direct_pack0_' + REV)
SOURCE = DI / 'campaigns' / (cw.THREE_PREFIX + ve.SOURCE)
QUEUES = ('spot','reserved')
PHASES = ('natural','mixed','self','fixed','r3','x','y','repeat')


def zero():
    return BASE.name == 'direct_pack0_' + REV


def h35():
    return BASE.name == 'direct_pack22_' + REV


def validate_release():
    check(zero() and cw.RELEASE.parent.name == 'releases' and re.fullmatch('[a-f0-9]{40}', REV)
          and (cw.RELEASE / 'RELEASE_SHA').read_text().strip() == REV
          and BASE.resolve() == BASE and BASE.is_dir(), 'Not an installed P01 release')


def name(case, queue):
    if zero():
        check(case == 'a0' and queue in QUEUES, 'Expected only the cold-start a0 diagnostic')
        return '0390_pk0_' + queue[0]
    check(case in CASES and queue in QUEUES, 'Unknown queue or case')
    if h35():
        check(case == 'a10', 'Pack22 is A10 only')
        return '0390_pc_' + case + queue[0]
    return '0390_dp_' + case + queue[0]


def build(case, queue, token):
    job_name = name(case, queue)
    check(re.fullmatch('[0-9a-f]{32}', token), 'Invalid attempt')
    root = BASE / case
    p = read(SOURCE / case[0] / 'plan.json')
    r = {k:p[k] for k in ('identity','sampler_identity','manifest','manifest_id',
       'manifest_sha','python','upstream','verl_src','tau','probe_result_sha')}
    start = int(case[1:])
    return dict(r, p01=case, schema=zero_control.SCHEMA if zero() else h35_control.SCHEMA if h35() else SCHEMA, revision=REV, release=str(cw.RELEASE),
                sources=plan.sources(), arm=case[0], stage='diagnostic', start=start, limit=start+1,
                folder=str(root/'attempts'/token), root=str(root), nodes=2, hours=3, queue=queue,
                fast_validation=True, dual_training=True, optimized_dual=True, reserve_bytes=SPACE,
                job_name=job_name)


def verify_request(req):
    validate_release()
    case = req['p01']
    f = Path(req['folder'])
    check(req == build(case,req['queue'],f.name) and f.resolve() == f
          and sys.executable == req['python'] and sha(SOURCE/case[0]/'plan.json') == ve.PLAN_SHA[case[0]]
          and sha(req['manifest']) == req['manifest_sha'], 'Unbound diagnostic request')


def checkpoint(case):
    return BASE/case/'checkpoints'/('global_step_' + case[1:])


def pin(case, src, p):
    from d4_mopd import checkpoints
    if zero():
        check(case == 'a0' and p['arm'] == 'a', 'Unexpected source plan')
        root = BASE / case
        zero_control.assert_empty_state(root)
        return copy_metadata(root, src, ('agent.yaml', 'cpu_preflight.json'))
    source = DI/'diagnostics'/PINS[case]['path']
    if h35():
        check(case == 'a10', 'Wrong Pack22 source')
        source = BASE.parent/('direct_p01_'+PREDECESSOR)/case/'checkpoints'/'global_step_10'
    dst = checkpoint(case)
    step = int(case[1:])
    check(source.resolve(strict=True)==source and sha(source/'mopd_complete.json')==PINS[case]['marker'],
          'Changed diagnostic source')
    check(checkpoints.inventory(source)==read(source/'mopd_complete.json')['contents'], 'Snapshot drift')
    if not dst.exists():
        stage = dst.parent / ('.staging_' + uuid.uuid4().hex)
        stage.mkdir(parents=True)
        for f in sorted(source.rglob('*')):
            target = stage / f.relative_to(source)
            check(not f.is_symlink(), 'Symlink in checkpoint')
            if f.is_dir():
                target.mkdir()
            else:
                check(f.is_file(), 'Non-regular input')
                os.link(f, target, follow_symlinks=False)
                check(os.path.samefile(f, target), 'Not a hardlinked checkpoint')
        stage.rename(dst)
    root = BASE / case
    check(receipts.latest(root,p)==step and sha(dst/'mopd_complete.json')==PINS[case]['marker'],
          'Unexpected checkpoint')
    cp = receipts.boundary(root,p,step)
    token = cp['source_attempt']
    check(re.fullmatch('[a-zA-Z0-9_.-]+',token) and token not in ('.','..'), 'Bad source attempt')
    paths=['agent.yaml','cpu_preflight.json',f'attempts/{token}/update_{step}.json']
    check(sha(src/paths[-1])==PINS[case]['source_update'], 'Wrong prior lengths')
    return copy_metadata(root, src, paths)


def copy_metadata(root, src, paths):
    for key in paths:
        source_file=src/key
        check(source_file.stat().st_size<32<<20 and source_file.is_file() and not source_file.is_symlink(),
              'Invalid source metadata')
        write(root/key,source_file.read_text())
        check(sha(root/key)==sha(source_file),'Unstable source')
    return {key:sha(root/key) for key in paths}


def preview(case,m,req,rows):
    from d3_mopd.curriculum import digest
    from .sampler import DirectSampler
    s=DirectSampler(rows,m['spec'],req['upstream'],arm=case[0],tau=req['tau'] if case[0]=='a' else 0.)
    if not zero():
        proof=receipts.boundary(req['root'],req,req['start'])
        s.load_state_dict(proof['sampler'])
    before=s.state_dict()
    indices=s._draw()
    if zero():
        from d4_teachers.common import digest as receipt_digest
        check(case=='a0' and req['start']==before['cursor']==0 and before['sha256']==PINS[case]['sampler']
              and receipt_digest(sorted(s.pending_ids))==PINS[case]['sample_ids_sha256']
              and sorted(s.counts.values())==[512]*4, 'Changed initial state or original probe prompts')
    check(s.identity==req['sampler_identity'] and len(s.pending_ids)==2048 and
          s.pending_ids==[rows[i]['sample_id'] for i in indices] and
          digest(s.pending_ids)==PINS[case]['next_ids'], 'CPU sampler differs from historical next step')
    return dict(cursor=before['cursor'],sampler=before['sha256'],ratios=s.ratios,
                counts=s.counts,ordered_ids=digest(s.pending_ids))


def prepare(followups=False):
    validate_release()
    from d4_mopd import assets,preflight
    from d4_mopd.cpu_replay import compiler_runtime
    from d3_verl.preflight import _rows
    from . import scale_topology
    from omegaconf import OmegaConf
    with lock(BASE/'prepare.lock'):
        check(not (BASE/'enabled.json').exists(), 'Already launched')
        compiler_runtime()
        preflight.require_native_abi(preflight.native_abi())
        versions=preflight.environment(gpu_packages=True)
        m=rows=None
        proof={}
        check(not ((zero() or h35()) and followups), 'No Pack22 follow-ups')
        for case in (('a0',) if zero() else ('a10',) if h35() else FOLLOWUPS if followups else CASES):
            root,src=BASE/case,SOURCE/case[0]
            root.mkdir(exist_ok=True)
            check(root.resolve()==root,'Bad root')
            p,cpu=ve._original(src, DI/'campaigns'/('fast_validation_'+REV)/case[0])
            check(cpu['versions']==versions, 'Runtime packages differ')
            meta=pin(case,src,p)
            req=build(case,'spot','0'*32)
            if m is None:
                m=assets.verify(req['manifest'])
                sys.path.insert(1,req['verl_src'])
                from .trainer import Runner
                from . import p01_routes, p01_rollout
                rows=_rows(m,'train')
            check(m['identity']==req['manifest_id'] and m['python']==sys.executable and
                  m['verl_src']==req['verl_src'],'Environment or manifest drift')
            replay=preview(case,m,req,rows)
            if h35():
                meta["h35.json"] = h35_control.adopt(root, BASE.parent/("direct_p01_"+PREDECESSOR), REV, replay)
            for queue in QUEUES:
                test=build(case,queue,'0'*32)
                check(cw.allocation(test)==(2,3) and '#PBS -q '+pbs.QUEUES[queue] in cw.render(test),
                      'Unexpected diagnostic allocation')
            with scale_topology.install():
                cfg=plan.compose(m,req)
                native=preflight.validate_native_config(cfg)
                check(scale_topology.validate_config(cfg)==2 and len(scale_topology._resume_means(cfg.mopd))==(0 if zero() else 4)
                      and cfg.trainer.default_local_dir==str(root/'checkpoints')
                      and cfg.mopd.run_dir==cfg.mopd.control_root==str(root) and cfg.data.val_batch_size==1024
                      and not cfg.trainer.del_local_ckpt_after_load and cfg.data.dataloader_num_workers==0,
                      'Non-isolated diagnostic')
                if zero():
                    check(cfg.trainer.save_freq==-1 and cfg.trainer.test_freq==-1
                          and not cfg.trainer.val_before_train and p01_rollout.DRAWS[case]==replay['ordered_ids']
                          and cfg.actor_rollout_ref.model.path==m['student']['path'],
                          'Invalid released model, save, validation or rollout configuration')
                old=OmegaConf.load(src/'cpu_config_3n_200.yaml')
                for path in ('actor_rollout_ref.actor','actor_rollout_ref.model','distillation','data'):
                    def values(c):
                        return OmegaConf.to_container(OmegaConf.select(c,path),resolve=True)
                    before=values(old)
                    if path=='data':
                        before['val_batch_size']=1024
                    check(before==values(cfg),'Changed training configuration '+path)
                OmegaConf.save(cfg,root/'cpu_config.yaml')
            ready=dict(status='PASS',case=case,revision=REV,identity=p['identity'],pins=PINS[case],
                       files=meta,preview=replay,sources=req['sources'],native=native,**stamp())
            write(root/'ready.json',ready)
            proof[case]=sha(root/'ready.json')
            print(case,'CPU PASS',replay,flush=True)
        scope = {'predecessor':PREDECESSOR} if followups else {}
        write(BASE/'prepared.json',dict(revision=REV,cases=proof,**scope,**stamp()))


def verify_inputs(req):
    verify_request(req)
    case,root=req['p01'],Path(req['root'])
    if zero():
        zero_control.assert_empty_state(root)
    ready=read(root/'ready.json')
    check(read(BASE/'prepared.json')['cases'][case]==sha(root/'ready.json')
          and ready['sources']==req['sources'] and ready['status']=='PASS' and ready['pins']==PINS[case]
          and ready['identity']==req['identity'] and ready['revision']==REV
          and all(sha(root/k)==v for k,v in ready['files'].items())
          and (zero() or sha(checkpoint(case)/'mopd_complete.json')==PINS[case]['marker'])
          and receipts.latest(root,req)==req['start'] and not (root/'validation').exists(),
          'CPU binding, checkpoint or diagnostic root changed')
    return ready


def verify_results(req):
    root,f=Path(req['root']),Path(req['folder'])
    ready=verify_inputs(req)
    start,end=req['start'],req['limit']
    draw=ready['preview']
    if zero():
        return zero_control.verify(req,draw)
    if h35():
        return h35_control.verify(req,draw)
    from .dual_forward import verify_receipt
    verify_receipt(f,req['identity'],step=end,optimized_dual=True,p01=req['p01'])
    resume=read(f/'resume.json')
    state=read(f/'curriculum_resume.json')
    driver=read(f/'driver_done.json')
    result=read(f/'result.json')
    grad=read(root/'grad/result.json')
    rows=read(root/'rollout/complete.json')
    update=read(f/f'update_{end}.json')
    for i in (start,end):
        sync=read(f/f'sync_{i}.json')
        check(sync['identity']==req['identity'] and sync['step']==i and sync['status']=='PASS'
              and sync['replicas']==4, 'Student sync incomplete')
    check(resume['step']==state['step']==driver['start']==start and resume['model_optimizer_scheduler_rng_and_loader']
          and state['sampler']==draw['sampler'] and driver['p01']==req['p01'] and driver['terminal_draw']==end*2048
          and driver['step']==result['step']==update['step']==grad['step']==rows['step']==end
          and update['identity']==req['identity']==driver['identity']==result['identity']
          and all(update['curriculum'][k]==draw[k] for k in ('counts','ordered_ids','ratios'))
          and rows['rows']==2048 and rows['case']==req['p01'] and rows['ordered_ids']==draw['ordered_ids']
          and update['optimizer_updates_per_rollout_batch']==1 and update['verifier']['status']=='PASS'
          and result['status']==update['direct']['status']==grad['status']==read(f/'routes.json')['status']=='PASS'
          and set(grad['rounds'])==set(PHASES) and len(list(f.glob('update_*.json')))==1,
          'Diagnostic proof failed')
    check(all(r['status']=='PASS' and r['binding']==grad['binding'] and r['mode']==mode
              for mode,r in grad['rounds'].items()) and 'actual' in grad['adam']
          and set(('packing','fixed_packing','halves','r3'))<=set(grad['summary']),
          'Incomplete joint projection results')
    return dict(step=end,case=req['p01'],revision=REV,grad_sha=sha(root/'grad/result.json'),
                route_sha=sha(f/'routes.json'),rollout_sha=sha(root/'rollout/complete.json'),status='PASS')


def passed(case):
    root=BASE/case
    p=read(root/'pass.json')
    if not p:
        return False
    folder=root/'attempts'/p['attempt']
    req=read(folder/'request.json')
    accepted=read(folder/'accepted.json')
    check(req['p01']==case and req['folder']==str(folder) and
          p['id']==accepted['id']==read(folder/'submitted.json')['id'] and
          p['accepted']==sha(folder/'accepted.json') and p['exit']=='0' and
          accepted['proof']==verify_results(req),'Changed pass receipt')
    return True


def fence(case):
    return dict(kind='P01_DELEGATED',case=case,predecessor=PREDECESSOR,
                successor=REV,proof=sha(BASE/'prepared.json'))


def scheduled_cases():
    # Older releases run the serial A10 -> A55/B50 protocol. A separate
    # follow-up release must never request A10 or share its writable roots.
    proof=read(BASE/'prepared.json',{})
    if zero():
        check(proof.get('revision')==REV and set(proof.get('cases', {}))=={'a0'}
              and 'predecessor' not in proof, 'Unbound cold-start campaign')
        return ('a0',)
    if h35():
        check(proof.get('revision') == REV and set(proof['cases']) == {'a10'}
              and 'predecessor' not in proof, 'Unbound Pack22 campaign')
        return ('a10',)
    if 'predecessor' not in proof:
        check(not proof or set(proof['cases'])==set(CASES),'Incomplete campaign')
        return CASES
    check(proof['predecessor']==PREDECESSOR and proof['revision']==REV!=PREDECESSOR
          and set(proof['cases'])==set(FOLLOWUPS),'Invalid follow-up campaign')
    prior=BASE.parent/('direct_p01_'+PREDECESSOR)
    for case in FOLLOWUPS:
        stop=prior/case/'STOP'
        check(stop.resolve()==stop and read(stop)==fence(case),'Prior scheduler not fenced: '+case)
    return FOLLOWUPS


def eligible(case):
    if zero() or h35():
        return case in scheduled_cases()
    if scheduled_cases()==FOLLOWUPS:
        return case in FOLLOWUPS
    return case in CASES and (case=='a10' or passed('a10'))


def enabled(case):
    return (not (BASE/'STOP').exists() and not (BASE/case/'STOP').exists()
            and read(BASE/'enabled.json',{}).get('proof')==sha(BASE/'prepared.json')
            and not (BASE/case/'blocked.json').exists() and not (BASE/case/'pass.json').exists()
            and eligible(case))


def job_for(req):
    f=Path(req['folder'])
    check((f/'stage.pbs').read_text()==cw.render(req) and read(f/'request.json')==req, 'Script or request changed')
    return dict(queue=req['queue'],revision=REV,case=req['p01'],folder=str(f),name=req['job_name'],
                script_sha=sha(f/'stage.pbs'),request_sha=sha(f/'request.json'))


def verify_worker(req):
    verify_inputs(req)
    f,root=Path(req['folder']),Path(req['root'])
    owner=read(f/'owner.json')
    jid=os.environ['PBS_JOBID']
    job=job_for(req)
    check(read(f/'intent.json')['job']==job and owner==read(root/'owner.json')
          and all(owner[k]==v for k,v in job.items())
          and jid==owner['id']==read(f/'submitted.json')['id'] and active(root/'mpi.lock')
          and not (f/'revoked.json').exists() and enabled(req['p01']), 'Missing diagnostic lease')
    plan.pins(req['verl_src'])


def worker(folder):
    req=read(folder/'request.json')
    verify_request(req)
    case,q,root=req['p01'],req['queue'],Path(req['root'])
    jid=os.environ['PBS_JOBID']
    check(str(folder)==req['folder'] and pbs.ID.fullmatch(jid) and os.environ['PBS_JOBNAME']==req['job_name']
          and os.environ['PBS_QUEUE']==pbs.QUEUES[q] and pwd.getpwuid(os.getuid()).pw_name==pbs.ACCOUNT
          and os.environ.get('PBS_O_LOGNAME',pbs.ACCOUNT)==pbs.ACCOUNT,'Foreign diagnostic worker')
    hosts=list(dict.fromkeys(Path(os.environ['PBS_NODEFILE']).read_text().split()))
    physical={h.split('.')[0] for h in hosts}
    check(len(hosts)==len(physical)==2 and socket.gethostname().split('.')[0] in physical,'Wrong physical layout')
    client=pbs.PBS(folder/'commands.jsonl')
    write(folder/'boot.json',dict(id=jid,**cw.process()))
    with lock(root/'dispatch.lock',wait=True):
        job=job_for(req)
        check(read(folder/'intent.json')['job']==job and client.reconcile(job)==jid,
              'Wrong submission identity')
        if (not enabled(case) or (folder/'revoked.json').exists() or read(root/'owner.json')
                or read(root/f'{q}.json')!=job or active(root/'mpi.lock')):
            write(folder/'superseded.json',dict(id=jid,**stamp()))
            return 0
        verify_inputs(req)
        check(not (folder/'owner.json').exists(),'Repeated writer')
        write(folder/'hosts',''.join(h+'\n' for h in hosts))
        write(folder/'python.txt',req['python']+'\n')
        owner=dict(job,id=jid,**cw.process())
        write(root/'owner.json',owner)
        write(folder/'owner.json',owner)
        event(BASE/'events.jsonl','START',case=case,queue=q,id=jid,attempt=folder.name)
    try:
        with lock(root/'mpi.lock') as lease:
            verify_worker(req)
            rc=cw.run_mpi(folder,req,lease,client)
            if rc==0:
                verify_worker(req)
                write(folder/'accepted.json',dict(id=jid,proof=verify_results(req),**stamp()))
            return rc
    except BaseException as exc:
        write(folder/'worker_error.json',dict(id=jid,error=repr(exc),**stamp()))
        raise


def external(job,row,client):
    code=str(row.get('Exit_status'))
    comment=str(row.get('comment',''))
    if code in ('-29','271','265','-11','-10') and re.search(r'walltime|wall time',comment,re.I):
        return 'walltime'
    if code not in ('271','265','143','137','-29','-11','-10','None','1','-3','-9'):
        return None
    if re.search(r'(?:terminated by|deleted at request of) root@[\w.-]+',comment):
        return 'admin'
    trace=client.command(['tracejob','-n','2',job['id']])
    if re.search(r'deleted at request of root@[\w.-]+',trace):
        return 'admin'
    if re.search(r'walltime .*exceeded|exceeded .*walltime',trace,re.I):
        return 'walltime'


def admission(client,q):
    from d3_mopd.guardian import wall_hours
    check(client.storage()['headroom']>=SPACE*(1 if zero() or h35() else len(CASES)),'Insufficient storage')
    if q=='spot':
        rows=client.live()
        used,left=client.points()
        pending=sum((pbs.nodes_for(r)*wall_hours(r)*pbs.RATE for r in rows.values()
                     if r['queue']==pbs.QUEUES[q] and r['job_state'] in ('Q','H','W','T')),0)
        reserve=pending+6*pbs.RATE
        check(used+reserve<=pbs.POINT_LIMIT and left>=reserve,'Spot headroom exhausted')


def submit(case,q,client):
    root=BASE/case
    path=root/f'{q}.json'
    check(enabled(case) and not path.exists() and not read(root/'owner.json'),'Inactive case')
    admission(client,q)
    req=build(case,q,uuid.uuid4().hex)
    verify_inputs(req)
    folder=Path(req['folder'])
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'request.json',req)
    write(folder/'stage.pbs',cw.render(req))
    job=job_for(req)
    write(path,job)
    jid=client.submit(job,continuation=lambda j: j==job and enabled(case) and read(path)==job)
    event(BASE/'events.jsonl','SUBMITTED',case=case,queue=q,id=jid,attempt=folder.name)
    return jid


def progress(root):
    grad = root / 'grad'
    rounds = [m for m in (pack22_math.ROUNDS if zero() or h35() else PHASES) if (grad/f'{m}.json').is_file()]
    if zero() or h35():
        # Ignore stale fragments of a failed factorial block. They must not
        # trigger retirement of the still-queued SPOT job after a new start.
        info = read(grad/'inputs.json', {})
        owner = read(root/'owner.json', {})
        if info and not (grad/'factorial.json').is_file():
            current = not owner or Path(owner['folder']).name == info['attempt']
            rounds = [m for m in rounds if m in ('repeat', 'self') or
                      (current and read(grad/f'{m}.json').get('run') == info['run'])]
    return dict(rollouts=len(list((root/'rollout').glob('[0-9][0-9][0-9][0-9].bin'))),
                rounds=rounds)


def reconcile(case,q,client):
    root=BASE/case
    path=root/f'{q}.json'
    job=read(path)
    if not job:
        return
    f=Path(job['folder'])
    check(job==job_for(build(case,q,f.name)), 'Changed dispatch binding')
    if (f/'rejected.json').exists() or not (f/'intent.json').exists():
        check(not (f/'submitted.json').exists() and not (f/'boot.json').exists(),'Ambiguous rejection')
        path.unlink()
        return
    jid=client.reconcile(job)
    full=dict(job,id=jid)
    row=client.observe(full)
    status=row['job_state']
    owner=read(root/'owner.json',{})
    record=dict(id=jid,state=status,exit=str(row.get('Exit_status')),comment=row.get('comment'))
    write(f/'pbs_state.json',dict(record,**stamp()))
    if status not in pbs.TERMINAL:
        if status in ('Q','H') and (not enabled(case) or (owner and owner['id']!=jid and
                       (owner['queue']=='spot' or len(progress(root)['rounds'])>=4))):
            client.cancel_queued(full,authorize=lambda: read(path)==job and
                                 read(root/'owner.json',{}).get('id')!=jid,held_sibling=True)
            event(BASE/'events.jsonl','RETIRE_SIBLING',case=case,queue=q,id=jid)
        return
    if owner.get('id')==jid and (active(root/'mpi.lock') or active(root/'writer.lock')):
        return
    if (f/'revoked.json').exists() or (f/'superseded.json').exists():
        check(owner.get('id')!=jid,'Revoked active owner')
        outcome='RETIRED'
    elif record['exit']=='0' and (f/'accepted.json').is_file():
        req=read(f/'request.json')
        receipt=read(f/'accepted.json')
        check(owner.get('id')==jid==receipt['id'] and receipt['proof']==verify_results(req),'Invalid GPU pass')
        write(root/'pass.json',dict(record,attempt=f.name,accepted=sha(f/'accepted.json'),**stamp()))
        outcome='PASS'
    else:
        why=external(full,row,client)
        if why:
            outcome='INTERRUPTED_'+why
            write(root/f'{q}_retry.json',dict(record,after=time.time()+(1200 if q=='reserved' and why=='admin' else 0)))
        else:
            outcome='BLOCKED'
            write(root/'blocked.json',dict(record,attempt=f.name,**stamp()))
    event(BASE/'events.jsonl',outcome,case=case,queue=q,**record)
    write(f/'terminal.json',dict(record,outcome=outcome,**stamp()))
    if owner.get('id')==jid:
        (root/'owner.json').unlink()
    path.unlink()


def cycle(case,client):
    root=BASE/case
    errors={}
    with lock(root/'dispatch.lock',wait=True):
        for q in QUEUES:
            try:
                reconcile(case,q,client)
            except Exception as exc:
                errors[q]=repr(exc)
        if not errors and enabled(case) and not read(root/'owner.json') and not active(root/'mpi.lock'):
            for q in QUEUES:
                if (root/f'{q}.json').exists() or time.time()<read(root/f'{q}_retry.json',{}).get('after',0):
                    continue
                try:
                    submit(case,q,client)
                except Exception as exc:
                    errors[q]=repr(exc)
        write(root/'poll.json',dict(errors=errors,**stamp()))
        if errors:
            event(BASE/'events.jsonl','POLL_ERRORS',case=case,errors=errors)


def observe():
    print(json.dumps(snapshot(),ensure_ascii=False,indent=2),flush=True)


def snapshot():
    out=dict(revision=REV,supervisor=read(BASE/'supervisor.json'),watcher=read(BASE/'watcher.json'),
             finished=read(BASE/'finished.json'),cases={})
    for case in scheduled_cases():
        root=BASE/case
        info=dict(progress=progress(root),owner=read(root/'owner.json',{}).get('id'),
                  passed=read(root/'pass.json'),blocked=read(root/'blocked.json'),poll=read(root/'poll.json'),jobs={})
        for q in QUEUES:
            job=read(root/f'{q}.json')
            if job:
                f=Path(job['folder'])
                info['jobs'][q]=dict(attempt=f.name,id=read(f/'submitted.json',{}).get('id'),
                                     pbs=read(f/'pbs_state.json'),worker=read(f/'worker_heartbeat.json'))
        out['cases'][case]=info
    return out


def done():
    return all((BASE/c/'pass.json').exists() and passed(c) and not any(
               (BASE/c/f'{q}.json').exists() for q in QUEUES) for c in scheduled_cases())


def supervisor():
    with lock(BASE/'supervisor.lock'):
        client=pbs.PBS(BASE/'commands.jsonl')
        while not (BASE/'STOP').exists():
            write(BASE/'supervisor.json',cw.process())
            for case in scheduled_cases():
                try:
                    if eligible(case):
                        cycle(case,client)
                except Exception:
                    event(BASE/'events.jsonl','ERROR',case=case,error=traceback.format_exc())
            if done():
                write(BASE/'finished.json',dict(status='PASS',revision=REV,**stamp()))
                break
            time.sleep(30)


def spawn(action):
    argv=[sys.executable,'-B','-E','-s','-u','-m','direct_verl.p01_control',action]
    event(BASE/'commands.jsonl','SPAWN',argv=argv)
    with (BASE/f'{action}.log').open('ab') as out:
        p=subprocess.Popen(argv,cwd=cw.RELEASE,stdin=subprocess.DEVNULL,stdout=out,
                           stderr=subprocess.STDOUT,start_new_session=True)
    event(BASE/'commands.jsonl','SPAWNED',argv=argv,pid=p.pid)
    return p


def watcher():
    with lock(BASE/'watcher.lock'):
        proc=None
        while not any((BASE/p).exists() for p in ('finished.json','STOP')):
            write(BASE/'watcher.json',cw.process())
            if proc is not None and proc.poll() is not None:
                event(BASE/'commands.jsonl','EXIT',pid=proc.pid,rc=proc.returncode,argv=proc.args)
                proc=None
            if not active(BASE/'supervisor.lock') and proc is None:
                proc=spawn('supervisor')
            time.sleep(20)


def launch():
    with lock(BASE/'prepare.lock'):
        check(not (BASE/'STOP').exists() and not (BASE/'finished.json').exists(),'Disabled or done')
        cases=scheduled_cases()
        for case in cases:
            verify_inputs(build(case,'spot','0'*32))
        proof=sha(BASE/'prepared.json')
        if not (BASE/'enabled.json').exists():
            write(BASE/'enabled.json',dict(proof=proof,**stamp()))
        check(enabled(cases[0]) or passed(cases[0]),'Initial case blocked')
        if not active(BASE/'watcher.lock'):
            spawn('watcher')
    for _ in range(60):
        if active(BASE/'watcher.lock') and active(BASE/'supervisor.lock') and (BASE/cases[0]/'poll.json').exists():
            break
        time.sleep(1)
    observe()


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','prepare_followups','launch','watcher','supervisor','worker','observe'])
    parser.add_argument('folder',type=Path,nargs='?')
    args=parser.parse_args()
    validate_release()
    if args.action=='prepare_followups':
        raise SystemExit(prepare(followups=True))
    raise SystemExit(worker(args.folder) if args.action=='worker' else globals()[args.action]())
