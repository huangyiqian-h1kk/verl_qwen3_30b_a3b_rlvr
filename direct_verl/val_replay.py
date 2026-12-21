"""Isolated three-node replay of an existing, validated Direct checkpoint.

The source run is read-only. Only file hardlinks in the separate diagnostics
tree are loaded. Neither trainer.fit nor the best-checkpoint selector runs.
"""
from pathlib import Path
import json
import math
import sys
import time

from d4_teachers.common import digest, file_sha, need, now, read, write
from d4_mopd import checkpoints
from d4_mopd.metrics import SELECTION_KEY
from . import plan
from .receipts import latest
from . import val_compare

SCHEMA = 'direct-validation-replay-1024-v1'
SOURCE = 'ad630ae22e6cb498d0465733bd7e5e17e463cfe6'
SOURCE_JOB = '3259601.pbs1'


def check_request(req):
    root, folder = Path(req["root"]), Path(req["folder"])
    rev, q = req['revision'], req['queue']
    need(root.name == "replay" and root.parent.name.startswith("val1024_")
         and root.parent.parent.name == "diagnostics" and root.is_absolute() and ".." not in root.parts
         and folder == root / "attempts" / (rev[:8] + "_" + q)
         and req["schema"] == SCHEMA and req["validation_only"] is True
         and req["job_name"] == "0390_val1024_" + q[0] and q in ("reserved", "spot")
         and req["arm"] == "a" and req["stage"] == "validation" and req["nodes"] == req["hours"] == 3
         and (req["start"],req["limit"]) == (10,200) and req["source_job"] == SOURCE_JOB,
         "Invalid isolated validation request")


def verify_input(root, req):
    meta = read(root.parent / 'reference.json')
    path = Path(meta['source_attempt'])
    need(meta["source_revision"] == SOURCE and meta["source_job"] == SOURCE_JOB
         and meta["identity"] == req["identity"] and meta["step"] == 10
         and path.parent.parent == root.parents[2]/"campaigns"/("direct_three_spot_"+SOURCE)/"a"
         and file_sha(path/"request.json") == meta["request_sha"]
         and file_sha(meta["source_jsonl"]) == meta["jsonl_sha"], "Original validation changed")
    need(not (root/'validation').exists() and not (root/'best_validation.json').exists()
         and latest(root, req) == 10 and len(list((root/'checkpoints').iterdir())) == 1,
         "Replay must have a single checkpoint and no validation cache")
    ref = checkpoints.evaluation_reference(root/'checkpoints',req['identity'],'direct_a',10,req['sampler_identity'])
    need(ref['checkpoint_identity']==meta['reference']['checkpoint_identity'], "Frozen checkpoint drift")
    need(file_sha(req['manifest']) == req['manifest_sha'] and (root/'agent.yaml').read_text()==plan.joint.AGENT,
         "Wrong base manifest or agent")
    return meta


def verify_replay(req):
    check_request(req)
    root, folder = Path(req['root']), Path(req['folder'])
    release = plan.RELEASE
    need(root.resolve(strict=True)==root and folder.resolve(strict=True)==folder
         and root.parents[2]==release.parents[1] and release.name==req["revision"] and
         (release/"RELEASE_SHA").read_text().strip()==release.name and str(release)==req["release"]
         and sys.executable==req["python"], "Mismatch in validation release")
    owner = read(root/'winner.json')
    cpu = read(root/('preflight_'+release.name[:8]+'.json'))
    need(owner==read(folder/'owner.json') and owner['folder']==str(folder)
         and cpu['status']=='PASS' and req['sources']==plan.sources()
         and cpu['request_sha'][req['queue']]==file_sha(folder/'request.json')==owner['request_sha']
         and cpu['reference_sha']==file_sha(root.parent/'reference.json'), "Invalid validation binding")
    plan.pins(req['verl_src'])
    verify_input(root,req)


def prepare(root):
    from d4_mopd import assets, preflight
    from . import scale_topology
    release=plan.RELEASE
    rev=release.name
    need(release.parent.name=='releases' and (release/'RELEASE_SHA').read_text().strip()==rev
         and root.parents[2]==release.parents[1] and root.resolve(strict=True)==root
         and not (root/'winner.json').exists(), "Unexpected diagnostic location or existing writer")
    ref=read(root.parent/'reference.json')
    src=read(Path(ref['source_attempt'])/'request.json')
    need(src['python']==sys.executable and src['revision']==SOURCE and src["arm"]=="a" and
         src['identity']==ref['identity'] and src['nodes']==3, "Mismatched source request")
    verify_input(root,src)
    m=assets.verify(src['manifest'])
    need(m['identity']==src['manifest_id'], "Wrong base")
    old=val_compare._load(ref['source_jsonl'],256)
    need(digest(list(old))==m['data_summary']['validation']['ids_sha256'], "Wrong baseline order")
    sys.path.insert(1,src['verl_src'])
    plan.pins(src['verl_src'])
    versions=preflight.environment(gpu_packages=True)
    from .trainer import Runner
    from omegaconf import OmegaConf
    prefix=rev[:8]
    receipt=root/('preflight_'+prefix+'.json')
    need(not receipt.exists(), "Already prepared")
    hashes={}
    for q in ('reserved','spot'):
        folder=root/'attempts'/(prefix+'_'+q)
        req={k:src[k] for k in ('identity','sampler_identity','manifest','manifest_id','manifest_sha',
                                'python','upstream','verl_src','tau','probe_result_sha')}
        req.update(root=str(root),folder=str(folder),revision=rev,release=str(release),sources=plan.sources(),
                   schema=SCHEMA,arm='a',queue=q,nodes=3,hours=3,job_name='0390_val1024_'+q[0],
                   stage='validation',start=10,limit=200,validation_only=True,reserve_bytes=50_000_000_000,
                   source_job=SOURCE_JOB)
        check_request(req)
        need(not (folder/'intent.json').exists() and not folder.is_symlink(), "Existing submission")
        with scale_topology.install():
            cfg=plan.compose(m,req)
            preflight.validate_native_config(cfg)
            need(scale_topology.validate_config(cfg)==3 and
                 len(scale_topology._resume_means(cfg.mopd))==4, "Missing rollout state")
        write(folder/'request.json',req)
        OmegaConf.save(cfg,folder/'cpu_config.yaml')
        hashes[q]=file_sha(folder/'request.json')
    write(receipt,dict(status='PASS',request_sha=hashes,reference_sha=file_sha(root.parent/'reference.json'),
                       revision=rev,versions=versions,at_utc=now()))
    print('Prepared isolated validation-only runs',hashes,flush=True)


def evaluate(trainer, folder):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from d4_mopd.integration import plain
    from .scale_topology import validate_config
    cfg = trainer.config
    need(cfg.mopd.validation_only and cfg.trainer.val_only and validate_config(cfg)==3
         and len(trainer.val_dataloader)==1 and len(trainer.val_dataset)==1024
         and not (folder/'validation_generations'/'10.jsonl').exists(), "Unexpected validation source")
    trainer.global_steps=0
    trainer._load_checkpoint()
    need(trainer.global_steps==trainer.mopd_loaded_step==10, "Incorrect restored step")
    trainer.checkpoint_manager.update_weights(trainer.global_steps)
    before=trainer.sampler.state_dict()['sha256']
    started=now()
    t0=time.monotonic()
    try:
        metrics=RayPPOTrainer._validate(trainer)
        seconds=time.monotonic()-t0
    finally:
        trainer._shutdown_dump_executor()
    need(trainer.global_steps==10 and before==trainer.sampler.state_dict()['sha256']
         and SELECTION_KEY in metrics, "Validation mutated sampler or missed a metric")
    write(folder/'driver_done.json',dict(step=10,start=10,identity=cfg.mopd.identity,
          validation_only=True,seconds=seconds,started_utc=started,at_utc=now(),metrics=plain(metrics),
          sampler=before, optimizer_steps=0, scheduler_steps=0))


def finalize(req, driver):
    from .scale_topology import verify_trace
    folder=Path(req['folder'])
    meta=verify_input(Path(req['root']),req)
    need(driver['validation_only'] and driver['identity']==req['identity'] and
         driver['step']==10 and driver['optimizer_steps']==driver['scheduler_steps']==0
         and not any(folder.glob('update_*.json')), "Unexpected model update")
    verify_trace(folder,req['identity'],10,10,nodes=3,training=True,replay=True)
    events=[json.loads(line) for line in (folder/'phase_events.jsonl').read_text().splitlines()]
    dispatch,=[r for r in events if r['stage']=='joint_dispatch' and r['event']=='VERIFIED']
    need(dispatch['validation'] and min(dispatch['prompts_by_replica'])>0 and
         dispatch['queue_peak']>0 and all(s['peak']<=20 for s in dispatch['by_replica']),
         "Missing continuous dispatch evidence")
    result=val_compare.compare(meta['source_jsonl'],folder/'validation_generations'/'10.jsonl')
    old=read(Path(meta['source_attempt']).parent.parent/'validation'/'step_10.json')
    need(result['step']==10 and result['order_equal'] and
         math.isclose(result['macro']['old'],old['metrics'][SELECTION_KEY],abs_tol=1e-8) and
         math.isclose(result['macro']['new'],driver['metrics'][SELECTION_KEY],abs_tol=1e-8),
         "Inconsistent result provenance")
    result.update(old_seconds=meta['seconds'],new_seconds=driver['seconds'],
                  speedup=meta['seconds']/driver['seconds'],response_tokens=dispatch['response_tokens'],
                  original_job=meta['source_job'],job=read(folder/'owner.json')['id'],
                  checkpoint_identity=meta['reference']['checkpoint_identity'])
    write(folder/'paired.json',result)
    return dict(validation_only=True,optimizer_steps=0,scheduler_steps=0,revision=req['revision'],
                paired_sha=file_sha(folder/'paired.json'),speedup=result['speedup'])


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
