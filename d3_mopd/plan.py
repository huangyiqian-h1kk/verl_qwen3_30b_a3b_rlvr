"""Bind each PBS attempt to exactly one training history before Ray starts."""
import os
import json
import shlex
import sys
from pathlib import Path
from . import UPSTREAM_COMMIT, CONTAINER,checkpoint,pbs
from .curriculum import digest, OPTIONS
from .pbs import check,read,write,sha,stamp

def assignment(task, nodes=None):
    if nodes is not None:
        check(type(nodes) is int and nodes in (1,2),"topology mismatch")
    if task in ("r1","r4"):
        return task,int(task[-1]),"T4" if nodes==2 else "T1",200
    check(task in ("11","14","31","41","34","44"),"unknown test")
    return ("r"+task[-1] if task[0]=="1" else "bench"+task),int(task[-1]),"T"+task[0],2

SCIENCE=("d3_mopd/activation.py","d3_mopd/patch_no_entropy.py","d3_mopd/sampler.py","d3_mopd/curriculum.py","d3_mopd/train_args.sh","d3_mopd/patch_metrics.py",
         "d3_mopd/stage.py","d3_mopd/teachers.py","d3_mopd/validation.py","d4_mopd/reward.py",
         "d4_mopd/verifier_worker.py","d4_mopd/metrics.py")

def recipe(assets,arm,r,release):
    return dict(schema="0390-d3-recipe-v1",arm=arm,responses=r,rollouts=200,seed=42,
                prompts=2048,global_batch=2048,context=65536,assets=assets["identity"],
                upstream=UPSTREAM_COMMIT,image=CONTAINER,watcher=OPTIONS,router_replay="R2",
                files={name:sha(release/name) for name in SCIENCE})

def formal_binding(task, recorded, expected):
    """Keep the adopted R1 sampler identity across the teacher port-only fix."""
    if recorded==expected:
        return expected
    from .supervise import TEACHER_FILE, ORIGINAL_PORTS_SHA, PRIVATE_PORTS_SHA
    check(task=="r1" and expected["files"][TEACHER_FILE]==PRIVATE_PORTS_SHA
          and recorded==dict(expected,files={**expected["files"],TEACHER_FILE:ORIGINAL_PORTS_SHA}),
          "incompatible training recipe")
    return recorded

def trial_parent(formal, shadow, identity, r):
    """Verify the wrapper's pin before opening a writer in the private run."""
    from .t4_snapshot import _valid
    check(shadow.resolve()==shadow and (shadow/"checkpoints"/checkpoint.LEDGER).is_file(),
          "missing or unsafe T4 snapshot")
    pin=read(shadow/"checkpoints"/checkpoint.LEDGER).get("t4_snapshot")
    check(pin,"missing T4 snapshot pin")
    source=pin["original"]
    _valid(source,identity,r)
    ledger=read(formal/"checkpoints"/checkpoint.LEDGER)
    receipt=digest(source)
    check(any(e["digest"]==receipt for e in ledger["commits"]+ledger["retired"]),
          "T4 snapshot not from formal run")
    current=checkpoint.recover(shadow,identity=identity,responses=r)
    _valid(current,identity,r)
    check(current["checkpoint_identity"]==pin["pinned"]
          and current["parent"]==source["checkpoint_identity"]
          and current["files"]==source["files"]
          and current["next_rollout_id"]==source["next_rollout_id"]<199,
          "invalid T4 snapshot boundary")
    return source,current

def create():
    task=os.environ["D3_TASK"]
    base=Path(os.environ["D3_ROOT"]).resolve()
    attempt=Path(os.environ["D3_ATTEMPT"]).resolve()
    request=read(attempt/"request.json")
    spec,job=request["spec"],request["job"]
    arm,r,layout,limit=assignment(task,spec["nodes"])
    check(spec["nodes"]==(1 if layout=="T1" else 2),"topology mismatch")
    trial=attempt.name=="trial"
    if trial:
        check(job.get("challenge") and limit==200 and layout=="T4"
              and job["folder"]==str(attempt.parent) and read(attempt.parent/"request.json")==request,
              "unbound T4 trial")
    assets=read(Path(os.environ["D3_ASSETS"])/"assets.json")
    release=Path(os.environ["D3_RELEASE"])
    check(assets["identity"]=="1004bfef3dc2916ac57860bb92a3f5114cac88795ddbb39f852717cf739228a6","dataset mismatch")
    binding=recipe(assets,arm,r,release)
    run=base/"runs"/arm
    owner=read(attempt/"owner.json")
    check(owner==read(attempt.parent/"owner.json") and owner["id"]==os.environ["PBS_JOBID"]
          and owner["generation"]==os.environ["D3_GENERATION"] and owner["task"]==task,"writer mismatch")
    if trial:
        check(owner["folder"]==str(attempt.parent),"trial owner mismatch")
    if task=="r4":
        q=owner["queue"]
        check(q in pbs.QUEUES and q==job["queue"] and os.environ["PBS_QUEUE"]==pbs.QUEUES[q],
              "R4 formal queue")
    if task in ("r1","r4") and owner["queue"]=="spot" and (task=="r4" or spec.get("formal_spot")):
        check(owner.get("registration")==request.get("registration") and spec["task"]==task
              and os.environ.get("D3_QUEUE")==job["queue"]=="spot"
              and os.environ["PBS_QUEUE"]==pbs.QUEUES["spot"] and str(release)==spec["release"],
              "formal SPOT owner mismatch")
        pbs.check_spot_policy(base,spec,request.get("registration"))
    if limit==200:
        binding=formal_binding(task,read(run/"recipe.json"),binding)
        proof=read(base/"guardian/adoptions"/(arm+".json"))
        check(proof and proof["identity"]==digest(binding),"missing formal adoption")
    elif not (run/"recipe.json").exists():
        write(run/"recipe.json",binding)
    identity=digest(binding)
    if trial:
        shadow=attempt/"shadow"
        source,pinned=trial_parent(run,shadow,identity,r)
        if source["next_rollout_id"]==2:
            check(source["checkpoint_identity"]==proof["checkpoint_identity"],"adoption lineage mismatch")
        run=shadow
        limit=source["next_rollout_id"]+1
    check(read(run/"recipe.json")==binding,"incompatible training recipe")
    save=run/"checkpoints"/owner["generation"]
    previous=checkpoint.begin(run,save,identity=identity,responses=r)
    if trial:
        check(previous==pinned,"T4 snapshot changed during launch")
    start=previous["next_rollout_id"] if previous else 0
    check(start<=limit and (start>=2 or limit==2),"inconsistent resume boundary")
    if limit==200 and start==2:
        check(previous["checkpoint_identity"]==proof["checkpoint_identity"],"adoption lineage mismatch")
    start_utc=owner["utc"]
    plan=dict(task=task,run=str(run),arm=arm,layout=layout,identity=identity,responses=r,
              save=str(save),load=previous["load"] if previous else "",start=start,limit=limit,
              checkpoint_identity=previous["checkpoint_identity"] if previous else None,
              queue=owner["queue"],hours=spec["hours"],start_utc=start_utc,job=owner["id"],
              generation=owner["generation"],release=release.name,**stamp())
    write(attempt/"plan.json",plan)
    print("D3_PLAN",json.dumps(plan),flush=True)

def exports():
    plan=read(Path(os.environ["D3_ATTEMPT"])/"plan.json")
    check(plan["generation"]==os.environ["D3_GENERATION"],"attempt mismatch")
    for name,key in dict(D3_R="responses",D3_LAYOUT="layout",D3_SAVE="save",D3_LOAD="load",D3_RUN="run",
                         D3MOPD_IDENTITY="identity").items():
        print("export "+name+"="+shlex.quote(str(plan[key])))

if __name__=="__main__":
    if len(sys.argv)==1:
        create()
    elif sys.argv[1:]==["exports"]:
        exports()
    else:
        raise ValueError("bad launch mode")
