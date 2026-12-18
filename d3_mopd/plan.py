"""Bind each PBS attempt to exactly one training history before Ray starts."""
import os
import json
import shlex
import sys
from pathlib import Path
from . import UPSTREAM_COMMIT, CONTAINER,checkpoint
from .curriculum import digest, OPTIONS
from .pbs import check,read,write,sha,stamp

def assignment(task):
    if task in ("r1","r4"):
        return task,int(task[-1]),"T1",200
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

def create():
    task=os.environ["D3_TASK"]
    arm,r,layout,limit=assignment(task)
    base=Path(os.environ["D3_ROOT"]).resolve()
    attempt=Path(os.environ["D3_ATTEMPT"]).resolve()
    assets=read(Path(os.environ["D3_ASSETS"])/"assets.json")
    release=Path(os.environ["D3_RELEASE"])
    check(assets["identity"]=="1004bfef3dc2916ac57860bb92a3f5114cac88795ddbb39f852717cf739228a6","dataset mismatch")
    binding=recipe(assets,arm,r,release)
    identity=digest(binding)
    run=base/"runs"/arm
    run.mkdir(exist_ok=True,parents=True)
    owner=read(attempt/"owner.json")
    check(owner==read(attempt.parent/"owner.json") and owner["id"]==os.environ["PBS_JOBID"]
          and owner["generation"]==os.environ["D3_GENERATION"] and owner["task"]==task,"writer mismatch")
    if task=="r4":
        check(owner["queue"]=="reserved" and os.environ["PBS_QUEUE"]=="R9920261000","R4 formal queue")
    if limit==200:
        proof=read(base/"guardian/adoptions"/(arm+".json"))
        check(proof and proof["identity"]==identity,"missing formal adoption")
    if not (run/"recipe.json").exists():
        write(run/"recipe.json",binding)
    check(read(run/"recipe.json")==binding,"incompatible training recipe")
    save=run/"checkpoints"/owner["generation"]
    previous=checkpoint.begin(run,save,identity=identity,responses=r)
    start=previous["next_rollout_id"] if previous else 0
    check(start<=limit and (start>=2 or limit==2),"inconsistent resume boundary")
    if limit==200 and start==2:
        check(previous["checkpoint_identity"]==proof["checkpoint_identity"],"adoption lineage mismatch")
    start_utc=owner["utc"]
    spec=read(attempt/"request.json")["spec"]
    check(layout=="T1" if spec["nodes"]==1 else layout in ("T3","T4"),"topology mismatch")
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
