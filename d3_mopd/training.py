"""One synchronous, independently resumable campaign segment per writer."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
from .pbs import read,write,check,stamp
from . import checkpoint,records
from .teachers import attempt,log

def remaining(plan):
    t0=datetime.fromisoformat(plan["start_utc"])
    return plan["hours"]*3600-(datetime.now(timezone.utc)-t0).total_seconds()

def guard_save():
    # Host samples personal + shared quota, including other campaigns, every 30s.
    # Leave room for four concurrent full writers and temperature of the estimate.
    rec=read(attempt()/"storage.json") or read(attempt()/"storage_start.json")
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(rec["utc"])).total_seconds()
    check(-120<age<180 and rec["headroom"]>=2_400_000_000_000,"save blocked by capacity or stale quota")
    log("BEFORE_SAVE",used=rec["used"],headroom=rec["headroom"])

def base_validation():
    """Evaluate the initial HF student independently of the two timed rollouts."""
    from .validation import validate,check_verifier
    from .teachers import assets,servers
    from .pbs import lock
    plan=read(attempt()/"plan.json")
    if plan["limit"]!=200:
        return
    run=Path(plan["run"])
    root=Path(os.environ["D3_ROOT"])
    kwargs=dict(assets_dir=os.environ["D3_ASSETS"])
    check_verifier(kwargs["assets_dir"])
    base=root/"base_validation"
    with lock(root/"baseline.lock",wait=True):
        if not (base/"validation/step_0.json").is_file():
            student=assets()["student"]
            log("BASE_VALIDATION_START")
            with servers({"student0":student,"student1":student},4,"base") as urls:
                validate(None,0,run_dir=base,identity=assets()["identity"],urls=urls,**kwargs)
        validate(None,0,run_dir=run,identity=plan["identity"],base_run_dir=base,**kwargs)
    log("BASE_VALIDATION_DONE",base=str(base))

def policy(n,r,limit):
    return n>=2 and (n==limit or r==4 or n%5==0 or n==3)

def validate_boundary(manager,plan,proof):
    from .validation import SELECTION_KEY
    import ray
    n=proof["next_rollout_id"]
    if plan["limit"]==200 and n%10==0:
        log("VALIDATION_START",completed=n)
        kw=dict(assets_dir=os.environ["D3_ASSETS"],run_dir=plan["run"],identity=plan["identity"],
                checkpoint=proof["load"],checkpoint_identity=proof["checkpoint_identity"])
        scores=ray.get(manager.d3_validate.remote(n,kw))
        check(scores["status"]=="PASS" and scores["samples"]==1024,"validation incomplete")
        log("VALIDATION_DONE",completed=n,macro=scores["metrics"][SELECTION_KEY],seconds=scores["elapsed_s"])

def retire_old(run,bindings):
    best=read(run/"best_validation.json",{})
    selected=best.get("step",0)
    if best:
        check(best["identity"]==bindings["identity"] and best["split"]=="validation","invalid selection")
    removed=checkpoint.prune(run,best=selected-1,**bindings)
    if removed:log("RETIRE",zero_based_rollouts=removed)

def result(plan,n,proof,durations):
    check(proof and proof["next_rollout_id"]==n<=plan["limit"] and
          proof["optimizer_updates"]==n*plan["responses"],"missing payload proof")
    return dict(task=plan["task"],status="PASS" if n==plan["limit"] else "RESUME_REQUIRED",
                start_rollout=plan["start"],identity=plan["identity"],responses=plan["responses"],
                layout=plan["layout"],completed_rollouts=n,optimizer_updates=proof["optimizer_updates"],
                synchronized=True,checkpoint_identity=proof["checkpoint_identity"],durations=durations)

def train(args,manager,actor,synchronize):
    import ray
    plan=read(attempt()/"plan.json")
    run=Path(plan["run"])
    r=plan["responses"]
    binding=dict(identity=plan["identity"],responses=r)
    proof=checkpoint.recover(run,**binding)
    n=plan["start"]
    check(n==args.start_rollout_id and r==args.n_samples_per_prompt and
          args.num_rollout==200 and args.global_batch_size==2048,"effective training mismatch")
    if proof:
        check((proof["next_rollout_id"],proof["checkpoint_identity"],proof["load"])==
              (n,plan["checkpoint_identity"],args.load),"checkpoint changed during restore")
        write(attempt()/"resume.json",dict(status="PASS",checkpoint=proof["checkpoint_identity"],
              first_rollout=n+1,completed_rollouts=n,optimizer_updates=n*r,**stamp()))
        validate_boundary(manager,plan,proof)
        retire_old(run,binding)
    else:
        check(n==0 and plan["limit"]==2,"no verified starting state")
    durations=[]
    for i in range(n,plan["limit"]):
        started=time.monotonic()
        log("ROLLOUT_START",rollout=i+1,remaining_s=remaining(plan))
        data=ray.get(manager.generate.remote(i))
        scored=time.monotonic()
        ray.get(actor.async_train(i,data))
        records.verify(i,r)
        del data
        updated=time.monotonic()
        n=i+1
        # Stop at a full boundary rather than starting a round we cannot commit.
        estimate=max(2700*r,1.4*(updated-started))
        end_segment=plan["limit"]==200 and remaining(plan)<estimate+900
        save=policy(n,r,plan["limit"]) or end_segment
        if save:
            guard_save()
            actor.save_model(i,force_sync=True)
            ray.get(manager.save.remote(i))
        synchronize(args,manager,actor,n)
        if save:
            proof=checkpoint.seal(run,args.save,i,**binding)
            log("CHECKPOINT",completed=n,bytes=proof["bytes"],identity=proof["checkpoint_identity"])
        times=dict(rollout=n,rollout_and_teacher_s=scored-started,train_s=updated-scored,
                   elapsed_s=time.monotonic()-started,saved=save)
        durations.append(times)
        write(attempt()/f"rollout_{n:04d}.json",dict(**times,**stamp()))
        log("ROLLOUT_DONE",**times)
        if (plan["limit"]==2 and n==1) or (plan["limit"]==200 and save and remaining(plan)<plan["hours"]*1800):
            write(attempt()/"halfway.json",dict(status="PASS",generation=plan["generation"],completed=n,**stamp()))
        if save:
            if plan["limit"]==200 and n%10==0 and remaining(plan)<10800:
                return result(plan,n,proof,durations) | {"status":"RESUME_REQUIRED"}
            validate_boundary(manager,plan,proof)
            retire_old(run,binding)
            if end_segment or (plan["limit"]==200 and remaining(plan)<estimate+900):
                break
    return result(plan,n,proof,durations)

if __name__=="__main__":
    base_validation()
