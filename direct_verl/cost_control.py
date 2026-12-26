"""Finite SPOT benchmark. All writes are under a new per-release diagnostics root."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pwd
import re
import socket
import statistics
import subprocess
import sys
import time
import traceback
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, read, sha, stamp, write
from d4_teachers.common import digest
from . import control_worker as cw, plan, val_execution as ve

SCHEMA = "verl-r1-cost-v1"
CASES = ("single", "dual", "vanilla", "d3")
METHODS = {"single": ("single_probe",), "dual": ("dual_probe",),
           "vanilla": ("native", "split"), "d3": ("native", "split")}
# nodes, wall clock hours, last optimizer step, PBS name
RESOURCES = {"single": (1, 6, 174, "0390_cost_1p"), "dual": (2, 5, 174, "0390_cost_2p"),
             "vanilla": (2, 7, 180, "0390_cost_mix"), "d3": (2, 7, 180, "0390_cost_d3")}
SPACE = 20_000_000_000
REV = cw.RELEASE.name
DI = cw.RELEASE.parents[1]
BASE = DI / "diagnostics" / ("verl_cost_" + REV)
SOURCE = DI / "campaigns" / (cw.THREE_PREFIX + ve.SOURCE) / "a"
HISTORY = cw.RELEASE / "benchmarks/d3_real_160_kl_replay.csv"
HISTORY_SHA = "d78e11396d5e75cc0077c1eaa36c4c6b12dfdd367b8d386c72dea9a96b74f438"
MARKER = "862e4a15a7c09dd0ff161c8e1fe86124c53d3972e72ff9955b521649348638df"
MIX = "fc2a6b97d831912c40a690a0114fb153fd2ed6074b9bea93ca22a1a389e99c00"


def allocation(req):
    case = req["cost_case"]
    check(case in CASES and req["cost_method"] in METHODS[case], "unknown benchmark")
    n, h, end, name = RESOURCES[case]
    folder = Path(req["folder"])
    check(req["schema"] == SCHEMA and req["queue"] == "spot" and req["arm"] == "d3_r1"
          and req["stage"] == "cost" and req["job_name"] == name
          and (req["nodes"], req["hours"], req["start"], req["limit"]) == (n, h, 170, end)
          and all(type(req[k]) is int for k in ("nodes","hours","start","limit"))
          and req["revision"] == REV and req["release"] == str(cw.RELEASE)
          and req["root"] == str(BASE / case) and folder.parent == BASE / case / "attempts"
          and re.fullmatch("[0-9a-f]{32}", folder.name)
          and not any(k in req for k in ("flex","dual_training","dual_recovery","validation_only",
                                         "optimized_dual","preflight_race")), "unbound cost allocation")
    return n, h


def validate_release():
    check(cw.RELEASE.parent.name == "releases" and re.fullmatch("[0-9a-f]{40}", REV)
          and (cw.RELEASE/"RELEASE_SHA").read_text().strip() == REV
          and BASE.resolve(strict=True) == BASE and sha(SOURCE/"plan.json") == ve.PLAN_SHA["a"]
          and sha(HISTORY) == HISTORY_SHA and not os.getenv("D4_MOPD_EXECUTION_RECORD"),
          "foreign benchmark release or history")


def build(case, method, token):
    p = read(SOURCE/"plan.json")
    n, h, end, name = RESOURCES[case]
    root = BASE/case
    cp = Path(p["manifest"]).parent/"runs/domain_mix/checkpoints/global_step_170"
    req = {k:p[k] for k in ("manifest","manifest_id","manifest_sha","python","upstream","verl_src","tau","probe_result_sha")}
    req.update(cost_case=case, cost_method=method, schema=SCHEMA, revision=REV,
               release=str(cw.RELEASE), sources=plan.sources(), arm="d3_r1", stage="cost",
               start=170, limit=end, root=str(root), nodes=n, hours=h, queue="spot",
               fast_validation=True, reserve_bytes=SPACE, job_name=name, sampler_identity=MIX,
               cost_checkpoint=str(cp), cost_marker=MARKER, cost_history=str(HISTORY),
               cost_history_sha=HISTORY_SHA, source_identity=p["identity"])
    req["identity"] = digest(req)
    req["folder"] = str(root/"attempts"/token)
    allocation(req)
    return req


def verify_request(req):
    validate_release()
    f = Path(req["folder"])
    allocation(req)
    check(build(req["cost_case"],req["cost_method"],f.name) == req and f.resolve() == f
          and req["python"] == sys.executable and sha(req["manifest"]) == req["manifest_sha"]
          and sha(Path(req["cost_checkpoint"])/"mopd_complete.json") == MARKER,
          "request, runtime or reference checkpoint changed")


def inputs(req):
    verify_request(req)
    root = Path(req["root"])
    cpu = read(root/"cpu_preflight.json")
    check(read(BASE/"prepared.json")["cases"][req["cost_case"]] == sha(root/"cpu_preflight.json")
          and cpu["status"] == "PASS" and cpu["identities"][req["cost_method"]] == req["identity"]
          and (root/"agent.yaml").read_text() == plan.joint.AGENT
          and not any((root/"checkpoints").glob("global_step_*")), "CPU proof changed")


def prepare():
    validate_release()
    from d4_mopd import assets, checkpoints, preflight
    from d4_mopd.cpu_replay import compiler_runtime
    from d3_verl.preflight import _rows
    from omegaconf import OmegaConf
    with lock(BASE/"prepare.lock"):
        check(not (BASE/"enabled.json").exists(), "already enabled")
        compiler_runtime()
        preflight.require_native_abi(preflight.native_abi())
        versions = preflight.environment(gpu_packages=True)
        prototype = build("single","single_probe","0"*32)
        m = assets.verify(prototype["manifest"])
        check(m["identity"] == prototype["manifest_id"] and m["python"] == sys.executable
              and m["verl_src"] == prototype["verl_src"], "wrong manifest")
        plan.pins(m["verl_src"])
        cp = Path(prototype["cost_checkpoint"])
        marker = read(cp/"mopd_complete.json")
        check(cp.resolve(strict=True)==cp and sha(cp/"mopd_complete.json")==MARKER
              and marker["identity"] == m["identity"] and marker["step"] == 170
              and marker["status"] == "PASS" and marker["arm"] == "domain_mix"
              and checkpoints.inventory(cp) == marker["contents"], "wrong Vanilla Mix source")
        sys.path.insert(1,m["verl_src"])
        from . import cost_topology, cost_runtime, cost_trainer, cost_engine
        from .cost_sampler import CostSampler
        rows = _rows(m,"train")
        proofs = {}
        for case in CASES:
            root = BASE/case
            root.mkdir(exist_ok=True)
            check(root.resolve()==root and not (root/"owner.json").exists(), "unsafe root")
            write(root/"agent.yaml", plan.joint.AGENT)
            ids = {}
            sampler = CostSampler(rows, m["spec"], prototype["upstream"], str(HISTORY), case)
            check(sampler.mix.identity == MIX == marker["sampler_identity"], "sampler drift")
            for method in METHODS[case]:
                req = build(case,method,"0"*32)
                verify_request(req)
                folder = Path(req["folder"])
                folder.mkdir(parents=True,exist_ok=True)
                check(cw.allocation(req) == RESOURCES[case][:2] and "#PBS -q rt_HF\n" in cw.render(req)
                      and "direct_verl.cost_control worker" in cw.render(req), "bad PBS")
                cfg = cost_runtime.compose(m,req)
                with cost_topology.install(cfg):
                    preflight.validate_native_config(cfg)
                cost_trainer.guard(cfg, folder)
                OmegaConf.save(cfg,root/("config_"+method+".yaml"))
                ids[method] = req["identity"]
            write(root/"cpu_preflight.json",dict(status="PASS",case=case,revision=REV,versions=versions,
                  identities=ids,marker=MARKER,sampler=MIX,history=sampler.history_state,**stamp()))
            proofs[case]=sha(root/"cpu_preflight.json")
            print(case, "CPU PASS", ids, sampler.history_state, flush=True)
        write(BASE/"prepared.json",dict(revision=REV,cases=proofs,**stamp()))


def decision(summary):
    """Only a clean dual probe with both a majority win and a lower total can choose split."""
    check(summary["status"]=="PASS" and summary["case"]=="dual" and summary["method"]=="dual_probe"
          and summary["measured_steps"]==[172,173,174], "missing warm-up or measurements")
    a,b=summary["native_seconds"],summary["split_seconds"]
    check(len(a)==len(b)==3 and all(math.isfinite(x) and x>0 for x in a+b),"bad timing")
    saved=[x-y for x,y in zip(a,b)]
    return dict(method="split" if sum(saved)>0 and statistics.median(saved)>0 else "native",
                native_seconds=a,split_seconds=b,median_saved_seconds=statistics.median(saved),
                total_saved_seconds=sum(saved))


def results(req):
    f=Path(req["folder"])
    res,report=read(f/"result.json"),read(f/"cost_summary.json")
    case=req["cost_case"]
    end=req["limit"]
    check(res["status"]==report["status"]=="PASS" and res["identity"]==report["identity"]==req["identity"]
          and res["step"]==report["step"]==end and report["case"]==res["cost_case"]==case
          and report["nodes"]==res["nodes"]==req["nodes"]
          and report["method"]==res["cost_method"]==req["cost_method"]
          and report["measured_steps"]==list(range(172 if end==174 else 171,end+1))
          and report["response_tokens"]>0 and 0<report["seconds"]<math.inf
          and report["endpoint"]["model_step"]==end+1
          and report["endpoint"]["sampler_step"]==end+1-(10 if case=="d3" else 0),
          "missing timing or next batch")
    proof={}
    for step in range(171,end+1):
        row=read(f/f"update_{step}.json")
        check(row["identity"]==req["identity"] and row["step"]==step
              and row["optimizer_updates_per_rollout_batch"]==1 and row["method"]==report["method"],
              "unbound optimizer receipt")
        if case=="d3":
            rec=row["curriculum"]["d3"]
            nex=report["endpoint"] if step==end else read(f/f"update_{step+1}.json")["curriculum"]["draw"]
            check(row["curriculum"]["applied"] and rec["next_ratios"]==nex["ratios"]
                  and bool(rec["diagnostic"]["updated"])==(step==end), "lost curriculum update")
        for key in ("sync","update","cost_step"):
            fname=f"{key}_{step}.json"
            proof[fname]=sha(f/fname)
    for key in ("driver_done.json","resume.json","result.json","cost_summary.json"):
        proof[key]=sha(f/key)
    if case=="dual":
        proof["choice"]=decision(report)
    return proof


def job_for(req):
    f=Path(req["folder"])
    return dict(folder=str(f), name=req["job_name"], queue="spot", nodes=req["nodes"],
                hours=req["hours"], script_sha=sha(f/"stage.pbs"), request_sha=sha(f/"request.json"))


def choice(case):
    if case in ("single","dual"):
        return METHODS[case][0]
    rec=read(BASE/"dual/pass.json")
    if not rec:
        return None
    f=BASE/"dual/attempts"/rec["attempt"]
    check(re.fullmatch("[a-f0-9]{32}",f.name) and sha(f/"accepted.json")==rec["accepted"]
          and rec["exit"]=="0" and rec["state"] in pbs.TERMINAL, "unconfirmed dependency")
    proof=read(f/"accepted.json")
    info=proof["proof"]
    check(proof["id"]==rec["id"] and info["cost_summary.json"]==sha(f/"cost_summary.json")
          and info["choice"]==decision(read(f/"cost_summary.json")), "changed probe acceptance")
    return info["choice"]["method"]


def enabled(case):
    root=BASE/case
    return (not any(p.exists() for p in (BASE/"STOP",root/"STOP",root/"pass.json",root/"blocked.json"))
            and read(BASE/"enabled.json",{}).get("proof")==sha(BASE/"prepared.json")
            and choice(case) is not None)


def worker(f):
    req=read(f/"request.json")
    inputs(req)
    case,root=req["cost_case"],Path(req["root"])
    jid=os.environ["PBS_JOBID"]
    check(str(f)==req["folder"] and pbs.ID.fullmatch(jid) and os.environ["PBS_JOBNAME"]==req["job_name"]
          and os.environ["PBS_QUEUE"]==pbs.QUEUES["spot"] and pwd.getpwuid(os.getuid()).pw_name==pbs.ACCOUNT
          and os.environ.get("PBS_O_LOGNAME",pbs.ACCOUNT)==pbs.ACCOUNT, "unexpected owner or queue")
    hosts=list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    physical={h.split(".")[0] for h in hosts}
    check(len(hosts)==len(physical)==req["nodes"] and socket.gethostname().split(".")[0] in physical,
          "wrong benchmark allocation")
    client=pbs.PBS(f/"commands.jsonl")
    write(f/"boot.json",dict(id=jid,**cw.process()))
    with lock(root/"dispatch.lock",wait=True):
        job=job_for(req)
        check(read(f/"intent.json")["job"]==job and client.reconcile(job)==jid and enabled(case)
              and req["cost_method"]==choice(case) and read(root/"spot.json")==job
              and not read(root/"owner.json") and not (f/"owner.json").exists(),"stale benchmark worker")
        write(f/"hosts","".join(h+"\n" for h in hosts))
        write(f/"python.txt",req["python"]+"\n")
        owner=dict(job,id=jid,**cw.process())
        write(root/"owner.json",owner)
        write(f/"owner.json",owner)
        event(BASE/"events.jsonl","START",case=case,id=jid,attempt=f.name)
    try:
        with lock(root/"mpi.lock") as lease:
            rc=cw.run_mpi(f,req,lease,client)
            if rc==0:
                inputs(req)
                check(owner==read(root/"owner.json") and job==job_for(req),"attempt binding changed")
                write(f/"accepted.json",dict(id=jid,proof=results(req),**stamp()))
            return rc
    except BaseException as exc:
        write(f/"worker_error.json",dict(id=jid,error=repr(exc),**stamp()))
        raise


def admission(client,case):
    n,h=RESOURCES[case][:2]
    check(client.storage()["headroom"]>=SPACE,"insufficient diagnostic space")
    used,left=client.points()
    # ABCI debits running jobs at admission. Reserve queued jobs once as well.
    pending=0
    for row in client.live().values():
        if row["queue"]==pbs.QUEUES["spot"] and row["job_state"] in ("Q","H","W","T"):
            hours,minutes,seconds=map(int,row["Resource_List"]["walltime"].split(":"))
            pending+=pbs.nodes_for(row)*(hours+int(bool(minutes or seconds)))
    amount=(pending+n*h)*pbs.RATE
    check(used+amount<=pbs.POINT_LIMIT and left>=amount,"insufficient SPOT headroom")
    event(BASE/"events.jsonl","ADMISSION",case=case,used=str(used),reserved=str(amount))


def submit(case,client):
    root=BASE/case
    path=root/"spot.json"
    check(enabled(case) and not path.exists() and not read(root/"owner.json"),"inactive case")
    admission(client,case)
    req=build(case,choice(case),uuid.uuid4().hex)
    inputs(req)
    folder=Path(req["folder"])
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/"request.json",req)
    write(folder/"stage.pbs",cw.render(req))
    job=job_for(req)
    write(path,job)
    jid=client.submit(job,continuation=lambda j: j==job and enabled(case) and read(path)==job)
    event(BASE/"events.jsonl","SUBMITTED",case=case,id=jid,attempt=folder.name,method=req["cost_method"])


def reconcile(case,client):
    root=BASE/case
    path=root/"spot.json"
    job=read(path)
    if not job:
        return
    f=Path(job["folder"])
    req=read(f/"request.json")
    check(req==build(case,choice(case),f.name) and job==job_for(req),"dispatch changed")
    if (f/"rejected.json").exists() or not (f/"intent.json").exists():
        check(not (f/"submitted.json").exists() and not (f/"boot.json").exists(),"ambiguous submission")
        write(root/"retry.json",dict(after=time.time()+300,reason="rejected",**stamp()))
        path.unlink()
        return
    check(read(f/"intent.json")["job"]==job,"foreign intent")
    jid=client.reconcile(job)
    row=client.observe(dict(job,id=jid))
    record=dict(id=jid,state=row["job_state"],exit=str(row.get("Exit_status")),
                resources=row.get("resources_used"),comment=row.get("comment"),attempt=f.name)
    write(f/"pbs_state.json",dict(record,**stamp()))
    if record["state"] not in pbs.TERMINAL or active(root/"mpi.lock") or active(root/"writer.lock"):
        return
    owner=read(root/"owner.json",{})
    check(not owner or owner["id"]==jid,"different owner")
    if record["exit"]=="0" and (f/"accepted.json").exists():
        proof=read(f/"accepted.json")
        check(proof["id"]==jid and proof["proof"]==results(req),"invalid cost receipt")
        outcome="PASS"
        write(root/"pass.json",dict(record,accepted=sha(f/"accepted.json"),**stamp()))
    else:
        # A cost window cannot splice two attempts. At most one fresh repeat
        # for a confirmed external interruption. No retries of application failures.
        if (record["exit"] in ("271","265","-11","-10","143","137","-9")
                and re.search(r"(?:deleted at request of|terminated by) root@[\w.-]+",str(record["comment"]))
                and not (root/"external.json").exists() and not (f/"worker_error.json").exists()):
            outcome="EXTERNAL"
            write(root/"external.json",dict(record,**stamp()))
            write(root/"retry.json",dict(after=time.time()+60,reason=outcome,**stamp()))
        else:
            outcome="BLOCKED"
            write(root/"blocked.json",dict(record,**stamp()))
    write(f/"terminal.json",dict(record,outcome=outcome,**stamp()))
    event(BASE/"events.jsonl",outcome,case=case,**record)
    if owner:
        (root/"owner.json").unlink()
    path.unlink()


def observe():
    data=dict(revision=REV,watcher=read(BASE/"watcher.json"),supervisor=read(BASE/"supervisor.json"),
              finished=read(BASE/"finished.json"),cases={})
    for case in CASES:
        root=BASE/case
        d=data["cases"][case]=dict(passed=read(root/"pass.json"),blocked=read(root/"blocked.json"),
                                   poll=read(root/"poll.json"),method=choice(case))
        job=read(root/"spot.json")
        if job:
            f=Path(job["folder"])
            d.update(id=read(f/"submitted.json",{}).get("id"),started=read(f/"boot.json"),
                     pbs=read(f/"pbs_state.json"),worker=read(f/"worker_heartbeat.json"),
                     attempt=f.name,updates=sorted(p.stem for p in f.glob("update_*.json")))
    print(json.dumps(data,indent=2),flush=True)


def supervisor():
    with lock(BASE/"supervisor.lock"):
        client=pbs.PBS(BASE/"commands.jsonl")
        while not (BASE/"STOP").exists():
            write(BASE/"supervisor.json",cw.process())
            for case in CASES:
                root=BASE/case
                error=None
                try:
                    with lock(root/"dispatch.lock",wait=True):
                        reconcile(case,client)
                        if (enabled(case) and not (root/"spot.json").exists() and not read(root/"owner.json")
                                and time.time()>=read(root/"retry.json",{}).get("after",0)):
                            submit(case,client)
                except Exception:
                    error=traceback.format_exc()
                    event(BASE/"events.jsonl","POLL_ERROR",case=case,error=error)
                write(root/"poll.json",dict(error=error,**stamp()))
            if all(not (BASE/c/"spot.json").exists() and
                   ((BASE/c/"pass.json").is_file() or (BASE/c/"blocked.json").is_file()
                    or (c in ("vanilla","d3") and (BASE/"dual/blocked.json").exists())) for c in CASES):
                ok=all((BASE/c/"pass.json").exists() for c in CASES)
                write(BASE/"finished.json",dict(status="PASS" if ok else "BLOCKED",**stamp()))
                break
            time.sleep(45)


def spawn(action):
    argv=[sys.executable,"-B","-E","-s","-u","-m","direct_verl.cost_control",action]
    event(BASE/"commands.jsonl","SPAWN",argv=argv)
    with (BASE/f"{action}.log").open("ab") as out:
        proc=subprocess.Popen(argv,cwd=cw.RELEASE,stdin=subprocess.DEVNULL,stdout=out,
                              stderr=subprocess.STDOUT,start_new_session=True)
    event(BASE/"commands.jsonl","SPAWNED",argv=argv,pid=proc.pid)
    return proc


def watcher():
    with lock(BASE/"watcher.lock"):
        proc=None
        while not any((BASE/p).exists() for p in ("finished.json","STOP")):
            write(BASE/"watcher.json",cw.process())
            if proc is not None and proc.poll() is not None:
                event(BASE/"commands.jsonl","EXIT",pid=proc.pid,rc=proc.returncode,argv=proc.args)
                proc=None
            if not active(BASE/"supervisor.lock") and proc is None:
                proc=spawn("supervisor")
            time.sleep(20)


def launch():
    with lock(BASE/"prepare.lock"):
        check(not (BASE/"STOP").exists() and not (BASE/"finished.json").exists(),"stopped")
        for case in CASES:
            for method in METHODS[case]:
                inputs(build(case,method,"0"*32))
        proof=sha(BASE/"prepared.json")
        if not (BASE/"enabled.json").exists():
            write(BASE/"enabled.json",dict(proof=proof,**stamp()))
        check(read(BASE/"enabled.json")["proof"]==proof,"prepared release changed")
        if not active(BASE/"watcher.lock"):
            spawn("watcher")
    for _ in range(80):
        if all((BASE/c/"poll.json").exists() for c in ("single","dual")):
            break
        time.sleep(1)
    observe()


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","launch","watcher","supervisor","worker","observe"])
    parser.add_argument("folder",type=Path,nargs="?")
    args=parser.parse_args()
    validate_release()
    if args.action=="worker":
        sys.exit(worker(args.folder))
    globals()[args.action]()
