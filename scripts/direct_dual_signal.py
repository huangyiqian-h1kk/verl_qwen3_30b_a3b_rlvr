"""Run the 9a9c311 Direct watcher with time-bound evidence for interrupted Ray shutdowns.

Only the original watcher handles grants and qsub. The overlay resolves two
specific blocked signatures under its watch lock. No training files are changed.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from d3_mopd.pbs import PBS, active, check, event, lock, now, read, sha, stamp, write
from direct_verl import dual_reserved as dr
from direct_verl.dual_retry import _ray, socket_exit

TRAIN = "9a9c31168ad58e4bd2dbb49359c2400bb4d1891a"
PREVIOUS_OPERATOR = "c14655a7443869b5229b5148989200454ece49de"
PREVIOUS_SHA = "72398f68fcdb1b5f5cefda1d370f8b9418b48da6d2e551542044a46e9445081d"
BLOCKED_B = "3293759.pbs1"
PRIOR = {"a": "3282195.pbs1", "b": "3285012.pbs1"}
SHUTDOWN = "BLOCKED: Unverified or conflicting exit: FAIL_application_failure_not_ray_signal_exit"
INTERRUPTED = "BLOCKED: Unverified SystemExit(1)"
HANDLE, META = dr.handle, dr.metadata
FILE = Path(__file__).resolve()
REV = FILE.parent.name
OP = sha(FILE)
at = socket_exit._time
JST = socket_exit._JST


def delete_time(row, trace, jid):
    """Bind a single delete sequence even when the PBS clock ticks between records."""
    who = re.fullmatch(r"(?:Job run at .+ and )?terminated by (root@login\d+)",
                       " ".join(row.get("comment", "").split()))
    check(row["job_state"] == "F" and str(row["Exit_status"]) == "271" and who,
          "No attributed Reserved root exit")
    headers = re.findall(r"^\s*Job:\s*(\S+)", trace, re.M)
    lines = [" ".join(s.split()) for s in trace.splitlines()
             if re.search(r"delete job request|Job sent signal|Job to be deleted at request", s, re.I)]
    check(headers == [jid] and len(lines) == 3, "Ambiguous tracejob history")
    expected = ("delete job request received", "Job sent signal TermJob on delete",
                "Job to be deleted at request of " + who[1])
    times = []
    for line, message in zip(lines, expected):
        check(line[19:] == " S " + message, "Unconfirmed root TermJob")
        times.append(datetime.strptime(line[:19], "%m/%d/%Y %H:%M:%S").replace(tzinfo=JST))
    check(times[0] <= times[1] <= times[2] and (times[2]-times[0]).total_seconds() <= 1,
          "Ambiguous root TermJob timing")
    return times[1], lines


def verify_cause(reason, identity, killed, events, outcome, result, digest):
    check(outcome["rc"] == 1 and outcome["signals"] in ([15], [15, 15])
          and result["identity"] == identity and len(events) >= 2, "Missing matching SIGTERM")
    start, err = events[-2:]
    check(not any(e["event"] in ("ERROR", "FAIL", "FAILED") or e.get("error") or e.get("error_type")
                  for e in events[:-1])
          and start["event"] == "START" and err["event"] == "ERROR"
          and start["stage"] == err["stage"] and start.get("step") == err.get("step")
          and (err["error_type"], err["error"]) == ("SystemExit", "1")
          and at(start["utc"]) < killed, "Unrelated training error")
    # MPI, worker and driver finish independently. PBS timestamps have one-second resolution.
    end = at(outcome["utc"])
    check(all(1 <= (t - killed).total_seconds() <= 30 for t in (end, at(err["utc"]))),
          "Unproven exit ordering")
    if reason == INTERRUPTED:
        check(result == dict(status="RUNNING", identity=identity, at_utc=result["at_utc"])
              and at(result["at_utc"]) <= at(start["utc"]) and outcome["result_sha"] == digest,
              "Unbound interrupted driver")
        return "DRIVER_INTERRUPTED"
    check(reason == SHUTDOWN and result["status"] == "FAIL"
          and result["error"] == "[Errno 32] Broken pipe", "Unexpected result")
    parts = result["traceback"].split(
        "\n\nDuring handling of the above exception, another exception occurred:\n\n")
    check(len(parts) == 2
          and dr.hand.vh.ray_exit_trace(dict(status="FAIL", error="1", traceback=parts[0]))
          and "ray.get(runner.run.remote(config))" in parts[0]
          and parts[1].startswith("Traceback (most recent call last):")
          and parts[1].count("Traceback (most recent call last):") == 1
          and all(x in parts[1] for x in ("ray.shutdown()", "in disconnect", "in print_worker_logs"))
          and parts[1].rstrip().endswith("BrokenPipeError: [Errno 32] Broken pipe")
          and all(line.startswith(" ") for part in parts for line in part.strip().splitlines()[1:-1]),
          "Not an isolated Ray shutdown pipe error")
    finish = at(result["at_utc"])
    check(1 <= (finish - killed).total_seconds() <= 30, "Unrelated driver failure")
    if outcome["result_sha"] != digest:
        # Only the reviewed A95 attempt has independent evidence of its late driver write.
        check(outcome["id"] == PRIOR["a"]
              and outcome["result_sha"] == "a3b849aea20048fa109272463bffdc00b7b7503a3da6d15983731379dafe2b50"
              and digest == "b7b109cc0240202e8a0c7772d6e14251a4668ca22c0075c496b60b5938c13bc1"
              and 0 < (finish - end).total_seconds() < 2, "Unbound late result")
    return "RAY_SHUTDOWN_PIPE"


def prove(a, rs, client):
    root, base = dr.ROOT/a, dr.BASE/a
    job = rs["job"]
    j = job["id"]
    state = read(base/"state.json")
    check(dr.allowed(a) and state.get("mode") == dr.MODE and not state.get("job")
          and rs["status"] == "BLOCKED" and rs["reason"] in (SHUTDOWN, INTERRUPTED)
          and rs["folder"] == job["folder"] and job["revision"] == TRAIN
          and job["dual_training"] and job["queue"] == "reserved" and job["arm"] == a
          and not any(active(root/k) for k in dr.LEASES), "Not an idle two-node arm")
    f = dr.pw.bound(a, job)
    req = dr.hand._request(root, job, f)
    row = client.observe(job)
    check(row["job_state"] == "F" and dr.pbs.nodes_for(row) == 2 and req
          and dr.dual_retry.terminal(a, job, row, client=client) == rs["reason"],
          "Original classification changed")
    check(not any((f/k).exists() for k in ("worker_error.json","driver_done.json","revoked.json"))
          and all(read(f/f"{kind}_{n}.json")["status"] == "PASS"
                  for kind in ("cuda_runtime","gpu_node") for n in range(2)), "Worker failure")
    owner, grant, boot, outcome, result = [read(f/(k+".json")) for k in
                                          ("owner","grant","boot","outcome","result")]
    check(owner["id"] == boot["id"] == grant["id"] == outcome["id"] == j
          and owner["pid"] == boot["pid"] and owner["host"] == boot["host"]
          and grant["approval_sha"] == dr.pw.APPROVAL and grant["revision"] == TRAIN,
          "Unverified writer or grant")
    events = dr.hand.vh._phases(f)
    days = (now().astimezone(JST).date() - at(outcome["utc"]).astimezone(JST).date()).days + 1
    check(days in (1,2,3), "Outside trace window")
    trace = client.command(["tracejob","-n",str(days),j],timeout=100)
    killed, lines = delete_time(row,trace,j)
    finished = datetime.strptime(row["mtime"],"%a %b %d %H:%M:%S %Y").replace(tzinfo=JST)
    check(killed <= finished <= now() and (finished-killed).total_seconds() <= 600,
          "Ambiguous PBS completion")
    digest = sha(f/"result.json")
    kind = verify_cause(rs["reason"],req["identity"],killed,events,outcome,result,digest)
    done = max((e["step"] for e in events if e["stage"]=="student_weight_sync"
                and e["event"]=="FINISH"),default=req["start"])
    _ray._check_log(f/"pbs.log",req["start"],done)
    step = dr.pc.latest(a)
    check(step >= max(dr.route.TARGET[a],req["start"],state["last"]["checkpoint"])
          and not any(not (p/"mopd_complete.json").is_file()
                      for p in (root/"checkpoints").glob("global_step_*")), "Incomplete checkpoint")
    proof = dr.receipts.boundary(root,req,step)
    return dict(id=j, reason="EXTERNAL_ROOT", exit_status=271, checkpoint=step,
                sampler=proof["sampler"]["sha256"], utc=finished.astimezone(timezone.utc).isoformat(),
                jst=finished.isoformat(), evidence=kind, trace=lines, previous=rs["reason"],
                outcome_sha=sha(f/"outcome.json"), result_sha=digest, result_sha_at_exit=outcome["result_sha"],
                runtime=TRAIN, operator=REV)


def reconcile(a, rs, client, parent):
    if parent or rs["status"]!="BLOCKED" or rs.get("reason") not in (SHUTDOWN,INTERRUPTED):
        return HANDLE(a,rs,client,parent)
    proof = prove(a,rs,client)
    root = dr.ROOT/a
    with lock(root/dr.LEASES[0]), lock(root/dr.LEASES[1]):
        check(dr.allowed(a) and read(dr.BASE/a/"reserved.json")==rs
              and not read(dr.BASE/a/"state.json").get("job")
              and dr.pc.latest(a)==proof["checkpoint"], "Arm changed during proof")
        path = Path(rs["folder"])/"terminal.json"
        if not path.exists():
            write(path,proof)
        check(read(path)==proof, "Existing terminal evidence differs")
        event(dr.JOURNAL,"ROOT_EXIT_RECONCILED",arm=a,terminal=proof)
        return dict(status="PAUSED",last=proof)


def check_peer(rs):
    """Only an already executing Direct A or an inactive cooldown may overlap rotation."""
    a = "a"
    root = dr.ROOT / a
    check(dr.allowed(a) and not read(dr.BASE/a/"state.json").get("job"), "A route changed")
    leased = [active(root/k) for k in dr.LEASES]
    if rs["status"] == "PAUSED" and not rs.get("job"):
        last = rs["last"]
        check(last["reason"] == "EXTERNAL_ROOT" and not any(leased) and not rs.get("folder")
              and 0 <= (now()-at(last["utc"])).total_seconds() < dr.DELAY-180, "A retry imminent")
        return
    check(rs["status"] in ("TRAINING","GRANTED") and all(leased), "A not past startup")
    job = rs["job"]
    f = dr.pw.bound(a,job)
    req = dr.hand._request(root,job,f)
    check(job["id"] == "3293762.pbs1" and job["revision"] == TRAIN and job["dual_training"]
          and job["queue"] == "reserved" and req["root"] == str(root)
          and read(f/"grant.json")["id"] == read(f/"owner.json")["id"] == job["id"]
          and read(f/"result.json")["status"] == "RUNNING" and dr.hand.vh._phases(f)
          and not (f/"outcome.json").exists(), "A worker identity or launch phase changed")


def precheck():
    check(not dr.pc.stopped() and read(dr.STOP)==dr.POLICY and dr.DELAY==1200,
          "Stopped or changed controller")
    rs=read(dr.BASE/"b"/"reserved.json")
    check(rs["job"]["id"] == BLOCKED_B and rs["reason"] == INTERRUPTED, "B changed")
    proof=prove("b",rs,PBS(dr.BASE/"observation.jsonl"))
    print("PROVED",proof,flush=True)
    check(proof["id"]==BLOCKED_B and proof["checkpoint"]==80 and proof["evidence"]=="DRIVER_INTERRUPTED",
          "Unexpected B proof")
    check_peer(read(dr.BASE/"a"/"reserved.json"))
    for k in ("supervisor","heartbeat"):
        h=read(dr.BASE/(k+".json"))
        check(h["revision"]==TRAIN and h["handoff_revision"]==PREVIOUS_OPERATOR
              and h["signal_operator_sha"]==PREVIOUS_SHA and h["mode"]==dr.MODE
              and h["reserved_root_retry_seconds"]==1200 and dr.hand.vh._fresh(h,180),
              "Unexpected previous operator")
    check(read(dr.BASE/"b"/"reserved.json")==rs and not dr.pc.stopped()
          and all(active(dr.BASE/k) for k in ("supervisor.lock","watch.lock")),
          "Operator or B changed")


def upgrade():
    # The previous watch holds watch.lock for its lifetime. Only its own loop fence
    # is used. Active training checks the per-arm run directory, never this marker.
    stop=dr.EXEC/"STOP"
    with lock(dr.BASE/"dual_switch.lock"):
        precheck()
        token=dict(operator=REV,nonce=uuid.uuid4().hex,**stamp())
        with stop.open("x") as file:
            json.dump(token,file)
        event(dr.JOURNAL,"SIGNAL_OPERATOR_DRAIN",operator=REV,prior=PREVIOUS_OPERATOR,job=BLOCKED_B)
        deadline=time.monotonic()+210
        while any(active(dr.BASE/k) for k in ("supervisor.lock","watch.lock")):
            check(time.monotonic()<deadline, "Previous operator still running")
            time.sleep(2)
        check(read(stop)==token and read(dr.STOP)==dr.POLICY and not (dr.BASE/"STOP").exists(),
              "Operator fence changed")
        stop.rename(dr.EXEC/("drained_"+token["nonce"]+".json"))
        # The normal watch loop re-proves B under watch.lock before writing.
        child=dr.spawn("supervise")
        print("SIGNAL_OPERATOR",REV,child.pid,stamp(),flush=True)


def inspect():
    client = PBS(dr.BASE/"observation.jsonl")
    check(read(dr.STOP)==dr.POLICY and not dr.pc.stopped(), "Control changed")
    names = {f"0390_di_{a}{suffix}" for a in "ab" for suffix in ("2r","3r","3")}
    check(not any(r["Job_Name"] in names and r["job_state"] not in dr.pbs.TERMINAL
                  for r in client.live().values()),"Active formal tickets")
    for a in "ab":
        rs=read(dr.BASE/a/"reserved.json")
        check(rs["job"]["id"] == PRIOR[a], "Attempt changed")
        print("PROVED",a,prove(a,rs,client),flush=True)


def install():
    # Cooperative shutdown using only the idle execution's own private stop marker.
    stop=dr.EXEC/"STOP"
    with lock(dr.BASE/"dual_switch.lock"):
        inspect()
        for k in ("supervisor","heartbeat"):
            h=read(dr.BASE/(k+".json"))
            check(h["revision"]==TRAIN and h["handoff_revision"]==TRAIN and h["mode"]==dr.MODE
                  and dr.hand.vh._fresh(h,180), "Unrecognized live operator")
        locks=[dr.BASE/k for k in ("supervisor.lock","watch.lock")]
        check(all(active(p) for p in locks) and not dr.pc.stopped(), "Controller not ready")
        token=dict(operator=REV,nonce=uuid.uuid4().hex,**stamp())
        with stop.open("x") as file:
            json.dump(token,file)
        event(dr.JOURNAL,"IDLE_OPERATOR_DRAIN",operator=REV,prior=TRAIN)
        deadline=time.monotonic()+100
        while any(active(p) for p in locks):
            check(time.monotonic()<deadline, "Prior operator still running")
            time.sleep(2)
        check(read(stop)==token and read(dr.STOP)==dr.POLICY and not (dr.BASE/"STOP").exists(),
              "Operator fence changed")
        check(all(read(dr.BASE/a/"reserved.json")["status"]=="BLOCKED"
                  and not any(active(dr.ROOT/a/k) for k in dr.LEASES) for a in "ab"),"Writer changed")
        stop.rename(dr.EXEC/("drained_"+token["nonce"]+".json"))
        child=dr.spawn("supervise")
        print("DUAL_SIGNAL_OPERATOR",REV,child.pid,stamp(),flush=True)


if __name__=="__main__":
    role, digest = sys.argv[-1],sys.argv[-2]
    check(Path.cwd()==dr.pc.cw.RELEASE and dr.REV==TRAIN and OP==digest and re.fullmatch("[a-f0-9]{40}",REV)
          and FILE==dr.EXEC/"operators"/REV/"direct_dual_signal.py" and read(dr.STOP)==dr.POLICY,
          "Wrong release, operator or previous-controller fence")
    dr.ARGS=[sys.executable,"-B","-E","-s","-u",str(FILE),OP]
    if role=="precheck":
        precheck()
    elif role=="upgrade":
        upgrade()
    elif role=="inspect":
        inspect()
    elif role=="install":
        install()
    elif role in ("supervise","watch"):
        check(not dr.pc.stopped(), "Operator stopped")
        socket_exit._delete_time=delete_time
        dr.handle=reconcile
        dr.metadata=lambda:dict(META(),handoff_revision=REV,signal_operator_sha=OP)
        (dr.supervise if role=="supervise" else dr.watch)()
    else:
        raise ValueError("Unknown role")
