"""Run the 9a9c311 Direct watcher with time-bound evidence for interrupted Ray shutdowns.

Only the original watcher handles grants and qsub. The overlay resolves four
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
PREVIOUS_OPERATOR = "71b1b265d1a11403c62881166970e7bac3aea0d8"
PREVIOUS_SHA = "b8ca26914f8115b70ca7e62727fafafc73c2486e096c3424ad3137a6da0998c6"
BLOCKED_A = "3303056.pbs1"
PRIOR = {"a": "3282195.pbs1", "b": "3285012.pbs1"}
SHUTDOWN = "BLOCKED: Unverified or conflicting exit: FAIL_application_failure_not_ray_signal_exit"
INTERRUPTED = "BLOCKED: Unverified SystemExit(1)"
ACQUIRE = "BLOCKED: unrecognized or chained Ray failure"
UPDATE_RPC = "BLOCKED: Independent phase failure: ActorUnavailableError"
CAUSES = (SHUTDOWN, INTERRUPTED, ACQUIRE, UPDATE_RPC)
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


def check_acquire(events, first):
    """Allow only the interrupted load-balancer RPC in this rollout implementation."""
    lines = _ray._ANSI.sub("", events[-1]["error"]).splitlines()
    syncs = [e["step"] for e in events if (e["stage"], e["event"]) == ("student_weight_sync", "FINISH")]
    check(first is not None and syncs and syncs == list(range(first, syncs[-1]+1)),
          "Unverified sync history before generation")
    check(len(lines) >= 8 and lines[0].startswith("ray::PhasedAgentLoopWorker.generate_sequences() (pid=")
          and all(line.startswith("  ") for line in lines[1:-1])
          and not _ray._BAD.search("\n".join(lines[:-1]))
          and re.fullmatch(r'  File "[^"]+/verl/workers/rollout/llm_server.py", line \d+, in generate', lines[-7])
          and lines[-6].strip() == "server_id, server = await self._acquire_server("
          and re.fullmatch(r" +\^+", lines[-5])
          and lines[-4] == f'  File "{dr.pc.cw.RELEASE}/direct_verl/scale_topology.py", line 249, in _acquire_server'
          and lines[-3].strip() == "rank, handle = await self._load_balancer.acquire.remote("
          and re.fullmatch(r" +\^+", lines[-2]) and _ray._RPC.fullmatch(lines[-1]),
          "Not an isolated Direct load-balancer disconnect")


def check_teacher_start(events):
    # The two-node bootstrap loads one teacher at a time, before any restore.
    expected = [(stage, event, domain) for domain in dr.receipts.DOMAINS
                for stage in ("teacher_init", "teacher_initial_sleep")
                for event in ("START", "FINISH")]
    prefix = [(e["stage"], e["event"], e.get("teacher")) for e in events[:-1]]
    check(len(prefix) % 4 == 1 and prefix == expected[:len(prefix)]
          and events[-1].get("teacher") == prefix[-1][2]
          and all(e.get("step") is None for e in events), "Unexpected teacher initialization trace")


def verify_cause(reason, identity, killed, events, outcome, result, digest, first=None):
    check(outcome["rc"] == 1 and outcome["signals"] in ([15], [15, 15])
          and result["identity"] == identity and len(events) >= 2, "Missing matching SIGTERM")
    start, err = events[-2:]
    check(not any(e["event"] in ("ERROR", "FAIL", "FAILED") or e.get("error") or e.get("error_type")
                  for e in events[:-1])
          and start["event"] == "START" and err["event"] == "ERROR"
          and start["stage"] == err["stage"] and start.get("step") == err.get("step")
          and at(start["utc"]) < killed, "Unrelated training error")
    # MPI, worker and driver finish independently. PBS timestamps have one-second resolution.
    end = at(outcome["utc"])
    check(all(1 <= (t - killed).total_seconds() <= 30 for t in (end, at(err["utc"]))),
          "Unproven exit ordering")
    if reason == UPDATE_RPC:
        # Ray can return the same direct RPC error during initialization and updates.
        # A missing worker by itself never establishes an administrative exit.
        syncs = [e["step"] for e in events if (e["stage"], e["event"]) == ("student_weight_sync", "FINISH")]
        check(err["stage"] in ("student_update", "teacher_init") and err["error_type"] == "ActorUnavailableError"
              and _ray._RPC.fullmatch("ray.exceptions.ActorUnavailableError: " + err["error"])
              and outcome["signals"] == [15] and 1 <= (at(err["utc"])-killed).total_seconds() <= 15
              and at(err["utc"]) <= end, "Unverified actor cancellation")
        if err["stage"] == "teacher_init":
            check_teacher_start(events)
        else:
            check(first is not None and syncs and first < err["step"] <= 200
                  and syncs == list(range(first, err["step"])), "Unexpected pre-update sync history")
    elif reason == ACQUIRE:
        check(err["stage"] == "student_generation" and err["error_type"] == "RayTaskError(ActorUnavailableError)"
              and outcome["signals"] == [15] and 1 <= (at(err["utc"])-killed).total_seconds() <= 15
              and at(err["utc"]) <= end, "Unverified generation cancellation")
        check_acquire(events, first)
    else:
        check((err["error_type"], err["error"]) == ("SystemExit", "1"), "Unrelated training error")
    if reason in (INTERRUPTED, ACQUIRE, UPDATE_RPC):
        check(result == dict(status="RUNNING", identity=identity, at_utc=result["at_utc"])
              and at(result["at_utc"]) <= at(start["utc"]) and outcome["result_sha"] == digest,
              "Unbound interrupted driver")
        if reason == UPDATE_RPC:
            return "RAY_TEACHER_INIT_CANCELLED" if err["stage"] == "teacher_init" else "RAY_UPDATE_CANCELLED"
        return "RAY_ACQUIRE_CANCELLED" if reason == ACQUIRE else "DRIVER_INTERRUPTED"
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


def verify_publication(folder, req, done, killed):
    """Recover only from complete saved state after a clean, ordered prefix."""
    first = req["start"]
    expected = {f"sync_{i}.json" for i in range(first, done + 1)}
    check({p.name for p in folder.glob("sync_*.json")} == expected
          and {p.name for p in folder.glob("update_*.json")} ==
          {f"update_{i}.json" for i in range(first+1, done+1)}, "Unconfirmed partial update")
    for i in range(first, done + 1):
        s = read(folder/f"sync_{i}.json")
        check(s["step"] == i and s["identity"] == req["identity"] and s["status"] == "PASS"
              and s["replicas"] == 4 and at(s["at_utc"]) < killed, "Unbound sync receipt")
        if i > first:
            u = read(folder/f"update_{i}.json")
            check(u["identity"] == req["identity"] and u["step"] == i
                  and u["optimizer_updates_per_rollout_batch"] == 1 and u["direct"]["status"] == "PASS"
                  and u["verifier"]["status"] == "PASS", "Incomplete prior update")


def prove(a, rs, client):
    root, base = dr.ROOT/a, dr.BASE/a
    job = rs["job"]
    j = job["id"]
    state = read(base/"state.json")
    check(dr.allowed(a) and state.get("mode") == dr.MODE and not state.get("job")
          and rs["status"] == "BLOCKED" and rs["reason"] in CAUSES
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
    kind = verify_cause(rs["reason"],req["identity"],killed,events,outcome,result,digest,req["start"])
    done = max((e["step"] for e in events if e["stage"]=="student_weight_sync"
                and e["event"]=="FINISH"),default=req["start"])
    _ray._check_log(f/"pbs.log",req["start"],done)
    step = dr.pc.latest(a)
    check(step >= max(dr.route.TARGET[a],req["start"],state["last"]["checkpoint"])
          and not any(not (p/"mopd_complete.json").is_file()
                      for p in (root/"checkpoints").glob("global_step_*")), "Incomplete checkpoint")
    if kind == "RAY_TEACHER_INIT_CANCELLED":
        check(at(outcome["utc"]) < finished and step == req["start"] == grant["start"]
              and not any((f/name).exists() for name in ("resume.json", "curriculum_resume.json"))
              and not any(f.glob("sync_*.json")) and not any(f.glob("update_*.json")),
              "Teacher startup conflicts with training evidence")
    if kind == "RAY_UPDATE_CANCELLED":
        check(at(outcome["utc"]) < finished and step <= done
              and done < req["limit"] and grant["start"] == req["start"], "Invalid update boundary")
        verify_publication(f, req, done, killed)
    proof = dr.receipts.boundary(root,req,step)
    return dict(id=j, reason="EXTERNAL_ROOT", exit_status=271, checkpoint=step,
                sampler=proof["sampler"]["sha256"], utc=finished.astimezone(timezone.utc).isoformat(),
                jst=finished.isoformat(), evidence=kind, trace=lines, previous=rs["reason"],
                outcome_sha=sha(f/"outcome.json"), result_sha=digest, result_sha_at_exit=outcome["result_sha"],
                runtime=TRAIN, operator=REV)


def reconcile(a, rs, client, parent):
    if parent or rs["status"]!="BLOCKED" or rs.get("reason") not in CAUSES:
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
    """Only an verified queued or running Direct B or an inactive cooldown may overlap rotation."""
    a = "b"
    root = dr.ROOT / a
    check(dr.allowed(a) and not read(dr.BASE/a/"state.json").get("job"), "B route changed")
    leased = [active(root/k) for k in dr.LEASES]
    if rs["status"] == "PAUSED" and not rs.get("job"):
        last = rs["last"]
        check(last["reason"] == "EXTERNAL_ROOT" and not any(leased) and not rs.get("folder")
              and 0 <= (now()-at(last["utc"])).total_seconds() < dr.DELAY-180, "B retry imminent")
        return
    if rs["status"] == "STANDBY" and rs.get("job"):
        job = rs["job"]
        check(rs.get("pbs") == "Q" and not any(leased) and job["arm"] == a
              and job["queue"] == "reserved" and job["name"] == "0390_di_b2r"
              and job["revision"] == TRAIN and job["dual_training"] and dr.pbs.ID.fullmatch(job["id"]),
              "Unexpected queued peer")
        f = dr.pw.bound(a,job)
        check(str(f) == rs["folder"] == job["folder"] and read(f/"submitted.json")["id"] == job["id"]
              and not any((f/name).exists() for name in ("grant.json","owner.json","boot.json",
                                                        "outcome.json","terminal.json","revoked.json")),
              "Queued peer already booting")
        return
    check(rs["status"] in ("TRAINING","GRANTED") and all(leased), "B not past startup")
    job = rs["job"]
    f = dr.pw.bound(a,job)
    req = dr.hand._request(root,job,f)
    check(job["arm"] == a and job["name"] == "0390_di_b2r" and dr.pbs.ID.fullmatch(job["id"]) and job["revision"] == TRAIN and job["dual_training"]
          and job["queue"] == "reserved" and req["root"] == str(root)
          and read(f/"grant.json")["id"] == read(f/"owner.json")["id"] == job["id"]
          and read(f/"result.json")["status"] == "RUNNING" and dr.hand.vh._phases(f)
          and not (f/"outcome.json").exists(), "B worker identity or launch phase changed")


def precheck():
    check(not dr.pc.stopped() and read(dr.STOP)==dr.POLICY and dr.DELAY==1200,
          "Stopped or changed controller")
    rs=read(dr.BASE/"a"/"reserved.json")
    check(rs["job"]["id"] == BLOCKED_A and rs["reason"] == UPDATE_RPC, "A changed")
    client=PBS(dr.BASE/"observation.jsonl")
    proof=prove("a",rs,client)
    print("PROVED",proof,flush=True)
    check(proof["id"]==BLOCKED_A and proof["checkpoint"]==95 and proof["evidence"]=="RAY_TEACHER_INIT_CANCELLED",
          "Unexpected A proof")
    peer=read(dr.BASE/"b"/"reserved.json")
    check_peer(peer)
    if peer["status"] == "STANDBY":
        row=client.observe(peer["job"])
        check(row["job_state"]=="Q" and dr.pbs.nodes_for(row)==2, "Peer no longer queued")
    check(not any(r["Job_Name"] in {"0390_di_a2r","0390_di_a3r","0390_di_a3"}
                  and r["job_state"] not in dr.pbs.TERMINAL for r in client.live().values()),
          "Unexpected live A ticket")
    prior=dr.EXEC/"operators"/PREVIOUS_OPERATOR
    check(sha(prior/"direct_dual_signal.py")==PREVIOUS_SHA and not (prior/"DRAIN").exists()
          and not (FILE.parent/"DRAIN").exists(), "Operator changed or draining")
    for k in ("supervisor","heartbeat"):
        h=read(dr.BASE/(k+".json"))
        check(h["revision"]==TRAIN and h["handoff_revision"]==PREVIOUS_OPERATOR
              and h["signal_operator_sha"]==PREVIOUS_SHA and h["mode"]==dr.MODE
              and h["reserved_root_retry_seconds"]==1200 and dr.hand.vh._fresh(h,180),
              "Unexpected previous operator")
    check(read(dr.BASE/"a"/"reserved.json")==rs and read(dr.BASE/"b"/"reserved.json")==peer
          and not dr.pc.stopped()
          and all(active(dr.BASE/k) for k in ("supervisor.lock","watch.lock")),
          "Operator or arms changed")


def upgrade():
    # Only the old operator sees its private DRAIN. No shared STOP or PBS mutation.
    prior=dr.EXEC/"operators"/PREVIOUS_OPERATOR
    drain=prior/"DRAIN"
    with lock(dr.BASE/"dual_switch.lock"):
        precheck()
        token=dict(operator=REV,nonce=uuid.uuid4().hex,**stamp())
        event(dr.JOURNAL,"SIGNAL_OPERATOR_DRAIN",operator=REV,prior=PREVIOUS_OPERATOR,job=BLOCKED_A)
        with drain.open("x") as file:
            json.dump(token,file)
        deadline=time.monotonic()+210
        while any(active(dr.BASE/k) for k in ("supervisor.lock","watch.lock")):
            check(time.monotonic()<deadline, "Previous operator still running")
            time.sleep(2)
        check(read(drain)==token and read(dr.STOP)==dr.POLICY and not dr.pc.stopped()
              and not (FILE.parent/"DRAIN").exists(), "Operator fence changed")
        # Keep the prior DRAIN as a fence. Only the new watch loop may reconcile A.
        child=dr.spawn("supervise")
        print("SIGNAL_OPERATOR",REV,child.pid,stamp(),flush=True)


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
    elif role in ("supervise","watch"):
        check(not dr.pc.stopped(), "Operator stopped")
        # Future upgrades can drain this operator without signalling queued workers.
        stopped = dr.pc.stopped
        dr.pc.stopped = lambda: stopped() or (FILE.parent/"DRAIN").exists()
        socket_exit._delete_time=delete_time
        dr.handle=reconcile
        dr.metadata=lambda:dict(META(),handoff_revision=REV,signal_operator_sha=OP)
        (dr.supervise if role=="supervise" else dr.watch)()
    else:
        raise ValueError("Unknown role")
