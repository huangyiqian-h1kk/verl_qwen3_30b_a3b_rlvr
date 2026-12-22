"""Recognize only the post-deletion Ray socket failure seen on B/3275684.

Called under the campaign watch lock before the regular priority tick. Never
submit, cancel, issue a grant, change a checkpoint or modify failure evidence.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

from d3_mopd.pbs import check, lock, read, sha, stamp, write

_CONFLICT = "Conflicting Reserved phase failure"
_RAY_WARNING = '/ray/_private/worker.py:2051: FutureWarning: Tip: In future versions of Ray, Ray will no longer override accelerator visible devices env var if num_gpus=0 or num_gpus=None (default). To enable this behavior and turn off this error message, set RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0'
_JST = timezone(timedelta(hours=9))
_RPC = re.compile(
    r"ray\.exceptions\.ActorUnavailableError: The actor [0-9a-f]{32} is unavailable: "
    r"The actor is temporarily unavailable: RpcError: RPC error: (?:Socket closed|Cancelling all calls) rpc_code: 14\. "
    r"The task may or may not have been executed on the actor\."
)
_BAD_LOG = re.compile(r"\b(?:ERROR|FATAL|Traceback|Exception|OOM|SIGSEGV|SIGABRT)\b|"
                      r"\w+(?:Error|Exception):|out of memory|segmentation fault|CUDA error|"
                      r"assertion failed|NCCL WARN|killed with", re.I)


def _time(value):
    at = datetime.fromisoformat(value)
    check(at.utcoffset() is not None, "Ambiguous clock")
    return at


def _ray_error(events):
    check(len(events) >= 2 and [e for e in events if e["event"] == "ERROR"] == [events[-1]]
          and not any(e.get("error") or e.get("error_type") or e["event"] in ("FAIL", "FAILED")
                      for e in events[:-1]), "Multiple or nonterminal phase failures")
    start, err = events[-2:]
    check(start["event"] == "START" and err["event"] == "ERROR"
          and start["stage"] == err["stage"] == "validation_generation"
          and err["error_type"] == "RayTaskError(ActorUnavailableError)", "Wrong Ray phase or error")
    lines = re.sub(r"\x1b\[\d+m", "", err["error"]).splitlines()
    check(len(lines) >= 3 and lines[0].startswith("ray::PhasedAgentLoopWorker.generate_sequences() (pid=")
          and all(s.startswith("  ") for s in lines[1:-1])
          and not _BAD_LOG.search("\n".join(lines[:-1]))
          and any("/rollout/llm_server.py" in s and "in generate" in s for s in lines)
          and any("await server.generate.remote(" in s for s in lines)
          and _RPC.fullmatch(lines[-1]), "Not the isolated ActorUnavailable RPC closure")
    return start, err


def _delete_time(row, trace, jid):
    who = re.fullmatch(r"(?:Job run at .+ and )?terminated by (root@login\d+)",
                       " ".join(row.get("comment", "").split()))
    check(row["job_state"] == "F" and str(row["Exit_status"]) == "271" and who,
          "No attributed Reserved root exit")
    headers = re.findall(r"^\s*Job:\s*(\S+)", trace, re.M)
    lines = [" ".join(s.split()) for s in trace.splitlines()
             if re.search(r"delete job request|Job sent signal|Job to be deleted at request", s, re.I)]
    check(headers in ([], [jid]) and len(lines) == 3, "Ambiguous tracejob history")
    at = lines[0][:19]
    check(lines == [at + " S " + text for text in (
        "delete job request received", "Job sent signal TermJob on delete",
        "Job to be deleted at request of " + who[1])], "Unconfirmed root TermJob")
    return datetime.strptime(at, "%m/%d/%Y %H:%M:%S").replace(tzinfo=_JST), lines


def _evidence(pc, root, f, job, req, row, trace):
    j, step, identity = job["id"], req["start"], req["identity"]
    result, outcome = read(f / "result.json"), read(f / "outcome.json")
    owner, boot, grant = (read(f / name) for name in ("owner.json", "boot.json", "grant.json"))
    check(grant["approval_sha"] == pc.APPROVAL and grant["revision"] == pc.REV
          and owner["id"] == boot["id"] == outcome["id"] == j
          and boot["host"] == owner["host"] and boot["pid"] == owner["pid"]
          and outcome["signals"] == [15] and outcome["rc"] == 1
          and outcome["result_sha"] == sha(f / "result.json")
          and result == dict(identity=identity, status="RUNNING", at_utc=result["at_utc"])
          and pc.hand.vh.classify(dict(job, request_sha=sha(f / "request.json")), row, req)
          == "EXTERNAL_ROOT", "Conflicting outcome, owner or signal")
    resume, curriculum, sync = (read(f / name) for name in (
        "resume.json", "curriculum_resume.json", f"sync_{step}.json"))
    proof = pc.receipts.boundary(root, read(root / "plan.json"), step)
    check(resume["step"] == curriculum["step"] == sync["step"] == step == pc.latest(job["arm"])
          and resume["identity"] == curriculum["identity"] == sync["identity"] == identity
          and resume["checkpoint"] == str(root / "checkpoints" / f"global_step_{step}")
          and resume["model_optimizer_scheduler_rng_and_loader"] is True
          and curriculum["sampler"] == proof["sampler"]["sha256"] and sync["status"] == "PASS"
          and sync["replicas"] == 2 * req["nodes"], "Unverified resume or stale checkpoint")
    for rank in range(req["nodes"]):
        for kind in ("gpu_node", "cuda_runtime"):
            probe = read(f / f"{kind}_{rank}.json")
            check(probe and probe["status"] == "PASS" and probe["identity"] == (req["manifest_id"] if kind=="gpu_node" else identity),
                  "Unverified or failed node preflight")
    start, err = _ray_error(pc.hand.vh._phases(f))
    killed, lines = _delete_time(row, trace, j)
    error, end = _time(err["utc"]), _time(outcome["utc"])
    # PBS timestamps have one-second resolution. The same second proves no ordering.
    check(_time(boot["utc"]) <= _time(result["at_utc"]) <= _time(sync["at_utc"])
          <= _time(start["utc"]) < killed
          and 1 <= (error - killed).total_seconds() <= 15 and 0 <= (end - error).total_seconds() <= 30,
          "Root termination did not unambiguously precede the socket error")
    with (f / "pbs.log").open() as stream:
        for line in stream:
            if _BAD_LOG.search(line):
                clean = re.sub(r"\x1b\[[0-9;]*m", "", line).rstrip()
                if clean.endswith(_RAY_WARNING) and len(_BAD_LOG.findall(clean)) == 1:
                    continue
                check("WARNING:" in line and "flash_attn.cute (FlashAttention-4)" in line
                      and re.sub(r" \[repeated \d+x across cluster\]$", "", clean).endswith("Cause: AttributeError: module 'cutlass.cute.core' "
                                                "has no attribute 'ThrMma'")
                      and len(_BAD_LOG.findall(line)) == 1, "Independent failure in PBS output")
    return lines, err


def reconcile(pc, a, client):
    """Return True only on an audited handoff. Any missing proof leaves both ledgers blocked."""
    check(a in ("a", "b"), "Unexpected Direct arm")
    base, root = pc.BASE / a, pc.ROOT / a
    st, rs = read(base / "state.json", {}), read(base / "reserved.json", {})
    if (st.get("status") != "BLOCKED" or rs.get("status") != "BLOCKED"
            or (rs.get("handoff") or {}).get("reason") != _CONFLICT):
        return False
    job, spot, step = rs["job"], st["job"], rs["start"]
    if getattr(pc, "PRIOR", None) and job["revision"] == pc.PRIOR:
        pc = pc.previous()
    pw, hand = pc.pw, pc.hand
    expected = dict(decision="BLOCKED", reason=_CONFLICT, checkpoint=step)
    check(rs["handoff"] == expected and st["reason"] == str(expected)
          and rs["pbs"] == "F" and st["pbs"] == "Q" and rs["folder"] == job["folder"]
          and rs.get("update") is None and job["arm"] == spot["arm"] == a
          and job["revision"] == pc.REV and job["id"] != spot["id"]
          and type(rs.get("consecutive", 0)) is int and rs.get("consecutive", 0) >= 0
          and step >= max(st["retired"]["checkpoint"], (st.get("last") or {}).get("checkpoint", 0),
                          (rs.get("last") or {}).get("checkpoint", 0)), "Conflicting handoff state")
    with lock(pc.BASE / "launch.lock"), lock(base / "retirement.lock"), \
            lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
        f, sf = pw.bound(a, job), pw.bound(a, spot)
        check(f == hand._slot(root, job, "reserved") and sf == hand._slot(root, spot, "spot")
              and f != sf, "Unbound attempts")
        record = base / ("socket_reconcile_" + job["id"] + ".json")
        files = [base / "state.json", base / "reserved.json", root / "plan.json",
                 *(f / p for p in ("request.json", "grant.json", "owner.json", "boot.json",
                                   "resume.json", "curriculum_resume.json", f"sync_{step}.json",
                                   "outcome.json", "result.json", "phase_events.jsonl", "pbs.log"))]
        files.extend(f.glob("gpu_node_*.json"))
        files.extend(f.glob("cuda_runtime_*.json"))
        digests = {p: sha(p) for p in files}

        def unchanged():
            check(not pc.stopped() and pw.authorized(a) and pw.original().allowed(a)
                  and hand._fenced(root, base) and read(base / "state.json") == st
                  and read(base / "reserved.json") == rs and not record.exists()
                  and not hand.retirement_path(base, job).exists() and not any(f.glob("update_*.json"))
                  and not any((f / p).exists() for p in ("worker_error.json", "terminal.json",
                                                          "driver_done.json", "revoked.json"))
                  and not any((sf / p).exists() for p in ("grant.json", "boot.json", "owner.json",
                      "worker_error.json", "revoked.json", "training_binding.json", "result.json", "outcome.json"))
                  and all(not p.is_symlink() and sha(p) == digest for p, digest in digests.items()),
                  "Changed or conflicting evidence")

        unchanged()
        req = hand._request(root, job, f)
        check(req and req["start"] == step, "Wrong Reserved grant")
        row = client.observe(job)
        trace = client.command(["tracejob", "-n", "1", job["id"]])
        lines, err = _evidence(pc, root, f, job, req, row, trace)
        check(client.observe(spot)["job_state"] == "Q" and pc.latest(a) == step
              and pw.bound(a, job) == f and pw.bound(a, spot) == sf, "SPOT or checkpoint changed")
        unchanged()
        terminal = dict(decision="READY", reason="EXTERNAL_ROOT", checkpoint=step, exit_status=271,
                        id=job["id"], start=step, revision=pc.REV, **stamp())
        paused = dict(status="PAUSED", last=terminal, consecutive=rs.get("consecutive", 0) + 1)
        standby = dict(st, status="STANDBY")
        standby.pop("reason")
        write(record, dict(prior=[st, rs], after=[standby, paused], deletion=lines, error=err,
                           operator_sha=sha(Path(__file__)), digests={str(p): v for p, v in digests.items()},
                           pbs={k: row[k] for k in ("job_state", "Exit_status", "comment")}, **stamp()))
        write(f / "terminal.json", terminal)
        write(base / "reserved.json", paused)
        write(base / "state.json", standby)
        return True
