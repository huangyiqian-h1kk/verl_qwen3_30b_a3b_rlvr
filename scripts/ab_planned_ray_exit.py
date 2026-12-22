"""Check a planned writer handoff before the controller publishes BLOCKED.

A SPOT worker checks for BLOCKED every four seconds. All writer/grant changes
stay with the caller, which holds watch.lock and already called hand.advance.
This observer never invokes qdel or updates either queue ledger.
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

from d3_mopd import pbs
from d3_mopd.pbs import event, lock, read, sha

_RAY_WARNING = '/ray/_private/worker.py:2051: FutureWarning: Tip: In future versions of Ray, Ray will no longer override accelerator visible devices env var if num_gpus=0 or num_gpus=None (default). To enable this behavior and turn off this error message, set RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0'
_JST = timezone(timedelta(hours=9))
_RPC = re.compile(
    r"ray\.exceptions\.ActorUnavailableError: The actor [0-9a-f]{32} is unavailable: "
    r"The actor is temporarily unavailable: RpcError: RPC error: (?:Socket closed|Cancelling all calls) rpc_code: 14\. "
    r"The task may or may not have been executed on the actor\."
)
_BAD = re.compile(r"\b(?:ERROR|FATAL|Traceback|Exception|OOM|SIGSEGV|SIGABRT)\b|"
                  r"\w+(?:Error|Exception):|out of memory|segmentation fault|CUDA error|"
                  r"assertion failed|NCCL WARN|killed with", re.I)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _time(value):
    dt = datetime.fromisoformat(value)
    _need(dt.utcoffset() is not None, "ambiguous clock")
    return dt


def _qdel(base, jid):
    """Require the controller's own unique recorded successful qdel for this exact ID."""
    records = []
    with (base / "commands.jsonl").open() as stream:
        for line in stream:
            if jid in line and "qdel" in line:
                row = json.loads(line)
                if row.get("argv") == ["qdel", jid]:
                    records.append(row)
    _need(len(records) == 2, "ambiguous qdel history")
    start, end = records
    _need(start["event"] == "START" and end["event"] == "FINISH"
          and start["call"] and start["call"] == end["call"]
          and end["rc"] == 0 and not end.get("error"), "failed or unpaired qdel")
    return start, end


def _deletion(row, trace, jid):
    owner = re.fullmatch(rf"(?:Job run at .+ and )?terminated by ({re.escape(pbs.ACCOUNT)}@login\d+)",
                         " ".join(row.get("comment", "").split()))
    _need(row["job_state"] == "F" and str(row["Exit_status"]) == "271" and owner,
          "unexpected source termination")
    headers = re.findall(r"^\s*Job:\s*(\S+)", trace, re.M)
    lines = [" ".join(s.split()) for s in trace.splitlines()
             if re.search(r"delete job request|Job sent signal|Job to be deleted at request", s, re.I)]
    _need(headers in ([], [jid]) and len(lines) == 3, "ambiguous tracejob deletion")
    at = lines[0][:19]
    _need(lines == [at + " S " + text for text in (
        "delete job request received", "Job sent signal TermJob on delete",
        "Job to be deleted at request of " + owner[1])], "unconfirmed site termination")
    return datetime.strptime(at, "%m/%d/%Y %H:%M:%S").replace(tzinfo=_JST), lines


def _isolated_error(events, intent, start_step):
    _need(len(events) >= 2 and [e for e in events if e["event"] == "ERROR"] == [events[-1]]
          and not any(e.get("error") or e.get("error_type") or e["event"] in ("FAIL", "FAILED")
                      for e in events[:-1]), "another phase failure")
    start, err = events[-2:]
    _need(start["event"] == "START" and err["event"] == "ERROR"
          and start["stage"] == err["stage"] == intent["phase"] == "student_generation"
          and start["utc"] == intent["generation_utc"], "unrelated phase error")
    syncs = [e["step"] for e in events if (e["stage"], e["event"]) == ("student_weight_sync", "FINISH")]
    _need(syncs == list(range(start_step, intent["completed"] + 1)), "unverified weight publication")
    # An interrupted asyncio generation may record only cancellation. This
    # identifies the phase signature; _verify still requires positive evidence
    # of the controller's own qdel, PBS attribution, timing and a clean log.
    if err["error_type"] == "CancelledError" and err["error"] == "":
        return err
    _need(err["error_type"] == "RayTaskError(ActorUnavailableError)", "unrelated phase error")
    lines = _ANSI.sub("", err["error"]).splitlines()
    _need(len(lines) >= 3 and lines[0].startswith("ray::PhasedAgentLoopWorker.generate_sequences() (pid=")
          and all(s.startswith("  ") for s in lines[1:-1])
          and not _BAD.search("\n".join(lines[:-1]))
          and any("/rollout/llm_server.py" in s and "in generate" in s for s in lines)
          and any("await server.generate.remote(" in s for s in lines)
          and _RPC.fullmatch(lines[-1]), "unrecognized or chained Ray failure")
    return err


_ALLOCATOR = re.compile(
    r"(?P<worker>\(RewardWorker pid=\d+, ip=[0-9.]+\)) \[rank\d+\]:"
    r"\[W(?P<at>\d{4} \d\d:\d\d:\d\d)\.\d+ CUDACachingAllocator\.cpp:\d+\] "
    r"memory allocation failed with OOM on device \d+ while trying to allocate \d+ bytes "
    r"\(free: \d+, total: \d+\)\."
)


def _check_log(path, first, done):
    # The allocator may warn and recover inside one reward backward. Require
    # both a completion from that same worker and a later verified update.
    pending = {}
    recovered = []
    with path.open() as stream:
        for line in stream:
            if pending and "[direct] reward_macro " in line:
                clean = _ANSI.sub("", line).rstrip()
                for worker in tuple(pending):
                    if re.fullmatch(re.escape(worker) + r" \[direct\] reward_macro \d+\.\d+s allocated peak \d+\.\d+ GiB", clean):
                        recovered.extend(pending.pop(worker))
            if _BAD.search(line):
                clean = _ANSI.sub("", line).rstrip()
                if clean.endswith(_RAY_WARNING) and len(_BAD.findall(clean)) == 1:
                    continue
                alloc = _ALLOCATOR.fullmatch(clean)
                if alloc:
                    pending.setdefault(alloc["worker"], []).append(alloc["at"])
                    continue
                _need("WARNING:" in clean and "flash_attn.cute (FlashAttention-4)" in clean
                      and len(_BAD.findall(clean)) == 1
                      and re.search(r"Cause: AttributeError: module 'cutlass\.cute\.core' has no attribute "
                                    r"'ThrMma'(?: \[repeated \d+x across cluster\])?$", clean),
                      "independent failure in PBS log")
    _need(not pending, "unresolved reward allocation failure")
    if recovered:
        _need(done > first, "no completed update after allocator warning")
        f = path.parent
        start = _time(read(f / f"sync_{first}.json")["at_utc"]).astimezone(_JST)
        updated = _time(read(f / f"update_{done}.json")["at_utc"]).astimezone(_JST)
        synced = _time(read(f / f"sync_{done}.json")["at_utc"]).astimezone(_JST)
        for at in recovered:
            warned = datetime.strptime(str(updated.year) + at, "%Y%m%d %H:%M:%S").replace(tzinfo=_JST)
            _need(start <= warned and warned + timedelta(seconds=1) <= updated <= synced,
                  "no later published update after allocator warning")
    return recovered


def _verify(pc, a, job, successor, f, req, intent, row, trace):
    hand, root, jid = pc.hand, pc.ROOT / a, job["id"]
    ident, first = req["identity"], req["start"]
    ckpt, done = intent["checkpoint"], intent["completed"]
    _need(intent["mode"] == "writer" and intent["successor"] == successor["id"]
          and intent["id"] == jid and intent["folder"] == str(f)
          and intent["script_sha"] == job["script_sha"] and intent["request_sha"] == sha(f / "request.json")
          and first <= done < 200 and ckpt == max(first, done // 5 * 5) == pc.latest(a)
          and intent["next_save"] == (done // 5 + 1) * 5 and intent["next_save"] - done > 2,
          "intent does not match the writer, successor or recovery point")
    boot, grant, owner, result, outcome = (read(f / (name + ".json"))
                                          for name in ("boot", "grant", "owner", "result", "outcome"))
    _need(boot["id"] == owner["id"] == grant["id"] == outcome["id"] == jid
          and boot["host"] == owner["host"] and boot["pid"] == owner["pid"]
          and grant["revision"] == pc.REV and grant["approval_sha"] == pc.APPROVAL
          and outcome["signals"] == [15] and outcome["rc"] == 1
          and outcome["result_sha"] == sha(f / "result.json")
          and result == dict(status="RUNNING", identity=ident, at_utc=result["at_utc"])
          and hand.vh.classify(dict(job, request_sha=intent["request_sha"]), row, req) == "UNCLASSIFIED",
          "conflicting signal, writer or outcome")
    for i in range(req["nodes"]):
        for kind in ("gpu_node", "cuda_runtime"):
            probe = read(f / f"{kind}_{i}.json")
            _need(probe and probe["status"] == "PASS" and probe["identity"] == (req["manifest_id"] if kind=="gpu_node" else ident), "unverified GPU probe")
    resume, curriculum, sync = (read(f / name) for name in (
        "resume.json", "curriculum_resume.json", f"sync_{done}.json"))
    val = read(root / "validation" / f"step_{done // 10 * 10}.json")
    _need(resume["identity"] == curriculum["identity"] == sync["identity"] == val["identity"] == ident
          and resume["step"] == curriculum["step"] == first
          and resume["checkpoint"] == str(root / "checkpoints" / f"global_step_{first}")
          and resume["model_optimizer_scheduler_rng_and_loader"] is True
          and sync["step"] == done and sync["status"] == "PASS" and sync["replicas"] == 2 * req["nodes"]
          and val["step"] == done // 10 * 10 and val["status"] == "PASS"
          and val["arm"] == "direct_" + a and val["split"] == "validation", "unbound progress")
    if first == ckpt:
        proof = pc.receipts.boundary(root, read(root / "plan.json"), first)
        _need(curriculum["sampler"] == proof["sampler"]["sha256"], "resume sampler changed")
    _need({p.name for p in f.glob("update_*.json")} == {f"update_{s}.json" for s in range(first+1, done+1)},
          "inconsistent updates")
    for step in range(first + 1, done + 1):
        update = read(f / f"update_{step}.json")
        _need(update["step"] == step and update["identity"] == ident
              and update["verifier"]["status"] == update["direct"]["status"] == "PASS"
              and update["optimizer_updates_per_rollout_batch"] == 1, "conflicting update")
    err = _isolated_error(hand.vh._phases(f), intent, first)
    issued, finished = _qdel(pc.BASE, jid)
    killed, lines = _deletion(row, trace, jid)
    began, ended = _time(issued["utc"]), _time(finished["utc"])
    error, closed = _time(err["utc"]), _time(outcome["utc"])
    # tracejob truncates timestamps to seconds. Refuse same-second causal ambiguity.
    _need(_time(boot["utc"]) <= _time(result["at_utc"]) <= _time(sync["at_utc"])
          <= _time(intent["generation_utc"]) < _time(intent["utc"]) <= began <= ended
          and began < killed + timedelta(seconds=1) and ended >= killed
          and 1 <= (error - killed).total_seconds() <= 15 and 0 <= (closed - error).total_seconds() <= 30,
          "unproven qdel-to-generation-error ordering")
    recovered = _check_log(f / "pbs.log", first, done)
    return dict(deletion=lines, qdel_call=issued["call"], phase_error_utc=err["utc"],
                phase_error_type=err["error_type"], recovered_allocator_warnings=recovered)


def reconcile_handoff(pc, a, rs, client, successor):
    """Return an advance-style decision. Never authorize a grant directly."""
    checkpoint, source, target = 0, None, None
    try:
        _need(a in ("a", "b") and successor, "no active Direct SPOT successor")
        job, base, root = rs["job"], pc.BASE / a, pc.ROOT / a
        source, target = job["id"], successor["id"]
        _need(job["arm"] == successor["arm"] == a and job["revision"] == pc.REV
              and job["queue"] == "reserved" and successor["queue"] == "spot" and source != target,
              "wrong campaign or queue")
        with lock(base / "retirement.lock"), lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
            hand, pw = pc.hand, pc.pw
            path = hand.retirement_path(base, job)
            intent = read(path)
            f, sf = pw.bound(a, job), pw.bound(a, successor)
            state, reserved = read(base / "state.json"), read(base / "reserved.json")
            _need(intent and reserved["job"] == job and state["job"] == successor
                  and state["status"] == "STANDBY" and reserved["status"] == "YIELDING"
                  and reserved["folder"] == str(f) and hand._slot(root, job, "reserved") == f
                  and hand._slot(root, successor, "spot") == sf and f != sf, "wrong live handoff")
            req = hand._request(root, job, f)
            _need(req and req["nodes"] in (2, 3) and (req["nodes"] == 3 or a == "a"),
                  "unverified training request")
            files = [path, root / "plan.json", base / "state.json", base / "reserved.json",
                     root / "validation" / f"step_{intent['completed'] // 10 * 10}.json",
                     *(f / name for name in ("boot.json", "request.json", "grant.json", "owner.json",
                         "resume.json", "curriculum_resume.json", "result.json", "outcome.json",
                         "phase_events.jsonl", "pbs.log"))]
            for pattern in ("gpu_node_*.json", "cuda_runtime_*.json", "sync_*.json", "update_*.json"):
                files.extend(f.glob(pattern))
            digests = {p: sha(p) for p in files}
            checkpoint = pc.latest(a)

            def unchanged():
                _need(not pc.stopped() and pw.authorized(a) and pw.original().allowed(a)
                      and hand._fenced(root, base) and state == read(base / "state.json")
                      and reserved == read(base / "reserved.json") and req == hand._request(root, job, f)
                      and intent == read(path) and pw.bound(a, job) == f and pw.bound(a, successor) == sf
                      and pc.latest(a) == checkpoint and hand._standby(root, successor)
                      and not any((f / name).exists() for name in (
                          "terminal.json", "worker_error.json", "driver_done.json", "revoked.json"))
                      and not any((sf / name).exists() for name in (
                          "grant.json", "request.json", "training_request.json", "training_binding.json",
                          "owner.json", "standby_exit.json", "outcome.json", "worker_error.json", "result.json"))
                      and all(not p.is_symlink() and sha(p) == digest for p, digest in digests.items()),
                      "changed proof or unavailable standby")

            unchanged()
            row = client.observe(job)
            trace = client.command(["tracejob", "-n", "1", source])
            evidence = _verify(pc, a, job, successor, f, req, intent, row, trace)
            _need(client.observe(successor)["job_state"] == "R", "SPOT no longer running")
            unchanged()
            answer = dict(decision="READY", reason="retired_for_spot", checkpoint=checkpoint, exit_status=271)
            event(base / "priority_handoff.jsonl", "PRIORITY_HANDOFF", source=source, successor=target,
                  evidence=evidence, digests={str(p): digest for p, digest in digests.items()}, **answer)
            return answer
    except (BlockingIOError, pbs.Unknown) as exc:
        return dict(decision="WAIT", reason="planned handoff observation: " + str(exc), checkpoint=checkpoint)
    except Exception as exc:
        return dict(decision="BLOCKED", reason="unverified planned handoff: " + str(exc), checkpoint=checkpoint)
