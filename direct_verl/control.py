"""Direct Influence PBS controller: isolated GPU diagnostic, A and B training.

The diagnostic never exports a model. Its checked, signed-influence scale
calibration and digest are the only run-specific inputs shared by both arms.
The training roots keep independent, native 0->4->8->200 trajectories.
"""
import argparse
import datetime as dt
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import uuid

from d3_mopd import pbs
from d3_mopd.guardian import wall_hours
from d3_mopd.pbs import check, event, lock, now, read, sha, stamp, write
# Reuse only the scheduler protocol and error policy. Never instantiate
# another experiment's runner or use its training or qualification state.
from d3_verl.control import (Guardian as _PBSProtocol, classify, peer_usage,
                             require_save_headroom as require_save_headroom, status as _pbs_status,
                             valid_start as _valid_training_start)
from . import JOINT_ARMS, PROBES, SCALE
from .three_binding import is_race
from .control_worker import (NAMES, RELEASE, ROUTES, SPOT_NAMES, THREE_HOURS, THREE_NAMES,
                             THREE_PREFIX, hours_for_arm, nodes_for_arm, render, three_spot, worker)

STAGES = {"qualify4": (0, 4), "qualify8": (4, 8), "train": (8, 200)}
NEXT = {"qualify4": "qualify8", "qualify8": "train"}
END = {"BLOCKED", "DONE"}


def _stopped(root):
    base = root.parent.parent if root.parent.name == "spot" else root.parent
    return ((root / "STOP").exists() or (root.parent / "STOP").exists()
            or (base / "STOP").exists()
            or (base.name == "repair_v1" and (base.parent / "STOP").exists()))


def status(root):
    return dict(_pbs_status(root), stopped=_stopped(root))


def _tau(result):
    value = result["tau"]
    check(type(value) in (int, float) and math.isfinite(value) and value > 0,
          "probe calibration must be positive and finite")
    return float(value)


def _proof(root, plan, plan_sha, stage, proof):
    folder = Path(proof["folder"])
    check(folder.resolve(strict=True).parent == root / "attempts"
          and read(folder / "terminal.json") == proof and proof["plan_sha"] == plan_sha
          and proof["reason"] == "PASS" and proof["stage"] == stage
          and sha(folder / "result.json") == proof["result_sha"], "damaged stage proof")
    job = proof["job"]
    check(job["folder"] == str(folder) and sha(folder / "request.json") == job["request_sha"]
          and sha(folder / "stage.pbs") == job["script_sha"]
          and read(folder / "submitted.json")["id"] == job["id"], "damaged job proof")
    req = read(folder / "request.json")
    check(all(req[k] == v for k, v in plan.items()) and req["stage"] == stage
          and req["plan_sha"] == plan_sha and req["folder"] == str(folder)
          and req["job_name"] == job["name"] and req["queue"] == job["queue"]
          and req["start"] == proof["start"] and req["limit"] == proof["limit"]
          and render(req) == (folder / "stage.pbs").read_text(), "foreign stage request")
    result = read(folder / "result.json")
    check(result["status"] == "PASS" and result["identity"] == plan["identity"]
          and result["step"] == req["limit"] and classify(job, proof["pbs"], req) == "PASS"
          and proof["pbs"]["job_state"] in pbs.TERMINAL, "unverified terminal evidence")
    return result


def probe_binding(probe_root):
    """Return only the accepted scale and hash, never a warm-up checkpoint."""
    root = Path(probe_root).resolve()
    if (root.parent / "flex_calibration.json").is_file():
        check(not root.parent.name.startswith(THREE_PREFIX), "three-node SPOT cannot import flex calibration")
        from .calibration import binding
        result = binding(root)
        check(result, "missing immutable calibration")
        return result
    plan = read(root / "plan.json")
    state = read(root / "guardian" / "state.json")
    check(plan["arm"] == "probe" and plan["probe_root"] == plan["root"] == str(root)
          and plan["release"] == str(RELEASE) and state and state["status"] == "DONE"
          and state["stage"] == "probe" and not state.get("job") and state["checkpoint"] == 0
          and state["identity"] == plan["identity"] and state["plan_sha"] == sha(root / "plan.json")
          and set(state["passed"]) == {"probe"}, "no verified GPU probe for this release")
    proof = state["passed"]["probe"]
    check(proof["start"] == 0 and proof["limit"] == 2, "wrong diagnostic stage")
    result = _proof(root, plan, state["plan_sha"], "probe", proof)
    if three_spot(plan):
        check(root.name == "probe" and proof["job"]["queue"] == "spot"
              and proof["job"]["name"] == THREE_NAMES["probe"]["probe"]
              and plan["revision"] == RELEASE.name and proof["checkpoint"] == 0,
              "unbound three-node SPOT calibration")
    return dict(tau=_tau(result), probe_result_sha=proof["result_sha"])


def valid_start(stage, step):
    if stage == "probe":
        return type(step) is int and step == 0
    return _valid_training_start(stage, step)


def _signal_exit(result):
    """Only the two documented Ray SIGTERM paths can explain a FAIL on yield."""
    from d4_mopd.job_exit import RAY_DRIVER_SIGTERM, ray_exit_trace
    from d4_mopd.job_exit_v2 import EXIT_SCHEMA
    details = result.get("exit_details")
    trace = result.get("traceback", "")
    if (result.get("status") != "FAIL" or "termination_evidence" in result
            or not isinstance(details, dict) or type(details.get("code")) is not int):
        return False
    if ray_exit_trace(result):
        return details == dict(schema=EXIT_SCHEMA, type="SystemExit", code=1,
                               ray_terminate_msg=RAY_DRIVER_SIGTERM)
    return (result.get("error") == "15" and isinstance(trace, str)
            and trace.count("Traceback (most recent call last):") == 1
            and trace.rstrip().endswith("SystemExit: 15")
            and "in sigterm_handler" in trace and "sys.exit(signum)" in trace
            and details == dict(schema=EXIT_SCHEMA, type="SystemExit", code=15, ray_terminate_msg=None))


def _verified_yield(job, row, req, step, result):
    """A controller-initiated rollback is neither an application PASS nor an external retry."""
    folder = Path(job["folder"])
    outcome = read(folder / "outcome.json") or {}
    if not outcome.get("yield_sha"):
        return
    path = folder / "yield_intent.json"
    proof = read(path)
    marker = dict(identity=req["identity"], attempt=folder.name, from_nodes=3,
                  to_nodes=3, from_queue="reserved", to_queue="spot")
    owner = read(folder / "owner.json")
    target = proof["successor"]
    standby = Path(target["folder"])
    check(is_race(req) and req["three_race"] is True and req["nodes"] == 3
          and req["queue"] == job["queue"] == "reserved" and row["job_state"] in pbs.TERMINAL
          and proof["id"] == job["id"] == owner["id"] == outcome["id"]
          and proof["request_sha"] == job["request_sha"] == owner["request_sha"] == sha(folder/"request.json")
          and outcome["yield_sha"] == sha(path) and not outcome["signals"]
          and proof["marker"] == marker == read(folder / "early_handoff.json")
          and proof["checkpoint"] == step and step <= proof["completed"] < proof["next_save"] - 2
          and standby != folder and standby.parent == folder.parent
          and target["slot_sha"] == proof["standby"]["slot_sha"] == sha(standby/"slot.json")
          and target["id"] == proof["standby"]["id"] == read(standby/"submitted.json")["id"] != job["id"]
          and not any((folder / p).exists() for p in ("worker_error.json", "driver_done.json")),
          "Unverified early handoff")
    rc, code = outcome["rc"], str(row.get("Exit_status"))
    if proof["mpi_pid"] is None:
        check(rc is None and code == "0" and not result and outcome["result_sha"] is None
              and not (folder/"finished").exists(), "Unexpected payload before MPI handoff")
    else:
        finished = folder / "finished"
        exit_status = finished.read_text().strip() if finished.is_file() else None
        signal_failure = _signal_exit(result)
        phases = [json.loads(line) for line in (folder/"phase_events.jsonl").read_text().splitlines()]
        check(all(e["event"] != "ERROR" or (e["stage"] == "student_generation"
                  and (e.get("error_type"), e.get("error")) in (("SystemExit", "15"), ("CancelledError", "")))
                  for e in phases), "Independent training failure during handoff")
        check(type(proof["mpi_pid"]) is int and proof["mpi_pid"] > 0
              and read(folder/"worker_heartbeat.json")["mpi_pid"] == proof["mpi_pid"]
              and result.get("identity") == req["identity"] and outcome["result_sha"] == sha(folder/"result.json")
              and (result.get("status") == "RUNNING" or signal_failure)
              and rc in (-15, 15, 143, 1) and code == str(128 - rc if rc < 0 else rc)
              and (rc != 1 or signal_failure or exit_status == "143")
              and (exit_status in (None, "143", "15") or (signal_failure and exit_status == "1"))
              and all((read(folder/f"{name}_{i}.json") or {}).get("status") != "FAIL"
                      for i in range(3) for name in ("cuda_runtime", "gpu_node")),
              "Unconfirmed MPI shutdown or conflicting application failure")
    return proof


def spot_projection(client, live, arm="a", nodes=None, *, hours=None):
    pending = sum((pbs.RATE * pbs.nodes_for(row) * wall_hours(row) for row in live.values()
                   if row["job_state"] not in pbs.TERMINAL and row["queue"] == pbs.QUEUES["spot"]),
                  Decimal(0))
    cost = pbs.RATE * (nodes or nodes_for_arm(arm)) * (hours or hours_for_arm(arm))
    used, group = client.points()
    room = min(pbs.POINT_LIMIT - used, group)
    return dict(used=str(used), group_remaining=str(group), remaining=str(room), rate=str(pbs.RATE),
                pending_ceiling=str(pending), candidate_ceiling=str(cost), allowed=room >= pending + cost)


class Guardian(_PBSProtocol):
    """Use the existing journal, lock, restart, qsub reconciliation and heartbeat code."""

    def __init__(self, root, client=None, runtime=None):
        if runtime is None:
            from . import runtime
        super().__init__(Path(root), client, runtime)

    def stopped(self):
        # The campaign STOP fences new submissions, supervisor restarts and
        # queued workers across all arms. It does not cancel an allocation.
        return _stopped(self.root)

    def verify(self):
        super().verify()
        self.arm = self.plan["arm"]
        self.three = three_spot(self.plan)
        self.dual_queue = is_race(self.plan)
        self.shadow = self.arm in PROBES and self.root.parent.name == "spot"
        self.routes = ("spot",) if self.shadow or self.three else ROUTES[self.arm]
        self.names = THREE_NAMES[self.arm] if self.three else NAMES[self.arm]
        if self.shadow:
            self.names = {"probe": SPOT_NAMES[self.arm]}
        self.flexible = self.plan.get("schema") == "direct-verl-flex-r1-v2"
        if self.flexible:
            check(self.arm in ("a","b"), "bad flex arm")
        # Independent probes do not consume or confer the joint qualification.
        keys = (self.arm,) if self.arm == "single_probe" or self.arm in SCALE else JOINT_ARMS
        self.roots = {k: Path(self.plan[k + "_root"]).resolve() for k in keys}
        self.nodes = 3 if self.three else nodes_for_arm(self.arm)
        self.hours = THREE_HOURS[self.arm] if self.three else hours_for_arm(self.arm)
        if self.three:
            check(self.plan["revision"] == RELEASE.name and not self.flexible and not self.shadow
                  and not (self.root.parent / "flex_calibration.json").exists()
                  and all(path == self.root.parent / k for k, path in self.roots.items()),
                  "invalid three-node SPOT campaign")
        check(self.arm in ROUTES and self.roots[self.arm] == self.root and
              len(set(self.roots.values())) == len(keys) and all(str(p) == self.plan[k + "_root"]
              for k, p in self.roots.items()), "invalid Direct campaign roots")
        if self.dual_queue:
            # runtime.verify_plan authenticated the previous calibration and both input contracts.
            check(self.three and self.arm in ("a", "b"), "invalid three-node queue race")
            self.routes = ("spot", "reserved")
        elif self.arm in PROBES:
            check(self.plan["tau"] is None and self.plan["probe_result_sha"] is None,
                  "diagnostic cannot import another scale")
        elif self.flexible:
            from .calibration import validate_training
            validate_training(self.plan)
        else:
            probe = read(self.roots["probe"] / "plan.json")
            check(all(self.plan[k] == probe[k] for k in
                      ("release", "a_root", "b_root", "probe_root", "peer_root", "manifest_sha")),
                  "foreign Direct probe")
            if self.three:
                check(three_spot(probe) and all(self.plan[k] == probe[k] for k in
                      ("revision", "sources", "upstream", "python", "verl_src")),
                      "different three-node SPOT probe release or inputs")
            binding = probe_binding(self.roots["probe"])
            check(all(self.plan[k] == v for k, v in binding.items()), "changed Direct probe binding")

    def load(self):
        state = read(self.state)
        if state is None:
            check(not any((self.root / "attempts").glob("*/intent.json"))
                  and self.latest() == 0, "controller state missing from existing run")
            return dict(plan_sha=self.plan_sha, identity=self.plan["identity"],
                        stage="probe" if self.arm in PROBES else "qualify4",
                        status="READY", checkpoint=0, passed={})
        check(state["plan_sha"] == self.plan_sha and state["identity"] == self.plan["identity"]
              and sha(self.path) == self.plan_sha, "plan or release conflicts with saved state")
        check(state["status"] in {"READY", "OPEN", *END} and
              (state["status"] == "BLOCKED" or (state["status"] == "OPEN") == bool(state.get("job"))),
              "inconsistent job registration")
        if self.flexible or self.dual_queue:
            slots = state.get("slots",{})
            pending = list(slots.values())
            assigned = state.get("job")
            items = pending + ([assigned] if assigned else [])
            from .flex import slot_key
            check(all((j.get("three_race") is True) == self.dual_queue for j in items)
                  and all(key == slot_key(job) for key,job in slots.items())
                  and (not assigned or not assigned.get("preflight_race") or state["stage"] in ("qualify4","qualify8"))
                  and len({(j["nodes"],j["queue"]) for j in items}) == len(items)
                  and all(self.dual_queue or x["nodes"] != y["nodes"] or (x.get("preflight_race") is True
                          and y.get("preflight_race") is True)
                          for i,x in enumerate(items) for y in items[i+1:])
                  and len({j["folder"] for j in items}) == len(items)
                  and len({j["id"] for j in items if j.get("id")}) == sum(bool(j.get("id")) for j in items),
                  "duplicate or unbound Direct allocation")
        stages = list(self.names)
        stage = state["stage"]
        check(stage in stages and valid_start(stage, state["checkpoint"]), "invalid recovery stage")
        expected = set(stages[:stages.index(stage)])
        if state["status"] == "DONE":
            check(stage == stages[-1] and state["checkpoint"] == (0 if stage == "probe" else 200),
                  "premature completion")
            expected.add(stage)
        check(expected == set(state["passed"]), "missing prerequisite stage")
        for name, proof in state["passed"].items():
            _proof(self.root, self.plan, self.plan_sha, name, proof)
        return state

    def payload(self, state, folder, queue):
        stage, start = state["stage"], state["checkpoint"]
        check(queue in self.routes and stage in self.names and valid_start(stage, start),
              "invalid recovery step or queue")
        limit = 2 if stage == "probe" else STAGES[stage][1]
        return dict(self.plan, folder=str(folder), start=start, limit=limit, stage=stage, queue=queue,
                    nodes=self.nodes, hours=self.hours, job_name=self.names[stage], plan_sha=self.plan_sha)

    def request(self, state):
        job = state["job"]
        folder = Path(job["folder"])
        if self.flexible or self.dual_queue:
            from .flex import request
            expected = request(self, state, job)
        else:
            expected = self.payload(state, folder, job["queue"])
        check(state["status"] == "OPEN" and job["name"] == expected["job_name"]
              and folder.resolve().parent == self.root / "attempts"
              and sha(folder / "request.json") == job["request_sha"]
              and read(folder / "request.json") == expected
              and sha(folder / "stage.pbs") == job["script_sha"]
              and (folder / "stage.pbs").read_text() == render(expected), "unbound PBS attempt")
        return expected

    def submit(self, state, queue):
        folder = self.root / "attempts" / uuid.uuid4().hex
        folder.mkdir(parents=True, exist_ok=False)
        req = self.payload(state, folder, queue)
        write(folder / "request.json", req)
        write(folder / "stage.pbs", render(req))
        job = dict(folder=str(folder), queue=queue, name=req["job_name"],
                   request_sha=sha(folder / "request.json"), script_sha=sha(folder / "stage.pbs"))
        state.update(status="OPEN", job=job)
        self.save(state)
        event(self.log, "SUBMIT", job=job, stage=req["stage"], start=req["start"], plan_sha=self.plan_sha)
        job["id"] = self.client.submit(job, continuation=self.authorized)
        self.save(state)
        event(self.log, "SUBMITTED", job=job)

    def retry(self, state):
        # Only a durable, reconciled refusal permits changing queue preference.
        # A lost qsub response remains OPEN until the original ID is known.
        job = state["job"]
        if (Path(job["folder"]) / "rejected.json").is_file():
            state["refused_queue"] = job["queue"]
        else:
            state.pop("refused_queue", None)
        super().retry(state)

    def sibling(self, live):
        """Read-only. Pending submissions fence both arms under the shared lock."""
        if self.arm in PROBES:
            return 0, None
        key = "b" if self.arm == "a" else "a"
        root = self.roots[key]
        plan = read(root / "plan.json")
        state = read(root / "guardian" / "state.json")
        if not plan and not state:
            return 0, "a_priority" if key == "a" else None
        check(plan and plan["root"] == str(root) and plan["arm"] == key and
              all(plan[k] == self.plan[k] for k in ("release", "peer_root", "a_root", "b_root",
                                                    "probe_root", "probe_result_sha")),
              "inconsistent sibling plan")
        if self.three:
            check(three_spot(plan) and all(self.plan[k] == plan[k] for k in
                  ("revision", "sources", "tau", "manifest_sha")), "unbound SPOT sibling")
        if not state:
            return 0, "a_priority" if key == "a" else None
        check(state["plan_sha"] == sha(root / "plan.json") and state["identity"] == plan["identity"]
              and state["status"] in {"OPEN", "READY", *END}, "unbound sibling status")
        if state.get("slots"):
            for candidate in state["slots"].values():
                if not candidate.get("id") or candidate["id"] not in live:
                    return 0, "sibling_submission_unresolved"
                pbs.validate(candidate, live[candidate["id"]])
            if state["status"] == "READY":
                return plan["reserve_bytes"], None
        if key == "a" and state["status"] in ("READY", "BLOCKED"):
            return 0, "a_priority"
        if state["status"] == "OPEN":
            job = state["job"]
            jid = job.get("id")
            if not jid or jid not in live:
                return 0, "sibling_submission_unresolved"
            pbs.validate(job, live[jid])
            return plan["reserve_bytes"], None
        return 0, None

    def admit(self, state):
        if self.writing():
            return dict(reason="writer_lock_held")
        if state.get("retry_after") and now() < dt.datetime.fromisoformat(state["retry_after"]):
            return dict(reason="retry_backoff", retry_after=state["retry_after"])
        self.verify()
        check(self.latest() == state["checkpoint"], "checkpoint changed outside guardian")
        peer_lock = self.peer / "controller.lock"
        check(peer_lock.is_file() and self.peer.resolve() != self.directory.resolve(),
              "missing shared admission lock")
        choices = {}
        ready = []
        for queue in self.routes:
            try:
                if self.client.ready(queue):
                    ready.append(queue)
                else:
                    choices[queue] = "queue_not_started"
            except Exception as exc:
                choices[queue] = "queue_unknown"
                event(self.log, "QUEUE_UNAVAILABLE", queue=queue, error=repr(exc))
        if not ready:
            return dict(reason="queues_unavailable", choices=choices)
        ready.sort(key=lambda q: q == state.get("refused_queue"))
        storage = self.client.storage()
        with lock(peer_lock):
            live = self.client.live()
            reserved, missing = peer_usage(self.peer, live)
            if missing:
                return dict(reason="peer_submission_unresolved", missing=missing)
            sibling, reason = self.sibling(live)
            if reason:
                return dict(reason=reason)
            jobs = {jid: row for jid, row in live.items() if row["job_state"] not in pbs.TERMINAL}
            nodes = {q: {jid: pbs.nodes_for(r) for jid, r in jobs.items() if r["queue"] == name}
                     for q, name in pbs.QUEUES.items()}
            counts = {q: sum(ids.values()) for q, ids in nodes.items()}
            # Compute headroom for both diagnostic layouts if both are open.
            # They have separate roots, supervisor locks and immutable outputs.
            from .plan import RESERVE
            for companion in PROBES:
                for name in (NAMES[companion]["probe"],SPOT_NAMES[companion]):
                    if name not in self.names.values() and any(row["Job_Name"] == name for row in jobs.values()):
                        sibling += RESERVE[companion]
            if self.shadow or self.arm in SCALE or self.root.parent.name == "repair_v1" or self.three:
                for key in ("a", "b"):
                    if any(row["Job_Name"].startswith("0390_di_"+key+"1") for row in jobs.values()):
                        sibling += RESERVE[key]
            info = dict(account_nodes=counts, requested=self.nodes, jobs=nodes, choices=choices,
                        peer_reserve=reserved, sibling_reserve=sibling,
                        required=self.plan["reserve_bytes"], **storage)
            # Record usage, but let PBS schedule the request. R/Q/H counts
            # inform point projections and the audit, not a private node cap.
            if storage["headroom"] < reserved + sibling + self.plan["reserve_bytes"]:
                return dict(reason="storage_reserve", **info)
            if any(row["Job_Name"] in self.names.values() for row in jobs.values()):
                return dict(reason="other_direct_writer", **info)
            for queue in ready:
                if queue == "spot":
                    try:
                        budget = spot_projection(self.client, live, self.arm, self.nodes, hours=self.hours)
                    except Exception as exc:
                        choices[queue] = "points_unknown"
                        event(self.log, "SPOT_UNKNOWN", error=repr(exc))
                        continue
                    info["spot"] = budget
                    event(self.log, "SPOT_BUDGET", **budget)
                    if not budget["allowed"]:
                        choices[queue] = "points"
                        continue
                if self.stopped():
                    return dict(reason="stopped")
                event(self.log, "ADMITTED", queue=queue, **info)
                self.submit(state, queue)
                return dict(reason="submitted", queue=queue, **info)
            return dict(reason="no_eligible_queue", **info)

    def tick(self):
        if not self.flexible and not self.dual_queue:
            return super().tick()
        from .flex import tick
        return tick(self)

    def terminal(self, state, row, req):
        job = state["job"]
        folder = Path(job["folder"])
        stage = state["stage"]
        if job["queue"] == "spot":
            event(self.log, "SPOT_TERMINAL", job_id=job["id"], arm=self.arm, stage=stage,
                  nodes=req.get("nodes", self.nodes), walltime=(row.get("resources_used") or {}).get("walltime"),
                  requested_ceiling=str(pbs.RATE * req.get("nodes", self.nodes) * self.hours))
        report = dict(stage=stage, folder=str(folder), job=job, plan_sha=self.plan_sha,
                      start=req["start"], limit=req["limit"], pbs=job["observation"], **stamp())
        try:
            result = read(folder / "result.json") or {}
            handoff = self.flexible and result.get("handoff_to_nodes") == 2
            if handoff:
                check(stage == "train" and req["nodes"] == 1
                      and req["start"] < result["step"] < req["limit"]
                      and read(folder/"handoff.json") == dict(identity=req["identity"],
                          attempt=folder.name, from_nodes=1, to_nodes=2), "unbound handoff")
            if self.dual_queue and result.get("handoff_to_nodes") == 3:
                check(stage == "train" and req["queue"] == "reserved"
                      and result.get("handoff_to_queue") == "spot"
                      and req["start"] < result["step"] < req["limit"]
                      and result["step"] % 5 == 0, "wrong three-node queue handoff")
                handoff = True
            limit = result["step"] if handoff else req["limit"]
            reason = classify(job, row, dict(req, limit=limit))
            step = self.latest()
            check(valid_start(stage, step) and req["start"] <= step,
                  "checkpoint rollback or unapproved recovery step")
            if self.dual_queue and job["queue"] == "reserved" and not reason.startswith("EXTERNAL_"):
                yielded = _verified_yield(job, row, req, step, result)
                if yielded:
                    check(not self.writing(), "Writer leases still held at handoff")
                    reason = "HANDOFF"
                    report.update(early_handoff=yielded, result_sha=sha(folder/"result.json") if result else None)
            if reason == "PASS":
                check(step == (0 if stage == "probe" else limit), "missing terminal checkpoint")
                self.runtime.verify_pass(req)
                if handoff:
                    reason = "HANDOFF"
                if stage == "probe" and self.arm not in SCALE:
                    _tau(read(folder / "result.json"))
                report["result_sha"] = sha(folder / "result.json")
            state["checkpoint"] = step
            report.update(reason=reason, checkpoint=step)
        except Exception as exc:
            report.update(reason="INVALID_EVIDENCE", error=repr(exc))
        write(folder / "terminal.json", report)
        event(self.log, "TERMINAL", report=report)
        state["last_terminal"] = report
        if report["reason"] == "PASS":
            state["passed"][stage] = report
            state.pop("job")
            state.pop("retry_after", None)
            state.pop("refused_queue", None)
            state["consecutive"] = 0
            if stage in ("train", "probe"):
                state["status"] = "DONE"
            else:
                state.update(status="READY", stage=NEXT[stage])
        elif report["reason"] == "HANDOFF":
            state.pop("job")
            state.update(status="READY", consecutive=0)
        elif report["reason"].startswith("EXTERNAL_"):
            if state["checkpoint"] > req["start"]:
                state["consecutive"] = 0
            self.retry(state)
        else:
            state.update(status="BLOCKED", error=report)
        self.save(state)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("supervise", "guardian", "worker", "status"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "status":
        print(json.dumps(status(root), indent=2))
        return
    controller = Guardian(root)
    if args.action == "worker":
        check(args.attempt, "missing --attempt")
        return worker(controller, args.attempt)
    if args.action == "guardian":
        return controller.run()
    from .control_supervisor import Supervisor
    Supervisor(controller).run()


if __name__ == "__main__":
    raise SystemExit(main())
