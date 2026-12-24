"""Validate training evidence before accepting an allocation or resuming a save."""
from collections import Counter
import json
import math
from pathlib import Path

from d3_mopd.curriculum import digest as sampler_digest
from d3_verl.runtime import verify_trace as verify_generation
from d4_mopd import DOMAINS, checkpoints
from d4_mopd.metrics import SELECTION_KEY
from d4_teachers.common import digest, need, read
from . import PROBES, SCALE
from .control_worker import three_spot
from .plan import request_nodes
from .scale_rollout import dual_training_start


def _finite(values):
    return set(values) == set(DOMAINS) and all(type(v) in (int,float) and math.isfinite(v)
                                                for v in values.values())


def _valid_target(p):
    return _finite(p) and abs(sum(p.values()) - 1) < 1e-10 and min(p.values()) >= .1 - 1e-12


def boundary(root, plan, step):
    folder = Path(root) / "checkpoints" / f"global_step_{step}"
    proof, commit = read(folder / "direct.json"), read(folder / "mopd_complete.json")
    s = proof["sampler"]
    need(plan["arm"] in ("a", "b") and commit["identity"] == proof["identity"] == plan["identity"]
         and commit["status"] == "PASS" and commit["arm"] == "direct_" + plan["arm"]
         and commit["step"] == proof["step"] == step and 0 < step <= 200
         and (step in (4, 8) or (step >= 10 and step % 5 == 0))
         and commit["resumed_from"] == proof["loaded_step"]
         and commit["sampler_identity"] == s["identity"] == plan["sampler_identity"]
         and s["cursor"] == 2048 * step, "Incomplete or foreign Direct checkpoint")
    state = json.loads(s["state_json"])
    need(sampler_digest(state) == s["sha256"] and state["cursor"] == s["cursor"]
         and len(state["history"]) == step and state["identity"] == s["identity"]
         and all(_finite(row["influence"]) for row in state["history"])
         and _valid_target(state["ratios"]), "Inconsistent signed sampler history")
    if step in (4, 8):
        need(proof["loaded_step"] == step - 4, "Qualification requires 0->4 and 4->8")
    return proof


def latest(root, plan):
    root = Path(root)
    if plan["arm"] in PROBES:
        need(not any((root / "checkpoints").glob("global_step_*")), "Diagnostic produced training state")
        return 0
    folder = checkpoints.latest(root / "checkpoints", plan["identity"], "direct_" + plan["arm"],
                                plan["sampler_identity"])
    if folder is None:
        return 0
    step = read(folder / "mopd_complete.json")["step"]
    boundary(root, plan, step)
    return step


def handoff_ready(req, step):
    """Only the current single-node writer can relinquish a fresh native save."""
    if not (req["arm"] in ("a", "b") and req.get("stage") == "train" and request_nodes(req) == 1
            and type(step) is int and 8 <= req["start"] < step < req["limit"] == 200 and step % 5 == 0):
        return False
    folder, root = Path(req["folder"]), Path(req["root"])
    signal = folder / "handoff.json"
    if not signal.is_file() or read(signal) != dict(identity=req["identity"], attempt=folder.name,
                                                    from_nodes=1, to_nodes=2):
        return False
    need(folder.parent == root / "attempts" and latest(root, req) == step, "Missing handoff checkpoint")
    proof = boundary(root, req, step)
    need(proof["source_attempt"] == folder.name and proof["loaded_step"] == req["start"],
         "Foreign handoff checkpoint")
    return True


def verify_calibration(actor):
    """Require the aligned replay on the second, intentionally uneven draw."""
    from .probe_checks import check_gradient_noise
    metrics = actor["metrics"]
    required = dict(step=2, probe=1, aligned_probe=1, adam_verified=1, rng_verified=1, world_size=8,
                    optimizer_steps=1, scheduler_steps=1, verified=1)
    need(all(metrics.get(k) == v for k, v in required.items())
         and all(math.isfinite(x) for x in metrics.values()) and metrics["aligned_microbatches"] >= 4
         and math.isclose(metrics["gradient_tolerance"], check_gradient_noise(metrics), rel_tol=1e-6),
         "Missing matched native gradient, RNG or Adam check")
    tau = actor["probe_tau"]
    need(tau == metrics["probe_tau"] and tau > 0 and metrics["signal_abs_max"] > 0
         and 0 <= metrics["repeat_relative"] <= .2 and math.isclose(
             tau, max(10 * metrics["repeat_abs_max"], .5 * metrics["split_abs_max"]), rel_tol=1e-6),
         "Invalid calibration scale")


def verify_recovery_validation(folder, row, manifest_path, identity, sampler, *, marker="dual_recovery"):
    """Recompute the A55 score from this attempt's 1,024 fresh completions."""
    from d4_mopd.metrics import source_metrics
    from .val_compare import _load

    answers = _load(Path(folder) / "validation_generations/55.jsonl", 256)
    manifest = read(manifest_path)
    need(row["status"] == "PASS" and row["identity"] == identity and row["arm"] == "direct_a"
         and row["split"] == "validation" and row["step"] == 55 and row[marker] is True
         and row["sampler"] == sampler and 0 < row["seconds"] < math.inf
         and all(r["step"] == 55 for r in answers.values())
         and digest(list(answers)) == manifest["data_summary"]["validation"]["ids_sha256"],
         "Wrong validation inputs or checkpoint for dual recovery")
    computed = source_metrics({key: [r[key] for r in answers.values()]
                               for key in ("reward", "mopd_domain", "mopd_source", "mopd_sample_id")})
    need(SELECTION_KEY in computed and all(k in row["metrics"] and math.isclose(row["metrics"][k], v, abs_tol=1e-8)
         for k, v in computed.items()), "Dual recovery scores disagree with the generated answers")


def _verify_serial(actor, obs, verifier, rows):
    """Serial training has no third-node transfer or parallel timing metrics."""
    m = actor["metrics"]
    required = dict(step=obs["step"], probe=0, world_size=8, verified=1, optimizer_steps=1, scheduler_steps=1)
    stages = ("direct_reinforce", *("direct_" + d for d in DOMAINS), "direct_restore", "load_optimizer", "adam")
    need(actor.get("probe_tau") is None and all(m.get(k) == v for k, v in required.items())
         and all(math.isfinite(v) for v in m.values()) and m["preclip_norm"] > 0
         and not any(k.startswith(("scale_", "aligned_", "packing_")) for k in m)
         and all(m.get(s + "_seconds", 0) > 0 for s in stages)
         and all(m["prompts_" + d] == obs["counts"][d] and m["influence_" + d] == obs["influence"][d]
                 for d in DOMAINS), "Unverified serial REINFORCE, MOPD or Adam update")
    _verify_gol(verifier, rows)


def _verify_gol(verifier, rows):
    from . import gol_guard
    need(verifier["gol_policy"] == gol_guard.POLICY and verifier["gol_source_sha256"] == gol_guard.SOURCE_SHA
         and verifier["gol_recoveries"] == sum("gol_recovery" in r for r in rows)
         and all(r.get("gol_recovery", gol_guard.POLICY) == gol_guard.POLICY for r in rows),
         "Wrong Direct training verifier for two-node update")


def _dual_training(req):
    # A trace may end at an interrupted save boundary. Its original immutable
    # request still targets step 200 and is checked separately from that prefix.
    # Both frozen plans bind the positive probe tau. Direct B's sampler uses
    # zero instead, checked below on every update including after restore.
    dual = req.get("dual_training", False)
    need(type(dual) is bool and (not dual or (
        three_spot(req) and not req.get("dual_recovery") and not req.get("validation_only")
        and req["arm"] in ("a", "b") and req["queue"] == "reserved" and req["stage"] == "train"
        and req.get("fast_validation") is True and type(req["nodes"]) is int and req["nodes"] == 2
        and dual_training_start(req["start"], req["arm"]) and type(req["limit"]) is int
        and req["start"] <= req["limit"] <= 200
        and type(req["tau"]) in (float, int) and 0 < req["tau"] < math.inf)),
        "Wrong Direct two-node training request")
    return dual


def check_update(folder, req, step, previous):
    folder = Path(folder)
    record = read(folder / f"update_{step}.json")
    obs, verifier, actor = (record[k] for k in ("curriculum", "verifier", "direct"))
    scores = read(folder / "influence_verifier" / f"step_{step}" / "scores.json")
    rows = scores["records"]
    need(record["identity"] == req["identity"] and record["step"] == obs["step"] == step
         and verifier == scores["summary"] and verifier["step"] == step and verifier["status"] == "PASS"
         and verifier["records_sha256"] == digest(rows) and all(r["step"] == step for r in rows)
         and verifier["rows"] == len(rows) == len(set(r["uid"] for r in rows)) == 2048
         and record["sample_ids_sha256"] == digest(sorted(r["sample_id"] for r in rows))
         and Counter(r["domain"] for r in rows) == obs["counts"] and _finite(verifier["domain_means"])
         and _finite(obs["influence"]) and _finite(obs["kl"]) and _valid_target(obs["ratios"])
         and _valid_target(obs["next_ratios"]) and record["optimizer_updates_per_rollout_batch"] == 1,
         "Invalid Direct score, influence or optimizer receipt")
    if previous is not None:
        need(obs["ratios"] == previous, "Wrong effective curriculum step")
    arm = req["arm"]
    diag = obs["diagnostic"]
    three = three_spot(req)
    dual_training = _dual_training(req)
    if dual_training or req.get("dual_recovery") or req.get("triple_probe"):
        from . import scale_scoring
        if dual_training:
            need(req["start"] < step <= req["limit"], "Two-node update outside the training segment")
        else:
            need(not three and arm == "a" and step == 56, "Wrong dual recovery update")
        scale_scoring.verify_receipt(folder, step)
        if dual_training:
            _verify_serial(actor, obs, verifier, rows)
        else:
            from . import scale_engine, dual_forward
            m = actor["metrics"]
            need(actor.get("probe_tau") is None and all(m["prompts_" + d] == obs["counts"][d]
                 and m["influence_" + d] == obs["influence"][d] for d in DOMAINS),
                 "Parallel actor and reported curriculum differ")
            _verify_gol(verifier, rows)
            if req.get("triple_probe"):
                from . import triple_forward, triple_reward
                triple_reward.verify_metrics(m, step)
                triple_forward.verify_receipt(folder, req["identity"])
                triple_reward.verify_receipt(folder, req["identity"])
            else:
                scale_engine.verify_metrics(m, step, dual_recovery=True)
                dual_forward.verify_receipt(folder, req["identity"])
    elif arm in SCALE or three:
        from . import scale_scoring, scale_engine
        scale_scoring.verify_receipt(folder, step)
        metrics = actor["metrics"]
        if three:
            need(all(metrics["prompts_" + d] == obs["counts"][d]
                     and metrics["influence_" + d] == obs["influence"][d] for d in DOMAINS),
                 "Actor and curriculum domains diverged")
        if three and arm == "probe" and step == 2:
            verify_calibration(actor)
        elif arm in PROBES:
            scale_engine.verify_metrics(metrics, step)
        else:
            scale_engine.verify_metrics(metrics, step, training=True)
            need(actor.get("probe_tau") is None, "Training recomputed the probe scale")
        if step == 1 and arm in PROBES:
            repeat = metrics["packing_mixed_repeat"]
            need(0 <= repeat <= .035 and metrics["packing_mixed_to_aligned"] >= 0
                 and metrics["packing_microbatches"] >= 4 and math.isclose(
                     metrics["packing_tolerance"], min(.10, max(.025, repeat * 5)), rel_tol=1e-6)
                 and 0 <= metrics["packing_merged_relative"] <= metrics["packing_tolerance"],
                 "Invalid packing control or merge error")
        if arm in PROBES or step == 1:
            replay = read(Path(req["root"]) / "cpu_preflight.json")["replay"]
            need(obs["ordered_ids"] == replay["ordered_draws"][step-1]
                 and (actor.get("probe_tau") is not None) == (three and arm == "probe" and step == 2),
                 "Incorrect scale draw or unexpected calibration")
    if arm in PROBES and arm not in SCALE and not three and step == 1:
        need(actor["status"] == "PRIMED" and actor["influence"] is None,
             "Probe must prime Adam with a native update")
    else:
        need(actor["status"] == "PASS" and actor["influence"] == obs["influence"],
             "Curriculum not bound to the measured reward gradient")
    if arm in PROBES:
        expected = [512]*4 if step == 1 else [939,475,369,265]
        need(diag["probe_fixed"] and obs["counts"] == dict(zip(DOMAINS, expected)),
             "Incorrect diagnostic distribution")
    elif arm == "a":
        need(diag["updated"] and diag["tau"] == req["tau"] and
             obs["ratios"] == obs["jittered_ratios"], "A did not apply the calibrated update")
    else:
        need(diag["updated"] == (step >= 20 and step % 10 == 0) and diag["tau"] == 0
             and (diag["updated"] or obs["next_ratios"] == obs["ratios"]), "B cadence changed")
        if step <= 20:
            replay = read(Path(req["root"]) / "cpu_preflight.json")["replay"]
            need(obs["ordered_ids"] == replay["ordered_draws"][step-1], "B warmup IDs changed")
    return obs["next_ratios"]


def _verify_single_generation(folder, req, sync_end):
    """Check the native phase order and all student versions on one node."""
    identity, start, end = req["identity"], req["start"], req["limit"]
    last = end if sync_end is None else sync_end
    need(last == end or (last == end - 1 and end in (4, 8) and start == end - 4),
         "Invalid single-node sync boundary")
    events = [json.loads(line) for line in (folder / "phase_events.jsonl").read_text().splitlines()]
    for e in events:
        # An interrupted allocation may have saved the final update, then lost
        # just its final sync. A fresh allocation must prove that version.
        lost_sync = last < end and e["stage"] == "student_weight_sync" and e.get("step") == end
        need(not e["stage"].startswith("joint_") and (lost_sync or e["event"] != "ERROR"),
             "Failed or foreign single-node trace")
    finished = [e for e in events if e["event"] == "FINISH"]
    for phase in ("teacher_init", "teacher_initial_sleep"):
        need(Counter(e["teacher"] for e in finished if e["stage"] == phase) == Counter(DOMAINS),
             "Incomplete single-node teacher initialization")
    expected = [("student_weight_sync", start)]
    for step in range(start + 1, end + 1):
        expected.extend((name, None) for name in ("student_generation", "student_sleep", "teachers_wake",
                                                 "teacher_scoring", "teachers_sleep"))
        expected.extend((name, step) for name in ("training_verifier", "student_update", "student_weight_sync"))
    actual = []
    for e in finished:
        stage = e["stage"]
        if stage == "validation_generation":
            need(req["arm"] not in PROBES and actual and actual[-1][0] == "student_weight_sync"
                 and actual[-1][1] % 10 == 0, "Unexpected single-node validation")
        elif stage not in ("teacher_init", "teacher_initial_sleep"):
            actual.append((stage, e.get("step")))
    if last < end and actual == expected[:-1]:
        expected.pop()
    need(actual == expected, "Missing or out-of-order single-node phases")
    for step in range(start, last + 1):
        sync = read(folder / f"sync_{step}.json")
        need(sync["status"] == "PASS" and sync["identity"] == identity and sync["step"] == step
             and sync["replicas"] == 2 and sync["versions"] == [[0, step], [1, step]],
             "Missing or stale single-node weight sync")


def verify_trace(folder, req, *, sync_end=None):
    start, end = req["start"], req["limit"]
    if _dual_training(req):
        from . import scale_topology
        need(request_nodes(dict(req, limit=200)) == 2, "Wrong two-node training allocation")
        scale_topology.verify_trace(folder, req["identity"], start, end, nodes=2, training=True,
                                    sync_end=sync_end, fast_validation=True, dual_training=True)
    elif req.get("triple_probe"):
        from . import scale_topology
        need(request_nodes(req) == 3 and (start, end, sync_end) == (55, 56, None)
             and type(req["tau"]) in (float, int) and 0 < req["tau"] < math.inf, "Invalid triple segment")
        scale_topology.verify_trace(folder, req["identity"], start, end, nodes=3, training=True,
                                    fast_validation=True, triple_probe=True)
    elif req.get("dual_recovery"):
        from . import scale_topology
        need(req["dual_recovery"] is True and req.get("fast_validation") is True and req["arm"] == "a"
             and req["queue"] == "spot" and request_nodes(req) == 2
             and type(req["tau"]) in (float, int) and 0 < req["tau"] < math.inf
             and (start, end, sync_end) == (55, 56, None), "Invalid dual recovery segment")
        scale_topology.verify_trace(folder, req["identity"], start, end, nodes=2, training=True,
                                    fast_validation=True, dual_recovery=True)
    elif three_spot(req):
        from . import scale_topology
        training = req["arm"] in ("a", "b")
        need(training or (start, end, sync_end) == (0, 2, None), "Invalid three-node calibration")
        scale_topology.verify_trace(folder, req["identity"], start, end, nodes=request_nodes(req),
                                    sync_end=sync_end, training=training,
                                    fast_validation=req.get("fast_validation", False))
    elif req["arm"] in SCALE:
        from . import scale_topology
        need((start, end, sync_end) == (0, 2, None), "Invalid scale diagnostic segment")
        scale_topology.verify_trace(folder, req["identity"], start, end, nodes=request_nodes(req))
    elif request_nodes(req) == 1:
        if req["arm"] == "single_probe":
            need((start, end, sync_end) == (0, 2, None), "Invalid single-node diagnostic segment")
        _verify_single_generation(folder, req, sync_end)
    else:
        verify_generation(folder, req["identity"], start, end, sync_end=sync_end)
    previous = dict.fromkeys(DOMAINS, .25) if start == 0 else read(folder / "curriculum_resume.json")["ratios"]
    for n in range(start+1, end+1):
        previous = check_update(folder, req, n, previous)


def verify_pass(req):
    root, folder = Path(req["root"]), Path(req["folder"])
    identity, start, end = req["identity"], req["start"], req["limit"]
    result, driver = read(folder / "result.json"), read(folder / "driver_done.json")
    handoff = "handoff_to_nodes" in result or "handoff_to_nodes" in driver
    if handoff:
        need(result.get("handoff_to_nodes") == driver.get("handoff_to_nodes") == 2 and
             handoff_ready(req, result["step"]), "Unverified single-node handoff")
        end = result["step"]
    resume, replay = read(folder / "resume.json"), read(folder / "curriculum_resume.json")
    if _dual_training(req):
        need(not handoff and end == 200 and result["start"] == start and not driver.get("dual_recovery")
             and resume["checkpoint"] == str(root / "checkpoints" / f"global_step_{start}"),
             "Incomplete two-node production receipt")
    need(result["status"] == "PASS" and result["step"] == driver["step"] == end
         and identity == result["identity"] == resume["identity"] == replay["identity"] == driver["identity"]
         and resume["step"] == replay["step"] == driver["start"] == start
         and resume["model_optimizer_scheduler_rng_and_loader"] is bool(start), "Incomplete restore evidence")
    nodes = result["physical_gpu_memory"]["nodes"]
    need(len(nodes) == request_nodes(req) and all(len(n["devices"]) == 8 for n in nodes),
         "Missing GPU telemetry")
    verify_trace(folder, dict(req, limit=end))
    if req.get("dual_recovery") or req.get("triple_probe"):
        marker = "triple_probe" if req.get("triple_probe") else "dual_recovery"
        checkpoint = root / "checkpoints/global_step_55"
        need(not handoff and driver.get(marker) is True and result["start"] == start
             and resume["checkpoint"] == str(checkpoint) and latest(root, req) == start
             and list((root / "checkpoints").glob("global_step_*")) == [checkpoint]
             and list(folder.glob("update_*.json")) == [folder / "update_56.json"]
             and not any((root / "validation").glob("step_*.json"))
             and not (root / "best_validation.json").exists(), "Unexpected training artifact or checkpoint")
        source = boundary(root, req, start)["sampler"]
        before = json.loads(source["state_json"])
        after = json.loads(driver["sampler_after"]["state_json"])
        update = read(folder / "update_56.json")["curriculum"]
        from .sampler import _ema, probabilities
        ema = _ema(before["ema"], update["influence"])
        expected = probabilities(ema, req["tau"])
        expected = {d: v / sum(expected.values()) for d, v in expected.items()}
        need(replay["sampler"] == source["sha256"] and replay["ratios"] == before["ratios"]
             and before["next_refresh"] == 56 and after["next_refresh"] == 57
             and before["windows"] == after["windows"] == []
             and before["ema"] == before["scores"] and _finite(before["ema"])
             and after["ema"] == after["scores"] == update["diagnostic"]["ema"] == ema
             and driver["sampler_after"]["identity"] == after["identity"]
             and driver["sampler_after"]["cursor"] == after["cursor"]
             and driver["sampler"] == driver["sampler_after"]["sha256"] == sampler_digest(after)
             and after["identity"] == req["sampler_identity"] and after["cursor"] == 56 * 2048
             and after["history"] == before["history"] + [dict(influence=update["influence"],
                                                             ordered_ids=update["ordered_ids"])]
             and after["ratios"] == update["next_ratios"] == expected, "Dual recovery lost the step-55 curriculum")
        verify_recovery_validation(folder, read(folder / "validation_55.json"), req["manifest"],
                                   identity, source["sha256"], marker=marker)
        return
    if req["arm"] in SCALE:
        need(result["scale_nodes"] == request_nodes(req) and latest(root, req) == 0 and
             "tau" not in result and not handoff and not (root / "best_validation.json").exists(),
             "Scale diagnostic cannot change training or calibration")
        return
    if req["arm"] in PROBES:
        measured = read(folder / "update_2.json")["direct"]
        need(start == 0 and end == 2 and latest(root,req) == 0 and
             measured["probe_tau"] == result["tau"] and math.isfinite(result["tau"]) and result["tau"] > 0,
             "Invalid probe evidence")
        return
    need(latest(root, req) == end, "Missing final checkpoint")
    proof = boundary(root, req, end)
    need(driver["sampler"] == proof["sampler"]["sha256"], "Sampler does not match native save")
    if start and end <= 8:
        need(replay["sampler"] == boundary(root, req, start)["sampler"]["sha256"],
             "Qualification sampler changed across restart")
    if end in (4,8):
        original = root / "attempts" / proof["source_attempt"]
        need(original.resolve().parent == root / "attempts", "Invalid checkpoint origin")
        source = read(original / "request.json")
        need(source["start"] == end-4 and source["limit"] == end and source["identity"] == identity
             and source["arm"] == req["arm"] and source["folder"] == str(original),
             "Wrong qualification source")
        if original != folder:
            verify_trace(original, source, sync_end=end-1)
        if end == 8:
            prior = boundary(root, req, 4)
            need(prior["source_attempt"] != proof["source_attempt"] and
                 read(original / "curriculum_resume.json")["sampler"] == prior["sampler"]["sha256"],
                 "Fourth-step restart did not restore the original sampler")
    # The pinned trainer saves and syncs before validation. On handoff, the
    # incoming process must validate a 10n boundary before its first draw.
    for step in range(0, end if handoff else end+1, 10):
        evaluation = read(root / "validation" / f"step_{step}.json")
        need(evaluation["identity"] == identity and evaluation["status"] == "PASS" and
             evaluation["step"] == step and evaluation["arm"] == "direct_" + req["arm"] and
             math.isfinite(evaluation["metrics"][SELECTION_KEY]), "Missing official validation")
