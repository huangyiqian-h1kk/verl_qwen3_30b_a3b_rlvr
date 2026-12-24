"""Overlap the A55 probe's native student log probabilities with teacher scoring.

Only Node 1 runs actor inference. The phased runtime still owns all wake/sleep
transitions. The teacher and verifier see the original rollout order. The actor
sees the exact order that verl will use after its own data-parallel balancing.
"""
import asyncio
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace

from d4_mopd import phase_runtime as phase
from d4_teachers.common import digest, need, read, write
from .scale_rollout import BATCH

_INPUTS = ("input_ids", "position_ids", "attention_mask", "response_mask", "prompts", "responses")
_FILE = "dual_forward_56.json"


def _view(batch, temperature):
    """Select only model inputs before any scoring task can attach its columns."""
    need(len(batch) == BATCH and not any(k in batch.batch for k in
         ("teacher_ids", "teacher_logprobs", "routed_experts", "old_log_probs", "temperature")),
         "Unexpected dual forward batch")
    view = batch.select(batch_keys=_INPUTS, non_tensor_batch_keys=("multi_modal_inputs",), meta_info_keys=())
    uids = batch.non_tensor_batch[phase.FIELDS[0]]
    need(len(set(uids)) == BATCH and not any(view.non_tensor_batch["multi_modal_inputs"]),
         "Expected unique text-only training examples")
    view.non_tensor_batch["uid"] = uids.copy()
    view.meta_info.update(temperature=temperature, images_seqlens=[])
    return view


def _forward(trainer, view):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    clock = {}
    if trainer.config.trainer.balance_batch:
        trainer._balance_batch(view, metrics={})
    view.meta_info["global_token_num"] = view.batch["attention_mask"].sum(-1).tolist()

    # Time just the worker-group call separately from host packing/unpacking.
    # This is a driver RPC interval, not a measurement of GPU kernel occupancy.
    def timed_forward(data):
        clock["actor_start_ns"] = monotonic_ns()
        output = trainer.actor_rollout_wg.compute_log_prob(data)
        clock["actor_end_ns"] = monotonic_ns()
        return output

    proxy = SimpleNamespace(config=trainer.config, actor_rollout_wg=SimpleNamespace(compute_log_prob=timed_forward))
    clock["start_ns"] = monotonic_ns()
    result = RayPPOTrainer._compute_old_log_prob(proxy, view)
    clock["end_ns"] = monotonic_ns()
    return view, result, clock


def _timings(clock, scoring):
    """Intersect actor waiting time with the union of teacher RPCs, counting each ns once."""
    start, end = clock["actor_start_ns"], clock["actor_end_ns"]
    need(0 < clock["start_ns"] <= start < end <= clock["end_ns"], "Bad dual forward clock")
    cursor, overlap = start, 0
    for call in sorted(scoring["calls"], key=lambda c: c["start_ns"]):
        overlap += max(0, min(call["end_ns"], end) - max(cursor, call["start_ns"]))
        cursor = max(cursor, call["end_ns"])
    return dict(actor_seconds=(end-start)/1e9, old_logprob_seconds=(clock["end_ns"]-clock["start_ns"])/1e9,
                teacher_overlap_seconds=overlap/1e9,
                cpu_overlap_seconds=max(0, min(end, scoring["cpu_end_ns"])-max(start, scoring["cpu_start_ns"]))/1e9)


def _check_inputs(view, batch):
    import torch

    info = batch.non_tensor_batch
    uids = list(view.non_tensor_batch["uid"])
    phase.require_same_order(uids, info["uid"])
    phase.require_same_order(uids, info[phase.FIELDS[0]])
    need(len(batch) == BATCH and not any(info["multi_modal_inputs"]) and
         all(batch.meta_info[k] == v for k, v in view.meta_info.items()) and
         "routed_experts" not in batch.batch and "temperature" not in batch.batch,
         "Changed student forward metadata")
    for key in _INPUTS:
        x, y = view.batch[key], batch.batch[key]
        need(x.dtype == y.dtype and torch.equal(x, y), f"Student forward mismatch: {key}")
    return uids


def _receipt(folder, identity, clock, uids):
    scoring = read(folder / "scoring_step_56.json")
    scores = read(folder / "influence_verifier/step_56/scores.json")
    source = [r["uid"] for r in scores["records"]]
    need(scoring["status"] == "PASS" and scoring["step"] == 56 and scoring["rows"] == BATCH
         and scoring["records_sha256"] == digest(scores["records"])
         and len(source) == len(uids) == len(set(source)) == BATCH and set(source) == set(uids),
         "Student forward and verifier examples differ")
    # A slow CPU pack may hide the RPC overlap. Preserve every subsequent
    # backward timing in this private probe, but reject it at acceptance.
    times = _timings(clock, scoring)
    status = "PASS" if times["teacher_overlap_seconds"] > 0 else "NO_OVERLAP"
    return dict(status=status, identity=identity, step=56, weight_step=55, rows=BATCH, input_checks=list(_INPUTS),
                source_uid_sha256=digest(source), balanced_uid_sha256=digest(uids),
                **clock, **times)


def verify_receipt(folder, identity):
    folder = Path(folder)
    proof = read(folder / _FILE)
    clock = {key: proof[key] for key in ("start_ns", "end_ns", "actor_start_ns", "actor_end_ns")}
    uids = proof["balanced_uids"]
    need(proof == dict(_receipt(folder, identity, clock, uids), balanced_uids=uids),
         "Inconsistent student forward evidence")
    need(proof["status"] == "PASS", "Student log probabilities did not overlap teacher RPCs")
    return proof


def install(trainer):
    """One attempt-local hook. Validation never runs the training scorer."""
    cfg = trainer.config.mopd
    runtime = trainer.phase_runtime
    need(cfg.get("dual_recovery") is True and not cfg.get("dual_training") and cfg.direct_arm == "a"
         and (cfg.segment_start, cfg.segment_limit, cfg.scale_nodes) == (55, 56, 2)
         and runtime is trainer.async_rollout_manager.phase_runtime
         and runtime.checkpoint is trainer.checkpoint_manager and runtime.checkpoint.nodes == 2
         and len(runtime.checkpoint.replicas) == 4 and trainer.config.actor_rollout_ref.rollout.n == 1
         and not getattr(runtime, "_dual_forward", False), "Expected one isolated two-node A55 probe")
    runtime._dual_forward = True
    generate = runtime.generate
    pending = None
    path = trainer.folder / _FILE

    async def overlap(generation, scoring, *, validate, expected_count):
        async def score(batch):
            nonlocal pending
            need(runtime.state == "SCORING" and runtime.teachers.phase_state == "AWAKE"
                 and runtime.checkpoint.student_asleep and runtime.checkpoint.published_step == 55
                 and trainer.global_steps == 56 and pending is None and not path.exists(),
                 "Unexpected or duplicate student forward")
            view = _view(batch, trainer.config.actor_rollout_ref.rollout.temperature)

            async def student():
                with runtime.recorder.stage("student_old_logprob", step=56):
                    return await asyncio.to_thread(_forward, trainer, view)

            forward, scored = await phase.await_all([student(), scoring(batch)])
            pending = forward
            return scored

        return await generate(generation, scoring if validate else score, validate=validate,
                              expected_count=expected_count)

    def consume(batch):
        nonlocal pending
        runtime.assert_training_ready()
        need(pending is not None and trainer.global_steps == 56 and runtime.checkpoint.published_step == 55
             and not path.exists(), "Missing, stale or reused student forward")
        (view, result, clock), pending = pending, None
        uids = _check_inputs(view, batch)
        proof = _receipt(trainer.folder, cfg.identity, clock, uids)
        write(path, dict(proof, balanced_uids=uids))
        runtime.recorder.event("dual_forward", "VERIFIED" if proof["status"] == "PASS" else "OBSERVED", **proof)
        return result

    runtime.generate = overlap
    trainer._compute_old_log_prob = consume
