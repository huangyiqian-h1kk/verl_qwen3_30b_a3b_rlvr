"""Concurrent actor inference, teacher scoring and early verifier-driven reward.

Private Direct A55 -> A56 replay only. Student rollout replicas are already
asleep. Node 1 computes old log-probs, node 2 scores and node 3 can start its
reward backward immediately after CPU verification. The ordinary balanced
batch is checked before either the log-probs or the reward result is used.
"""
import asyncio
from pathlib import Path
from time import monotonic_ns

from d4_mopd import phase_runtime as phase
from d4_teachers.common import digest, need, read, write
from . import dual_forward as native

_FILE = "triple_forward_56.json"
_CLOCK = ("start_ns", "end_ns", "actor_start_ns", "actor_end_ns", "early_prepare_ns",
          "early_dispatch_ns", "early_return_ns", "actor_batch_verified_ns")
_EXTRA = ("influence_reward", "di_domain", "di_fold", "di_step", "di_probe")


def _dispatch(trainer, view, verified):
    """Construct the later actor order using the native balance and Direct DP rules."""
    from . import engine, triple_reward

    clock = dict(early_prepare_ns=monotonic_ns())
    info = verified.non_tensor_batch
    phase.require_same_order(view.non_tensor_batch["uid"], info["uid"])
    view.non_tensor_batch["data_source"] = info["data_source"].copy()
    view.batch["influence_reward"] = verified.batch["influence_reward"].clone()
    if trainer.config.trainer.balance_batch:
        trainer._balance_batch(view, metrics={})
    view.meta_info["global_token_num"] = view.batch["attention_mask"].sum(-1).tolist()
    engine.prepare_batch(view, view.batch["influence_reward"].tolist(), step=56, probe=False)
    clock["early_dispatch_ns"] = monotonic_ns()
    triple_reward.start(trainer, view)
    clock["early_return_ns"] = monotonic_ns()
    return view, clock


def _receipt(folder, identity, clock, balanced, direct):
    forward_clock = {k: clock[k] for k in _CLOCK[:4]}
    proof = native._receipt(folder, identity, forward_clock, balanced)
    scoring = read(folder / "scoring_step_56.json")
    need(len(direct) == len(balanced) and set(direct) == set(balanced),
         "Early reward and forward examples differ")
    cpu_end = scoring["cpu_end_ns"]
    prepare, dispatch, returned, checked = (clock[k] for k in _CLOCK[4:])
    teacher_end = max(c["end_ns"] for c in scoring["calls"])
    need(cpu_end <= prepare <= dispatch <= returned <= checked and
         max(clock["end_ns"], teacher_end) <= checked, "Invalid triple reward dispatch clock")
    # These measure driver handoff and lead, never GPU kernel overlap.
    return dict(proof, **{k: clock[k] for k in _CLOCK[4:]}, balanced_uids=balanced,
                direct_uids=direct, direct_uid_sha256=digest(direct),
                verified_reward_sha256=scoring["records_sha256"], reward_checks=list(_EXTRA),
                verifier_to_dispatch_seconds=(dispatch-cpu_end)/1e9,
                dispatch_rpc_seconds=(returned-dispatch)/1e9,
                dispatch_lead_vs_teacher_seconds=(teacher_end-returned)/1e9,
                dispatch_lead_vs_update_seconds=(checked-returned)/1e9)


def verify_receipt(folder, identity):
    folder = Path(folder)
    proof = read(folder / _FILE)
    clock = {k: proof[k] for k in _CLOCK}
    need(proof == _receipt(folder, identity, clock, proof["balanced_uids"], proof["direct_uids"]),
         "Inconsistent triple forward evidence")
    need(proof["status"] == "PASS", "Student log probabilities did not overlap teacher RPCs")
    return proof


def verify_actor_batch(trainer, batch):
    """Require the exact order, inputs, domains, folds and rewards before any update."""
    import torch

    state = getattr(trainer, "_triple_actor_check", None)
    runtime = trainer.phase_runtime
    runtime.assert_training_ready()
    path = trainer.folder / _FILE
    cfg = trainer.config.mopd
    need(state is not None and cfg.get("triple_probe") is True and trainer.global_steps == 56
         and runtime.checkpoint.published_step == 55 and not path.exists(),
         "Missing, stale or reused early reward batch")
    view, clock, balanced = state
    direct = native._check_inputs(view, batch)
    phase.require_same_order(view.non_tensor_batch["data_source"], batch.non_tensor_batch["data_source"])
    need("di_aligned_probe" not in batch.batch, "Unexpected calibration batch")
    for key in _EXTRA:
        x, y = view.batch[key], batch.batch[key]
        need(x.dtype == y.dtype and torch.equal(x, y), f"Early reward batch mismatch: {key}")
    clock["actor_batch_verified_ns"] = monotonic_ns()
    proof = _receipt(trainer.folder, cfg.identity, clock, balanced, direct)
    write(path, proof)
    trainer._triple_actor_check = None
    runtime.recorder.event("triple_forward", "VERIFIED" if proof["status"] == "PASS" else "OBSERVED",
                           **{k:v for k,v in proof.items() if k not in ("balanced_uids", "direct_uids")})
    return proof


def install(trainer):
    cfg = trainer.config.mopd
    runtime = trainer.phase_runtime
    path = trainer.folder / _FILE
    need(cfg.get("triple_probe") is True and not cfg.get("dual_recovery")
         and not cfg.get("dual_training") and not cfg.get("validation_only") and cfg.direct_arm == "a"
         and (cfg.segment_start, cfg.segment_limit, cfg.scale_nodes) == (55, 56, 3)
         and runtime is trainer.async_rollout_manager.phase_runtime
         and runtime.checkpoint is trainer.checkpoint_manager and runtime.checkpoint.nodes == 3
         and len(runtime.checkpoint.replicas) == 6 and trainer.config.actor_rollout_ref.rollout.n == 1
         and not getattr(runtime, "_dual_forward", False) and not getattr(runtime, "_triple_forward", False)
         and not path.exists(), "Expected one isolated three-node A55 probe")
    runtime._triple_forward = True
    generate = runtime.generate
    pending = None
    started = False

    async def overlap(generation, scoring, *, validate, expected_count):
        async def score(batch):
            nonlocal pending, started
            need(runtime.state == "SCORING" and runtime.teachers.phase_state == "AWAKE"
                 and runtime.checkpoint.student_asleep and runtime.checkpoint.published_step == 55
                 and trainer.global_steps == 56 and not started and not path.exists()
                 and not hasattr(runtime, "_triple_early_callback"), "Unexpected or duplicate triple forward")
            started = True
            temperature = trainer.config.actor_rollout_ref.rollout.temperature
            # Independent TensorDict selections share read-only rollout storage.
            # Rebalancing indexes each selection into its own row order.
            student_view = native._view(batch, temperature)
            reward_view = native._view(batch, temperature)
            launched = False
            early = None

            async def student():
                with runtime.recorder.stage("student_old_logprob", step=56):
                    return await asyncio.to_thread(native._forward, trainer, student_view)

            async def dispatch(verified):
                nonlocal launched, early
                need(not launched and runtime.state == "SCORING" and runtime.checkpoint.student_asleep
                     and runtime.checkpoint.published_step == 55, "Stale or duplicate early reward dispatch")
                launched = True
                with runtime.recorder.stage("triple_reward_dispatch", step=56):
                    early = await asyncio.to_thread(_dispatch, trainer, reward_view, verified)

            runtime._triple_early_callback = dispatch
            try:
                forward, scored = await phase.await_all([student(), scoring(batch)])
            finally:
                del runtime._triple_early_callback
            need(early is not None, "Missing early reward dispatch")
            pending = forward, early
            return scored

        return await generate(generation, scoring if validate else score, validate=validate,
                              expected_count=expected_count)

    def consume(batch):
        nonlocal pending
        runtime.assert_training_ready()
        need(pending is not None and trainer.global_steps == 56 and runtime.checkpoint.published_step == 55
             and not path.exists(), "Missing, stale or reused triple forward")
        (view, result, clock), (early, dispatch_clock) = pending
        pending = None
        balanced = native._check_inputs(view, batch)
        trainer._triple_actor_check = early, {**clock, **dispatch_clock}, balanced
        return result

    runtime.generate = overlap
    trainer._compute_old_log_prob = consume
