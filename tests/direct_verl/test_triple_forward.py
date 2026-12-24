"""CPU replay with verl packing, teacher scoring, frozen verifier and delayed RPCs."""
import asyncio
import threading
from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from d4_teachers.common import read, write
from direct_verl import engine, scale_scoring, triple_forward as tf
from test_dual_forward import probe  # noqa: F401
from test_scale_scoring import inputs  # noqa: F401


def _trainer(probe):
    trainer = probe[0]
    trainer.config.mopd.update(dict(triple_probe=True, dual_recovery=False, scale_nodes=3))
    trainer.checkpoint_manager.nodes = 3
    trainer.checkpoint_manager.replicas = range(6)
    trainer.actor_rollout_wg._dispatch_info = {"actor":[0, 0, 0, 0, 1, 1, 1, 1]}
    return trainer


@pytest.fixture
def replay(probe, inputs, monkeypatch):
    from direct_verl import triple_reward, scale_engine
    from verl.utils import tensordict_utils as tu
    trainer = _trainer(probe)
    trainer.config.distillation = dict(enabled=True)
    trainer.distillation_config = Obj(distillation_loss=Obj(loss_settings=Obj(use_topk=False)))
    trainer.config.actor_rollout_ref.rollout.multi_turn = dict(enable=False)
    trainer.config.actor_rollout_ref.actor.update(dict(calculate_entropy=False, entropy_coeff=0.,
            ppo_mini_batch_size=2048, ppo_epochs=1, data_loader_seed=42, shuffle=False))
    trainer.triple_sync = dict(step=55)
    actual_start = triple_reward.start
    early_fingerprints = []

    def fingerprints(packed):
        assert tu.get(packed, "global_batch_size") == tu.get(packed, "mini_batch_size") == 2048
        assert tu.get(packed, "epochs") == 1 and not tu.get(packed, "dataloader_kwargs")["shuffle"]
        assert tu.get(packed, "temperature") == .75 and packed["influence_reward"].dtype == torch.float32
        counts = packed["di_domain"].bincount()
        for rank, piece in enumerate(tu.chunk_tensordict(packed, 2)):
            assert len(piece) == 1024
            piece["di_count"] = counts[piece["di_domain"]]
            yield scale_engine.fingerprint(piece, rank, 56, rank, [], [])

    def reward_worker(packed):
        assert "teacher_logprobs" not in packed and "old_log_probs" not in packed
        early_fingerprints.extend(fingerprints(packed))
        return list(range(8))

    trainer.triple_groups = {3: Obj(triple_backward=reward_worker)}
    manager, original, data, verified = inputs
    trainer.config.mopd.manifest_path = str(manager.config.mopd.manifest_path)
    manager.config = trainer.config
    trainer.async_rollout_manager = manager
    manager.phase_runtime = trainer.phase_runtime
    original.meta_info["global_steps"] = 56
    data.batch["input_ids"] = torch.cat([data.batch["prompts"], data.batch["responses"]], dim=1)
    data.batch["position_ids"] = data.batch["attention_mask"].cumsum(dim=1)
    data.non_tensor_batch["multi_modal_inputs"] = np.array([{} for _ in range(len(data))], dtype=object)
    serving, dispatched, student = threading.Event(), threading.Event(), threading.Event()
    send = manager.agent_loop_workers[0].score_teacher_batch.remote
    actor = trainer.actor_rollout_wg.compute_log_prob

    async def teacher(piece):
        serving.set()
        result = await send(piece)
        # Keep RPC live until early dispatch and student actor call, so the
        # test would deadlock if the controller waited for teacher completion.
        assert await asyncio.to_thread(dispatched.wait, 15)
        assert await asyncio.to_thread(student.wait, 15)
        return result

    def forward(batch):
        assert serving.wait(15)
        result = actor(batch)
        student.set()
        return result

    def start(owner, early):
        assert owner is trainer and not dispatched.is_set() and verified.is_set()
        assert "teacher_ids" not in data.batch and "influence_reward" not in data.batch
        assert set(early.batch.keys()) == set(tf.native._INPUTS + tf._EXTRA)
        assert set(early.non_tensor_batch) == {"multi_modal_inputs", "data_source", "uid"}
        ids = torch.tensor([int(u[1:]) for u in early.non_tensor_batch["uid"]])
        torch.testing.assert_close(early.batch["influence_reward"], (ids % 3).float()/2, rtol=0, atol=0)
        assert (early.batch["di_step"] == 56).all() and not early.batch["di_probe"].any()
        assert trainer.phase_runtime.state == "SCORING"
        actual_start(owner, early)
        dispatched.set()

    monkeypatch.setattr(triple_reward, "start", start)
    trainer.actor_rollout_wg.compute_log_prob = forward
    for worker in manager.agent_loop_workers:
        worker.score_teacher_batch.remote = teacher

    async def generate():
        return data

    async def score(batch):
        return await scale_scoring.parallel_score(manager, original, batch)

    tf.install(trainer)
    runtime = trainer.phase_runtime
    result = asyncio.run(runtime.generate(generate, score, validate=False, expected_count=2048))
    assert result is data and dispatched.is_set() and student.is_set()
    assert runtime.state == "IDLE" and not hasattr(runtime, "_triple_early_callback")
    assert "uid" not in data.non_tensor_batch
    scale_scoring.verify_receipt(trainer.folder, 56)
    data.non_tensor_batch.update(original.non_tensor_batch)
    data.batch["token_level_rewards"] = data.batch["rm_scores"].clone()
    trainer._balance_batch(data, metrics={})
    data.meta_info.update(temperature=.75, global_token_num=data.batch["attention_mask"].sum(-1).tolist(),
                          images_seqlens=[])
    lp, mfu = trainer._compute_old_log_prob(data)
    assert mfu == .25
    ref, _ = type(trainer)._compute_old_log_prob(trainer, data)
    for key in ("old_log_probs", "entropys"):
        torch.testing.assert_close(lp.batch[key], ref.batch[key], rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="reused"):
        trainer._compute_old_log_prob(data)
    data.batch["old_log_probs"] = lp.batch["old_log_probs"]
    scale_scoring.attach_rewards(data, manager.scale_tokenizer, trainer.config.mopd.manifest_path, trainer.folder, 56)
    engine.prepare_batch(data, data.batch["influence_reward"].tolist(), step=56, probe=False)
    def student_worker(packed):
        assert "teacher_logprobs" in packed and "old_log_probs" in packed
        assert list(fingerprints(packed)) == early_fingerprints
        return tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": {"mfu": 0.1}})

    assert trainer.triple_early == list(range(8))
    type(trainer)._update_actor(triple_reward._proxy(trainer, student_worker), data)
    return trainer, data


def test_concurrent_forward_and_early_reward(replay):
    trainer, batch = replay
    tf.verify_actor_batch(trainer, batch)
    proof = tf.verify_receipt(trainer.folder, "run")
    assert len({proof[k+"_uid_sha256"] for k in ("direct","balanced","source")}) == 3
    assert 0 < proof["teacher_overlap_seconds"] <= proof["actor_seconds"]
    assert 0 < proof["dispatch_lead_vs_teacher_seconds"] <= proof["dispatch_lead_vs_update_seconds"]
    assert list(batch.non_tensor_batch["uid"]) == proof["direct_uids"]
    with pytest.raises(RuntimeError, match="reused"):
        tf.verify_actor_batch(trainer, batch)
    location = trainer.folder/tf._FILE
    write(location, dict(read(location), early_prepare_ns=1))
    with pytest.raises(RuntimeError, match="clock"):
        tf.verify_receipt(trainer.folder, "run")


def test_early_dispatch_checks_actual_direct_batch(replay):
    trainer, batch = replay
    for key in ("position_ids", "influence_reward", "di_domain", "di_fold", "di_step"):
        batch.batch[key][0] += 1
        with pytest.raises(RuntimeError, match=key):
            tf.verify_actor_batch(trainer, batch)
        batch.batch[key][0] -= 1
    batch.non_tensor_batch["uid"][0] = "changed"
    with pytest.raises(RuntimeError, match="reordered"):
        tf.verify_actor_batch(trainer, batch)
    assert not (trainer.folder/tf._FILE).exists()


def test_production_cannot_install(probe):
    trainer = _trainer(probe)
    for key, val in (("triple_probe", False), ("dual_recovery", True), ("direct_arm", "b"),
                     ("segment_limit", 200), ("segment_start", 60), ("scale_nodes", 2)):
        orig = trainer.config.mopd[key]
        trainer.config.mopd[key] = val
        with pytest.raises(RuntimeError, match="isolated"):
            tf.install(trainer)
        trainer.config.mopd[key] = orig
    tf.install(trainer)
    with pytest.raises(RuntimeError, match="isolated"):
        tf.install(trainer)


def test_validation_unmodified_and_failed_scoring_cleans_callback(probe):
    trainer, batch, generation, _, started = probe
    tf.install(_trainer(probe))
    runtime = trainer.phase_runtime

    async def fail(_):
        raise RuntimeError("teacher error")

    assert asyncio.run(runtime.generate(generation, fail, validate=True, expected_count=2048)) is batch
    assert not started.is_set()
    with pytest.raises(RuntimeError, match="teacher error"):
        asyncio.run(runtime.generate(generation, fail, validate=False, expected_count=2048))
    assert started.is_set() and runtime.state == "FAILED"
    assert not hasattr(runtime, "_triple_early_callback")
    with pytest.raises(RuntimeError, match="failed"):
        trainer._compute_old_log_prob(batch)
