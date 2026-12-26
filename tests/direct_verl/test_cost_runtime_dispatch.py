"""CPU replay of shared scoring, translated metadata, and the dual forward."""
import asyncio
from pathlib import Path

import numpy as np
import pytest
import torch

from d4_mopd.phase_runtime import FIELDS
from d4_teachers.common import read
from direct_verl import cost_runtime as run, cost_topology as topology
from test_cost_runtime import inputs as config_inputs
from test_dual_forward import probe  # noqa: F401
from test_scale_scoring import inputs  # noqa: F401


@pytest.mark.parametrize("case,method", [("single", "single_probe"), ("d3", "native")])
def test_deferred_teacher_dispatch_without_reward(tmp_path, inputs, case, method):
    manager, _, batch, finished = inputs
    manager.config = run.compose(*config_inputs(tmp_path, case, method))
    reference = asyncio.run(manager.agent_loop_workers[0].score_teacher_batch.remote(batch))
    scored = asyncio.run(topology.score_teachers(manager, batch, 171))
    assert scored is batch and not finished.is_set() and "influence_reward" not in batch.batch
    for key in ("teacher_ids", "teacher_logprobs"):
        torch.testing.assert_close(scored.batch[key], reference.batch[key], rtol=0, atol=0)
    proof = topology.verify_teachers(tmp_path, "test", 171)
    assert proof["transported_positions"] < proof["full_width"] * 2048
    assert proof["verifier_workers"] == 0
    with pytest.raises(RuntimeError, match="duplicate"):
        asyncio.run(topology.score_teachers(manager, batch, 171))


def test_balanced_forward_and_parallel_teachers(tmp_path, inputs, probe):
    manager, _, batch, finished = inputs
    trainer, _, _, _, started = probe
    config = run.compose(*config_inputs(tmp_path, "vanilla", "native"))
    config.actor_rollout_ref.rollout.temperature = .75
    trainer.config = manager.config = config
    trainer.global_steps = 171
    manager.phase_runtime = trainer.phase_runtime
    trainer.checkpoint_manager.published_step = 170
    trainer.async_rollout_manager = manager
    topology.init_replica(trainer)
    batch.batch["input_ids"] = torch.cat([batch.batch["prompts"], batch.batch["responses"]], dim=1)
    batch.batch["position_ids"] = batch.batch["attention_mask"].cumsum(1)
    batch.non_tensor_batch["multi_modal_inputs"] = np.array([{} for _ in range(2048)], dtype=object)

    async def scoring(data):
        return await topology.score_teachers(manager, data, 171)

    async def generate():
        return batch

    result = asyncio.run(trainer.phase_runtime.generate(generate, scoring, validate=False, expected_count=2048))
    assert started.is_set() and not finished.is_set() and result is batch
    assert trainer.phase_runtime.teachers.phase_state == "ASLEEP"
    batch.non_tensor_batch["uid"] = batch.non_tensor_batch[FIELDS[0]].copy()
    trainer._balance_batch(batch, metrics={})
    batch.meta_info.update(temperature=.75, global_token_num=batch.batch["attention_mask"].sum(-1).tolist(),
                           images_seqlens=[])
    assert topology.score(trainer, batch) is None
    actual, _ = trainer._compute_old_log_prob(batch)
    ref, _ = type(trainer)._compute_old_log_prob(trainer, batch)
    assert torch.equal(actual.batch["old_log_probs"], ref.batch["old_log_probs"])
    proof = read(Path(trainer.folder) / "dual_forward_171.json")
    assert proof["cpu_overlap_seconds"] is None and proof["weight_step"] == 170
    assert proof["balanced_uid_sha256"] != proof["source_uid_sha256"]
    with pytest.raises(RuntimeError, match="reused"):
        trainer._compute_old_log_prob(batch)
