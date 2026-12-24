"""CPU replay with genuine verl balancing, packing and logprob reconstruction."""
import asyncio
from pathlib import Path
import threading
from time import monotonic_ns
from types import SimpleNamespace as Obj

import numpy as np
import pytest
import torch

from d4_mopd.phase_runtime import PhaseRuntime, FIELDS
from d4_teachers.common import digest, read, write
from direct_verl import dual_forward as df


@pytest.fixture
def probe(tmp_path, monkeypatch):
    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    from omegaconf import OmegaConf
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorData
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.tensordict_utils import get

    n = 2048
    uid = np.array([f"u{i}" for i in range(n)], dtype=object)
    ids = torch.arange(1, 5*n+1).view(n, 5)
    mask = torch.ones_like(ids)
    mask[::2, 0], mask[::3, -1] = 0, 0
    batch = DataProto(batch=TensorDict(dict(input_ids=ids, position_ids=mask.cumsum(1),
                      attention_mask=mask, response_mask=mask[:, 2:], prompts=ids[:, :2],
                      responses=ids[:, 2:]), batch_size=n), non_tensor_batch={
                      FIELDS[0]:uid, "multi_modal_inputs":np.array([{} for _ in range(n)], dtype=object)},
                      meta_info={"timing":{"foo":1}})
    started, done = threading.Event(), threading.Event()
    checkpoint = Obj(nodes=2, published_step=55, student_asleep=False, replicas=range(4))
    teachers = Obj(phase_state="ASLEEP")

    async def sleep():
        checkpoint.student_asleep = True

    async def wake():
        assert checkpoint.student_asleep
        teachers.phase_state = "AWAKE"

    async def stop():
        assert done.is_set()
        teachers.phase_state = "ASLEEP"

    def forward(data):
        assert get(data, "temperature") == .75 and not get(data, "compute_loss")
        assert get(data, "calculate_entropy")
        assert get(data, "global_token_num") == data["attention_mask"].sum(-1).tolist()
        assert checkpoint.student_asleep
        if not done.is_set():
            assert teachers.phase_state == "AWAKE"
        started.set()
        tokens = data["input_ids"].float()
        done.set()
        return dict(entropy=tokens, log_probs=tokens, metrics=NonTensorData({"mfu":.25}))

    async def score(data):
        start = monotonic_ns()
        assert await asyncio.to_thread(started.wait, 20)
        assert data is batch and list(uid) == list(data.non_tensor_batch[FIELDS[0]])
        records = [dict(uid=u) for u in uid]
        end = monotonic_ns()
        write(tmp_path/"influence_verifier/step_56/scores.json",dict(records=records))
        write(tmp_path/"scoring_step_56.json", dict(step=56, status="PASS", rows=n,
              records_sha256=digest(records), calls=[dict(start_ns=start,end_ns=end)],
              cpu_start_ns=start,cpu_end_ns=end))
        for key in ("teacher_ids","teacher_logprobs"):
            data.batch[key] = torch.ones((n, 5, 1))
        return data

    async def generation():
        return batch

    teachers.wake_teachers, teachers.sleep_teachers = wake, stop
    checkpoint.sleep_replicas = sleep
    runtime = PhaseRuntime(checkpoint,teachers)
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create(dict(mopd=dict(dual_recovery=True,direct_arm="a",identity="run",
                    segment_start=55,segment_limit=56,scale_nodes=2),trainer=dict(balance_batch=True),
                    actor_rollout_ref=dict(actor={},rollout=dict(n=1,temperature=.75))))
    trainer.phase_runtime, trainer.global_steps, trainer.folder = runtime, 56, tmp_path
    trainer.async_rollout_manager = Obj(phase_runtime=runtime)
    trainer.checkpoint_manager = checkpoint
    trainer.actor_rollout_wg = Obj(_dispatch_info={"actor":[0,1,2,3]},compute_log_prob=forward)
    return trainer, batch, generation, score, started


def _run(probe):
    trainer, batch, generation, score, _ = probe
    df.install(trainer)
    result = asyncio.run(trainer.phase_runtime.generate(generation, score, validate=False, expected_count=len(batch)))
    assert result is batch and trainer.phase_runtime.state == "IDLE"
    assert batch.meta_info == {"timing":{"foo":1}} and "uid" not in batch.non_tensor_batch
    batch.non_tensor_batch["uid"] = batch.non_tensor_batch[FIELDS[0]].copy()
    trainer._balance_batch(batch, metrics={})
    batch.meta_info.update(temperature=.75, global_token_num=batch.batch["attention_mask"].sum(-1).tolist(),
                           images_seqlens=[])
    return trainer, batch


def test_native_balanced_forward_matches_serial(probe):
    trainer, batch = _run(probe)
    lp, mfu = trainer._compute_old_log_prob(batch)
    ref, _ = type(trainer)._compute_old_log_prob(trainer,batch)
    assert mfu == .25
    for key in ("old_log_probs","entropys"):
        assert torch.equal(lp.batch[key],ref.batch[key])
    proof = df.verify_receipt(trainer.folder, "run")
    assert proof["balanced_uid_sha256"] != proof["source_uid_sha256"]
    assert 0 < proof["teacher_overlap_seconds"] <= proof["actor_seconds"]
    with pytest.raises(RuntimeError, match="reused"):
        trainer._compute_old_log_prob(batch)
    path = trainer.folder/"dual_forward_56.json"
    write(path,dict(read(path), actor_seconds=0))
    with pytest.raises(RuntimeError, match="evidence"):
        df.verify_receipt(trainer.folder,"run")


@pytest.mark.parametrize("key", ["position_ids","uid","temperature"])
def test_reject_changed_inputs(probe,key):
    trainer, batch = _run(probe)
    if key=="uid":
        batch.non_tensor_batch[key][0] = "other"
    elif key=="temperature":
        batch.meta_info[key]=.6
    else:
        batch.batch[key][0,0]+=1
    with pytest.raises(RuntimeError):
        trainer._compute_old_log_prob(batch)
    assert not (trainer.folder/"dual_forward_56.json").exists()


def test_validation_unchanged_and_failure_joins(probe):
    trainer, batch, generation, _, started = probe
    df.install(trainer)
    runtime = trainer.phase_runtime
    async def fail(data):
        raise RuntimeError("teacher error")
    assert asyncio.run(runtime.generate(generation, fail, validate=True, expected_count=2048)) is batch
    assert not started.is_set()
    with pytest.raises(RuntimeError,match="teacher error"):
        asyncio.run(runtime.generate(generation,fail,validate=False,expected_count=2048))
    assert started.is_set() and runtime.state=="FAILED"
    with pytest.raises(RuntimeError,match="failed"):
        trainer._compute_old_log_prob(batch)


def test_no_live_training_hook(probe):
    trainer = probe[0]
    trainer.config.mopd.dual_recovery = False
    with pytest.raises(RuntimeError,match="isolated"):
        df.install(trainer)


def test_rpc_overlap_does_not_double_count():
    times = dict(start_ns=2,end_ns=105,actor_start_ns=10,actor_end_ns=100)
    scoring = dict(cpu_start_ns=1,cpu_end_ns=20,calls=[dict(start_ns=a,end_ns=b)
                    for a,b in [(90,112),(5,35),(10,40),(45,50)]])
    assert df._timings(times,scoring)["teacher_overlap_seconds"] == 45 / 1e9
    scoring["calls"]=[dict(start_ns=100,end_ns=120)]
    assert df._timings(times, scoring)["teacher_overlap_seconds"] == 0


def test_nonoverlap_retains_diagnostic_but_fails_acceptance(probe):
    trainer, batch = _run(probe)
    scoring = trainer.folder / "scoring_step_56.json"
    write(scoring, dict(read(scoring), calls=[dict(start_ns=1, end_ns=2)]))
    lp, _ = trainer._compute_old_log_prob(batch)
    assert len(lp) == 2048
    proof = read(trainer.folder / "dual_forward_56.json")
    assert proof["status"] == "NO_OVERLAP" and proof["teacher_overlap_seconds"] == 0
    with pytest.raises(RuntimeError, match="overlap"):
        df.verify_receipt(trainer.folder, "run")
