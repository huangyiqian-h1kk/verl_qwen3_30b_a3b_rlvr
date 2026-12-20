"""Exercise real CPU DataProto, teacher postprocessing, and Direct row checks."""
import asyncio
from pathlib import Path
from types import SimpleNamespace as Obj
import threading

import numpy as np
import pytest
import torch

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import StageRecorder, FIELDS, sequence_digest
from d4_teachers.common import read, write
from direct_verl import reward, scale_scoring as sc
from multidomain.common import digest


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    local = Path(__file__).resolve().parents[3] / "upstream_verl"
    if local.exists():
        monkeypatch.syspath_prepend(str(local))
    from verl import DataProto
    from tensordict import TensorDict
    from d4_mopd.phase_runtime import PhasedAgentLoopWorker

    n = 2048
    p, r = 9, 12
    uids = [f"u{i}" for i in range(n)]
    labels = [d for d, count in zip(DOMAINS, (939, 475, 369, 265)) for _ in range(count)]
    prompts, responses = torch.zeros(n, p, dtype=torch.long), torch.zeros(n, r, dtype=torch.long)
    attention = torch.zeros(n, p+r, dtype=torch.long)
    lengths_p, lengths_r, hashes, extra, truths, raw, table = [], [], [], [], [], [], {}
    for i, d in enumerate(labels):
        a, b = 2 + i % 5, 3 + i % 8
        prompt, response = [11] * (a - 1) + [i+1], [i+1] * b
        prompts[i, -a:] = torch.tensor(prompt)
        responses[i, :b] = torch.tensor(response)
        attention[i, p-a:p+b] = 1
        raw.append(str(response))
        lengths_p.append(a)
        lengths_r.append(b)
        hashes.append(sequence_digest(prompt + response))
        key, prompt_sha = "x"+str(i), digest(prompt)
        extra.append(dict(split="train", domain=d, sample_id=key, source="src", prompt_tokens=a,
                          prompt_token_hash=prompt_sha, generation_max_tokens=24))
        table[key] = (d, "src", prompt_sha, reward._sha("{}"))
        truths.append(dict(ground_truth="{}"))

    def array(data):
        return {k: np.array(v, dtype=object) for k, v in data.items()}

    data = DataProto(batch=TensorDict(dict(prompts=prompts, responses=responses,
                     response_mask=attention[:, p:], attention_mask=attention,
                     rm_scores=torch.zeros_like(responses).float()), batch_size=n),
                     non_tensor_batch=array(dict(raw_completion=raw, **dict(zip(
                         FIELDS, [uids, labels, hashes, lengths_p, lengths_r])))))
    original = DataProto(non_tensor_batch=array(dict(uid=uids, data_source=labels,
                         extra_info=extra, reward_model=truths)), meta_info=dict(global_steps=1))
    path = tmp_path / "manifest.json"
    write(path, dict(verifier_identity="frozen", data_summary={"train":{"sha256":"test"}},
                     spec=dict(train_batch_size=n, updates=200), data={"train":["fixtures"]}))
    tokenizer = Obj(pad_token_id=0, decode=lambda ids, **kwargs: str(ids))
    manager = Obj(config=Obj(mopd=Obj(manifest_path=path)), scale_folder=tmp_path,
                  scale_tokenizer=tokenizer, phase_runtime=Obj(recorder=StageRecorder(), state="SCORING",
                  teachers=Obj(phase_state="AWAKE"), checkpoint=Obj(student_asleep=True)))
    monkeypatch.setattr(reward, "_inventory", lambda *args: table)
    teacher_started, verifier_finished = threading.Event(), threading.Event()

    async def compute(sequence_ids, routing_key):
        teacher_started.set()
        assert routing_key == labels[sequence_ids[-1]-1]
        ids = torch.tensor(sequence_ids[1:]+[0], dtype=torch.int32).view(-1, 1)
        return ids, -ids.float()

    async def send(piece):
        worker = Obj(config={"mopd":{"execution_profile":"joint_rollout","d3_joint_rollout":True}},
                     distillation_enabled=True, teacher_server_manager=Obj(compute_teacher_logprobs_single=compute),
                     tokenizer=tokenizer)
        return await PhasedAgentLoopWorker.score_teacher_batch(worker, piece)

    def frozen(requests, manifest, folder, workers):
        assert len(requests) == n and workers == 16 and teacher_started.wait(10)
        verifier_finished.set()
        return [dict(req["key"], score=(i % 3)/2, parse_error=False, verifier_timeout=False,
                     verifier_repaired=False, verifier_retry_count=0) for i,req in enumerate(requests)]

    monkeypatch.setattr(reward, "_score", frozen)
    manager.agent_loop_workers = [Obj(score_teacher_batch=Obj(remote=send)) for _ in range(8)]
    return manager, original, data, verifier_finished


def test_native_teacher_padding_and_reordered_rewards(inputs, tmp_path):
    manager, original, data, finished = inputs
    # Compare to the same pinned native scoring call on the original full
    # padding. No GPU or actual model is used in this replay.
    ref = asyncio.run(manager.agent_loop_workers[0].score_teacher_batch.remote(data))
    result = asyncio.run(sc.parallel_score(manager, original, data))
    assert finished.is_set() and result is data and "influence_reward" not in data.batch
    for k in ("teacher_ids", "teacher_logprobs"):
        torch.testing.assert_close(data.batch[k], ref.batch[k], rtol=0, atol=0)
    receipt = sc.verify_receipt(tmp_path, 1)
    assert receipt["transported_positions"] < receipt["full_width"]*2048
    assert 0 < receipt["overlap_seconds"] <= min(receipt["teacher_seconds"], receipt["verifier_seconds"])
    assert [receipt["domains"][d]["rows"] for d in DOMAINS] == [939,475,369,265]
    data.non_tensor_batch.update(original.non_tensor_batch)
    data.batch["token_level_rewards"] = data.batch["rm_scores"].clone()
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(44))
    data.reorder(order)
    args = (data, manager.scale_tokenizer, manager.config.mopd.manifest_path, tmp_path, 1)
    first = data.batch["responses"][0,0].item()
    data.batch["responses"][0,0] = 10001
    with pytest.raises(RuntimeError, match="lineage"):
        sc.attach_rewards(*args)
    data.batch["responses"][0,0] = first
    summary = sc.attach_rewards(*args)
    assert summary["rows"] == 2048 and not data.batch["token_level_rewards"].any()
    torch.testing.assert_close(data.batch["influence_reward"], (order % 3).float() / 2)
    with pytest.raises(RuntimeError, match="leaked"):
        sc.attach_rewards(*args)
    path = tmp_path / "scoring_step_1.json"
    receipt = read(path)
    receipt["calls"][0]["rows"][0] = receipt["calls"][0]["rows"][1]
    write(path, receipt)
    with pytest.raises(RuntimeError, match="duplicate"):
        sc.verify_receipt(tmp_path, 1)


@pytest.mark.parametrize("key", ["attention_mask", "response_mask"])
def test_invalid_discarded_padding(inputs, key):
    manager, _, data, _ = inputs
    data.batch[key][0, -1] = 1
    with pytest.raises(RuntimeError, match="beyond teacher lengths"):
        asyncio.run(sc._teachers(data, manager.agent_loop_workers, 0))


def test_teacher_failure_does_not_publish_scores(inputs, tmp_path):
    manager, original, data, finished = inputs

    async def fail(_):
        await asyncio.sleep(.001)
        raise RuntimeError("native teacher failed")

    manager.agent_loop_workers[1].score_teacher_batch.remote = fail
    with pytest.raises(RuntimeError, match="native teacher failed"):
        asyncio.run(sc.parallel_score(manager, original, data))
    assert finished.is_set() and not (tmp_path / "scoring_step_1.json").exists()
    assert "teacher_ids" not in data.batch and "influence_reward" not in data.batch


def test_dispatch_prioritizes_each_teacher_and_releases_clients():
    domains = list(DOMAINS) * 80
    lengths = list(range(1, len(domains)+1))
    active, assigned = set(), []

    async def call(worker, rows):
        assert worker not in active
        active.add(worker)
        assert len({domains[i] for i in rows}) == 1
        assigned.append((worker, domains[rows[0]]))
        await asyncio.sleep(.005 if worker == 0 else 0)
        active.remove(worker)
        return 500

    trace = asyncio.run(sc._dispatch(range(4), domains, lengths, call))
    assert {d for _,d in assigned[:4]} == set(DOMAINS)
    assert sum(w == 0 for w, _ in assigned) == 1
    assert sorted(i for c in trace for i in c["rows"]) == list(range(len(domains)))
