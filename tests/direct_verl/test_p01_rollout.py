"""Isolated CPU checks for the durable P01 draw; no Ray cluster required."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from d4_mopd.phase_runtime import FIELDS, sequence_digest
from direct_verl import p01_rollout as p
from direct_verl import scale_topology as scale
from direct_verl.scale_rollout import SlotRouter


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("DIRECT_P01_DIR", str(tmp_path))
    monkeypatch.setenv("DIRECT_P01_CASE", "a10")
    return tmp_path / "rollout"


def inputs(i):
    return ([1] * (i+1), dict(temperature=1., top_k=-1, top_p=1., repetition_penalty=1.,
                                logprobs=False, max_tokens=5), i,
            dict(domain=p.DOMAINS[i], source="original", split="train", sample_id=f"id{i}"))


def result(i):
    return NS(token_ids=[11+i, 12], log_probs=[-.2, -.5], stop_reason="completed", num_preempted=0,
              extra_fields={"global_steps":10},
              routed_experts=np.tile(np.arange(8, dtype=np.int32), (i+2, p.LAYERS, 1)))


def server(monkeypatch, example):
    source = Path(__file__).resolve().parents[3] / "upstream_verl"
    if source.exists():
        monkeypatch.syspath_prepend(str(source))
    from omegaconf import OmegaConf

    c = OmegaConf.create({"actor_rollout_ref":{"rollout":{"name":"vllm"}}})
    events = []
    def rpc(fn):
        async def remote(*args, **kw):
            events.append((args,kw))
            return fn(*args, **kw)
        return NS(remote=remote)
    srv = NS(generate=rpc(lambda **kw: example))
    lb = NS(acquire=rpc(lambda *a: (2,srv)), complete=rpc(lambda *a: None))
    return scale.ScaleClient(config=c, load_balancer_handle=lb), events


def test_new_and_retry(root, monkeypatch):
    sample = result(1)
    sample.extra_fields["num_cached_tokens"] = 1
    client, events = server(monkeypatch, sample)
    params = inputs(1)
    a = asyncio.run(p.generate(client, "req", *params))
    assert not params[1]["logprobs"]
    assert a.extra_fields["p01_cache_hit"] == 0
    assert a.log_probs is a.routed_experts is None
    assert [e[0] for e in events] == [("req",1,2,5), (), ("req",2,2,10)]
    assert events[1][1]["sampling_params"]["logprobs"] is True
    row = p.read_row(1)
    assert row["num_cached_tokens"] == 1
    assert row["routes"].dtype == np.uint8
    np.testing.assert_array_equal(row["routes"], sample.routed_experts)
    assert row["ids"].tolist() == [1,1,12,12] and row["prompt_len"] == 2
    assert row["ids"].base is row["log_probs"].base is None
    np.testing.assert_allclose(row["log_probs"], [-.2,-.5])
    assert (root/"0001.bin").stat().st_size < sample.routed_experts.nbytes
    events.clear()
    b = asyncio.run(p.generate(client, "rerun", *params))
    assert b.token_ids == a.token_ids and b.extra_fields["p01_cache_hit"] == 1
    assert b.extra_fields["p01_cache_sha"] == a.extra_fields["p01_cache_sha"]
    assert [e[0] for e in events] == [("rerun",1,2,5), ("rerun",2,2,10)]
    assert not client._requests
    with pytest.raises(RuntimeError, match="Foreign"):
        asyncio.run(p.generate(client, "wrong", [2,1], *params[1:]))
    path = root/"0001.bin"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="Corrupt"):
        asyncio.run(p.generate(client, "corrupt", *params))
    assert len(events) == 2


@pytest.mark.parametrize("fault", ["stale", "duplicate", "range", "shape", "nan", "aborted", "recipe"])
def test_unverified_never_published(root, fault, monkeypatch):
    sample = result(0)
    args = inputs(0)
    if fault == "stale":
        sample.extra_fields["global_steps"] = 9
    elif fault == "duplicate":
        sample.routed_experts[0,2,1] = 0
    elif fault == "range":
        sample.routed_experts[1,47,7] = 128
    elif fault == "shape":
        sample.routed_experts = sample.routed_experts[1:]
    elif fault == "nan":
        sample.log_probs[0] = float("nan")
    elif fault == "aborted":
        sample.stop_reason = "aborted"
    else:
        args[1]["top_p"] = .9
    client, _ = server(monkeypatch, sample)
    with pytest.raises(RuntimeError):
        asyncio.run(p.generate(client, "bad", *args))
    assert not (root/"0000.bin").exists()


def test_restore_scores_on_reordered_draw(root, monkeypatch):
    monkeypatch.setattr(p,"BATCH",2)
    monkeypatch.setitem(p.DRAWS, "a10", p.digest(["id0","id1"]))
    info = {"p01_cache_row":[1,0], "p01_cache_hit":[0,0], "p01_cache_sha":[],
            "data_source":[], "extra_info":[], FIELDS[2]:[], FIELDS[3]:[], FIELDS[4]:[2,2]}
    for i in [1,0]:
        sample = result(i)
        client, _ = server(monkeypatch, sample)
        ids, params, _, extra = inputs(i)
        answer = asyncio.run(p.generate(client, f"req{i}", ids, params, i, extra))
        info["p01_cache_sha"].append(answer.extra_fields["p01_cache_sha"])
        info["data_source"].append(extra["domain"])
        info["extra_info"].append(extra)
        info[FIELDS[2]].append(sequence_digest(ids + sample.token_ids))
        info[FIELDS[3]].append(len(ids))
    data = dict(prompts=torch.tensor([[1,1],[0,1]]),
                teacher_ids=torch.arange(10, dtype=torch.int32).view(2,5,1),
                teacher_logprobs=-torch.arange(10).float().view(2,5,1),
                old_log_probs=-torch.arange(6).float().view(2,3), influence_reward=torch.tensor([1.,0.]))
    batch = NS(batch=data,non_tensor_batch=info)
    p.attach_rows(batch,11)
    assert data.pop("p01_row").tolist() == [1,0]
    receipt = json.loads((root/"complete.json").read_bytes())
    assert receipt["response_tokens"] == 4 and receipt["prompt_tokens"] == 3
    assert receipt["ordered_ids"] == p.DRAWS["a10"] and len(receipt["scores_sha256"]) == 64
    for k,v in data.items():
        data[k] = v.flip(0)
    for k,v in info.items():
        info[k] = v[::-1]
    info["p01_cache_hit"] = [1,1]
    data["teacher_logprobs"].fill_(-7.)
    data["old_log_probs"].fill_(-8.)
    p.attach_rows(batch,11)
    assert data.pop("p01_row").tolist() == [0,1]
    assert data["old_log_probs"].tolist() == [[-3.,-4.,-8.],[0.,-1.,-8.]]
    assert data["teacher_logprobs"].squeeze(-1).tolist() == [[-7.,-6.,-7.,-8.,-7.],[0.,-1.,-2.,-3.,-7.]]
    data["influence_reward"][0] = 1.
    with pytest.raises(RuntimeError, match="influence_reward"):
        p.attach_rows(batch,11)
    data["influence_reward"][0] = 0.
    info["p01_cache_sha"].reverse()
    with pytest.raises(RuntimeError, match="route/response"):
        p.attach_rows(batch,11)
    info["p01_cache_row"] = [0,0]
    with pytest.raises(RuntimeError, match="repeated"):
        p.attach_rows(batch,11)
    assert json.loads((root/"complete.json").read_bytes()) == receipt


def test_full_cache_completion_routes(root, monkeypatch):
    client, _ = server(monkeypatch, result(0))
    dispatch = SlotRouter([None]*4, 10, dict.fromkeys(p.DOMAINS, 10), validation_batch=1024,
                          fast_validation=True, dual_training=True)
    dispatch.begin(11, 10, list(p.DOMAINS)*512)
    async def complete(*args):
        dispatch.complete(*args)
    client._load_balancer = NS(acquire=NS(remote=dispatch.acquire), complete=NS(remote=complete))
    async def restore():
        await asyncio.gather(*(client.restore_p01(str(i), i, [1], {"max_tokens":5}, 2, 10)
                               for i in range(2048)))
    asyncio.run(restore())
    rows, stats = dispatch.finish(11)
    assert len(rows) == 2048 and stats["response_tokens"] == 4096
    assert not client._requests and stats["prompts_by_replica"] == [512]*4


@pytest.mark.parametrize("diag", [True, False])
def test_actual_mopd_agent_path(root, monkeypatch, diag):
    sample = result(1)
    client, events = server(monkeypatch, sample)
    from d4_mopd.agent_loop import MOPDAgentLoop
    from multidomain import agent_loop
    from multidomain.common import digest
    if not diag:
        monkeypatch.delenv("DIRECT_P01_DIR")
        monkeypatch.delenv("DIRECT_P01_CASE")
        sample.log_probs = sample.routed_experts = None
    ids, params, row, extra = inputs(1)
    monkeypatch.setattr(agent_loop, "render", lambda *args: ids)
    monkeypatch.delenv("MD_STAGE", raising=False)
    extra.update(prompt_tokens=len(ids), prompt_token_hash=digest(ids), generation_max_tokens=params.pop("max_tokens"))

    async def run():
        agent = MOPDAgentLoop.__new__(MOPDAgentLoop)
        agent.server_manager, agent.loop = client, asyncio.get_running_loop()
        agent.tokenizer = NS(decode=lambda *args, **kw: "answer")
        return await agent.run(params, raw_prompt=[], tools_json="[]", extra_info=extra,
                               priority=np.int64(row), mopd_split="train")
    output = asyncio.run(run())
    assert output.response_ids == sample.token_ids and output.reward_score == 0.
    assert output.routed_experts is output.response_logprobs is None
    assert events[1][1]["sampling_params"]["logprobs"] is diag
    assert ("p01_cache_row" in output.extra_fields) == diag
    assert (root / "0001.bin").exists() == diag
