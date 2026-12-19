"""Exact CPU parity and restart tests. Set D3MOPD_UPSTREAM to the pinned checkout."""
from __future__ import annotations

import io
import itertools
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from d3_mopd import curriculum
from d3_verl.sampler import BATCH, DOMAINS, D3Sampler, domain_kl
from d4_mopd.spec import load_spec
# Reuse the Slime fixtures with its actual Dataset, DataSource and stratified plugin.
from runpy import run_path
_fixtures = run_path(str(Path(__file__).resolve().parents[1] / "d3/test_curriculum.py"))
attempt, dataset, source = (_fixtures[k] for k in ("attempt","dataset","source"))


@pytest.fixture(scope="module")
def upstream():
    checkout = Path(os.getenv("D3MOPD_UPSTREAM", Path(__file__).resolve().parents[3] / "d3_ops_20261218/D3"))
    if not checkout.exists():
        pytest.skip("Set D3MOPD_UPSTREAM to the reviewed author checkout")
    return checkout


@pytest.fixture(scope="module")
def rows():
    return [dict(domain=d, sample_id=f"{d}-{i}") for d in DOMAINS for i in range(10000)]


def kl(step):
    return {d: 0.6 - j * step / 1500 for j, d in enumerate(DOMAINS)}


def draw(sampler):
    return list(itertools.islice(iter(sampler), BATCH))


def test_actual_slime_order_before_and_after_watcher_updates(source, rows, upstream, monkeypatch):
    monkeypatch.setenv("D3MOPD_UPSTREAM", str(upstream))
    args, module = source
    reference = module.D3DataSource(args)
    candidate = D3Sampler(rows, load_spec(), upstream)
    before = random.getstate()
    for step in range(1, 42):
        groups = reference.get_samples(BATCH)
        ids = [g[0].metadata["sample_id"] for g in groups]
        indices = draw(candidate)
        assert candidate.pending_ids == [rows[i]["sample_id"] for i in indices] == ids
        assert candidate.counts == reference.pending["prompts"]
        assert candidate.ratios == reference.pending["ratios"]
        assert candidate.cursor == step * BATCH
        if step == 1:
            assert [candidate.counts[d] for d in DOMAINS] == [488, 635, 506, 419]
        if step == 21:
            assert max(candidate.ratios.values()) > 0.25
        curriculum.emit_observation(step - 1, {f"rollout/opd_reverse_kl/{d}": v for d, v in kl(step).items()},
                                    candidate.counts)
        record = candidate.commit(step, kl(step))
        reference._commit_previous()
        diagnostic = json.loads(curriculum.journal(step-1, "status").read_bytes())["diagnostic"]
        assert record["diagnostic"] == diagnostic
        assert record["diagnostic"]["updated"] == (step in (20, 30, 40))
        assert record["ordered_ids"] == reference.curriculum.history[-1]["draw"]["ordered_ids"]
        assert not candidate.pending_ids and not candidate.counts
    assert random.getstate() == before


def test_dataloader_interruption_and_exact_replay(rows, upstream):
    def loader():
        return StatefulDataLoader(range(len(rows)), sampler=D3Sampler(rows, load_spec(), upstream),
                                  batch_size=BATCH, num_workers=0, drop_last=True)

    run = loader()
    assert len(run) == 200
    it = iter(run)
    for step in range(1, 41):
        next(it)
        run.sampler.commit(step, kl(step))
        if step in (4, 8, 19, 20, 30, 40):
            buf = io.BytesIO()
            torch.save(run.state_dict(), buf)
            buf.seek(0)
            restarted = loader()
            restarted.load_state_dict(torch.load(buf, weights_only=True))
            # The original process starts a draw then dies before committing it.
            interrupted = next(it)
            new_it = iter(restarted)
            assert torch.equal(interrupted, next(new_it))
            assert restarted.sampler.pending_ids == run.sampler.pending_ids
            assert restarted.sampler.counts == run.sampler.counts
            assert restarted.sampler.commit(step+1, kl(step+1)) == run.sampler.commit(step+1, kl(step+1))
            assert restarted.sampler.state_dict() == run.sampler.state_dict()
            # Restore the interrupted process to its saved boundary for the next loop.
            buf.seek(0)
            run = loader()
            run.load_state_dict(torch.load(buf, weights_only=True))
            it = iter(run)


def test_full_horizon_and_stale_environment(rows, upstream, monkeypatch):
    monkeypatch.setenv("D3MOPD_DOMAIN_MAP", "bad=bad")
    monkeypatch.setenv("D3MOPD_RATIO_JITTER", "0")
    sampler = D3Sampler(rows, load_spec(), upstream)
    it = iter(sampler)
    for step in range(1, 201):
        assert len(list(itertools.islice(it, BATCH))) == BATCH
        if step == 1:
            assert [sampler.counts[d] for d in DOMAINS] == [488, 635, 506, 419]
        sampler.commit(step, kl(step))
    assert sampler.cursor == len(sampler) == 409600
    assert list(it) == []
    resumed = D3Sampler(rows, load_spec(), upstream)
    resumed.load_state_dict(sampler.state_dict())
    assert resumed.state_dict() == sampler.state_dict()
    assert list(resumed) == []


def test_commit_requires_one_complete_batch(rows, upstream):
    s = D3Sampler(rows, load_spec(), upstream)
    it = iter(s)
    next(it)
    with pytest.raises(RuntimeError, match="outstanding"):
        s.commit(1, kl(1))
    with pytest.raises(RuntimeError, match="uncommitted"):
        s.state_dict()
    list(itertools.islice(it, BATCH-1))
    with pytest.raises(RuntimeError, match="prefetch"):
        next(it)
    for observation in ({}, dict(kl(1), math=float("nan")), dict(kl(1), math="0.1")):
        with pytest.raises(RuntimeError, match="finite"):
            s.commit(1, observation)
    with pytest.raises(RuntimeError, match="outstanding"):
        s.commit(2, kl(1))
    s.commit(1, kl(1))
    with pytest.raises(RuntimeError, match="outstanding"):
        s.commit(1, kl(1))


def test_state_binding_and_replay_checks(rows, upstream):
    s = D3Sampler(rows, load_spec(), upstream)
    draw(s)
    s.commit(1, kl(1))
    saved = s.state_dict()
    with pytest.raises(RuntimeError, match="cursor"):
        s.load_state_dict(dict(saved, cursor=0))
    with pytest.raises(RuntimeError, match="digest"):
        s.load_state_dict(dict(saved, sha256="x"))
    with pytest.raises(RuntimeError, match="recipe"):
        D3Sampler(rows[::-1], load_spec(), upstream).load_state_dict(saved)
    payload = json.loads(saved["state_json"])
    payload["history"][0]["ordered_ids"] = "changed"
    with pytest.raises(RuntimeError, match="prompt IDs"):
        s.load_state_dict(dict(saved, state_json=curriculum.encode(payload).decode(),
                               sha256=curriculum.digest(payload)))


@pytest.mark.parametrize("change", [dict(seed=41), dict(rollout_n=4), dict(updates=8), dict(train_batch_size=8)])
def test_refuse_different_recipe(rows, upstream, change):
    with pytest.raises(RuntimeError, match="full 200"):
        D3Sampler(rows, dict(load_spec(), **change), upstream)


def test_reject_bad_inventory_or_upstream(rows, upstream, tmp_path):
    with pytest.raises(RuntimeError, match="duplicate"):
        D3Sampler([rows[1]] + rows[1:], load_spec(), upstream)
    with pytest.raises(RuntimeError, match="inventory"):
        D3Sampler(rows[1:], load_spec(), upstream)
    path = tmp_path / "slime_plugins/data_sources/stratified.py"
    path.parent.mkdir(parents=True)
    path.write_text("raise AssertionError()")
    with pytest.raises(RuntimeError, match="unreviewed author sampler"):
        D3Sampler(rows, load_spec(), tmp_path)


@pytest.fixture
def batch():
    # The first and last responses are Math. Their unequal lengths distinguish
    # mean-of-means (1.5) from pooling tokens (-0.75). Padding holds NaNs.
    responses = torch.tensor([[4, 5, 6]] * 5)
    mask = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1], [1, 1, 1]])
    teacher = torch.full((5, 5, 1), float("nan"))
    old = torch.tensor([[-2., 0, 0], [-2, -4, 0], [-1, -1, -1], [-4, 0, -1], [-5, -6, -7]])
    teacher[:, 1:4, 0] = torch.tensor([[-8., 0, 0], [-1, -1, 0], [-1, -1, -1], [-3, 0, -4], [-3, -3, -3]])
    teacher[:, 1:4, 0].masked_fill_(~mask.bool(), float("nan"))
    ids = torch.zeros_like(teacher, dtype=torch.long)
    ids[:, 1:4, 0] = responses * mask
    return SimpleNamespace(batch=dict(prompts=torch.ones((5, 2)), responses=responses,
                                      response_mask=mask, teacher_ids=ids, teacher_logprobs=teacher,
                                      old_log_probs=old.requires_grad_()),
                           non_tensor_batch={"data_source": [*DOMAINS, "math"]})


def test_domain_reverse_kl_with_mask_and_reordering(batch):
    expected = dict(zip(DOMAINS, [1.5, -2., 0., 1.]))
    assert domain_kl(batch) == expected
    assert batch.batch["old_log_probs"].grad is None
    for key, tensor in batch.batch.items():
        batch.batch[key] = tensor.flip(0).repeat((8,) + (1,) * (tensor.ndim-1))
    batch.non_tensor_batch["data_source"] = batch.non_tensor_batch["data_source"][::-1] * 8
    assert domain_kl(batch) == expected


@pytest.mark.parametrize("bad", ["domain", "mask", "ids", "teacher", "student"])
def test_bad_domain_reverse_kl(batch, bad):
    if bad == "domain":
        batch.non_tensor_batch["data_source"][1] = "unknown"
    elif bad == "mask":
        batch.batch["response_mask"][0].zero_()
    elif bad == "ids":
        batch.batch["teacher_ids"][0, 1, 0] = 42
    elif bad == "teacher":
        batch.batch["teacher_logprobs"][0, 1, 0] = float("inf")
    else:
        batch.batch["old_log_probs"] = torch.full((5, 3), float("nan"))
    with pytest.raises(RuntimeError):
        domain_kl(batch)


def test_preflight_arrow_inventory_and_native_restarts(tmp_path, rows, upstream, monkeypatch):
    from collections import Counter
    import pyarrow as pa
    import pyarrow.parquet as pq
    from d3_verl import preflight
    from d4_teachers.common import digest as manifest_digest

    m = dict(identity="synthetic", data={}, data_summary={}, spec=load_spec())

    def stage(split, values):
        path = tmp_path / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist([dict(v, mopd_split=split) for v in values]), path)
        m["data"][split] = [str(path)]
        m["data_summary"][split] = dict(rows=len(values), domains=dict(Counter(v["domain"] for v in values)),
                                       ids_sha256=manifest_digest([v["sample_id"] for v in values]))

    stage("train", [dict(row, source=row["domain"]) for row in rows])
    val = [dict(domain=d, sample_id=f"val-{d}-{i}",
                source="deepmath_l8" if d == "math" and i >= 128 else d)
           for d in DOMAINS for i in range(256)]
    stage("validation", val)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = preflight.replay(m, upstream)
    assert result["sampler_identity"] == D3Sampler(rows, m["spec"], upstream).identity
    assert set(result["restart_draws"]) == {"4->5", "8->9", "20->21"}
    assert result["validation_rows"] == 1024
    assert result["slime_warmup_verified"] is False
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    m["identity"] = preflight._VANILLA
    with pytest.raises(RuntimeError, match="differ from Slime"):
        preflight.replay(m, upstream)
    monkeypatch.setattr(preflight, "_WARMUP", result["warmup_digest"])
    assert preflight.replay(m, upstream)["slime_warmup_verified"]
    val[0]["source"] = "deepmath_l9"
    stage("validation", val)
    with pytest.raises(RuntimeError, match="Nemotron"):
        preflight.replay(m, upstream)
    stage("validation", val[1:])
    with pytest.raises(RuntimeError, match="1024 validation"):
        preflight.replay(m, upstream)


def test_lazy_loader_restore_cannot_override_committed_state(rows, upstream):
    original = D3Sampler(rows, load_spec(), upstream)
    states = []
    for step in (1, 2):
        draw(original)
        original.commit(step, kl(step))
        states.append(original.state_dict())
    restored = D3Sampler(rows, load_spec(), upstream)
    restored.load_state_dict(states[1])
    restored.load_state_dict(states[1])
    with pytest.raises(RuntimeError, match="conflicting second"):
        restored.load_state_dict(states[0])
    assert restored.state_dict() == states[1]
