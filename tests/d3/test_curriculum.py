"""CPU tests. Set D3MOPD_UPSTREAM to run the pinned Slime integration tests."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from d3_mopd import curriculum as c, patch_metrics


@pytest.fixture
def attempt(monkeypatch, tmp_path):
    monkeypatch.setenv("D3MOPD_ATTEMPT_DIR", str(tmp_path / "first"))
    monkeypatch.setenv("D3MOPD_IDENTITY", "fixed-lineage")
    monkeypatch.setenv("D3MOPD_DOMAIN_MAP", "|".join(f"{d}={d}" for d in c.DOMAINS))
    monkeypatch.setenv("D3MOPD_RATIO_JITTER", "0.30")


@pytest.fixture(scope="module")
def upstream():
    if "D3MOPD_UPSTREAM" not in os.environ:
        pytest.skip("D3MOPD_UPSTREAM must point to the reviewed author checkout")
    return Path(os.environ["D3MOPD_UPSTREAM"])


def metrics(idx):
    # Different decline rates induce a non-uniform mixture after warmup.
    return {f"rollout/opd_reverse_kl/{d}": 0.5 - idx * j / 500 for j, d in enumerate(c.DOMAINS)}


def test_per_rollout_immutable_observation(attempt):
    counts = {d: 2048 for d in c.DOMAINS}
    for _ in range(4):
        c.emit_observation(0, metrics(0), counts)
    path = c.journal(0, "observation")
    assert list(path.parent.iterdir()) == [path]
    assert json.loads(path.read_bytes())["responses"] == counts
    with pytest.raises(RuntimeError, match="conflicting"):
        c.emit_observation(0, metrics(1), counts)


@pytest.mark.parametrize("issue", ["missing", "nan", "other_domain", "empty", "zero"])
def test_invalid_metrics(attempt, issue):
    values = metrics(0)
    counts = {d: 512 for d in c.DOMAINS}
    if issue == "missing":
        values.pop("rollout/opd_reverse_kl/if")
    if issue == "nan":
        values["rollout/opd_reverse_kl/if"] = float("nan")
    if issue == "other_domain":
        counts["new"] = 1
    if issue == "empty":
        counts.clear()
    if issue == "zero":
        counts["if"] = 0
    with pytest.raises(RuntimeError):
        c.emit_observation(0, values, counts)
    assert not c.journal(0, "observation").exists()


def test_patch_once(upstream, tmp_path):
    dest = tmp_path / patch_metrics.TARGET
    dest.parent.mkdir(parents=True)
    shutil.copyfile(upstream / patch_metrics.TARGET, dest)
    assert patch_metrics.patch(tmp_path)
    assert not patch_metrics.patch(tmp_path)
    data = dest.read_bytes()
    assert data.count(patch_metrics.ANCHOR + patch_metrics.HOOK) == 1
    dest.write_bytes(data + b"\n")
    with pytest.raises(RuntimeError, match="Unexpected"):
        patch_metrics.patch(tmp_path)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "train.jsonl"
    with path.open("w") as f:
        for d in c.DOMAINS:
            for i in range(10000):
                md = dict(data_source=d, domain=d, sample_id=f"{d}-{i}", generation_max_tokens=2048)
                print(json.dumps(dict(prompt=str(i), label="", metadata=md)), file=f)
    return str(path)


@pytest.fixture
def source(upstream, monkeypatch, attempt, tmp_path, dataset):
    """Use the author's Dataset, DataSource and both stratified sampler layers."""
    pytest.importorskip("torch")

    def module(name, **attrs):
        obj = ModuleType(name)
        obj.__dict__.update(attrs)
        obj.__package__ = name.rpartition(".")[0]
        monkeypatch.setitem(sys.modules, name, obj)
        return obj

    def load(name, root):
        path = root / (name.replace(".", "/") + ".py")
        obj = module(name, __file__=str(path))
        # Inherit this test file's postponed annotations for Python 3.9.
        exec(compile(path.read_bytes(), str(path), "exec"), obj.__dict__)
        return obj

    module("ray")
    module("slime.utils.types", Sample=SimpleNamespace, MultimodalTypes=None)
    module("slime.utils.timer", Timer=None)
    module("slime.utils.misc", load_function=None)
    module("slime.utils.processing_utils", load_processor=lambda *a, **k: None, load_tokenizer=lambda *a, **k: None)
    load("slime.utils.data", upstream)
    load("slime.rollout.data_source", upstream)
    author = load("slime_plugins.data_sources.stratified", upstream)
    module("slime_plugins.data_sources", stratified=author)
    sampler = load("d3_mopd.sampler", Path(__file__).resolve().parents[2])
    args = SimpleNamespace(
        n_samples_per_prompt=1, rollout_shuffle=True, rollout_seed=42,
        rollout_batch_size=2048, over_sampling_batch_size=2048, global_batch_size=2048,
        rollout_global_dataset=True, dynamic_sampling_filter_path=None, buffer_filter_path=None,
        hf_checkpoint="", dump_details=None, prompt_data=dataset, rollout_max_prompt_len=None,
        multimodal_keys=None, input_key="prompt", label_key="label", metadata_key="metadata",
        tool_key=None, apply_chat_template=False, apply_chat_template_kwargs=None,
        load=str(tmp_path / "checkpoint"), save=str(tmp_path / "checkpoint"),
    )
    return args, sampler


def ids(groups):
    return [(s.index, s.group_index, s.metadata["sample_id"]) for g in groups for s in g]


def observe(groups, idx):
    counts = dict(Counter(s.metadata["domain"] for g in groups for s in g))
    c.emit_observation(idx, metrics(idx), counts)


@pytest.mark.parametrize("r", [1, 4])
def test_synchronous_resume_and_epoch_wrap(source, tmp_path, monkeypatch, r):
    args, sampler = source
    args.n_samples_per_prompt = r
    ds = sampler.D3DataSource(args)
    ds.load(-1)
    # A stale external status file must never change this recipe.
    monkeypatch.setenv("D3MOPD_STATUS_PATH", str(tmp_path / "stale.json"))
    (tmp_path / "stale.json").write_text('{"mode":"dynamic-composite","domains":null}')
    for idx in range(41):
        groups = ds.get_samples(2048)
        assert len(groups) == 2048 and all(len(g) == r for g in groups)
        assert groups[0][0].index == idx * 2048 * r
        assert groups[-1][-1].group_index == (idx + 1) * 2048 - 1
        observe(groups, idx)
        if idx in (1, 19, 29, 40):
            ds.save(idx)
            ds.save(idx)
            assert len(ds.curriculum.history) == idx + 1
    assert set(ds.curriculum.writer.initial_kl) == set(c.DOMAINS)
    assert min(ds._per_domain_epoch.values()) >= 1
    assert len(list(c.journal(0, "status").parent.glob("*.status.json"))) == 41
    assert c.journal(0, "status").is_file()
    for i in (0, 18, 19, 20, 29, 39, 40):
        report = json.loads(c.journal(i, "status").read_bytes())
        assert report["diagnostic"]["updated"] == (i in (19, 29, 39))
    assert ds.curriculum.history[19]["draw"]["ratios"] == {d: 0.25 for d in c.DOMAINS}
    assert max(ds.curriculum.history[20]["draw"]["ratios"].values()) > 0.25
    assert len(set(ds.curriculum.history[0]["draw"]["prompts"].values())) > 1
    # Simulate a kill after actor metrics but before saving model state.
    expected = ds.get_samples(2048)
    observe(expected, 41)
    monkeypatch.setenv("D3MOPD_ATTEMPT_DIR", str(tmp_path / "second"))
    new = sampler.D3DataSource(args)
    new.load(40)
    assert len(new.curriculum.history) == 41
    actual = new.get_samples(2048)
    assert ids(expected) == ids(actual)
    assert new._snapshot() == ds._snapshot()
    assert not c.journal(41, "observation").exists()
    observe(actual, 41)
    new.save(41)
    assert len(new.curriculum.history) == 42


def test_invalid_checkpoint_and_attempt(source, tmp_path, monkeypatch):
    args, sampler = source
    original = sampler.D3DataSource(args)
    groups = original.get_samples(2048)
    with pytest.raises(RuntimeError, match="missing reduced"):
        original.get_samples(2048)
    observe(groups, 0)
    original.save(0)
    with pytest.raises(RuntimeError, match="stale attempt"):
        sampler.D3DataSource(args).get_samples(2048)
    with pytest.raises(RuntimeError, match="missing sampler"):
        sampler.D3DataSource(args).load(1)
    args.n_samples_per_prompt = 4
    with pytest.raises(RuntimeError, match="recipe"):
        sampler.D3DataSource(args).load(0)
    args.n_samples_per_prompt = 1
    monkeypatch.setenv("D3MOPD_IDENTITY", "other-lineage")
    with pytest.raises(RuntimeError, match="recipe"):
        sampler.D3DataSource(args).load(0)
    monkeypatch.setenv("D3MOPD_IDENTITY", "fixed-lineage")
    torch = sampler.torch
    path = sampler.state_path(args.save, 0)
    state = torch.load(path, weights_only=True)
    payload = json.loads(state["state_json"])
    payload["offset"]["math"] += 1
    state["state_json"] = c.encode(payload).decode()
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="digest"):
        sampler.D3DataSource(args).load(0)
    state["sha256"] = c.digest(payload)
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="cursors"):
        sampler.D3DataSource(args).load(0)


def test_reject_oversampling_and_partial_counts(source):
    args, sampler = source
    args.over_sampling_batch_size = 4096
    with pytest.raises(RuntimeError, match="2048"):
        sampler.D3DataSource(args)
    args.over_sampling_batch_size = 2048
    args.dynamic_sampling_filter_path = "foo"
    with pytest.raises(RuntimeError, match="filtering"):
        sampler.D3DataSource(args)
    args.dynamic_sampling_filter_path = None
    ds = sampler.D3DataSource(args)
    with pytest.raises(RuntimeError, match="oversampling"):
        ds.get_samples(4096)
    groups = ds.get_samples(2048)
    observe(groups[:-1], 0)
    with pytest.raises(RuntimeError, match="counts differ"):
        ds.save(0)
    assert not sampler.state_path(args.save, 0).exists()
