"""CPU replay of Direct signed smoothing and native StatefulDataLoader boundaries."""
import io
import itertools
import json
import math
import os
from pathlib import Path
import random

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from d3_mopd.curriculum import digest, encode
from d3_verl.sampler import D3Sampler
from d4_mopd.spec import load_spec
from direct_verl.sampler import ALPHA, BATCH, DOMAINS, DirectSampler, probabilities, PROBE_COUNTS


@pytest.fixture(scope="module")
def upstream():
    root = Path(os.environ.get("D3MOPD_UPSTREAM", Path(__file__).resolve().parents[3] / "d3_ops_20261218/D3"))
    if not root.exists():
        pytest.skip("Set D3MOPD_UPSTREAM to the pinned sampler checkout")
    return root


@pytest.fixture(scope="module")
def rows():
    return [dict(domain=d, sample_id=f"{d}-{i}", mopd_split="train") for d in DOMAINS for i in range(10000)]


def signed(scale=1):
    return {d: v * scale for d, v in zip(DOMAINS, (4, 2, 1, -1), strict=True)}


def draw(sampler):
    return list(itertools.islice(iter(sampler), BATCH))


@pytest.mark.parametrize("value", [0., 1., -1., 1e-300, 1e300])
def test_constant_signal_is_uniform(value):
    assert probabilities(dict.fromkeys(DOMAINS, value), 0) == dict.fromkeys(DOMAINS, .25)


def test_signed_scores_floor_and_weak_scale():
    p = probabilities(signed(), 0.)
    assert list(p.values()) == pytest.approx([.45861690, .23192778, .18001825, .12943707])
    assert p == probabilities(signed(1e-300), 1e-300)
    assert p == probabilities(signed(1e300), 1e300)
    assert .1 < min(p.values()) < max(p.values()) < .7
    assert min(probabilities(signed(-1), 0), key=probabilities(signed(-1), 0).get) == "math"
    q = probabilities(signed(.01), 1.)
    assert .25 < max(q.values()) < .30 and min(q.values()) > .20
    worst = dict.fromkeys(DOMAINS, -.1)
    worst["math"] = .1
    assert max(probabilities(worst, 1.).values()) < .30


@pytest.mark.parametrize("arm,tau", [("a", 0), ("a", -1), ("a", True), ("b", .1), ("a", float("inf")),
                                      ("a", float("nan")), ("unknown", .1), ("probe", 1.)])
def test_invalid_recipe(rows, upstream, arm, tau):
    with pytest.raises(RuntimeError):
        DirectSampler(rows, load_spec(), upstream, arm=arm, tau=tau)


@pytest.mark.parametrize("signal", [None, "1", True, math.inf, -math.inf, math.nan])
def test_commit_validation_precedes_state_change(rows, upstream, signal):
    s = DirectSampler(rows, load_spec(), upstream, arm="a", tau=1.)
    draw(s)
    with pytest.raises(RuntimeError, match="finite"):
        s.commit(1, dict(signed(), math=signal))
    assert s.ratios == dict.fromkeys(DOMAINS, .25)
    record = s.commit(1, signed())
    assert record["diagnostic"]["ema"] == signed()
    with pytest.raises(RuntimeError):
        s.commit(1, signed())


def test_no_prefetch_or_intermediate_checkpoint(rows, upstream):
    s = DirectSampler(rows, load_spec(), upstream, arm="a", tau=1.)
    it = iter(s)
    next(it)
    with pytest.raises(RuntimeError, match="outstanding"):
        s.commit(1, signed())
    with pytest.raises(RuntimeError, match="uncommitted"):
        s.state_dict()
    list(itertools.islice(it, BATCH - 1))
    with pytest.raises(RuntimeError, match="prefetch"):
        next(it)
    with pytest.raises(RuntimeError, match="uncommitted"):
        s.state_dict()
    with pytest.raises(RuntimeError):
        s.commit(1, {})
    s.commit(1, signed())


@pytest.mark.parametrize("m,expected", [(1, [939, 475, 369, 265]), (.1, [551, 519, 503, 475]),
                                       (.01, [516, 513, 511, 508]), (.001, [512] * 4)])
def test_first_adaptive_draw_and_continuous_ema(rows, upstream, m, expected):
    s = DirectSampler(rows, load_spec(), upstream, arm="a", tau=4.)
    draw(s)
    assert s.counts == dict.fromkeys(DOMAINS, 512)
    first = s.commit(1, signed(m))
    assert first["diagnostic"]["weak"] == (m < 1.)
    draw(s)
    assert [s.counts[d] for d in DOMAINS] == expected
    record = s.commit(2, signed(-m))
    assert record["ratios"] == record["jittered_ratios"] == first["next_ratios"]
    assert record["diagnostic"]["ema"] == pytest.approx(signed(m * (1 - 2 * ALPHA)))


def test_probe_counts_are_fixed_not_adaptive(rows, upstream):
    s = DirectSampler(rows, load_spec(), upstream, arm="probe", tau=0.)
    draw(s)
    first = s.commit(1, signed(0.))
    assert first["counts"] == dict.fromkeys(DOMAINS, 512)
    draw(s)
    assert s.counts == PROBE_COUNTS
    assert s.commit(2, signed(-1))["diagnostic"]["probe_fixed"]


def test_direct_b_warmup_parity_and_rolling_windows(rows, upstream):
    reference = D3Sampler(rows, load_spec(), upstream)
    s = DirectSampler(rows, load_spec(), upstream, arm="b", tau=0.)
    before = random.getstate()
    ratios = dict.fromkeys(DOMAINS, .25)
    for step in range(1, 52):
        ids = draw(s)
        if step <= 20:
            assert draw(reference) == ids
            reference.commit(step, dict.fromkeys(DOMAINS, 1.))
        signal = [100, 1, -3, 2, -2, 4][(step - 1) // 10]
        row = s.commit(step, signed(signal))
        assert row["ratios"] == pytest.approx(ratios)
        assert row["diagnostic"]["updated"] == (step in (20, 30, 40, 50))
        if row["diagnostic"]["updated"]:
            score = {20: 1, 30: -1, 40: 0, 50: -1}[step]
            assert row["diagnostic"]["scores"] == pytest.approx(signed(score))
            ratios = probabilities(signed(score), 0)
        assert row["next_ratios"] == pytest.approx(ratios)
    assert before == random.getstate()


@pytest.mark.parametrize("arm,tau", [("a", .5), ("b", 0.)])
def test_native_loader_restart_and_full_horizon(rows, upstream, arm, tau):
    def sampler():
        return DirectSampler(rows, load_spec(), upstream, arm=arm, tau=tau)

    def loader():
        return StatefulDataLoader(range(len(rows)), batch_size=BATCH, num_workers=0, sampler=sampler(),
                                  drop_last=True)

    run = loader()
    ref, resumed = iter(run), None
    for step in range(1, 201):
        idx = next(ref)
        assert len(idx) == BATCH
        record = run.sampler.commit(step, signed(math.sin(step)))
        if resumed is not None:
            assert torch.equal(idx, next(iter(resumed)))
            assert resumed.sampler.commit(step, signed(math.sin(step))) == record
            assert resumed.sampler.state_dict() == run.sampler.state_dict()
            resumed = None
        if step in (1, 4, 8, 20, 30, 40):
            buf = io.BytesIO()
            torch.save(run.state_dict(), buf)
            buf.seek(0)
            resumed = loader()
            resumed.load_state_dict(torch.load(buf, weights_only=True))
            resumed.sampler.load_state_dict(run.sampler.state_dict())
    assert list(ref) == [] and run.sampler.cursor == len(run.sampler) == 200 * BATCH
    done = sampler()
    done.load_state_dict(run.sampler.state_dict())
    assert list(done) == []


def test_refuse_wrong_arm_changed_data_tau_or_history(rows, upstream):
    def make(arm="a", tau=1., inputs=rows):
        return DirectSampler(inputs, load_spec(), upstream, arm=arm, tau=tau)
    s = make()
    draw(s)
    s.commit(1, signed())
    state = s.state_dict()
    for candidate in (make("b", 0), make("probe", 0), make(tau=2.), make(inputs=rows[::-1])):
        with pytest.raises(RuntimeError, match="changed"):
            candidate.load_state_dict(state)
    for key in ("history", "offset", "ema", "scores", "next_refresh", "epoch"):
        p = json.loads(state["state_json"])
        if key == "history":
            p[key][0]["ordered_ids"] = "bad"
        elif key == "next_refresh":
            p[key] += 1
        else:
            p[key]["math"] += 1
        with pytest.raises(RuntimeError, match="Replayed"):
            make().load_state_dict(dict(state, state_json=encode(p).decode(), sha256=digest(p)))
    s.load_state_dict(state)
    with pytest.raises(RuntimeError, match="Conflicting"):
        s.load_state_dict(make().state_dict())
    with pytest.raises(RuntimeError, match="inventory"):
        make(inputs=[dict(rows[0], mopd_split="validation")] + rows[1:])
