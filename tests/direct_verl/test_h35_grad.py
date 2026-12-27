"""A10 H35 projection, memory lifetime, acceptance and interruption tests."""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from d4_teachers.common import digest, file_sha, read, write
from direct_verl import h35_grad as worker, h35_math as hm, scale_reward
from direct_verl.gradients import DOMAINS, Shard


def _record(root, mode, run="a", value=5.0, key="h35"):
    routes = {}
    for name in worker.base._trace_files(mode):
        write(root / name, dict(status="PASS", mode=mode, run=run))
        routes[name] = file_sha(root / name)
    comparisons = {}
    if mode in worker.PAIRS.values():
        first, = worker.REFS[mode]
        comparisons[first] = dict(reference_influence=5.0, reference_h_current_g=2.0, current_h_reference_g=4.0)
    row = dict(binding=key, status="PASS", mode=mode, routes=routes, run=run,
               comparisons=comparisons, influence=value)
    row["checksum"] = digest(row)
    write(root / f"{mode}.json", row)
    return row


def _pair(root, first):
    rows = {m: _record(root, m) for m in (first, worker.PAIRS[first])}
    write(root / f"block_{first}.json", worker._pair_receipt(rows, first))
    return rows


def test_resume_mask():
    assert worker.FULL == worker.ROUNDS[:3]
    assert tuple(m for group in worker.BLOCKS for m in group) == worker.ROUNDS[1:]
    assert worker._pending(bytes([0] + [1] * 19)) == ["natural"]
    for which in ("natural", "x", "r3x", "y", "r3y"):
        mask = [int(m == which) for m in worker.ROUNDS]
        with pytest.raises(RuntimeError, match="restart"):
            worker._pending(mask)
    with pytest.raises(RuntimeError, match="mask"):
        worker._pending(bytes(19))


@pytest.mark.parametrize("first", ["x", "r3x"])
def test_interrupt_pair_and_restart(tmp_path, first):
    root = tmp_path
    _record(root, "natural")
    _record(root, "self")
    last = worker.PAIRS[first]
    a = _record(root, first)
    b = _record(root, last, run="b")
    # Incomplete pair, including stale checksums on overwritten rank files.
    write(root / f"{last}_g_1.json", {"status": "new partial rerun"})
    assert set(worker._resume(root, "h35")) == {"self"}
    with pytest.raises(RuntimeError, match="reference mismatch"):
        worker._pair_receipt({first: a, last: b}, first)
    rows = _pair(root, first)
    assert set(worker._resume(root, "h35")) == {"self", first, last}
    # A previously committed block may not be silently discarded.
    with pytest.raises(RuntimeError, match="inputs changed"):
        worker._resume(root, "other")
    write(root / f"{last}_g_1.json", {"status": "different"})
    with pytest.raises(RuntimeError, match="route evidence"):
        worker._resume(root, "h35")
    _pair(root, first)
    write(root / f"block_{first}.json", {**worker._pair_receipt(rows, first), "run": "other"})
    with pytest.raises(RuntimeError, match="pair"):
        worker._resume(root, "h35")


def test_resume_rechecks_algebra_before_smaller_rounds(tmp_path):
    _pair(tmp_path, "x")
    _record(tmp_path, "n512_0")
    with pytest.raises(RuntimeError, match="unverified"):
        worker._resume(tmp_path, "h35")
    _record(tmp_path, "n1024_0", value=-4.0)
    with pytest.raises(RuntimeError, match="contrast mismatch"):
        worker._resume(tmp_path, "h35")
    _record(tmp_path, "n1024_0", value=4.0)
    assert set(worker._resume(tmp_path, "h35")) == {"x", "y", "n512_0", "n1024_0"}


@pytest.mark.parametrize("field", ["case", "step", "counts", "folds", "rollout", "shards"])
def test_original_batch_gate(field):
    info = dict(case="a10", step=11, counts=list(hm.COUNTS), folds=[[1], [2]],
                rollout="sha", shards=["a", "b"])
    worker._verify_original(dict(info, run="old"), info)
    with pytest.raises(RuntimeError, match="original A10"):
        worker._verify_original({**info, field: None}, info)


def _shard():
    vec = torch.ones(3)
    vec.main_grad = torch.zeros_like(vec)
    return Shard(vec, vec, 0, vec.numel(), True, False, None, {})


@pytest.mark.parametrize("skip", [(), ("r3",), ("self",), ("self", "r3"), hm.ROUNDS[1:]])
def test_only_keep_live_pairs_and_check_memory(monkeypatch, skip):
    modes = [m for m in worker.ROUNDS if m not in skip]
    stats = {"scale_mopd_" + d: [1.0, i + 100] for i, d in enumerate(DOMAINS)}
    u = NS(shards=[_shard()], clock=NS(stats=stats), details={})
    sess = NS(u=u, refs={}, modes=modes)
    peaks = []
    monkeypatch.setattr(worker.engine, "_reference_guard", lambda h, peak: peaks.append(peak) or 5.)
    for j, mode in enumerate(modes):
        u.shards[0].grad.fill_(j)
        if mode in ("self", "r3"):
            assert set(sess.refs) == {"natural"} and sess.refs["natural"][1].sum().item() == 0
        elif mode in ("y", "r3y"):
            prev, = worker.REFS[mode]
            assert set(sess.refs) == {prev} and sess.refs[prev][1][0].item() == j - 1
        else:
            assert not sess.refs
        worker._references(sess, mode, torch.ones(3))
    assert not sess.refs
    assert peaks == ([103] if {"self", "r3"}.intersection(modes) else [])


def _batch():
    domain = torch.cat([torch.repeat_interleave(torch.arange(4), torch.tensor(row))
                        for row in hm.LEAF_COUNTS])
    leaf = torch.arange(2048) // 256
    rand = torch.Generator().manual_seed(31)
    return dict(di_domain=domain, di_fold=leaf // 4, di_h35=leaf,
                influence_reward=torch.rand(2048, generator=rand),
                vec=torch.randn((2048, 3), generator=rand))


def _cpu_device(monkeypatch):
    for kind in ("tensor", "ones"):
        fn = getattr(torch, kind)
        def make(*args, _fn=fn, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return _fn(*args, **kwargs)
        monkeypatch.setattr(torch, kind, make)
    for action in ("barrier", "all_reduce", "broadcast"):
        monkeypatch.setattr(worker.dist, action, lambda *a, **k: None)
    for action in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, action, lambda: None)


@pytest.mark.parametrize("bad_gate", [False, True])
def test_full_student_loop_returns_natural_and_gates_small_pairs(monkeypatch, tmp_path, bad_gate):
    """Tiny CPU model with real projections, grouping, checksums and cross products."""
    _cpu_device(monkeypatch)
    batch, s, lr = _batch(), _shard(), 1e-6
    counts = list(hm.COUNTS)
    hist = torch.tensor(counts)[batch["di_domain"]]
    state = NS(current=None, started=[])
    def micro(part, _):
        x = part["vec"]
        weights = part.get("rollout_is_weights")
        if weights is not None:
            x = x * weights
        s.grad.copy_(x.sum(dim=0) / 2048)
        return dict(loss=[float(x.mean())], metrics={"n": [len(x)]})

    def begin(mode):
        state.current = mode
        state.started.append(mode)
        return nullcontext()

    def init(self, actor, data, ns, side):
        self.u, self.counts, self.side = actor, ns, side
        self.initial = NS(restore=lambda: None, same=lambda: True)
        self.rank, self.index = 0, {id(s.param): (1, 0)}
        self.rows, self.refs, self.info, self.losses = {}, {}, {}, {}
        self.meter = NS(capture=begin, pp=1, tp=0)
        self.root, self.key, self.run = tmp_path, "h35", "A"
        self.modes = worker.ROUNDS

    def report(self, mode):
        for side in ("g", "h"):
            for i in range(8):
                write(tmp_path / f"{mode}_{side}_{i}.json",
                      dict(mode=mode, status="PASS", side=side, pp=i // 4, tp=i % 2,
                           dp=i // 2 % 2, loss=self.losses))
        self.losses = {}

    def transfer(sock, values, sending):
        assert not sending
        data = dict(batch)
        if state.current not in worker.FULL:
            hm.apply_mask(data, state.current, counts, True)
        h = (data["vec"] * (data["influence_reward"] / (4 * hist))[:, None]).sum(dim=0)
        if bad_gate and state.current == worker.GATE:
            h.mul_(-1e5)
        values[0].copy_(h)
        return 12

    monkeypatch.setattr(worker.Session, "__init__", init)
    monkeypatch.setattr(worker.Session, "report", report)
    monkeypatch.setattr(worker.engine, "_select", lambda data, use: {k: v[use] for k, v in data.items()})
    monkeypatch.setattr(worker.engine, "_reference_guard", lambda *_: 5.0)
    monkeypatch.setattr(worker.wire, "start_reward", lambda *_: None)
    monkeypatch.setattr(worker.wire, "get_timing", lambda *_: {"scale_overlap_seconds": 1.2})
    monkeypatch.setattr(worker.wire, "transfer", transfer)
    monkeypatch.setattr(worker.base, "_domain_layers", lambda sess, h, saved: {
        d: [lr * torch.dot(h, g).item() * 2048 / n]
        for d, g, n in zip(DOMAINS, [*saved, s.grad], counts, strict=True)
    })
    real_project = worker.project
    monkeypatch.setattr(worker, "project", lambda *args: real_project(*args, full=False))
    monkeypatch.setattr(scale_reward, "_reserve", lambda *_: None)
    clock = NS(phase=lambda _: nullcontext(), stats={"scale_mopd_" + d: [0., 1.] for d in DOMAINS})
    actor = NS(shards=[s], sock=None, step=11, details={"bank_bytes_per_node": 12},
               clock=clock, lr=lr, loss=None, _backward=micro)
    if bad_gate:
        with pytest.raises(RuntimeError, match="contrast mismatch"):
            worker.student_rounds(actor, batch, counts)
        assert state.started == list(worker.ROUNDS[:8])
        assert not (tmp_path / "result.json").exists()
        return
    output, natural = worker.student_rounds(actor, batch, counts)
    assert state.started == list(worker.ROUNDS)
    assert output["metrics"]["n"] == counts and len(output["loss"]) == 4
    assert actor.details["h35_natural_norm"] == pytest.approx(float(batch["vec"].mean(0).norm()))
    result = read(tmp_path / "result.json")
    assert result["status"] == "PASS" and "adam" not in result
    assert result["summary"]["interaction"] == pytest.approx(0.)
    assert result["summary"]["cross_effect"] == pytest.approx(0.)
    assert set(worker._resume(tmp_path, "h35")) == set(worker.ROUNDS[1:])
    h = (batch["vec"] * (batch["influence_reward"] / (4 * hist))[:, None]).sum(dim=0)
    for i, d in enumerate(DOMAINS):
        g = batch["vec"][batch["di_domain"] == i].mean(0)
        assert natural[d] == pytest.approx(lr * torch.dot(g, h).item(), abs=1e-14)
    assert "rollout_is_weights" not in batch


def test_resume_failure_reaches_both_workers_before_backwards(monkeypatch, tmp_path):
    _cpu_device(monkeypatch)
    original_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda size, dtype, device: original_zeros(size, dtype=dtype))
    _pair(tmp_path, "x")
    _record(tmp_path, "n1024_0", value=-4.0)
    messages = []
    session = worker.Session.__new__(worker.Session)
    session.u = NS(sock=NS(sendall=messages.append))
    session.rank, session.root, session.side, session.key = 0, tmp_path, "g", "h35"
    with pytest.raises(RuntimeError, match="contrast mismatch"):
        session._broadcast_schedule()
    assert messages == [bytes([2] * len(worker.ROUNDS))]
    session.side = "h"
    monkeypatch.setattr(worker.wire, "recv", lambda sock, n: messages[0])
    with pytest.raises(RuntimeError, match="resume mask"):
        session._broadcast_schedule()


def test_reward_worker_transmits_each_masked_gradient(monkeypatch):
    _cpu_device(monkeypatch)
    batch, s, sent = _batch(), _shard(), {}
    counts = list(hm.COUNTS)
    hist = torch.tensor(counts)[batch["di_domain"]]
    state = NS(mode=None)
    def capture(mode):
        state.mode = mode
        return nullcontext()

    def init(self, actor, data, ns, side):
        self.u, self.side, self.counts = actor, side, ns
        self.modes = worker.ROUNDS
        self.meter = NS(pp=1, tp=0, capture=capture)
        self.initial = NS(restore=lambda: None, same=lambda: True)
        self.losses = {}

    def backward(part, loss):
        assert loss is worker.reinforce_loss
        n = torch.tensor(counts)[part["di_domain"]]
        s.grad.copy_((part["vec"] * (part["influence_reward"] / (4 * n))[:, None]).sum(dim=0))
        u.last_output = dict(loss=[float(s.grad.sum())])

    def send(sock, values, sending):
        assert sending and state.mode not in sent
        sent[state.mode] = values[0].clone()
        return 12

    monkeypatch.setattr(worker.Session, "__init__", init)
    monkeypatch.setattr(worker.Session, "report", lambda self, _: self.losses.clear())
    monkeypatch.setattr(worker.engine, "_select", lambda data, use: {k: v[use] for k, v in data.items()})
    monkeypatch.setattr(worker.wire, "send_timing", lambda *_: None)
    monkeypatch.setattr(worker.wire, "wait_for_signal", lambda *_: None)
    monkeypatch.setattr(worker.wire, "transfer", send)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: {})
    clock = NS(phase=lambda _: nullcontext(), stats={"h35_reward_" + m: [0., 1.] for m in worker.ROUNDS})
    u = NS(sock=None, shards=[s], _backward=backward, clock=clock)
    assert worker.reward_rounds(u, batch, counts) is u.last_output
    assert tuple(sent) == worker.ROUNDS and u.reward_bytes == 12
    assert [row["domain"] for row in u.fast2_timings] == list(DOMAINS)
    for mode, value in sent.items():
        data = dict(batch)
        if mode not in worker.FULL:
            hm.apply_mask(data, mode, counts, True)
        expected = (data["vec"] * (data["influence_reward"] / (4 * hist))[:, None]).sum(dim=0)
        torch.testing.assert_close(value, expected)
