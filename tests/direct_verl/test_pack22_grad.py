"""Small end-to-end projection, fail-closed and paired restart checks."""
import sys
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace as NS
import pytest
import torch

from d4_teachers.common import read, write
from direct_verl import pack22_grad as worker, h35_math as hm, scale_reward
from direct_verl.gradients import DOMAINS

sys.path.insert(0, str(Path(__file__).parent))
try:
    from test_h35_grad import _batch, _cpu_device, _shard
finally:
    sys.path.pop(0)


def test_paired_resume_mask():
    assert worker._pending(bytes([0] + [1]*6)) == ["natural"]
    assert worker._pending(bytes([0,1,1,0,0,0,0])) == ["natural", *worker.CELLS]
    for bad in ([0,1,1,1,0,0,0], [1]*7, [2]*7, [0]*6):
        with pytest.raises(RuntimeError):
            worker._pending(bytes(bad))


def test_paired_gradient_loop_and_restart(monkeypatch, tmp_path):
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
        self.root, self.key, self.run = tmp_path, "probe", "A"
        self.coef = NS(wrap=lambda loss, mode: loss)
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
        h = (data["vec"] * (data["influence_reward"] / (4 * hist))[:, None]).sum(dim=0)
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
    monkeypatch.setattr(worker, "project", lambda *args, **kw: real_project(*args, full=False, **kw))
    monkeypatch.setattr(scale_reward, "_reserve", lambda *_: None)
    clock = NS(phase=lambda _: nullcontext(), stats={"scale_mopd_" + d: [0., 1.] for d in DOMAINS})
    actor = NS(shards=[s], sock=None, step=11, details={"bank_bytes_per_node": 12},
               clock=clock, lr=lr, loss=None, _backward=micro)
    monkeypatch.setattr(worker.pack22_trace, "validate", lambda *_:{})
    output, natural = worker.student_rounds(actor, batch, counts)
    assert state.started == list(worker.ROUNDS)
    assert output["metrics"]["n"] == counts and len(output["loss"]) == 4
    assert actor.details["h35_natural_norm"] == pytest.approx(float(batch["vec"].mean(0).norm()))
    result = read(tmp_path / "result.json")
    assert result["status"] == "PASS" and "adam" not in result
    assert result["summary"]["single_factorial_run"]
    for mode in worker.CELLS:
        row = result["rounds"][mode]
        assert row["comparisons"]["natural"]["g"]["relative_l2"] < 1e-5
        assert row["layers"]["1"]["attention"]["g_delta2"] < 1e-10
    assert set(worker._resume(tmp_path, "probe")) == set(worker.ROUNDS[1:])
    with pytest.raises(RuntimeError, match="unbound"):
        worker._resume(tmp_path, "bad")
    marker = tmp_path / "factorial.json"
    marker.unlink()
    write(tmp_path / "both_h_0.json", {"partial": True})
    assert set(worker._resume(tmp_path, "probe")) == {"repeat", "self"}
    write(tmp_path / "repeat_g_0.json", {"bad": True})
    with pytest.raises(RuntimeError, match="changed"):
        worker._resume(tmp_path, "probe")
    h = (batch["vec"] * (batch["influence_reward"] / (4 * hist))[:, None]).sum(dim=0)
    for i, d in enumerate(DOMAINS):
        g = batch["vec"][batch["di_domain"] == i].mean(0)
        assert natural[d] == pytest.approx(lr * torch.dot(g, h).item(), abs=1e-14)
    assert "rollout_is_weights" not in batch


def test_reward_worker_transmits_macro_for_each_condition(monkeypatch):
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
    clock = NS(phase=lambda _: nullcontext(), stats={"pack22_reward_" + m: [0., 1.] for m in worker.ROUNDS})
    u = NS(sock=None, shards=[s], _backward=backward, clock=clock)
    assert worker.reward_rounds(u, batch, counts) is u.last_output
    assert tuple(sent) == worker.ROUNDS and u.reward_bytes == 12
    assert [row["domain"] for row in u.fast2_timings] == list(DOMAINS)
    for mode, value in sent.items():
        data = dict(batch)
        expected = (data["vec"] * (data["influence_reward"] / (4 * hist))[:, None]).sum(dim=0)
        torch.testing.assert_close(value, expected)
