"""CPU tests of the actual compact router interface and hook lifetimes."""

import hashlib
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from direct_verl import p01_routes as rt


def native_topk(x, k, num_groups=None, group_topk=None):
    return torch.topk(x, k, dim=1, sorted=torch.is_grad_enabled())


class FakeRouter(torch.nn.Module):
    def __init__(self, number, config):
        super().__init__()
        self.config, self.layer_number, self.router_replay = config, number, None

    def forward(self, logits):
        if self.router_replay is not None and not self.config.moe_router_fusion:
            prob, ids = self.router_replay.get_replay_topk(logits, rt.K, None, None, native_topk)
        else:
            prob, ids = native_topk(logits, rt.K)
        prob = prob.softmax(dim=-1)
        mapping = torch.zeros_like(logits, dtype=torch.bool).scatter(1, ids, True)
        return torch.zeros_like(logits).scatter(1, ids, prob), mapping


class FakeModel(torch.nn.Module):
    def __init__(self, fused):
        super().__init__()
        cfg = NS(moe_router_fusion=fused)
        self.routers = torch.nn.ModuleList([FakeRouter(i, cfg) for i in [25, 26]])

    def forward(self, x, *, packed_seq_params):
        return [r(x) for r in self.routers]


class Engine:
    def __init__(self, fused):
        self.module = [FakeModel(fused)]

    def prepare_model_inputs(self, data):
        return data

    def prepare_model_outputs(self, output, data):
        return output


def setup(self):
    self.model = self.engine.module[0]
    self.layers, self.modules = [25, 26], {r.layer_number: r for r in self.model.routers}
    self.world, self.tp, self.pp, self.dp, self.device = 1, 0, 1, 0, "cpu"
    self.fused = self.model.routers[0].config.moe_router_fusion


def load(self, data):
    self.rows = [[0, 0, 2, 3], [1, 1, 3, 2], [2, 2, 2, 2]]
    self.slots = {0: (0, 4), 1: (4, 8), 2: (8, 11)}
    self.ids = {i: np.arange(p+n) + i for i, _, p, n in self.rows}
    self.logp = {i: np.arange(n) * -0.1 for i, _, _, n in self.rows}
    self.labels = rt._bins(self.rows)
    self.rollout = np.tile(np.arange(rt.K, dtype=np.uint8), (len(self.labels), 2, 1))
    self.meta = dict(input_hash="test", rows=self.rows, layers=self.layers)


def make(meter, rows):
    ids = torch.nested.nested_tensor_from_jagged(
        torch.tensor(np.concatenate([meter.ids[r] for r in rows])),
        offsets=torch.tensor([0] + np.cumsum([len(meter.ids[r]) for r in rows]).tolist()))
    cu = torch.tensor([0] + np.cumsum([len(meter.ids[r])+2 for r in rows]).tolist())
    data = dict(input_ids=ids, p01_row=torch.tensor(rows), di_domain=torch.tensor(rows))
    logs = np.concatenate([np.r_[np.zeros(meter.rows[i][2]-1), meter.logp[i], 0.] for i in rows])
    return data, NS(cu_seqlens_q_padded=cu), torch.tensor(logs)


def run(meter, mode, order, drift=False, skip_recompute=False):
    engine = meter.engine
    model = engine.module[0]
    work = []
    with meter.capture(mode):
        for rows in order:
            data, packing, lp = make(meter, rows)
            x = torch.arange(rt.EXPERTS, dtype=torch.float32).expand(int(packing.cu_seqlens_q_padded[-1]), -1)
            x = (x.roll(2, 1) if drift else x) / rt.EXPERTS
            engine.prepare_model_inputs(data)
            with torch.no_grad():
                out = model(x, packed_seq_params=packing)
            engine.prepare_model_outputs({"log_probs": lp}, data)
            work.append((x, out))
        if not skip_recompute:
            for x, out in work:
                x = x.detach().requires_grad_()
                for router, (_, forward_map) in zip(model.routers, out, strict=True):
                    probs, rec = router(x)
                    assert torch.equal(rec, forward_map)
                    (probs * torch.arange(rt.EXPERTS)).sum().backward()
                    assert x.grad.norm() > 0
    assert "prepare_model_inputs" not in vars(engine) and "prepare_model_outputs" not in vars(engine)
    assert all(r.router_replay is None and not r._forward_hooks and
               r.config.moe_router_fusion == meter.fused for r in model.routers)
    assert not model._forward_hooks and not model._forward_pre_hooks
    return meter.finish()


@pytest.fixture
def meter(monkeypatch, tmp_path):
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "unit")
    monkeypatch.setenv("DIRECT_P01_DIR", str(tmp_path))
    monkeypatch.setattr(rt.RouteMeter, "_setup", setup)
    monkeypatch.setattr(rt.RouteMeter, "_load", load)
    monkeypatch.setattr(rt, "K", 3)
    monkeypatch.setattr(rt, "EXPERTS", 9)
    return rt.RouteMeter(Engine(False), {}, "g")


@pytest.mark.parametrize("fused", [False, True])
def test_exact_replay_after_repacking_and_activation_recompute(meter, fused):
    if fused:
        meter = rt.RouteMeter(Engine(True), {}, "h")
    groups = [[1, 2], [0]]
    mixed = [[0, 2], [1]]
    a = run(meter, "natural", groups)
    assert a["vs_rollout"]["changed_total"] == 22
    assert a["logp"]["math"][0] == 3 and a["logp"]["math"][4] < 1e-6
    natural_sha = hashlib.sha256(meter.reference.tobytes()).hexdigest()
    assert a["actual_route_sha"] == a["natural_route_sha"] == natural_sha
    assert a["target_route_sha"] is None and not a["replay"]
    b = run(meter, "mixed", mixed, True)
    assert b["vs_natural"]["replacements_total"] == 44
    assert b["pack_sha"] != a["pack_sha"] and b["microbatches"] == a["microbatches"]
    assert b["actual_route_sha"] != natural_sha
    coef = run(meter, "coef", mixed, True)
    assert coef == dict(b, mode="coef")
    assert coef["natural_route_sha"] == natural_sha and coef["target_route_sha"] is None
    assert not coef["replay"]
    for mode in ["self", "fixed", "both"]:
        c = run(meter, mode, groups if mode == "self" else mixed, True)
        assert c["vs_natural"]["changed_total"] == 0
        assert c["replay_recomputes"] == 4
        assert c["mode"] == mode and c["replay"]
        assert c["actual_route_sha"] == c["target_route_sha"] == c["natural_route_sha"] == natural_sha
        assert c["pack_sha"] == (a if mode == "self" else b)["pack_sha"]
    d = run(meter, "r3", groups)
    assert d["vs_natural"]["changed_total"] == 22
    assert d["vs_rollout"]["changed_total"] == 0
    assert d["target_route_sha"] == hashlib.sha256(meter.rollout.tobytes()).hexdigest() != natural_sha
    repeat = run(meter, "repeat", groups)
    assert repeat["vs_natural"]["changed_total"] == 0
    assert repeat["pack_sha"] == a["pack_sha"]


def test_joint_replay_rejects_changed_grouped_targets(meter):
    groups = [[1, 2], [0]]
    run(meter, "natural", groups)
    # Swapping two IDs keeps the expert set intact but changes the table.
    meter.reference[0, 0, [0, 1]] = meter.reference[0, 0, [1, 0]]
    with pytest.raises(RuntimeError, match="altered grouped reference"):
        run(meter, "both", [[0, 2], [1]], True)


def test_incomplete_recomputation_fails(meter):
    run(meter, "natural", [[0, 1, 2]])
    with pytest.raises(RuntimeError, match="incomplete backward replay"):
        run(meter, "self", [[0, 1, 2]], skip_recompute=True)


def test_missing_record_duplicate_row_and_changed_tokens_fail(meter):
    with pytest.raises(RuntimeError, match="missing route reference"):
        run(meter, "r3", [[0, 1, 2]])
    with pytest.raises(RuntimeError, match="repeated rollout"):
        run(meter, "natural", [[0, 0, 2]])
    data, packing, _ = make(meter, [0])
    data["input_ids"].values()[0] += 1
    with pytest.raises(RuntimeError, match="token alignment"):
        with meter.capture("natural"):
            meter.engine.prepare_model_inputs(data)
            meter.model(None, packed_seq_params=packing)
    assert not meter.model._forward_pre_hooks


def test_partition_excludes_final_tokens_padding_and_replication():
    key = rt._placed([1, 0], {1: (3, 5), 0: (0, 3)}, [0, 4, 10], set())
    assert key.tolist() == [3, 4, -1, -1, 0, 1, 2, -1, -1, -1]
    for width in (5, 10):
        kept = []
        for tp in [0, 1]:
            per, owner = rt._slice(key, width, tp, 2)
            if owner:
                kept.extend(per[per >= 0].tolist())
        assert sorted(kept) == list(range(5))


def test_compact_comparison_exact_by_position():
    a = np.tile(np.arange(8, dtype=np.uint8), (1201, 2, 1))
    b = a[:, :, ::-1].copy()
    b[0, 1, 0] = 13
    b[-1, 0, :2] = [11, 12]
    result = rt._comparison(a, b, rt._bins([[0, 2, 2, 1200]]), [15, 16], "cpu")
    assert result["changed_total"] == 2 and result["replacements_total"] == 3
    assert result["rows"][2] == [1, 128, 384, 688, 0, 0]
    assert result["replacements"][2][0] == [0, 1]
    assert result["replacements"][2][3] == [2, 0]
    gpu_path = rt._comparison(a, b, rt._bins([[0, 2, 2, 1200]]), [15, 16], torch.device("cpu"))
    assert result == gpu_path


def test_native_pair_binding_and_tamper_rejection(monkeypatch, tmp_path):
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "run")
    monkeypatch.setattr(rt, "LOCAL", 1)
    base = rt._source_path(tmp_path)
    for dp in range(2):
        for pp in range(2):
            for side in ("h", "g"):
                routes = np.tile(np.arange(8, dtype=np.uint8), (3, 24, 1))
                if dp == 1 and pp == 0 and side == "g":
                    routes[0, 15, 0] = 11
                rt._save_side(base, f"{side}_{dp}_{pp}", routes, dict(
                    layers=list(range(pp*24+1, pp*24+25)), rows=[[dp, 1, 3, 1]], input_hash="matched"))
    report = rt.compare_sides(tmp_path)
    assert report["changed_total"] == 1 and report["layer_positions"] == 3*48*2
    with (base / "g_0_0.npy").open("r+b") as fp:
        fp.seek(-1, 2)
        fp.write(b"\x00")
    with pytest.raises(RuntimeError, match="corrupt"):
        rt.compare_sides(tmp_path)
