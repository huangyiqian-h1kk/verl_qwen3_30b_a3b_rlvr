"""Released-weight 2×2 probe. Exercise live P01 signatures with CPU collectives."""
from pathlib import Path
import sys

import pytest
import torch

from d4_teachers.common import digest, file_sha, read, write
from direct_verl import pack22_grad as worker, pack22_trace as tx

sys.path.insert(0, str(Path(__file__).parent))
try:
    from test_pack22_trace import _trace
finally:
    sys.path.pop(0)


@pytest.fixture
def initial(tmp_path, monkeypatch):
    folder = tmp_path / "a0"
    monkeypatch.setenv("DIRECT_P01_CASE", "a0")
    monkeypatch.setenv("DIRECT_P01_DIR", str(folder))
    write(folder / "rollout/complete.json", dict(
        case="a0", step=1, rows=2048, prompt_tokens=4173, response_tokens=9573,
        ordered_ids=digest("draw"), batch_sha256=digest("rollout"), scores_sha256=digest("scores"),
    ))
    # One synthetic DP shard. Both peers have 128 rows per domain per fold.
    ix = torch.arange(1024)
    batch = dict(input_ids=ix, response_mask=ix > 0, influence_reward=ix.float(),
                 di_domain=ix % 4, di_fold=(ix // 4) % 2, p01_row=ix,
                 teacher_logprobs=ix.float(), teacher_ids=ix)
    tensor, to = torch.tensor, torch.Tensor.to
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: tensor(*a, **dict(kw, device="cpu")))
    monkeypatch.setattr(torch.Tensor, "to", lambda t,*a,**kw: t if a == ("cuda",) else to(t,*a,**kw))
    monkeypatch.setattr(worker.dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(worker.dist, "all_reduce", lambda t, group: t.mul_(2))
    monkeypatch.setattr(worker.dist, "all_gather", lambda peers,t: [p.copy_(t) for p in peers])
    root, info = worker.signature(batch, 1, [512]*4, None)
    write(root / "inputs.json", dict(info, binding=digest(info), run="original", resumed=[], attempt="job"))
    return root, info, batch


def test_initial_bindings(initial):
    root, info, batch = initial
    assert info["case"] == "a0" and info["weight_step"] == 0
    assert info["folds"] == [[256]*4]*2 and len(info["shards"]) == 8
    assert info["response_tokens"] == 9573
    assert info["layer_positions"] == 48*(4173+9573-2048)
    assert worker.signature(batch, 1, [512]*4, None) == (root, info)
    batch["teacher_logprobs"][0] = -123.
    assert digest(worker.signature(batch, 1, [512]*4, None)[1]) != digest(info)
    for step, ns in [(11, [512]*4), (1, [511, 513, 512, 512])]:
        with pytest.raises(RuntimeError, match="balanced A0"):
            worker.signature(batch, step, ns, None)


def test_changed_rollout(initial):
    root, info, _ = initial
    path = root.parent / "rollout/complete.json"
    write(path, dict(read(path), prompt_tokens=4175))
    with pytest.raises(RuntimeError, match="rollout totals"):
        tx._coverage(root, digest(info))


def test_changed_totals_even_with_rehash(initial):
    root, info, _ = initial
    info["layer_positions"] += 48
    write(root / "inputs.json", dict(info, binding=digest(info)))
    with pytest.raises(RuntimeError, match="input binding"):
        tx._coverage(root, digest(info))


def test_full_trace_dynamic_counts(initial, monkeypatch):
    root, info, _ = initial
    rows = {}
    # Only the synthetic emitter uses these constants, restore before verification.
    with monkeypatch.context() as patch:
        patch.setattr(tx, "TOKENS", info["response_tokens"])
        patch.setattr(tx, "LAYER_POSITIONS", info["layer_positions"])
        for mode in tx.ROUNDS:
            routes = {}
            for side in ("g", "h"):
                for rank in range(8):
                    t = _trace(mode, side, rank, "original")
                    if "k1" in t:
                        for cell in t["k1"]["by_domain"].values():
                            cell["rows"] = 256
                    path = root / f"{mode}_{side}_{rank}.json"
                    write(path, t)
                    routes[path.name] = file_sha(path)
            row = rows[mode] = dict(mode=mode, run="original", status="PASS",
                                    binding=digest(info), routes=routes)
            if mode != "natural":
                row["paired_reference"] = rows["natural"]["checksum"]
            row["checksum"] = digest(row)
    result = tx.validate(root, rows)
    assert result["both"]["k1"]["tokens"] == 9573
    assert result["fixed"]["h"]["layer_positions"] == 48*(4173+9573-2048)
    assert result["both"]["g"]["changed_total"] == 0
    path = root / "both_g_2.json"
    item = read(path)
    item["k1"]["by_domain"][tx.DOMAINS[0]]["rows"] -= 1
    write(path, item)
    rows["both"]["routes"][path.name] = file_sha(path)
    with pytest.raises(RuntimeError, match="K1 coverage"):
        tx.validate(root, rows)
