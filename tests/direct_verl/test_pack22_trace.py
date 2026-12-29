"""Compact A10-sized count fixtures, with independent TP/PP/DP receipts."""
import json
import math
from shutil import copyfile

import pytest

from d4_teachers.common import digest, file_sha, read
from direct_verl import pack22_trace as tx


def _write(path, payload):
    path.write_text(json.dumps(payload))


def _local(mode, n, k, rank):
    stats = dict(rows=n, tokens=k, sign_flip_count=0, zero_transition_count=0,
                 reference_squared=1., coefficient_delta_squared=0., coefficient_mae=0.)
    if mode in tx.CELLS:
        stats.update(coefficient_delta_squared=4. if rank % 2 else 1., coefficient_mae=0.5,
                     sign_flip_count=1)
    return stats


def _trace(mode, side, rank, run):
    dp, pp, tp = rank % 2, (rank // 2) % 2, rank // 4
    stacked, replay, frozen = mode in tx.CELLS, mode in tx.REPLAY, mode in tx.FROZEN
    ref = digest((side, rank, run))
    pos = tx.LAYER_POSITIONS // 48
    n = pos // 2 + dp * (pos % 2)
    changes = int(stacked and not replay)
    t = dict(mode=mode, side=side, dp=dp, pp=pp, tp=tp, status="PASS", rows=1024,
             positions=n, layers=list(range(1+24*pp, 25+24*pp)), topk=8,
             microbatches=2, native_fused=False, replay=replay, replay_recomputes=48 if replay else 0,
             pack_sha=digest((side, rank, stacked)), reference_sha=digest((rank, "input")),
             natural_route_sha=ref, target_route_sha=ref if replay else None,
             actual_route_sha=ref if not changes else digest((side, rank, "altered")))
    if not tp:
        t["vs_rollout"] = dict(layer_positions=n*24)
        if mode != "natural":
            t["vs_natural"] = dict(layer_positions=n*24, changed_total=changes, replacements_total=3*changes)
    if pp:
        tokens = [tx.TOKENS//8] * 4
        if dp:
            tokens[-1] += tx.TOKENS % 8
        if not tp:
            t["logp"] = {d:[k, 0., 0., 0., 0.] for d,k in zip(tx.DOMAINS,tokens)}
        if side == "g":
            rows = [172, 460+dp, 155-dp, 237]
            by = {d:_local(mode,r,k,dp) for d,r,k in zip(tx.DOMAINS,rows,tokens)}
            live = digest((mode, rank)) if stacked else ref
            t["k1"] = dict(mode=mode, frozen=frozen, reference_sha256=ref, live_sha256=live,
                           applied_sha256=ref if frozen else live, by_domain=by,
                           **tx._coefs(list(by.values())))
    return t


def _emit(root, mode, run):
    routes = {}
    for side in ("g", "h"):
        for rank in range(8):
            path = root / f"{mode}_{side}_{rank}.json"
            _write(path, _trace(mode,side,rank,run))
            routes[path.name] = file_sha(path)
    row = dict(mode=mode, run=run, status="PASS", binding="abc", routes=routes)
    if mode != "natural":
        row["paired_reference"] = read(root/"natural.json")["checksum"]
    row["checksum"] = digest(row)
    _write(root / (mode+".json"), row)
    return row


@pytest.fixture
def run(tmp_path):
    return {m:_emit(tmp_path,m,"original") for m in tx.ROUNDS}


def test_aggregate_once_across_dp_pp_tp(tmp_path, run):
    result = tx.validate(tmp_path, run)
    assert result["self"]["h"]["changed_total"] == 0
    assert result["both"]["g"]["changed_fraction"] == 0.
    assert result["coef"]["g"]["changed_total"] == 4
    assert result["mixed"]["h"]["replacement_fraction"] == 12/(8*tx.LAYER_POSITIONS)
    k = result["coef"]["k1"]
    assert k["tokens"] == tx.TOKENS and k["rows"] == 2048 and k["sign_flip_count"] == 8
    assert k["coefficient_relative_l2"] == pytest.approx(math.sqrt(2.5))
    assert k["sign_flip_rate"] == 8/tx.TOKENS and k["frozen"]


def test_archived_reference_is_required_after_resume(tmp_path,run):
    prior = tmp_path / "references" / digest("original")
    prior.mkdir(parents=True)
    for path in tmp_path.glob("natural*.json"):
        copyfile(path, prior / path.name)
    run["natural"] = _emit(tmp_path, "natural", "next")
    assert tx.validate(tmp_path, run)["mixed"]["run"] == "original"
    (prior / "natural_g_0.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Changed rank evidence"):
        tx.validate(tmp_path, run)


@pytest.mark.parametrize("mode,side,rank,key,bad", [
    ("both","g",0,"pack_sha",digest("wrong")),
    ("self","h",7,"target_route_sha",digest("other")),
    ("mixed","g",3,"replay",True),
    ("coef","g",2,"applied_sha256",digest("wrong")),
    ("both","g",6,"frozen",False),
    ("repeat","g",2,"tokens",123),
    ("fixed","h",1,"replay_recomputes",0),
    ("coef","h",2,"dp",1),
])
def test_rejects_misbound_rank_even_with_rehash(tmp_path, run, mode, side, rank, key, bad):
    path = tmp_path / f"{mode}_{side}_{rank}.json"
    t = read(path)
    (t if key in t else t["k1"])[key] = bad
    _write(path, t)
    run[mode]["routes"][path.name] = file_sha(path)
    with pytest.raises(RuntimeError):
        tx.validate(tmp_path, run)


def test_rejects_split_factorial(tmp_path, run):
    run["mixed"]["run"] = "next"
    with pytest.raises(RuntimeError, match="split"):
        tx.validate(tmp_path, run)


def test_rejects_different_reference_with_same_run(tmp_path, run):
    run["both"]["paired_reference"] = digest("unrelated")
    with pytest.raises(RuntimeError, match="paired"):
        tx.validate(tmp_path, run)
