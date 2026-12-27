"""H35 reuses the A10 inputs and changes only the gradient masks and route source."""
import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from d4_mopd.phase_runtime import FIELDS, sequence_digest
from direct_verl import p01_rollout as cache, p01_routes as rt


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """Create a tiny P01 receipt and hardlink it to a second diagnostic."""
    monkeypatch.setenv("DIRECT_P01_CASE", "a10")
    monkeypatch.setenv("DIRECT_P01_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "BATCH", 1)
    monkeypatch.setitem(cache.DRAWS, "a10", cache.digest(["id0"]))
    extra = dict(domain="math", source="math", split="train", sample_id="id0")
    params = dict(temperature=1., top_p=1., top_k=-1, repetition_penalty=1., max_tokens=5)
    args = ([14], params, 0, extra)
    result = NS(stop_reason="completed", extra_fields=dict.fromkeys(cache.VERSIONS, 10), token_ids=[11, 12],
                log_probs=[-.2, -.5], routed_experts=np.tile(np.arange(8), (2, 48, 1)), num_preempted=0)
    client = NS(generate=AsyncMock(return_value=result), restore_p01=AsyncMock())
    answer = asyncio.run(cache.generate(client, "original", *args))
    client.generate.reset_mock()
    info = {"p01_cache_row": [0], "p01_cache_sha": [answer.extra_fields["p01_cache_sha"]],
            "p01_cache_hit": [0], "data_source": ["math"], "extra_info": [extra],
            FIELDS[2]: [sequence_digest([14, 11, 12])], FIELDS[3]: [1], FIELDS[4]: [2]}
    data = dict(prompts=torch.tensor([[14]]), teacher_ids=torch.tensor([14, 11, 12], dtype=torch.int32).view(1, 3, 1),
                teacher_logprobs=-torch.arange(3).float().view(1, 3, 1),
                old_log_probs=torch.tensor([[-.3, -.4]]), influence_reward=torch.tensor([1.]))
    batch = NS(batch=data, non_tensor_batch=info)
    cache.attach_rows(batch, 11)
    data.pop("p01_row")
    info["p01_cache_hit"] = [1]
    root = tmp_path / "direct_h35_unit" / "a10"
    folder = root / "rollout"
    folder.mkdir(parents=True)
    original = tmp_path / "rollout"
    for src in original.iterdir():
        (folder / src.name).hardlink_to(src)
    (root / "h35.json").write_text("{}")
    monkeypatch.setenv("DIRECT_P01_DIR", str(root))
    sha = hashlib.sha256((original / "complete.json").read_bytes()).hexdigest()
    monkeypatch.setattr(cache, "H35_ROLLOUT_SHA", sha)
    monkeypatch.setattr(cache, "publish", lambda *_: pytest.fail("H35 must not republish frozen inputs"))
    return NS(root=root, folder=folder, original=original, batch=batch, client=client, args=args)


def test_only_verified_hardlinks_are_used(frozen):
    f = frozen
    before = {p.name: (p.stat().st_ino, p.read_bytes(), p.stat().st_mtime_ns) for p in f.original.iterdir()}
    reply = asyncio.run(cache.generate(f.client, "replay", *f.args))
    assert reply.token_ids == [11, 12] and reply.extra_fields["p01_cache_hit"] == 1
    f.client.generate.assert_not_called()
    f.client.restore_p01.assert_awaited_once()
    data = f.batch.batch
    data["old_log_probs"].zero_()
    data["teacher_logprobs"].zero_()
    cache.attach_rows(f.batch, 11)
    torch.testing.assert_close(data["old_log_probs"], torch.tensor([[-.3, -.4]]))
    torch.testing.assert_close(data["teacher_logprobs"], -torch.arange(3).float().view(1, 3, 1))
    assert before == {p.name: (p.stat().st_ino, p.read_bytes(), p.stat().st_mtime_ns) for p in f.folder.iterdir()}
    with pytest.raises(RuntimeError, match="Cannot write"):
        cache._store({}, [], None)


@pytest.mark.parametrize("fault", ["missing_row", "missing_flag", "bad_hash", "wrong_case"])
def test_invalid_inputs_do_not_trigger_generation(frozen, monkeypatch, fault):
    row = frozen.folder / "0000.bin"
    if fault == "missing_flag":
        (frozen.root / "h35.json").unlink()
    elif fault == "wrong_case":
        monkeypatch.setenv("DIRECT_P01_CASE", "b50")
    else:
        row.unlink()
        if fault == "bad_hash":
            row.write_bytes((frozen.original / row.name).read_bytes()[:-1])
    with pytest.raises(RuntimeError):
        asyncio.run(cache.generate(frozen.client, "bad", *frozen.args))
    frozen.client.generate.assert_not_called()
    frozen.client.restore_p01.assert_not_called()


@pytest.mark.parametrize("fault", ["scores", "manifest", "fake_hit", "mismatched_reward", "replaced_scores"])
def test_incomplete_or_changed_score_binding_fails(frozen, fault):
    if fault == "manifest":
        (frozen.folder / "complete.json").unlink()
    elif fault == "fake_hit":
        frozen.batch.non_tensor_batch["p01_cache_hit"] = [0]
    elif fault == "mismatched_reward":
        frozen.batch.batch["influence_reward"].zero_()
    else:
        scores = frozen.folder / "scores.bin"
        scores.unlink()
        if fault == "replaced_scores":
            # A valid local checksum alone is insufficient. Modify a teacher logp.
            body = bytearray((frozen.original / scores.name).read_bytes()[32:])
            body[body.index(b"\n") + 1 + 3 * 4] ^= 1
            scores.write_bytes(hashlib.sha256(body).digest() + body)
    with pytest.raises(RuntimeError):
        cache.attach_rows(frozen.batch, 11)
    assert "p01_row" not in frozen.batch.batch


@pytest.mark.parametrize("side,fused", [("g", False), ("h", True)])
def test_all_h35_forward_and_recompute_modes(tmp_path, monkeypatch, side, fused):
    # Reuse the existing small trainer and router callback harness from the P01 tests.
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    import test_p01_routes as toy

    monkeypatch.setenv("D4_MOPD_ATTEMPT", "run")
    monkeypatch.setenv("DIRECT_P01_DIR", str(tmp_path))
    monkeypatch.setattr(rt.RouteMeter, "_setup", toy.setup)
    monkeypatch.setattr(rt.RouteMeter, "_load", toy.load)
    monkeypatch.setattr(rt, "K", 3)
    monkeypatch.setattr(rt, "EXPERTS", 9)
    meter = rt.RouteMeter(toy.Engine(fused), {}, side)
    groups = [[1, 2], [0]]
    toy.run(meter, "natural", groups)
    assert toy.run(meter, "self", groups, drift=True)["vs_natural"]["changed_total"] == 0
    for mode in ("x", "y", "n1024_0", "n512_0", "n512_1", "n256_0", "n256_1", "n256_2", "n256_3"):
        report = toy.run(meter, mode, groups)
        assert not report["replay"] and report["vs_natural"]["changed_total"] == 0
    for mode in ("r3", "r3x", "r3y", "r512_0", "r512_1", "r256_0", "r256_1", "r256_2", "r256_3"):
        report = toy.run(meter, mode, groups)
        assert report["vs_rollout"]["changed_total"] == 0
        assert report["replay"] and report["replay_recomputes"] == 4
    with pytest.raises(RuntimeError, match="incomplete backward replay"):
        toy.run(meter, "r3x", groups, skip_recompute=True)
    # Restart with a changed native expert set and existing per-attempt routing files.
    toy.run(meter, "natural", groups, drift=True)
    bank = np.load(rt._source_path(tmp_path) / f"{side}_0_1.npy", allow_pickle=False)
    np.testing.assert_array_equal(bank, meter.reference)
    assert toy.run(meter, "self", groups)["vs_natural"]["changed_total"] == 0
