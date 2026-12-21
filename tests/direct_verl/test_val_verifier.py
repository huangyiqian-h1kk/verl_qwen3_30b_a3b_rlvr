"""CPU tests for validation subprocess admission and optional replica metrics."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from direct_verl import val_kv, val_verifier


def test_bounded_forwarding(monkeypatch):
    active = peak = 0

    async def score(domain, answer, truth, extra_info, manifest_path, **kwargs):
        nonlocal active, peak
        assert domain == "math" and answer == truth == extra_info["id"]
        assert manifest_path == "test.json" and kwargs == {"context": 3}
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        if answer in (0, 1):
            raise RuntimeError("verifier failure")
        return {"score": answer}

    monkeypatch.setattr(val_verifier.reward, "compute_score", score)

    async def run():
        result = await asyncio.gather(*(
            val_verifier.compute_score("math", i, i, {"id": i}, "test.json", context=3)
            for i in range(128)
        ), return_exceptions=True)
        assert all(isinstance(e, RuntimeError) and str(e) == "verifier failure" for e in result[:2])
        assert result[2:] == [{"score": i} for i in range(2, 128)]

    asyncio.run(asyncio.wait_for(run(), 3))
    assert peak == 2 and active == 0


def test_reject_training():
    with pytest.raises(RuntimeError, match="Training must bypass"):
        asyncio.run(val_verifier.compute_score("math", "", "", {"split": "train"}))


def test_snapshot_and_failure(tmp_path):
    async def good():
        return dict(kv_cache_usage=0.25, num_running_requests=14, num_waiting_requests=1)

    async def unavailable():
        raise RuntimeError("No metrics")

    async def run():
        path = tmp_path / "kv.jsonl"
        replicas = [SimpleNamespace(replica_rank=i, snapshot=f) for i, f in enumerate((good, unavailable))]
        async with val_kv.monitor(replicas, path):
            while not path.exists() or not path.read_text().endswith("\n"):
                await asyncio.sleep(0.01)
        a, b = map(json.loads, path.read_text().splitlines())
        assert a["utc"] == b["utc"]
        assert a == dict(await good(), replica_rank=0, utc=a["utc"])
        assert b == dict(error="RuntimeError", replica_rank=1, utc=b["utc"])

    asyncio.run(asyncio.wait_for(run(), 3))


def test_monitor_cancelled_on_generation_failure(tmp_path):
    async def run():
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def blocked():
            started.set()
            try:
                await asyncio.sleep(120)
            finally:
                stopped.set()

        with pytest.raises(ValueError, match="generation failed"):
            async with val_kv.monitor([SimpleNamespace(replica_rank=0, snapshot=blocked)], tmp_path / "kv"):
                await started.wait()
                raise ValueError("generation failed")
        assert stopped.is_set()

    asyncio.run(asyncio.wait_for(run(), 3))
