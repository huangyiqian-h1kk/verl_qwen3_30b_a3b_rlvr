"""Three-node isolated dispatch, with a fixed-work CPU replay of the router."""
import asyncio
from copy import deepcopy
import heapq

import pytest

from d4_mopd import DOMAINS, phase_runtime
from direct_verl.scale_rollout import (BATCH, END_WINDOW, GATE_TARGET, WAVE, WINDOW,
                                       SlotRouter, tail_cost, verify_tail)

Error = phase_runtime.PhaseContractError
MEANS = dict(zip(DOMAINS, [3400, 740, 160, 8000]))
TRAIN = ["if"]*WAVE + ["logic_algorithmic"]*512 + ["if"]*(512-WAVE) + ["math"]*512 + ["conversational_pivot"]*512


def router(**changes):
    opts = dict(servers=range(6), start=55, means=MEANS, fast_validation=True,
                validation_batch=1024, triple_probe=True)
    return SlotRouter(**{**opts, **changes})


@pytest.mark.parametrize("bad", [dict(start=50), dict(servers=range(4)), dict(servers=range(8)),
                                 dict(dual_training=True), dict(dual_recovery=True),
                                 dict(fast_validation=False), dict(triple_probe=1)])
def test_only_three_node_recovery(bad):
    with pytest.raises(Error):
        router(**bad)


async def validate(r):
    with pytest.raises(Error):
        r.begin(56, 55, TRAIN)
    r.begin(55, 55, list(DOMAINS)*256, True)

    async def one(i):
        rank, _ = await r.acquire(str(i), i, 128, 65408)
        await asyncio.sleep(0)
        r.complete(str(i), rank, 22, 55)

    await asyncio.gather(*(one(i) for i in range(1024)))
    rows, val = r.finish(55)
    assert len(rows) == 1024 and "tail" not in val and val["batch"] == 1
    assert r.last == 55 and r.means == MEANS
    with pytest.raises(Error):
        r.begin(55, 55, list(DOMAINS)*256, True)


def test_gate_timeout_without_a_second_client():
    async def run():
        r = router()
        await validate(r)
        r.begin(56, 55, TRAIN)
        rank, _ = await asyncio.wait_for(r.acquire("first", 0, 24, 65512), 2)
        assert r.gate_info["gate_reason"] == "timeout" and r.gate_info["gate_requests"] == 1
        r.complete("first", rank, 4, 55)
        with pytest.raises(Error):
            r.finish(56)

    asyncio.run(run())


def test_initial_cancellation_fails_waiters_instead_of_hanging():
    async def run():
        r = router()
        await validate(r)
        r.begin(56, 55, TRAIN)
        tasks = [asyncio.create_task(r.acquire(str(i), i, 24, 65512)) for i in range(2)]
        await asyncio.sleep(0)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        with pytest.raises(Error, match="Abandoned"):
            await asyncio.wait_for(tasks[1], 2)
        with pytest.raises(Error):
            r.finish(56)

    asyncio.run(run())


async def replay(probe, prompts, responses):
    """Identical arrivals and completions under a toy 16-lane server model.

    Time here is synthetic service units, never a measurement of GPU speed.
    The router, fleet cap, per-request admission and completions are real.
    """
    r = router(triple_probe=probe)
    if probe:
        await validate(r)
    r.begin(56, 55, TRAIN)
    tasks = [asyncio.create_task(r.acquire(str(i), i, p, 65536-p)) for i, p in enumerate(prompts)]
    await asyncio.sleep(0)
    assert len(r.running) == WAVE and all(s["active"] == WINDOW for s in r.slots)
    if probe:
        assert r.gate_info["gate_requests"] == GATE_TARGET
        assert r.gate_info["gate_reason"] == "target"
        assert all(TRAIN[i] == "logic_algorithmic" for i, _, _ in r.dispatch_order[:WAVE])
    else:
        assert all(TRAIN[i] == "if" for i, *_ in r.running.values())
    lanes = [[0]*16 for _ in range(6)]
    completions, assigned = [], set()
    now = 0
    while r.running:
        for key in r.running:
            if key in assigned:
                continue
            assigned.add(key)
            i, rank, p, limit, _ = r.running[key]
            assert p == prompts[i] and p+limit == 65536
            if probe and r.end_dispatches:
                assert r.slots[rank]["active"] <= END_WINDOW
            finish = max(now, lanes[rank][0]) + responses[i] + p//8
            heapq.heapreplace(lanes[rank], finish)
            heapq.heappush(completions, (finish, i, rank))
        now, i, rank = heapq.heappop(completions)
        r.complete(str(i), rank, responses[i], 55)
    assert len(assigned) == BATCH and not completions
    await asyncio.gather(*tasks)
    rows, report = r.finish(56)
    assert [row[:2] for row in rows] == list(zip(prompts, responses, strict=True))
    assert report["prior_mean_response"] == r.means == MEANS
    if probe:
        with pytest.raises(Error):
            r.begin(57, 56, TRAIN)
    return now, report


def test_fixed_workload_replay():
    # A deliberately adverse arrival order, a short-response domain first.
    prompts = [128 + (i*129 % 3900) for i in range(BATCH)]
    responses = [MEANS[d] for d in TRAIN]
    old, legacy = asyncio.run(replay(False, prompts, responses))
    new, report = asyncio.run(replay(True, prompts, responses))
    assert "tail" not in legacy and report["response_tokens"] == legacy["response_tokens"]
    verify_tail(report)
    assert report["tail"]["end_dispatches"] == WAVE
    assert new < old
    for key, val in (("gate_requests", 0), ("end_dispatches", 0), ("p99_finish_s", float("inf")),
                     ("policy", "unknown"), ("last_finish_s", -1)):
        bad = deepcopy(report)
        bad["tail"][key] = val
        with pytest.raises(Error):
            verify_tail(bad)


def test_decode_headroom_priority():
    assert tail_cost(128, 400, 800) == 400 + 128//8
    assert tail_cost(128, 64000, 800) > tail_cost(128, 900, 800)
    assert tail_cost(128, 64000, 3400) > tail_cost(4096, 61440, 740)
