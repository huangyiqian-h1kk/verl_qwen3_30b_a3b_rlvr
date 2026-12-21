"""Best-effort sampling of vLLM's live gauges for an isolated validation."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path


async def _sample(replica):
    row = {"replica_rank": replica.replica_rank}
    try:
        stats = await asyncio.wait_for(replica.snapshot(), timeout=2)
        usage = float(stats["kv_cache_usage"])
        running = int(stats["num_running_requests"])
        waiting = int(stats["num_waiting_requests"])
        if not 0 <= usage <= 1 or min(running, waiting) < 0:
            raise ValueError("Invalid vLLM gauges")
        row.update(kv_cache_usage=usage, num_running_requests=running, num_waiting_requests=waiting)
    except Exception as exc:
        # Missing telemetry must not look like an empty KV cache.
        row["error"] = type(exc).__name__
    return row


def _append(path, rows):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)


async def _poll(replicas, path):
    try:
        while True:
            start = asyncio.get_running_loop().time()
            utc = datetime.now(timezone.utc).isoformat()
            rows = await asyncio.gather(*(_sample(r) for r in replicas))
            await asyncio.to_thread(_append, path, [dict(row, utc=utc) for row in rows])
            await asyncio.sleep(max(0, 5 - (asyncio.get_running_loop().time() - start)))
    except Exception as exc:
        print("[validation] KV sampling unavailable:", type(exc).__name__, flush=True)


@asynccontextmanager
async def monitor(replicas, path):
    """Sample in parallel with generation, never gating generation on a snapshot."""
    task = asyncio.create_task(_poll(replicas, path))
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
