"""Limit the validation-only replay to two live verifier children per reward worker."""
import asyncio
from functools import lru_cache

from d4_mopd import reward


@lru_cache(maxsize=1)
def _slots(loop):
    # Ray runs each async RewardLoopWorker on its own event loop. Construct
    # inside that loop, even if the module was imported before it started.
    return asyncio.BoundedSemaphore(2)


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, manifest_path=None, **kwargs):
    # Acquire before launching a subprocess. Queuing doesn't count towards
    # the original per-example timeout. Scorer exceptions remain fatal.
    async with _slots(asyncio.get_running_loop()):
        return await reward.compute_score(
            data_source, solution_str, ground_truth, extra_info=extra_info,
            manifest_path=manifest_path, **kwargs,
        )
