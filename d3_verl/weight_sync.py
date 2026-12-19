"""Update both rollout pools at the same policy version before allowing any requests."""
import asyncio
import time
from d4_teachers.common import need


def _remote_group(workers):
    from verl.checkpoint_engine.base import RayWorkerGroup, RayClassWithInitArgs, _worker_cls
    return RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))


async def sync_replicas(manager, global_steps):
    """Use NCCL for node B first, then the native hybrid path on node A.

    Both pools are quiescent. Node B's COLOCATED wake restores its own KV
    buffers. No independent optimizer, file export or engine on the login node.
    Complete both exports without interleaving a trainer update or generation.
    """
    replicas, actor = manager.replicas, manager.actor_wg
    need(manager.backend == "nccl" and len(replicas) == 4 and actor.world_size == 8,
         "Expected four TP4 student replicas and eight source ranks")
    need(type(global_steps) is int and 0 <= global_steps <= 200, "Missing policy version")
    remote = replicas[2:]
    handles = [w for replica in remote for w in replica.workers]
    need(len(handles) == 8 and len(set(handles)) == 8, "Missing or duplicate node B receivers")
    group = _remote_group(handles)
    started = time.monotonic()
    await asyncio.gather(*(r.wake_up() for r in remote))
    manager.build_process_group(group)
    await asyncio.gather(*actor.update_weights(global_steps=global_steps, mode="nccl"),
                         *group.update_weights(global_steps=global_steps))
    await asyncio.gather(*actor.execute_checkpoint_engine(["finalize"] * actor.world_size),
                         *group.execute_checkpoint_engine(["finalize"] * group.world_size))
    middle = time.monotonic()
    await asyncio.gather(*actor.update_weights(global_steps=global_steps, mode="naive"))
    return {"joint/remote_seconds": middle - started, "joint/hybrid_seconds": time.monotonic() - middle}
