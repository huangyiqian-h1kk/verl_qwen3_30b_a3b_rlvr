"""Three-node Direct training: native segment boundaries and validation isolation."""
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.spec import load_spec
from d4_teachers.common import write
from direct_verl import plan, scale_topology as top
from direct_verl.scale_rollout import SlotRouter, VALIDATION_BATCHES

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))
Error = phase.PhaseContractError
MEANS = {d: i+1 for i, d in enumerate(DOMAINS)}


@pytest.mark.parametrize("arm", ["a", "b"])
def test_training_config(tmp_path, arm):
    from d4_mopd.preflight import validate_native_config
    manifest = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
                    data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
                    student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
                    manifest_path=str(tmp_path / "manifest.json"), identity="original")
    base = tmp_path / (plan.THREE_PREFIX + "test")
    req = dict(schema=plan.THREE_SCHEMA, nodes=3, upstream="ref", sampler_identity="sampler", identity="di")
    with top.install():
        probe = plan.compose(manifest, dict(req, start=0, limit=2, root=str(base/"probe"),
                                            folder=str(base/"probe/attempts/test"), arm="probe", tau=None))
        assert top.validate_config(probe) == 3 and not probe.trainer.val_before_train
        config = plan.compose(manifest, dict(req, start=0, limit=4, root=str(base/arm),
                                             folder=str(base/arm/"attempts/test"), arm=arm, tau=1e-7,
                                             probe_result_sha="verified"))
        assert config.mopd.three_spot and config.mopd.direct_arm == arm
        assert validate_native_config(config)["student_gpus"] == 8
        for start, end in [(0,4), (4,4), (4,8), (8,8), (8,200), (35,200), (200,200)]:
            config.mopd.segment_start, config.mopd.segment_limit = start, end
            config.trainer.save_freq = 4 if end <= 8 else 5
            assert top.validate_config(config) == 3
        config.mopd.scale_nodes = 4
        with pytest.raises(Error):
            top.validate_config(config)


def update(step):
    return dict(identity="di", step=step, domains={
        d: dict(prompts=512, response_tokens=512*mean) for d, mean in MEANS.items()})


def test_resumed_lengths(tmp_path):
    c = NS(run_dir=str(tmp_path), identity="di", segment_start=0)
    assert top._resume_means(c) == {}
    c.segment_start = 4
    write(tmp_path / "checkpoints/global_step_4/direct.json", dict(identity="di", step=4, source_attempt="old"))
    path = tmp_path / "attempts/old/update_4.json"
    write(path, update(4))
    assert top._resume_means(c) == MEANS
    write(path, update(3))
    with pytest.raises(Error):
        top._resume_means(c)


def test_router_validation_no_feedback():
    async def run():
        router = SlotRouter(range(6), start=30, means=MEANS)
        domains = list(DOMAINS)*512
        with pytest.raises(Error):
            router.begin(1, 0, domains)
        for n in range(VALIDATION_BATCHES):
            router.begin(30, 30, [DOMAINS[0]]*8, True)
            if n == 0:
                with pytest.raises(Error):
                    router.begin(31, 30, domains)
            for i in range(8):
                rank, _ = await router.acquire(str(i), i, 34, 1200)
                router.complete(str(i), rank, 1100, 30)
            _, info = router.finish(30)
            assert info["batch"] == n+1 and info["weight_step"] == 30
            assert router.means == MEANS and router.last == 30
            if n == 0:
                with pytest.raises(Error):
                    router.begin(31, 30, domains)
        with pytest.raises(Error):
            router.begin(30, 30, [DOMAINS[0]]*8, True)
        router.begin(31, 30, domains)
        for i in range(2048):
            rank, _ = await router.acquire(str(i), i, 34, 1200)
            router.complete(str(i), rank, 22, 30)
        _, report = router.finish(31)
        assert report["prior_mean_response"] == MEANS and router.means == dict.fromkeys(DOMAINS, 22)
    asyncio.run(run())


def test_agent_validation_no_teacher(monkeypatch):
    import torch
    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    router = SlotRouter(range(6), start=200, means=MEANS)
    events = []
    runtime = phase.PhaseRuntime(NS(published_step=200, nodes=3, student_asleep=False, limit=200),
                                 NS(phase_state="ASLEEP"), phase.StageRecorder(emit=events.append))

    def rpc(fn):
        async def call(*args):
            return fn(*args)
        return NS(remote=call)

    agent = NS(phase_runtime=runtime, router=NS(begin=rpc(router.begin), finish=rpc(router.finish)))

    class Data(NS):
        def __len__(self):
            return 8

    async def native(self, prompts):
        for i in range(8):
            rank, _ = await router.acquire(str(i), i, 2, 10)
            router.complete(str(i), rank, 3, 200)
        return Data(batch={"prompts": torch.ones(8, 2), "attention_mask": torch.ones(8, 5)},
                    non_tensor_batch={k: [200]*8 for k in ("global_steps", "min_global_steps", "max_global_steps")})

    monkeypatch.setattr(AgentLoopManager, "generate_sequences", native)
    prompts = Data(meta_info={"validate": True, "global_steps": 200},
                   non_tensor_batch={"uid": list("abcdefgh"), "data_source": [DOMAINS[0]]*8})
    assert len(top.ScaleAgentLoopManager.generate_sequences(agent, prompts)) == 8
    assert runtime.state == "IDLE" and not runtime.checkpoint.student_asleep and router.last == 200
    assert [e["stage"] for e in events] == ["validation_generation", "joint_dispatch", "validation_generation"]
    prompts.meta_info["global_steps"] = 199
    with pytest.raises(Error):
        top.ScaleAgentLoopManager.generate_sequences(agent, prompts)


def trace(folder, start, end, *, lost=False, cached=False):
    devices = [(str(j), str(i)) for j in range(3) for i in range(8)]
    placement = top.check_placement(devices, devices[8:16], 3)
    events = [dict(event="VERIFIED", stage="joint_placement", nodes=3,
                   auxiliary_ranks=[i//4 for i in range(8,24)], **placement),
              dict(event="VERIFIED", stage="reward_replica", devices=devices[16:24])]
    for version in range(start, end + 1):
        if lost and version == end:
            events.append(dict(event="ERROR", stage="student_weight_sync", step=version))
            break
        events.append(dict(event="VERIFIED", stage="joint_versions", step=version,
                           versions=[[i, version] for i in range(6)]))
        write(folder / f"sync_{version}.json", dict(identity="di", step=version, replicas=6, status="PASS"))
        if version % 10 == 0:
            if cached:
                write(folder.parent.parent / "validation" / f"step_{version}.json",
                      dict(identity="di", status="PASS", step=version, split="validation"))
            else:
                for i in range(VALIDATION_BATCHES):
                    events.append(dict(event="VERIFIED", stage="joint_dispatch", validation=True,
                                       step=version, weight_step=version, batch=i+1, response_tokens=16,
                                       prompts_by_replica=[2,2,1,1,1,1]))
        if version == end:
            break
        portions = [342,342,341,341,341,341]
        replicas = [dict(rank=i, prompts=n, prompt_tokens=2*n, response_tokens=n*(2+i%2),
                         active=0, work=0, peak=20, first_s=0, last_s=i+1) for i,n in enumerate(portions)]
        events.append(dict(event="VERIFIED", stage="joint_dispatch", validation=False,
                           step=version+1, weight_step=version, prompts_by_replica=portions,
                           response_tokens=5120, by_replica=replicas, window=20, prior_mean_response=MEANS if version else {},
                           deferred=900, queue_peak=800, finish_gap_s=5))
        write(folder / f"update_{version+1}.json", update(version+1))
    return events


@pytest.mark.parametrize("start,end,lost,cached", [(0,4,False,False), (4,8,True,False), (8,8,False,False),
                                                  (8,11,False,False), (10,12,False,True), (195,200,False,False),
                                                  (200,200,False,False), (200,200,False,True)])
def test_training_trace(tmp_path, start, end, lost, cached):
    folder = tmp_path / "attempts" / "run"
    events = trace(folder, start, end, lost=lost, cached=cached)

    def verify(rows):
        (folder / "phase_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in rows))
        top.verify_trace(folder, "di", start, end, nodes=3, training=True, sync_end=end-1 if lost else None)

    verify(events)
    with pytest.raises(Error):
        verify(events[:2] + events[3:])
    for i,e in enumerate(events):
        if e.get("validation") is True:
            with pytest.raises(Error):
                verify(events[:i]+events[i+1:])
            with pytest.raises(Error):
                verify(events[:i]+[dict(e, weight_step=-1)]+events[i+1:])
            break
    if lost:
        with pytest.raises(Error):
            verify(events[:-1] + [dict(events[-1], stage="student_generation")])
