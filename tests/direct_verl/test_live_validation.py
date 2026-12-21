"""Round-trip tests for optional 1024-way validation inside three-node training."""
import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import PhaseContractError
from d4_mopd.spec import load_spec
from d4_teachers.common import write
from direct_verl import plan, receipts, scale_topology as top
from direct_verl.scale_rollout import SlotRouter

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))


def request(tmp_path, arm="a"):
    root = tmp_path / (plan.THREE_PREFIX + "test") / arm
    return dict(root=str(root), folder=str(root / "attempts" / "run"), arm=arm, stage="train",
                schema=plan.THREE_SCHEMA, nodes=3, queue="spot", start=10, limit=200, identity="di",
                sampler_identity="prior", upstream="ref", tau=1e-5, probe_result_sha="verified",
                fast_validation=True)


@pytest.mark.parametrize("arm", ["a", "b"])
def test_config_changes_only_validation_and_telemetry(tmp_path, arm):
    from d4_mopd.preflight import validate_native_config
    from omegaconf import OmegaConf
    manifest = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
                    data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
                    student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
                    manifest_path=str(tmp_path / "manifest.json"), identity="base")
    req = request(tmp_path, arm)
    with top.install():
        legacy = plan.compose(manifest, dict(req, fast_validation=False))
        cfg = plan.compose(manifest, req)
        assert validate_native_config(cfg)["student_gpus"] == 8
        assert not cfg.trainer.val_only and not cfg.mopd.get("validation_only")
        assert cfg.data.val_batch_size == 1024 and cfg.mopd.fast_validation
        assert cfg.actor_rollout_ref.rollout.agent.num_workers == cfg.reward.num_workers == 8
        assert cfg.reward.custom_reward_function.path == "pkg://direct_verl.val_verifier"
        # Neither the sampler identity nor the stochastic rollout recipe may change.
        legacy.data.val_batch_size = 1024
        legacy.reward.custom_reward_function.path = "pkg://direct_verl.val_verifier"
        legacy.actor_rollout_ref.rollout.disable_log_stats = False
        legacy.mopd.fast_validation = True
        assert OmegaConf.to_container(legacy) == OmegaConf.to_container(cfg)
        cfg.trainer.val_only = True
        with pytest.raises(PhaseContractError):
            top.validate_config(cfg)


@pytest.mark.parametrize("bad", [dict(start=4), dict(start=11), dict(limit=8), dict(stage="qualify8"),
                                  dict(nodes=2), dict(arm="probe"), dict(validation_only=True),
                                  dict(fast_validation="true")])
def test_non_training_request_rejected(tmp_path, bad):
    with pytest.raises(RuntimeError):
        plan.compose({}, dict(request(tmp_path), **bad))


async def draw(router, step, validation):
    count = 1024 if validation else 2048
    version = step if validation else step - 1
    router.begin(step, version, list(DOMAINS) * (count // 4), validation)
    tasks = [asyncio.create_task(router.acquire(str(i), i, 20, 2048)) for i in range(count)]
    await asyncio.sleep(0)
    assert len(router.running) == 120
    for i in [*range(1, count), 0]:
        rank, _ = await tasks[i]
        router.complete(str(i), rank, i + 1 if validation else i % 4 + 1, version)
    rows, report = router.finish(step)
    assert [r[1] for r in rows] == [i + 1 if validation else i % 4 + 1 for i in range(count)]
    assert report["queue_peak"] == count - 120
    return dict(stage="joint_dispatch", event="VERIFIED", validation=validation, **report)


@pytest.mark.parametrize("cached", [False, True])
def test_next_training_step_and_receipt_after_restart(tmp_path, monkeypatch, cached):
    req = request(tmp_path)
    folder = Path(req["folder"])
    means = dict.fromkeys(DOMAINS, 35)
    router = SlotRouter(range(6), 10, means, validation_batch=1024, fast_validation=True)
    devices = [(str(i // 8), str(i)) for i in range(24)]
    events = [dict(event="VERIFIED", stage="joint_placement", nodes=3,
                   auxiliary_ranks=[i//4 for i in range(8,24)],
                   **top.check_placement(devices, devices[8:16], 3)),
              dict(event="VERIFIED", stage="reward_replica", devices=devices[16:24])]

    def sync(version):
        write(folder / f"sync_{version}.json", dict(identity="di", step=version, replicas=6, status="PASS"))
        events.append(dict(event="VERIFIED", stage="joint_versions", step=version,
                           versions=[[i, version] for i in range(6)]))

    async def run():
        sync(10)
        if cached:
            write(Path(req["root"]) / "validation" / "step_10.json",
                  dict(identity="di", status="PASS", step=10, split="validation"))
        else:
            with pytest.raises(PhaseContractError):
                router.begin(10, 10, ["math"] * 1024, True)
            events.append(await draw(router, 10, True))
            with pytest.raises(PhaseContractError):
                router.begin(10, 10, list(DOMAINS) * 256, True)
        assert router.last == 10 and router.means == means
        events.append(await draw(router, 11, False))
        assert events[-1]["prior_mean_response"] == means
        assert router.last == 11 and router.validation_batches == 0
        write(folder / "update_11.json", dict(identity="di", step=11, domains={
            d: dict(prompts=512, response_tokens=512*(i+1)) for i, d in enumerate(DOMAINS)}))
        sync(11)

    asyncio.run(asyncio.wait_for(run(), 15))
    (folder / "phase_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    # This test supplies rollout events only, not GPU optimizer receipts.
    updated = []
    ratios = dict(zip(DOMAINS, [0.4, 0.3, 0.2, 0.1]))
    write(folder / "curriculum_resume.json", dict(ratios=ratios))
    monkeypatch.setattr(receipts, "check_update", lambda f, r, i, prev: updated.append((i, prev)))
    receipts.verify_trace(folder, dict(req, limit=11))
    assert updated == [(11, ratios)]
    if not cached:
        with pytest.raises(PhaseContractError):
            receipts.verify_trace(folder, dict(req, limit=11, fast_validation=False))
