"""Production preflight uses one three-node release and one measured calibration."""
from pathlib import Path
import os
import sys

import pytest

from d4_mopd import DOMAINS
from d4_mopd.spec import load_spec
from direct_verl import plan, receipts
from direct_verl.control_worker import THREE_SCHEMA

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))


def registration(tmp_path, arm):
    root = tmp_path / "direct_three_spot_test" / arm
    root.mkdir(parents=True)
    return dict(schema=plan.campaign_schema(root.parent, arm), root=str(root), arm=arm, identity="three",
                upstream="sampler", sampler_identity="ids", tau=None if arm == "probe" else 1e-6,
                probe_result_sha=None if arm == "probe" else "bound")


@pytest.mark.parametrize("arm", ["probe", "a", "b"])
def test_native_three(tmp_path, arm):
    from omegaconf import OmegaConf
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s+".parquet"))] for s in ("train","validation","test")},
             student={"path":"student"}, teachers={d:{"path":d} for d in DOMAINS},
             manifest_path=str(tmp_path/"manifest.json"), identity="vanilla")
    reg = registration(tmp_path, arm)
    root = Path(reg["root"])
    assert reg["schema"] == THREE_SCHEMA
    configs = plan.validate_configs(m, reg, root)
    for key, record in configs.items():
        c = OmegaConf.load(root / f"cpu_config_{key}.yaml")
        assert c.mopd.three_spot and c.mopd.scale_nodes == 3
        assert c.mopd.direct_arm == arm and c.mopd.direct_tau == (reg["tau"] if arm == "a" else 0)
        assert c.data.train_batch_size == 2048 and c.actor_rollout_ref.rollout.n == 1
        assert c.actor_rollout_ref.rollout.max_model_len == 65536
        assert record["student_replicas"] == 6
        assert c.trainer.test_freq == (-1 if arm == "probe" else 10)
    record["student_replicas"] = 4
    with pytest.raises(RuntimeError):
        plan.validate_three_configs(configs, arm)


@pytest.mark.parametrize("arm", ["probe", "a", "b"])
def test_no_other_layout(tmp_path, arm):
    r = dict(registration(tmp_path, arm), queue="spot", nodes=3)
    assert plan.request_nodes(r) == 3
    for changes in (dict(queue="reserved"), dict(nodes=1), dict(nodes=2), dict(nodes=4),
                    dict(schema=plan.schema(arm)), dict(arm="scale3_probe")):
        with pytest.raises(RuntimeError):
            plan.request_nodes({**r, **changes})
    with pytest.raises(RuntimeError):
        plan.campaign_schema(Path(r["root"]).parent, "scale3_probe")


def test_calibration_rejects_missing_native_or_wrong_tau():
    metrics = dict(step=2, probe=1, aligned_probe=1, adam_verified=1, rng_verified=1, world_size=8,
                   optimizer_steps=1, scheduler_steps=1, verified=1, aligned_microbatches=44,
                   gradient_tolerance=.025, native_repeat_relative=.002, delayed_relative=.01,
                   merged_relative=.012, direct_relative=.01, direct_vs_merged_relative=.01,
                   direct_repeat_relative=.01, probe_tau=1e-5, signal_abs_max=1e-3,
                   repeat_relative=1e-3, repeat_abs_max=1e-6, split_abs_max=1e-5)
    receipts.verify_calibration(dict(metrics=metrics, probe_tau=1e-5))
    for changes in (dict(adam_verified=0), dict(rng_verified=0), dict(aligned_probe=0),
                    dict(merged_relative=.3), dict(repeat_abs_max=.01), dict(scheduler_steps=2)):
        with pytest.raises(RuntimeError):
            receipts.verify_calibration(dict(metrics={**metrics, **changes}, probe_tau=1e-5))
