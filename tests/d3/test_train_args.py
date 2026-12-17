"""Exercise the sourced launcher with the actual pinned Qwen3 MoE model file."""

import json
import os
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "d3_mopd/train_args.sh"


def test_shell_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


@pytest.fixture
def settings(tmp_path):
    if "D3MOPD_UPSTREAM" not in os.environ:
        pytest.skip("D3MOPD_UPSTREAM must point to the reviewed author checkout")
    root = tmp_path / "rendered assets"
    root.mkdir()
    student = root / "student directory"
    student.mkdir()
    (student / "config.json").write_text(json.dumps({"rope_theta": 10_000_000}))
    (root / "train.jsonl").touch()
    (root / "assets.json").write_text(json.dumps({
        "student": str(student), "data": {"train": str(root / "train.jsonl")},
    }))
    return dict(os.environ, D3_R="1", D3_LAYOUT="T1", D3_UPSTREAM=os.environ["D3MOPD_UPSTREAM"],
                D3_ASSETS=str(root), D3_ATTEMPT=str(tmp_path), D3_SAVE=str(root / "checkpoints"),
                D3MOPD_IDENTITY="fake", D3_LOAD="")


def build(settings, check=True):
    command = """
set -euo pipefail
source "$1"
[[ "$D3MOPD_UPSTREAM" == "$D3_UPSTREAM" && "$D3MOPD_ATTEMPT_DIR" == "$D3_ATTEMPT" ]]
[[ "$D3MOPD_RATIO_JITTER" == 0.30 && "$D3MOPD_DOMAIN_MAP" == *logic_algorithmic=logic_algorithmic ]]
printf '%s\\n' "${D3_ARGS[@]}"
"""
    return subprocess.run(["bash", "-c", command, "bash", str(SCRIPT)], capture_output=True,
                          text=True, env=settings, check=check)


@pytest.mark.parametrize("layout,gpus", [("T1", 8), ("T3", 8), ("T4", 16)])
@pytest.mark.parametrize("r", [1, 4])
def test_layout_and_recipe(settings, r, layout, gpus):
    settings.update(D3_LAYOUT=layout, D3_R=str(r))
    args = build(settings).stdout.splitlines()
    options = [x for x in args if x.startswith("--")]
    assert len(options) == len(set(options))
    for key, val in {
        "actor-num-nodes": 1, "actor-num-gpus-per-node": 8, "rollout-num-gpus": gpus,
        "rollout-num-gpus-per-engine": 4, "tensor-model-parallel-size": 2,
        "pipeline-model-parallel-size": 2, "expert-model-parallel-size": 2, "rotary-base": 10_000_000,
        "expert-tensor-parallel-size": 1, "num-layers": 48, "num-experts": 128,
        "rollout-batch-size": 2048, "over-sampling-batch-size": 2048, "global-batch-size": 2048,
        "n-samples-per-prompt": r, "num-steps-per-rollout": r, "num-rollout": 200, "save-interval": 1,
        "seq-length": 65536, "rollout-max-context-len": 65536, "max-tokens-per-gpu": 65536,
        "sglang-max-running-requests": 16, "sglang-server-concurrency": 16,
        "sglang-chunked-prefill-size": 8192, "sglang-max-prefill-tokens": 8192,
        "hf-checkpoint": str(Path(settings["D3_ASSETS"]) / "student directory"),
        "data-source-path": "d3_mopd.sampler.D3DataSource", "advantage-estimator": "cispo",
        "custom-rm-path": "d3_mopd.teachers.deferred", "opd-type": "sglang",
        "custom-reward-post-process-path": "d3_mopd.teachers.postprocess",
        "opd-kl-coef": 1, "kl-coef": 0, "eps-clip": 0.2, "eps-clip-high": 0.2,
        "weight-decay": 0.01, "adam-beta2": 0.98, "tis-clip": 2,
    }.items():
        assert args[args.index("--" + key) + 1] == str(val)
    assert ("--colocate" in options) == (layout != "T3")
    assert ("--offload-rollout" in options) == (layout != "T3")
    assert {"--offload-train", "--use-opd", "--use-tis", "--use-routing-replay"}.issubset(args)
    assert not set(options).intersection({"--use-rollout-routing-replay", "--load", "--use-wandb",
                                         "--apply-chat-template", "--use-rollout-logprobs",
                                         "--ref-load", "--use-kl-loss", "--normalize-advantages"})


def test_resume_checks(settings, tmp_path):
    root = tmp_path / "old checkpoint"
    root.mkdir()
    settings["D3_LOAD"] = str(root)
    assert build(settings, check=False).returncode != 0
    (root / "latest_checkpointed_iteration.txt").write_text("1\n")
    (root / "iter_0000001").mkdir()
    assert build(settings, check=False).returncode != 0
    (root / "rollout").mkdir()
    (root / "rollout/global_dataset_state_dict_1.pt").touch()
    args = build(settings).stdout.splitlines()
    assert args[args.index("--load") + 1] == str(root)
    assert "--start-rollout-id" not in args
    for key, val in [("D3_LAYOUT", "T2"), ("D3_R", "2")]:
        assert build({**settings, key: val}, check=False).returncode != 0


def test_check_rope_theta(settings):
    config = Path(settings["D3_ASSETS"]) / "student directory" / "config.json"
    config.write_text(json.dumps({"rope_theta": 1_000_000}))
    assert build(settings, check=False).returncode != 0
    config.write_text(json.dumps({"rope_theta": 10_000_000, "rope_parameters": {"rope_theta": 1_000_000}}))
    assert build(settings, check=False).returncode != 0


def test_cli_checks(settings, monkeypatch):
    from d3_mopd.preflight import check_cli

    settings.update(D3_R="4", D3_LAYOUT="T4")
    for key in ("D3_R", "D3_LAYOUT"):
        monkeypatch.setenv(key, settings[key])
    values = build(settings).stdout.splitlines()
    assert check_cli(values) == (4, "T4")
    for flag in ("--no-load-rng", "--use-rollout-routing-replay", "--use-tis"):
        with pytest.raises(RuntimeError):
            check_cli(values + [flag])
    values[values.index("--num-steps-per-rollout") + 1] = "1"
    with pytest.raises(RuntimeError, match="num-steps-per-rollout"):
        check_cli(values)


def test_cpu_preflight_overlay_and_shadowing(settings, tmp_path):
    from d3_mopd.stage import stage

    overlay = tmp_path / "staged"
    stage(settings["D3_UPSTREAM"], overlay)
    values = build(settings).stdout.splitlines()
    settings.update(D3_UPSTREAM=str(overlay), D3MOPD_UPSTREAM=str(overlay), PYTHONPATH=str(overlay))
    command = [os.sys.executable, "-B", "-m", "d3_mopd.preflight", "--cpu", "--", *values]
    result = subprocess.run(command, capture_output=True, text=True, env=settings, check=True)
    assert "D3_PREFLIGHT_PASS" in result.stdout
    settings["PYTHONPATH"] = os.environ["D3MOPD_UPSTREAM"]
    result = subprocess.run(command, capture_output=True, text=True, env=settings)
    assert result.returncode != 0 and "outside the staged overlay" in result.stderr
    settings["PYTHONPATH"] = str(overlay)
    with (overlay / "slime/ray/rollout.py").open("a") as f:
        f.write("\n")
    result = subprocess.run(command, capture_output=True, text=True, env=settings)
    assert result.returncode != 0 and "unexpected staged bytes" in result.stderr


def test_unregistered_option_rejected(monkeypatch):
    import argparse
    import sys
    from types import ModuleType

    from d3_mopd.preflight import parse_effective

    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument("--sglang-context-length", type=int)
        parsed, _ = parser.parse_known_args()
        return parsed

    mod = ModuleType("slime.utils.arguments")
    mod.parse_args = parse_args
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    assert parse_effective(["--sglang-context-length", "65664"]).sglang_context_length == 65664
    with pytest.raises(RuntimeError, match="ignored"):
        parse_effective(["--sglang-not-an-option", "64"])


@pytest.mark.parametrize("r", [1, 4])
def test_upstream_schedule_preserves_each_response_once(settings, r):
    # Test the actual upstream CPU scheduling code with a full-size rollout.
    # Execute isolated so the imported Slime does not leak into other tests.
    script = """
from types import SimpleNamespace
from slime.utils.dp_schedule import build_dp_schedule
import os

r = int(os.environ["D3_R"])
args = SimpleNamespace(use_dynamic_batch_size=True, max_tokens_per_gpu=65536, balance_data=True,
                       balance_by_flops=False, hidden_size=2048, num_attention_heads=32,
                       kv_channels=128, num_query_groups=4, vocab_size=151936,
                       ffn_hidden_size=6144, num_experts=128, moe_ffn_hidden_size=768,
                       moe_router_topk=8, num_layers=48, moe_layer_freq=[1]*48)
config = dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
lengths = [140, 4096, 65400, 1300, 8200, 65536, 4400, 1536] * (256 * r)
parts, local_ids, batches, gbs = build_dp_schedule(
    args, config, lengths, global_batch_size=2048, rollout_indices=list(range(len(lengths))))
assert gbs == [2048] * r and len(batches) == r
for step, count in enumerate(batches):
    start = sum(batches[:step])
    ids = []
    for rank in range(2):
        bins = local_ids[rank][start:start+count]
        assert len(bins) == count and count > 0
        for bin_ids in bins:
            batch = [parts[rank][idx] for idx in bin_ids]
            assert sum(lengths[idx] for idx in batch) <= 65536
            ids.extend(batch)
    assert sorted(ids) == list(range(2048 * step, 2048 * (step+1)))
"""
    settings.update(PYTHONPATH=settings["D3_UPSTREAM"], D3_R=str(r))
    subprocess.run([os.sys.executable, "-B", "-c", script], env=settings, check=True)
