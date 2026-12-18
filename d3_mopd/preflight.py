"""Check the exact Slime overlay and the effective CLI before driver startup.

Usage inside the image: python -m d3_mopd.preflight -- "${D3_ARGS[@]}"
--cpu is for off-cluster checks: validates source resolution and recipe without
importing GPU packages. It cannot certify installed CUDA/Megatron/SGLang.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from . import CONTAINER, UPSTREAM_COMMIT
from .curriculum import WATCHER_SHA256, digest

HOOKS = {
    "slime/backends/megatron_utils/model_provider.py": "configure(provider, args)",
    "slime/backends/megatron_utils/actor.py": "check_replay(RoutingReplay, num_microbatches, True, rollout_id)",
    "slime/backends/megatron_utils/loss.py": "with_entropy=args.entropy_coef != 0",
    "slime/backends/megatron_utils/data.py": "emit_observation(rollout_id, reduced_log_dict, per_domain_total_counts)",
    "slime/backends/megatron_utils/model.py": "report_step(rollout_id,step_id,step_global_batch_size,grad_norm)",
    "slime/rollout/sglang_rollout.py": "token_check(sample, prompt_ids, sampling_params)",
    "slime/ray/rollout.py": "after_generation(self, data, rollout_id)",
}
SLIME_IMAGE_TAG = "nightly-dev-20260614a"


def check(ok, message):
    if not ok:
        raise RuntimeError("D3 preflight: " + message)


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_overlay(root: Path):
    check((root / "docker/version.txt").read_text().strip() == SLIME_IMAGE_TAG, "unexpected Slime image tag")
    for name in ("slime", "slime_plugins"):
        spec = importlib.util.find_spec(name)
        check(spec and spec.origin and Path(spec.origin).resolve() == root / name / "__init__.py",
              f"{name} would resolve outside the staged overlay: {spec}")
    touched = json.loads((root / "D3_OVERLAY.json").read_bytes())
    check(set(HOOKS).issubset(touched), "missing overlay hooks")
    for rel, fingerprint in touched.items():
        path = (root / rel).resolve()
        check(root in path.parents and sha(path) == fingerprint, f"unexpected staged bytes at {rel}")
        data = path.read_text()
        # Pinned Slime's loss dispatcher uses Python 3.10 pattern matching.
        if rel.endswith("/loss.py") and sys.version_info < (3, 10):
            from .patch_no_entropy import PATCHED_SHA256
            check(fingerprint==PATCHED_SHA256, "unreviewed policy loss")
        else:
            compile(data, str(path), "exec", dont_inherit=True)
        if rel in HOOKS:
            check(data.count(HOOKS[rel]) == 1, f"expected one hook in {rel}")
    check(sha(root / "tools/d3mopd/watcher.py") == WATCHER_SHA256, "wrong D³ watcher")
    return digest(touched)


def check_cli(values):
    opts = [item for item in values if item.startswith("--")]
    check(len(opts) == len(set(opts)), "duplicate options")
    r = int(os.environ["D3_R"])
    layout = os.environ["D3_LAYOUT"]
    check(r in (1, 4) and layout in ("T1", "T3", "T4"), "unknown recipe")
    for name, exp in {
        "num-rollout": 200, "rollout-batch-size": 2048, "global-batch-size": 2048,
        "num-steps-per-rollout": r, "n-samples-per-prompt": r,
        "rotary-base": 10000000, "seq-length": 65536, "rollout-max-context-len": 65536,
        "rollout-num-gpus": 16 if layout == "T4" else 8, "advantage-estimator": "cispo",
        "data-source-path": "d3_mopd.sampler.D3DataSource", "sglang-context-length": 65664,
    }.items():
        key = "--" + name
        check(key in values and values[values.index(key)+1:values.index(key)+2] == [str(exp)],
              f"expected {key} {exp}")
    for key in ("--colocate", "--offload-rollout"):
        check((key in opts) == (layout != "T3"), f"inconsistent {key} for {layout}")
    check({"--use-opd", "--use-tis", "--use-routing-replay", "--offload-train"}.issubset(opts),
          "missing OPD, TIS, R2 or trainer offload")
    check(not {"--use-rollout-routing-replay", "--use-rollout-logprobs", "--apply-chat-template",
               "--normalize-advantages", "--use-kl-loss", "--no-load-optim", "--no-load-rng",
               "--no-save-optim", "--no-save-rng", "--finetune"}.intersection(opts),
          "incompatible recipe flags")
    return r, layout


def parse_effective(values):
    # Slime merges three parser results. Both backend parsers ignore unknown
    # arguments by design. Verify registration as well as the merged values.
    from slime.utils.arguments import parse_args

    registered = set()
    original = argparse.ArgumentParser.parse_known_args

    def observe(self, *args, **kwargs):
        registered.update(self._option_string_actions)
        return original(self, *args, **kwargs)

    with patch.object(sys, "argv", ["train.py", *values]), patch.object(
        argparse.ArgumentParser, "parse_known_args", observe
    ):
        args = parse_args()
    unknown = {s for s in values if s.startswith("--")} - registered
    check(not unknown, f"flags ignored by Slime/Megatron/SGLang: {sorted(unknown)}")
    return args


def check_effective(args, r, layout):
    expected = {
        "sglang_context_length": 65664, "sglang_tp_size": 4, "sglang_server_concurrency": 16,
        "sglang_max_running_requests": 16, "sglang_chunked_prefill_size": 8192,
        "sglang_max_prefill_tokens": 8192, "sglang_mem_fraction_static": 0.5,
        "rollout_max_context_len": 65536, "seq_length": 65536, "max_tokens_per_gpu": 65536,
        "tensor_model_parallel_size": 2, "pipeline_model_parallel_size": 2, "context_parallel_size": 1,
        "expert_model_parallel_size": 2, "expert_tensor_parallel_size": 1, "rotary_base": 10_000_000,
        "rollout_batch_size": 2048, "global_batch_size": 2048, "over_sampling_batch_size": 2048,
        "n_samples_per_prompt": r, "num_steps_per_rollout": r, "num_rollout": 200,
        "rollout_num_gpus": 16 if layout == "T4" else 8, "offload_train": True,
        "offload_rollout": layout != "T3", "colocate": layout != "T3",
        "bf16": True, "use_routing_replay": True, "use_rollout_routing_replay": False,
        "use_tis": True, "tis_clip": 2, "use_opd": True, "opd_type": "sglang", "opd_kl_coef": 1,
        "advantage_estimator": "cispo", "eps_clip": 0.2, "eps_clip_high": 0.2, "weight_decay": 0.01,
        "adam_beta2": 0.98, "lr": 1e-6, "lr_decay_style": "constant", "save_interval": 1,
        "custom_rm_path": "d3_mopd.teachers.deferred",
        "custom_reward_post_process_path": "d3_mopd.teachers.postprocess",
        "data_source_path": "d3_mopd.sampler.D3DataSource", "megatron_to_hf_mode": "bridge",
    }
    mismatch = {name: {"actual": getattr(args, name, None), "required": val} for name, val in expected.items()
                if getattr(args, name, None) != val}
    check(not mismatch, f"parsed recipe mismatch: {mismatch}")
    for key in ("no_load_optim", "no_load_rng", "no_save_optim", "no_save_rng", "finetune"):
        check(not getattr(args, key, False), f"unexpected {key}")
    return expected


def runtime(root, values, r, layout):
    import torch
    import sglang_router
    import torch_memory_saver
    from megatron.bridge import AutoBridge
    from megatron.core.transformer.moe import moe_utils, router

    check(torch.cuda.is_available() and torch.cuda.device_count() == 8, "expected 8 visible GPUs on this node")
    gpus = [torch.cuda.get_device_name(i) for i in range(8)]
    check(all("H200" in name for name in gpus), f"unexpected GPUs: {gpus}")
    versions = {}
    for name in ("sglang", "torch", "ray", "transformers", "megatron-core", "megatron-bridge"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "source"
    versions.update(cuda=torch.version.cuda, router=sglang_router.__version__)
    print("D3 runtime", json.dumps(versions, sort_keys=True), flush=True)
    check(versions["sglang"].startswith("0.5."), "unexpected SGLang version")
    check("slime" in versions["router"], "Slime router fork missing")
    check(callable(AutoBridge.from_hf_pretrained), "Megatron Bridge unavailable")
    for module, hook in ((moe_utils, "get_routing_replay_compute_topk(compute_topk)"),
                         (router, "register_routing_replay(self)")):
        check(hook in Path(module.__file__).read_text(), f"missing Slime R2 hook in {module.__file__}")
    saver = Path(torch_memory_saver.__file__).parent.parent
    check(any((saver / f"torch_memory_saver_hook_mode_preload{suffix}.abi3.so").is_file()
              for suffix in ("_cu12", "")), "training memory saver preload library missing")
    args = parse_effective(values)
    effective = check_effective(args, r, layout)
    for rel in [*HOOKS, "slime_plugins/data_sources/stratified.py", "slime/utils/arguments.py"]:
        mod = importlib.import_module(rel[:-3].replace("/", "."))
        check(Path(mod.__file__).resolve() == root / rel, f"wrong import: {mod.__file__}")
    from slime.utils.misc import load_function
    for key in ("data_source_path", "custom_rm_path", "custom_reward_post_process_path"):
        check(callable(load_function(getattr(args, key))), f"failed to load {key}")
    return {"versions": versions, "gpus": gpus, "effective": effective}


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    options = parser.parse_args(argv[:split])
    values = argv[split + 1:]
    root = Path(os.environ["D3_UPSTREAM"]).resolve()
    check(Path(os.environ.get("D3MOPD_UPSTREAM", str(root))).resolve() == root, "watcher path mismatch")
    report = {"mode": "cpu" if options.cpu else "gpu", "upstream": UPSTREAM_COMMIT,
              "image_recipe": CONTAINER, "overlay": check_overlay(root)}
    if values or not options.cpu:
        r, layout = check_cli(values)
        report.update(responses=r, layout=layout, cli_sha256=digest(values))
        if not options.cpu:
            report.update(runtime(root, values, r, layout))
    print("D3_PREFLIGHT_PASS", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
