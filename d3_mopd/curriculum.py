"""The author D³ composite watcher driven by synchronous, local training metrics.

The DP source rank publishes one observation *before* actor updates. Only a
subsequent synchronous draw or save (after train returned) consumes it. Never
derive resume state from these files: an interrupted update may have emitted KL.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

DOMAINS = ("math", "if", "conversational_pivot", "logic_algorithmic")
DOMAIN_MAP = {d: [d] for d in DOMAINS}
WATCHER_SHA256 = "8cb9f29802d6d8c17a3be5df0900533df2ff7be5e782b6e5544dca86fb53014e"
# examples/d3mopd/run.sh in the pinned author checkout.
OPTIONS = dict(ema_window=10, seed_points=5, update_every_steps=10,
               temperature=0.5, ratio_floor=0.10, progress_rolling_k=3)


def require(ok, message):
    if not ok:
        raise RuntimeError(f"D3 curriculum: {message}")


def encode(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(obj) -> str:
    return hashlib.sha256(encode(obj)).hexdigest()


def publish(path: Path, payload: bytes):
    """Atomic no-clobber publication on the shared file system."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                require(path.read_bytes() == payload, f"conflicting duplicate {path}")
        finally:
            tmp.unlink(missing_ok=True)


def identity() -> str:
    value = os.environ["D3MOPD_IDENTITY"]
    require(value.strip(), "empty experiment identity")
    return value


def journal(rollout_id: int, kind: str) -> Path:
    root = Path(os.environ["D3MOPD_ATTEMPT_DIR"])
    require(root.is_absolute(), "attempt directory must be absolute")
    require(type(rollout_id) is int and rollout_id >= 0, "invalid rollout ID")
    return root / "curriculum" / f"{rollout_id:06d}.{kind}.json"


def check_observation(record: dict, rollout_id: int):
    require(record["identity"] == identity() and record["rollout_id"] == rollout_id,
            f"wrong observation at rollout {rollout_id}")
    counts, kl = record["responses"], record["kl"]
    require(set(counts) == set(kl) == set(DOMAINS), "incomplete domain coverage")
    require(all(type(v) is int and v > 0 for v in counts.values()), "invalid domain counts")
    require(all(type(v) is float and math.isfinite(v) for v in kl.values()), "non-finite KL")


def emit_observation(rollout_id: int, reduced_log_dict: dict, per_domain_total_counts: dict):
    """Called on the actor DP source after reduction, once per *rollout*."""
    keys = {d: f"rollout/opd_reverse_kl/{d}" for d in DOMAINS}
    require(all(key in reduced_log_dict for key in keys.values()), "missing training reverse KL")
    record = dict(identity=identity(), rollout_id=rollout_id, responses=per_domain_total_counts,
                  kl={d: float(reduced_log_dict[key]) for d, key in keys.items()})
    check_observation(record, rollout_id)
    publish(journal(rollout_id, "observation"), encode(record))


@lru_cache(maxsize=2)
def _writer_class(root: str):
    path = Path(root) / "tools/d3mopd/watcher.py"
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == WATCHER_SHA256, "unreviewed author watcher")
    # Preserve the pinned algorithm verbatim. Its CLI's W&B client is unused,
    # and postponed annotations do not need the wandb.Api hint at run time.
    ns = {"__name__": "_d3_offline_watcher", "__file__": str(path)}
    exec(compile(source.replace(b"\nimport wandb\n", b"\n"), str(path),
                 "exec", dont_inherit=True), ns)
    return ns["WriterState"]


class Curriculum:
    def __init__(self):
        self.writer = _writer_class(os.environ["D3MOPD_UPSTREAM"])(0, 0, DOMAIN_MAP)
        self.series = {d: [] for d in DOMAINS}
        self.history = []

    def status(self) -> dict:
        status = self.writer.to_status_dict_dynamic_composite(identity())
        del status["updated_at"]
        return status

    def ratios(self):
        # Match the order of the author's status JSON, including its special
        # uniform warmup path. Domain order determines which RNG jitter is used.
        if not self.writer.mixture_ratio:
            return None
        ratios = {d: self.writer.mixture_ratio[d] for d in DOMAINS}
        require(all(math.isfinite(v) and v > 0 for v in ratios.values()), "invalid ratios")
        total = sum(ratios.values())
        return {d: r / total for d, r in ratios.items()}

    def consume(self, observation: dict, draw: dict):
        index = len(self.history)
        check_observation(observation, index)
        require(draw["rollout_id"] == index and observation["responses"] == draw["responses"],
                f"response counts differ from sampled quotas at rollout {index}")
        for d in DOMAINS:
            self.series[d].append((index + 1, observation["kl"][d]))
        diagnostic = self.writer.step_dynamic_composite(self.series, **OPTIONS)
        self.history.append({"observation": observation, "draw": draw})
        return diagnostic
