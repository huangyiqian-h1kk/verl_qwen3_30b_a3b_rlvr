"""Optional zero-coefficient policy-entropy optimization for a staged D³ tree.

Use before sealing the overlay manifest. The changed loss module must be
recorded in that manifest and bound to a new release. No call from the
default training path is implicit. For a zero coefficient the entropy
metric is absent, since no entropy is evaluated.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

TARGET = "slime/backends/megatron_utils/loss.py"
SOURCE_SHA256 = "a5bf7308843a9716c737126abdc1ee5e5354a06b39da5c436515f83a623719cf"
PATCHED_SHA256 = "72167e5af8325e6d9551f33f90bef5983d23c388363cbe0c73357a79e4887669"

# calculate_log_probs_and_entropy clones each chunk for entropy and
# _VocabParallelEntropy saves both logits and softmax until backward.
# Skip that path entirely at zero entropy weight. Keep the original
# loss, logs and gradients for every nonzero coefficient.
_CHANGES = (
    (
        b"""    When ``entropy_coef == 0``, entropy is computed under ``torch.no_grad()``
    to avoid retaining the computation graph and to skip cloning.""",
        b"""    The caller controls entropy computation with ``with_entropy``.""",
    ),
    (
        b'        "entropy_loss", "pg_clipfrac", "ppo_kl". Additional keys "kl_loss",',
        b'        "pg_clipfrac", "ppo_kl" and, for nonzero entropy weight,\n'
        b'        "entropy_loss". Additional keys "kl_loss",',
    ),
    (b"        with_entropy=True,\n", b"        with_entropy=args.entropy_coef != 0,\n"),
    (
        b"""    # entropy loss
    entropy = log_probs_and_entropy["entropy"]
    entropy = torch.cat(entropy, dim=0)
    entropy_loss = sum_of_sample_mean(entropy)

    loss = pg_loss - args.entropy_coef * entropy_loss
""",
        b"""    if args.entropy_coef != 0:
        entropy = torch.cat(log_probs_and_entropy["entropy"], dim=0)
        entropy_loss = sum_of_sample_mean(entropy)
        loss = pg_loss - args.entropy_coef * entropy_loss
    else:
        entropy_loss = None
        loss = pg_loss.clone()
""",
    ),
    (
        b'        "entropy_loss": entropy_loss.clone().detach(),\n',
        b'        **({"entropy_loss": entropy_loss.clone().detach()} if entropy_loss is not None else {}),\n',
    ),
)


def patch(overlay: Path) -> bool:
    root = Path(overlay).resolve()
    target = root / TARGET
    if target.resolve() != target:
        raise RuntimeError("Refusing to patch a symlinked loss module")
    data = target.read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    if fingerprint == PATCHED_SHA256:
        return False
    if fingerprint != SOURCE_SHA256:
        raise RuntimeError(f"Unexpected D3 loss implementation at {target}")
    for old, new in _CHANGES:
        if data.count(old) != 1:
            raise RuntimeError("Missing or ambiguous policy entropy hook")
        data = data.replace(old, new, 1)
    if hashlib.sha256(data).hexdigest() != PATCHED_SHA256:
        raise RuntimeError("Unexpected patched D3 loss digest")

    # Atomic replacement keeps any hard-linked original checkout untouched.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            tmp.chmod(target.stat().st_mode & 0o777)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    print("installed" if patch(args.overlay) else "already installed", TARGET, PATCHED_SHA256)
