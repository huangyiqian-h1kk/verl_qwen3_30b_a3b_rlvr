"""Apply once to the reviewed D³ checkout before staging it for Ray."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile


TARGET = "slime/backends/megatron_utils/data.py"
SOURCE_SHA256 = "5cfc6d3d168b29cd995de57c78c12385fe2037ddc5cd41cd813ad01f8cd3c18d"
ANCHOR = b'        reduced_log_dict = gather_log_data("rollout", args, rollout_id, log_dict)\n'
HOOK = b'''        if reduced_log_dict is not None and getattr(args, "data_source_path", "") == "d3_mopd.sampler.D3DataSource":
            from d3_mopd.curriculum import emit_observation

            emit_observation(rollout_id, reduced_log_dict, per_domain_total_counts)
'''


def patch(upstream: Path) -> bool:
    target = upstream / TARGET
    data = target.read_bytes()
    original = data.replace(ANCHOR + HOOK, ANCHOR, 1)
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256 or original.count(ANCHOR) != 1:
        raise RuntimeError(f"Unexpected D3 metrics implementation at {target}")
    if data != original:
        return False
    updated = original.replace(ANCHOR, ANCHOR + HOOK)
    compile(updated, str(target), "exec", dont_inherit=True)
    # Replace only this entry; never write through a hard link into the source checkout.
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            tmp.write(updated)
            tmp.flush()
            os.fsync(tmp.fileno())
            path.chmod(target.stat().st_mode & 0o777)
            os.replace(path, target)
        finally:
            path.unlink(missing_ok=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    print("D3 rollout metric hook:", "installed" if patch(args.upstream) else "already installed")
