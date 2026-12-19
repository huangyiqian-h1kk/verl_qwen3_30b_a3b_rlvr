"""Read-only CPU qualification of the D³@verl sampler on frozen Arrow rows."""
from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

from d3_mopd.curriculum import digest, require
from d4_teachers.common import digest as manifest_digest
from .sampler import BATCH, DOMAINS, D3Sampler

# digest([draw["ordered_ids"] for draws 1..20]) from Slime R1 jobs
# 3232828/3233998. Only the first 20 draws are independent of observed KL.
_VANILLA = "57661ece9b4f4bebccd344840d74002b105b1b8d2d1937d89e93b9a4db381c37"
_WARMUP = "2b1cf9e90741687b364d995b83a8b94e42d1f3619cf8768c520156b56c67bab3"


def _rows(manifest, split):
    import pyarrow.parquet as pq

    path, = manifest["data"][split]
    rows = pq.read_table(path, columns=["sample_id", "domain", "source", "mopd_split"]).to_pylist()
    summary = manifest["data_summary"][split]
    ids = [r["sample_id"] for r in rows]
    require(len(rows) == len(set(ids)) == summary["rows"] and all(r["mopd_split"] == split for r in rows)
            and manifest_digest(ids) == summary["ids_sha256"]
            and Counter(r["domain"] for r in rows) == summary["domains"], f"unexpected {split} inventory")
    return rows


def replay(manifest, upstream: Path):
    """Compare uninterrupted draws against an independently restored native loader.

    Keep only row indices in the loader. The projected rows keep the exact
    parquet order without reading prompt texts, test data or any old run state.
    The KL observations are synthetic and never published to the training run.
    """
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader

    spec = manifest["spec"]
    train, validation = (_rows(manifest, split) for split in ("train", "validation"))
    counts = Counter(r["domain"] for r in validation)
    sources = Counter(r["source"] for r in validation if r["domain"] == "math")
    require(spec["validation_per_domain"] == 256 and counts == dict.fromkeys(DOMAINS, 256),
            "expected 1024 validation samples, 256 per domain")
    require(sources["math"] == 128 and sources["deepmath_l8"] + sources["deepmath_l9"] == 128,
            "expected 128 Nemotron and 128 DeepMath validation samples")
    require(not {r["sample_id"] for r in train}.intersection(r["sample_id"] for r in validation),
            "training and validation IDs overlap")

    def loader():
        sampler = D3Sampler(train, spec, upstream)
        return StatefulDataLoader(range(len(train)), batch_size=BATCH, sampler=sampler,
                                  num_workers=0, drop_last=True)

    reference = loader()
    require(len(reference) == 200, "qualification must retain the full sampler horizon")
    draws, restarts = [], {}
    restored = None
    with torch.random.fork_rng(devices=[]):
        iterator = iter(reference)
        for step in range(1, 22):
            indices = next(iterator)
            ids = [train[i]["sample_id"] for i in indices.tolist()]
            require(len(ids) == BATCH and ids == reference.sampler.pending_ids, "loader changed prompt order")
            kl = {d: 0.5 - j * step / 500 for j, d in enumerate(DOMAINS)}
            record = reference.sampler.commit(step, kl)
            draws.append(record["ordered_ids"])
            require(record["diagnostic"]["updated"] == (step == 20), "wrong first ratio update")
            if step <= 20:
                require(record["ratios"] == dict.fromkeys(DOMAINS, 0.25), "unexpected warmup ratios")
            else:
                require(max(record["ratios"].values()) > 0.25, "step 21 missed the adaptive ratio")
            if restored is not None:
                require(torch.equal(indices, next(iter(restored))), "prompt order changed on restart")
                require(restored.sampler.commit(step, kl) == record and
                        restored.sampler.state_dict() == reference.sampler.state_dict(),
                        "resumed sampler diverged from uninterrupted draw")
                restarts[f"{step-1}->{step}"] = record["ordered_ids"]
                restored = None
            if step in (4, 8, 20):
                buf = io.BytesIO()
                torch.save(reference.state_dict(), buf)
                buf.seek(0)
                restored = loader()
                restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
                restored.sampler.load_state_dict(reference.sampler.state_dict())

    warmup = digest(draws[:20])
    compare_slime = manifest["identity"] == _VANILLA
    if compare_slime:
        require(warmup == _WARMUP, "warmup ordered prompt IDs differ from Slime R1")
    return dict(status="PASS", scope="CPU sampler replay, real row order and synthetic KL",
                sampler_identity=reference.sampler.identity, training_rows=len(train), horizon=len(reference),
                validation_rows=len(validation), validation_counts=dict(counts), math_sources=dict(sources),
                restart_draws=restarts, warmup_digest=warmup, slime_warmup_verified=compare_slime,
                first_ratio_update=20, first_adaptive_draw=21, gpu_execution_tested=False)
