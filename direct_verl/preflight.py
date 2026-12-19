"""Exercise real loaders and all update boundaries without running a GPU."""
from __future__ import annotations
import io
from collections import Counter
from pathlib import Path

from d3_mopd.curriculum import digest
from d3_verl.preflight import _rows, _WARMUP, _VANILLA
from d4_mopd import DOMAINS
from d4_teachers.common import need
from .sampler import DirectSampler


def replay(manifest, upstream: Path, arm: str, tau: float):
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader

    train, validation = (_rows(manifest, split) for split in ("train", "validation"))
    sources = Counter(r["source"] for r in validation if r["domain"] == "math")
    need(Counter(r["domain"] for r in validation) == dict.fromkeys(DOMAINS, 256)
         and sources["math"] == 128 and sources["deepmath_l8"] + sources["deepmath_l9"] == 128,
         "Invalid validation inventory")
    need(not {r["sample_id"] for r in train}.intersection(r["sample_id"] for r in validation),
         "Overlapping train and validation IDs")

    def loader():
        sampler = DirectSampler(train, manifest["spec"], upstream, arm=arm, tau=tau)
        return StatefulDataLoader(range(len(train)), batch_size=2048, sampler=sampler,
                                  num_workers=0, drop_last=True)
    reference = loader()
    need(len(reference) == 200, "Changed horizon")
    draws, restarts = [], {}
    steps = 2 if arm == "probe" else 41
    restored = None
    with torch.random.fork_rng(devices=[]):
        iterator = iter(reference)
        for step in range(1, steps + 1):
            indices = next(iterator)
            ids = [train[i]["sample_id"] for i in indices.tolist()]
            need(len(ids) == 2048 and ids == reference.sampler.pending_ids, "Unexpected prompt order")
            # Deliberately signed and time-varying. Never use held-out labels.
            values = [4, 2, 1, -1]
            shift = (step // 10) % len(values)
            scale = max(tau, 1e-7)
            signal = {d: (0.0 if arm == "probe" else values[(i + shift) % 4] * scale)
                      for i, d in enumerate(DOMAINS)}
            record = reference.sampler.commit(step, signal)
            draws.append(record["ordered_ids"])
            need(record["ordered_ids"] == digest(ids) and record["step"] == step,
                 "Unbound curriculum decision")
            if arm == "probe":
                expected = [512]*4 if step == 1 else [939,475,369,265]
                need(record["counts"] == dict(zip(DOMAINS, expected)), "Wrong probe mix")
            else:
                expected = arm == "a" or (step >= 20 and step % 10 == 0)
                need(record["diagnostic"]["updated"] == expected, "Wrong refresh")
                if step == 1 or (step <= 20 and arm == "b"):
                    need(record["ratios"] == dict.fromkeys(DOMAINS, .25), "Nonuniform initial ratios")
                if step == (2 if arm == "a" else 21):
                    need(max(record["ratios"].values()) > .25, "Missed first adaptive draw")
            if restored is not None:
                need(torch.equal(indices, next(iter(restored))), "Prompt order changed on restart")
                need(restored.sampler.commit(step, signal) == record and
                     restored.sampler.state_dict() == reference.sampler.state_dict(),
                     "Sampler diverged on restart")
                restarts[f"{step-1}->{step}"] = record["ordered_ids"]
                restored = None
            if step in (1, 4, 8, 20, 30, 40):
                buf = io.BytesIO()
                torch.save(reference.state_dict(), buf)
                buf.seek(0)
                restored = loader()
                restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
                restored.sampler.load_state_dict(reference.sampler.state_dict())
    warmup = digest(draws[:20])
    if arm == "b" and manifest["identity"] == _VANILLA:
        need(warmup == _WARMUP, "Direct B diverged from the reference warmup")
    return dict(status="PASS", scope="real training rows and synthetic signed influence", arm=arm,
                sampler_identity=reference.sampler.identity, training_rows=len(train), steps=steps,
                validation_rows=len(validation), restart_draws=restarts, ordered_draws=draws,
                warmup_digest=warmup, gpu_execution_tested=False)
