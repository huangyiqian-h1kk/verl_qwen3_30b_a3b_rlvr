"""Restart-safe, synchronous adapter around the author's stratified sampler.

Use as --data-source-path d3_mopd.sampler.D3DataSource. The source receives
zero-based rollout IDs from Slime. Checkpoints describe the state immediately
after that rollout, independent of R, placement or PBS attempt.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
from collections import Counter
from pathlib import Path

import torch
from slime_plugins.data_sources import stratified

from .curriculum import (
    DOMAIN_MAP, DOMAINS, OPTIONS, WATCHER_SHA256, Curriculum, digest, encode,
    identity, journal, publish, require,
)

BATCH = 2048
POOL_SIZE = 10_000
SAMPLER_SHA256 = "7b5f800d7d692259aee9b755f4d3b00733ad10388fc64d7d18e285c1a7e690e9"
SCHEMA = "0390-d3-stratified-v1"


def state_path(root, rollout_id):
    return Path(root) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"


class D3DataSource(stratified.DynamicRatioStratifiedRolloutDataSourceWithBuffer):
    def __init__(self, args):
        require(hashlib.sha256(Path(stratified.__file__).read_bytes()).hexdigest() == SAMPLER_SHA256,
                "unreviewed author sampler")
        require(args.rollout_batch_size == args.over_sampling_batch_size == args.global_batch_size == BATCH,
                "expected exactly 2048 prompts per draw and 2048 responses per optimizer step")
        require(args.n_samples_per_prompt in (1, 4), "expected R=1 or R=4")
        require(args.rollout_global_dataset and args.rollout_shuffle and args.rollout_seed == 42,
                "expected the shuffled global dataset with seed 42")
        require(not args.dynamic_sampling_filter_path and not getattr(args, "partial_rollout", False),
                "filtering or partial rollouts cannot preserve the sampled quotas")
        super().__init__(args)
        pools = self._per_domain_pools
        require(self._domain_map == DOMAIN_MAP and pools and set(pools) == set(DOMAINS),
                "D3MOPD_DOMAIN_MAP or training domains differ")
        require(self._read_jitter_strength() == 0.30, "expected D3MOPD_RATIO_JITTER=0.30")
        require(len(self.dataset) == POOL_SIZE * len(DOMAINS), "training dataset changed or filtered")
        ids = []
        for domain, pool in pools.items():
            require(len(pool) == POOL_SIZE, f"wrong training inventory for {domain}")
            for sample in pool:
                md = sample.metadata
                sid = md.get("sample_id")
                require(md.get("domain") == domain and isinstance(sid, str) and sid.strip(),
                        f"missing sample ID or wrong domain in {domain}")
                ids.append(sid)
        require(len(ids) == len(set(ids)), "duplicate training prompt IDs")
        self.recipe = {
            "schema": SCHEMA, "identity": identity(), "responses": args.n_samples_per_prompt,
            "batch": BATCH, "seed": args.rollout_seed, "jitter": 0.30, "options": OPTIONS,
            "pool_order": list(pools), "ordered_ids": digest(ids),
            "sampler": SAMPLER_SHA256, "watcher": WATCHER_SHA256,
        }
        self.curriculum = Curriculum()
        self.pending = None

    def _read_ratios_from_status(self):
        # The attempt-local watcher is synchronous. Never read an old run's
        # D3MOPD_STATUS_PATH, especially when resuming a previous checkpoint.
        return self.curriculum.ratios()

    def _draw_record(self, prompts):
        counts = Counter(s.metadata["data_source"] for s in prompts)
        require(len(prompts) == BATCH and set(counts) == set(DOMAINS), "incomplete draw")
        return {
            "rollout_id": len(self.curriculum.history), "identity": self.recipe["identity"],
            "ratios": self.curriculum.ratios() or {d: 1.0 / len(DOMAINS) for d in DOMAINS},
            "prompts": dict(counts),
            "responses": {d: n * self.args.n_samples_per_prompt for d, n in counts.items()},
            "ordered_ids": digest([s.metadata["sample_id"] for s in prompts]),
        }

    def _commit_previous(self):
        if self.pending is None:
            return
        idx = self.pending["rollout_id"]
        path = journal(idx, "observation")
        require(path.is_file(), f"missing reduced training KL for rollout {idx}")
        diag = self.curriculum.consume(json.loads(path.read_bytes()), self.pending)
        publish(journal(idx, "status"), encode({
            "rollout_id": idx, "completed_rollouts": idx + 1,
            "diagnostic": diag, "watcher": self.curriculum.status(),
        }))
        self.pending = None

    def get_samples(self, num_samples):
        require(num_samples == BATCH, "oversampling would change the rollout")
        self._commit_previous()
        idx = len(self.curriculum.history)
        require(not journal(idx, "observation").exists(), "stale attempt; use a fresh attempt directory")
        groups = super().get_samples(num_samples)
        require(all(len(g) == self.args.n_samples_per_prompt for g in groups), "wrong group size")
        self.pending = self._draw_record([g[0] for g in groups])
        publish(journal(idx, "draw"), encode(self.pending))
        return groups

    def add_samples(self, samples):
        require(not samples, "unexpected aborted prompt groups in synchronous rollout")

    def _snapshot(self):
        return {
            "recipe": self.recipe, "history": self.curriculum.history, "watcher": self.curriculum.status(),
            "sample_group_index": self.sample_group_index, "sample_index": self.sample_index,
            "offset": self._per_domain_offset, "epoch": self._per_domain_epoch,
        }

    def save(self, rollout_id):
        expected = len(self.curriculum.history) + int(self.pending is not None)
        require(rollout_id >= 0 and expected == rollout_id + 1, "out-of-order save")
        self._commit_previous()
        state = self._snapshot()
        buf = io.BytesIO()
        # JSON preserves the floats even on torch 1.13 whose restricted
        # weights-only unpickler does not accept the BINFLOAT opcode.
        torch.save({"state_json": encode(state).decode("utf-8"), "sha256": digest(state)}, buf)
        publish(state_path(self.args.save, rollout_id), buf.getvalue())

    def load(self, rollout_id=None):
        require(not self.curriculum.history and self.pending is None, "load requires a fresh source")
        if rollout_id == -1:  # Slime calls load(start_rollout_id - 1) even at startup.
            return
        require(type(rollout_id) is int and rollout_id >= 0, "explicit checkpoint ID required")
        path = state_path(self.args.load, rollout_id)
        require(path.is_file(), f"missing sampler checkpoint {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = json.loads(checkpoint["state_json"])
        require(checkpoint["sha256"] == digest(state), "sampler checkpoint digest mismatch")
        require(state["recipe"] == self.recipe and len(state["history"]) == rollout_id + 1,
                "checkpoint identity, recipe, dataset or rollout number differs")
        # Replay only the pinned CPU prompt selection, no group copies or model
        # calls. This restores every *in-place* epoch shuffle as well as the KL
        # seed lock and all K rolling windows. No old attempt logs are needed.
        for entry in state["history"]:
            prompts = super()._fetch_stratified_prompts(BATCH)
            random.Random(self.args.rollout_seed + self.sample_group_index).shuffle(prompts)
            draw = self._draw_record(prompts)
            require(draw == entry["draw"], "replayed quotas or prompt IDs differ")
            self.curriculum.consume(entry["observation"], draw)
            self.sample_group_index += BATCH
            self.sample_index += BATCH * self.args.n_samples_per_prompt
        require(self._snapshot() == state, "replayed cursors or watcher state differ")
