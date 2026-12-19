"""Synchronous D³ sampling for a zero-worker, checkpointed verl DataLoader.

Only the training loop can commit an observation, after the optimizer succeeds.
A restart reconstructs the author's epoch shuffles and rolling KL windows from
the committed sampler history. Neither a status file nor a PBS attempt is input.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from numbers import Real
from pathlib import Path
from types import SimpleNamespace

from d3_mopd.curriculum import (
    DOMAINS, DOMAIN_MAP, OPTIONS, WATCHER_SHA256, _writer_class, digest, encode, require,
)

SAMPLER_SHA256 = "7b5f800d7d692259aee9b755f4d3b00733ad10388fc64d7d18e285c1a7e690e9"
BATCH, SEED, JITTER = 2048, 42, 0.30
SCHEMA = "0390-d3-verl-r1-v1"


class _IndexSource:
    """Supply only the fields the author's stratified subclass needs from Slime."""
    def __init__(self, args):
        self.args = args
        self.sample_group_index = 0
        # Match Slime Dataset.shuffle(epoch_id=0) *before* domain partitioning.
        # A private RNG avoids reseeding the trainer.
        order = list(range(len(args.domains)))
        random.Random(args.rollout_seed).shuffle(order)
        self.dataset = SimpleNamespace(samples=[
            SimpleNamespace(metadata={"data_source": args.domains[i]}, row=i) for i in order
        ])


def _author_source(root):
    path = root / "slime_plugins/data_sources/stratified.py"
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == SAMPLER_SHA256, "unreviewed author sampler")
    # Load the exact pool shuffles, wraparound, jitter and quota implementation
    # without importing Slime or taking configuration from ambient environment.
    ns = {"__name__": "_d3_verl_stratified", "__file__": str(path),
          "RolloutDataSourceWithBuffer": _IndexSource}
    source = source.replace(b"from slime.rollout.data_source import RolloutDataSourceWithBuffer", b"")
    exec(compile(source, str(path), "exec", dont_inherit=True), ns)
    ns["os"] = SimpleNamespace(environ={
        "D3MOPD_DOMAIN_MAP": "|".join(f"{d}={d}" for d in DOMAINS),
        "D3MOPD_RATIO_JITTER": str(JITTER),
    })
    return ns["DynamicRatioStratifiedRolloutDataSourceWithBuffer"]


class D3Sampler:
    def __init__(self, rows, spec, upstream_root):
        require((spec["seed"], spec["train_batch_size"], spec["rollout_n"], spec["updates"])
                == (SEED, BATCH, 1, 200), "expected seed42, B2048, R1 and full 200-step horizon")
        self._ids = [r["sample_id"] for r in rows]
        self._domains = [r["domain"] for r in rows]
        require(Counter(self._domains) == dict.fromkeys(DOMAINS, 10000), "wrong training inventory")
        require(all(isinstance(i, str) and i.strip() for i in self._ids)
                and len(set(self._ids)) == len(rows), "missing or duplicate training IDs")
        self._length = spec["updates"] * BATCH
        root = Path(upstream_root).resolve()
        self._source_class = _author_source(root)
        self._writer_class = _writer_class(str(root))
        self.identity = digest(dict(schema=SCHEMA, spec=spec, domains=self._domains, ids=self._ids,
                                    sampler=SAMPLER_SHA256, watcher=WATCHER_SHA256,
                                    jitter=JITTER, options=OPTIONS))
        self._reset()

    def _reset(self):
        self.cursor = 0
        self._loaded = False
        self.pending_ids, self.counts = [], {}
        self._history = []
        self._series = {d: [] for d in DOMAINS}
        self._writer = self._writer_class(0, 0, DOMAIN_MAP)
        self._source = self._source_class(SimpleNamespace(domains=self._domains, rollout_seed=SEED,
                                                        rollout_shuffle=True))
        self._source._read_ratios_from_status = self._ratios
        # No prompt copies are necessary. The author fetcher only slices and
        # shuffles the items held in each pool after initialization.
        pools = self._source._per_domain_pools
        for domain in pools:
            pools[domain] = [s.row for s in pools[domain]]
        self._source.dataset = None

    def __len__(self):
        return self._length

    def _ratios(self):
        # None deliberately delegates warmup to the author's pool insertion
        # order. After warmup, use the same order as the Slime watcher JSON.
        if not self._writer.mixture_ratio:
            return None
        values = {d: self._writer.mixture_ratio[d] for d in DOMAINS}
        require(all(math.isfinite(v) and v > 0 for v in values.values()), "invalid D3 ratio")
        total = sum(values.values())
        return {d: v / total for d, v in values.items()}

    @property
    def ratios(self):
        """Target proportions before the author's per-draw jitter."""
        return self._ratios() or dict.fromkeys(DOMAINS, 1 / len(DOMAINS))

    def _draw(self):
        require(not self.pending_ids, "prefetch before the previous observation committed")
        source = self._source
        require(source.sample_group_index == self.cursor < len(self), "unexpected draw cursor")
        self._loaded = False
        indices = source._fetch_stratified_prompts(BATCH)
        # Slime get_samples performs a final shuffle before R-way expansion.
        random.Random(SEED + self.cursor).shuffle(indices)
        source.sample_group_index += BATCH
        self.counts = dict(Counter(self._domains[i] for i in indices))
        require(len(indices) == BATCH and set(self.counts) == set(DOMAINS), "incomplete draw")
        self.pending_ids = [self._ids[i] for i in indices]
        return indices

    def __iter__(self):
        while self.cursor < len(self):
            for index in self._draw():
                self.cursor += 1
                yield index

    def commit(self, step, kl_by_domain):
        require(type(step) is int and step == len(self._history) + 1 and self.pending_ids
                and self.cursor == step * BATCH, "expected exactly one complete outstanding step")
        require(set(kl_by_domain) == set(DOMAINS)
                and all(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
                        for v in kl_by_domain.values()), "expected four finite KL values")
        kl = {d: float(kl_by_domain[d]) for d in DOMAINS}
        ordered_ids = digest(self.pending_ids)
        ratios = self.ratios
        for d in DOMAINS:
            self._series[d].append((step, kl[d]))
        diag = self._writer.step_dynamic_composite(self._series, **OPTIONS)
        record = dict(step=step, counts=self.counts, ordered_ids=ordered_ids, kl=kl,
                      ratios=ratios, next_ratios=self.ratios, diagnostic=diag)
        self._history.append(dict(kl=kl.copy(), ordered_ids=ordered_ids))
        self.pending_ids, self.counts = [], {}
        return record

    def state_dict(self):
        require(not self.pending_ids and self.cursor == BATCH * len(self._history),
                "cannot checkpoint an uncommitted draw")
        status = self._writer.to_status_dict_dynamic_composite(self.identity)
        del status["updated_at"]
        payload = dict(identity=self.identity, cursor=self.cursor, history=self._history,
                       status=status, offset=self._source._per_domain_offset,
                       epoch=self._source._per_domain_epoch)
        return dict(identity=self.identity, cursor=self.cursor, state_json=encode(payload).decode(),
                    sha256=digest(payload))

    def load_state_dict(self, state):
        payload = json.loads(state["state_json"])
        require(payload["identity"] == state["identity"] == self.identity, "sampler recipe or data changed")
        require(state["sha256"] == digest(payload), "sampler digest mismatch")
        history = payload["history"]
        require(type(state["cursor"]) is int
                and state["cursor"] == payload["cursor"] == len(history) * BATCH <= len(self),
                "sampler cursor mismatch")
        # The trainer restores d3.json immediately. torchdata can then restore
        # data.pt lazily on first iteration. Both must describe the same draw.
        if self._loaded:
            require(self.state_dict() == state, "conflicting second sampler restore")
            return
        self._reset()
        for step, entry in enumerate(history, start=1):
            self._draw()
            self.cursor += BATCH
            record = self.commit(step, entry["kl"])
            require(record["ordered_ids"] == entry["ordered_ids"], "replayed prompt IDs differ")
        require(self.state_dict() == state, "replayed pool or watcher state differs")
        self._loaded = True


def domain_kl(batch):
    """Unclipped sampled reverse KL, averaged over valid tokens then responses.

    The full (possibly reordered) DataProto is available on the trainer before
    DP splitting. Native teacher scores at position p-1 predict response token 0.
    """
    import torch

    data = batch.batch
    domains = list(batch.non_tensor_batch["data_source"])
    masks = data["response_mask"]
    b, r = masks.shape
    p = data["prompts"].shape[1]
    require(len(domains) == b and set(domains) == set(DOMAINS), "incomplete domain coverage")
    require(p > 0 and data["prompts"].shape[0] == b and data["responses"].shape
            == data["old_log_probs"].shape == masks.shape, "invalid response layout")
    require(data["teacher_ids"].shape == data["teacher_logprobs"].shape == (b, p+r, 1),
            "invalid shifted teacher layout")
    per_response = []
    with torch.no_grad():
        # Bound temporary storage for full B2048 x 64K batches.
        for start in range(0, b, 32):
            rows = slice(start, start + 32)
            mask = masks[rows].bool()
            count = mask.sum(dim=1)
            require(bool((count > 0).all()) and bool((mask == masks[rows]).all()),
                    "invalid or empty response mask")
            positions = (rows, slice(p-1, p+r-1), 0)
            ids = data["teacher_ids"][positions]
            require(bool(((ids == data["responses"][rows]) | ~mask).all()), "teacher token misalignment")
            gap = data["old_log_probs"][rows].float() - data["teacher_logprobs"][positions].float()
            means = gap.masked_fill_(~mask, 0).sum(dim=1, dtype=torch.float64) / count
            require(bool(torch.isfinite(means).all()), "nonfinite sampled KL")
            per_response.extend(means.tolist())
    counts = Counter(domains)
    return {d: math.fsum(v for domain, v in zip(domains, per_response) if d == domain) / counts[d]
            for d in DOMAINS}
