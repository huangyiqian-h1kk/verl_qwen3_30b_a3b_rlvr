"""Synchronous Direct curriculum over the pinned stratified prompt pools.

A draw consumes exactly one optimizer batch. Only a successful update commits
an observation. Checkpoints reconstruct pool shuffles, cursor, EMA and jitter
from ordered IDs and the complete signed influence history.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from numbers import Real
from pathlib import Path
from types import SimpleNamespace

from d3_mopd.curriculum import digest, encode
from d3_verl.sampler import (
    BATCH, DOMAINS, JITTER, SAMPLER_SHA256, SEED, D3Sampler, _author_source,
    domain_kl as domain_kl,
)
from d4_teachers.common import need

SCHEMA = "0390-direct-verl-r1-v1"
WINDOW = 10
ALPHA = 2 / (WINDOW + 1)
MAX_WINDOWS = 3
TEMPERATURE = 0.5
FLOOR = 0.10
PROBE_COUNTS = dict(zip(DOMAINS, (939, 475, 369, 265), strict=True))


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _signed(values):
    need(set(values) == set(DOMAINS) and all(_number(v) for v in values.values()),
         "Expected four finite signed influence values")
    return {d: float(values[d]) for d in DOMAINS}


def probabilities(scores, tau):
    """Keep the sign, bound the normalization divisor and impose a target floor."""
    scores = _signed(scores)
    need(_number(tau) and tau >= 0, "Invalid normalization threshold")
    denom = max(tau, max(map(abs, scores.values())))
    if not denom:
        return dict.fromkeys(DOMAINS, 0.25)
    logits = {d: v / denom / TEMPERATURE for d, v in scores.items()}
    peak = max(logits.values())
    e = {d: math.exp(v - peak) for d, v in logits.items()}
    total = sum(e.values())
    # The floor applies before jitter, not to the eventual integer counts.
    return {d: FLOOR + (1 - len(DOMAINS) * FLOOR) * e[d] / total for d in DOMAINS}


def _ema(prev, value):
    if prev is None:
        return value.copy()
    # Prevent roundoff in constant windows from creating tiny nonzero scores
    # when signed window means cancel. B has no weak-signal floor.
    return {d: value[d] if prev[d] == value[d] else ALPHA * value[d] + (1 - ALPHA) * prev[d]
            for d in DOMAINS}


def _mean(windows, d):
    try:
        return math.fsum(w[d] for w in windows) / len(windows)
    except OverflowError:
        return math.fsum(w[d] / len(windows) for w in windows)


class DirectSampler(D3Sampler):
    """Use only the author's pool draws and final shuffle; never run a KL watcher."""

    def __init__(self, rows, spec, upstream_root, *, arm, tau):
        need(arm in ("a", "b", "probe"), "Unknown Direct arm")
        need(_number(tau) and (tau > 0 if arm == "a" else tau == 0),
             "Direct A requires a calibrated positive tau, B and probe require zero")
        need((spec["seed"], spec["train_batch_size"], spec["rollout_n"], spec["updates"])
             == (SEED, BATCH, 1, 200), "Expected seed42, B2048, R1 and full 200-step horizon")
        self.arm, self.tau = arm, float(tau)
        self._ids = [r["sample_id"] for r in rows]
        self._domains = [r["domain"] for r in rows]
        need(Counter(self._domains) == dict.fromkeys(DOMAINS, 10000)
             and all(r.get("mopd_split", "train") == "train" for r in rows), "Wrong training inventory")
        need(all(isinstance(i, str) and i.strip() for i in self._ids)
             and len(set(self._ids)) == len(rows), "Missing or duplicate training IDs")
        self._length = spec["updates"] * BATCH
        self._source_class = _author_source(Path(upstream_root).resolve())
        self.identity = digest(dict(schema=SCHEMA, spec=spec, domains=self._domains, ids=self._ids,
                                    arm=arm, tau=self.tau, window=WINDOW, max_windows=MAX_WINDOWS,
                                    alpha=ALPHA, temperature=TEMPERATURE, floor=FLOOR,
                                    jitter=JITTER if arm == "b" else 0,
                                    sampler=SAMPLER_SHA256, probe=PROBE_COUNTS if arm == "probe" else None))
        self._reset()

    def _reset(self):
        self.cursor = 0
        self._loaded = False
        self.pending_ids, self.counts = [], {}
        self._history = []
        self._ema = None
        self._windows = []
        self._scores = None
        self._next_refresh = 2 * WINDOW if self.arm == "b" else 1
        self._source = self._source_class(SimpleNamespace(domains=self._domains, rollout_seed=SEED,
                                                         rollout_shuffle=True))
        self._source._read_ratios_from_status = self._ratios
        if self.arm != "b":
            self._source._read_jitter_strength = lambda: 0.0
        pools = self._source._per_domain_pools
        for d in pools:
            pools[d] = [s.row for s in pools[d]]
        self._source.dataset = None

    def _ratios(self):
        if self._scores is None:
            # Warmup must preserve the source's insertion order when applying jitter.
            return None
        if self.arm == "probe":
            return {d: n / BATCH for d, n in PROBE_COUNTS.items()}
        values = probabilities(self._scores, self.tau)
        total = sum(values.values())
        return {d: v / total for d, v in values.items()}

    def _draw(self):
        need(not self.pending_ids, "No prefetch before a successful update")
        base = self._ratios() or dict.fromkeys(self._source._per_domain_pools, 0.25)
        # Jitter uses a per-cursor private RNG, so the second call is identical.
        self._jittered = self._source._jitter_ratios(base)
        expected = self._source._largest_remainder_quotas(self._jittered, BATCH)
        indices = super()._draw()
        need(self.counts == expected and all(n > 0 for n in self.counts.values()),
             "Incomplete Direct draw or sampling drift")
        return indices

    def commit(self, step, influence_by_domain):
        need(type(step) is int and step == len(self._history) + 1 and self.pending_ids
             and self.cursor == step * BATCH, "Expected one complete outstanding step")
        values = _signed(influence_by_domain)
        ratios = self.ratios
        updated = step == self._next_refresh
        if self.arm == "b":
            # At steps 20, 30 and 40 use one, two and three windows respectively.
            # The first ten values are warmup only. Never divide by an earlier
            # window value; reward-oriented influence can cross zero.
            self._ema = _ema(None if (step - 1) % WINDOW == 0 else self._ema, values)
            if updated:
                self._windows = (self._windows + [self._ema])[-MAX_WINDOWS:]
                self._scores = {d: _mean(self._windows, d) for d in DOMAINS}
                self._next_refresh += WINDOW
        else:
            self._ema = _ema(self._ema, values)
            self._scores = self._ema.copy()
            self._next_refresh += 1

        diag = dict(updated=updated, next_refresh=self._next_refresh, ema=self._ema.copy(),
                    windows=len(self._windows), scores=None if self._scores is None else self._scores.copy(),
                    tau=self.tau, weak=self.arm == "a" and max(map(abs, self._scores.values())) < self.tau,
                    probe_fixed=self.arm == "probe")
        if self.arm == "a":
            diag["without_tau"] = probabilities(self._scores, 0)
        ordered_ids = digest(self.pending_ids)
        record = dict(step=step, counts=self.counts, ordered_ids=ordered_ids, influence=values,
                      ratios=ratios, jittered_ratios=self._jittered, next_ratios=self.ratios,
                      diagnostic=diag)
        self._history.append(dict(influence=values.copy(), ordered_ids=ordered_ids))
        self.pending_ids, self.counts = [], {}
        return record

    def state_dict(self):
        need(not self.pending_ids and self.cursor == BATCH * len(self._history),
             "Cannot checkpoint an uncommitted draw")
        payload = dict(identity=self.identity, cursor=self.cursor, history=self._history,
                       ema=self._ema, windows=self._windows, scores=self._scores, ratios=self.ratios,
                       next_refresh=self._next_refresh, offset=self._source._per_domain_offset,
                       epoch=self._source._per_domain_epoch)
        return dict(identity=self.identity, cursor=self.cursor, state_json=encode(payload).decode(),
                    sha256=digest(payload))

    def load_state_dict(self, state):
        payload = json.loads(state["state_json"])
        need(payload["identity"] == state["identity"] == self.identity, "Sampler recipe or data changed")
        need(state["sha256"] == digest(payload), "Sampler digest mismatch")
        history = payload["history"]
        need(type(state["cursor"]) is int
             and state["cursor"] == payload["cursor"] == len(history) * BATCH <= len(self),
             "Sampler cursor mismatch")
        # StatefulDataLoader may perform a second lazy restore on first iteration.
        if self._loaded:
            need(self.state_dict() == state, "Conflicting second sampler restore")
            return
        self._reset()
        for step, entry in enumerate(history, 1):
            self._draw()
            self.cursor += BATCH
            record = self.commit(step, entry["influence"])
            need(record["ordered_ids"] == entry["ordered_ids"], "Replayed prompt IDs differ")
        need(self.state_dict() == state, "Replayed Direct pool or controller state differs")
        self._loaded = True
