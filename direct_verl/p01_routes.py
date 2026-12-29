"""Scoped natural/teacher-free replay observations for the joint student probe.

PP2, TP2, DP2, CP1, sequence parallel and full activation recomputation.
The two backward engines each observe their *own* training forwards.  The
frozen slots are (rollout row, unpadded input position, global layer), not
packed offsets.  A completion's last token and THD padding stay native.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.distributed as dist

from d4_mopd import DOMAINS

K, LAYERS, EXPERTS, LOCAL = 8, 48, 128, 1024
# Loss masks change which examples contribute, never the route source.
_VLLM = ("r3", "r3x", "r3y", "r512_0", "r512_1", "r256_0", "r256_1", "r256_2", "r256_3")
_NATIVE = ("natural", "x", "y", "n1024_0", "n512_0", "n512_1", "n256_0", "n256_1", "n256_2", "n256_3")
# Coefficient freezing is local to the loss. Keep each factorial cell's
# identity in the route trace even when its routing is unchanged.
REPLAY = ("self", "fixed", "both", *_VLLM)
MODES = (*_NATIVE, *REPLAY, "mixed", "coef", "repeat")
# Prompt excludes the final prompt position, which predicts response token 1.
BINS = ("prompt", "r1_128", "r129_512", "r513_2048", "r2049_8192", "r8193_plus")
CHUNK = 8192


def check(ok, msg):
    if not ok:
        raise RuntimeError("Direct P01 routes: " + msg)


def _bins(rows):
    """Dense CPU labels for exact domain x relative-position accounting."""
    parts = []
    for row, code, prompt, response in rows:
        labels = np.zeros(prompt - 1 + response, dtype=np.uint8)
        labels[prompt - 1:] = 1 + np.searchsorted(
            [128, 512, 2048, 8192], np.arange(1, response + 1))
        parts.append(labels + code * len(BINS))
    return np.concatenate(parts)


def _placed(rows, slots, cu, seen):
    """Map the actual padded THD layout to the full CPU cache, skipping final tokens."""
    check(len(cu) == len(rows) + 1 and cu[0] == 0, "bad THD boundaries")
    key = np.full(cu[-1], -1, dtype=np.int64)
    for i, r in enumerate(rows):
        check(r in slots and r not in seen, "unknown or repeated rollout row")
        start, stop = slots[r]
        check(stop > start and cu[i+1] - cu[i] >= stop-start+1, "short THD segment")
        key[cu[i]:cu[i]+stop-start] = np.arange(start, stop)
        seen.add(r)
    return key


def _slice(key, width, tp, world):
    check(width in (len(key), len(key)//world) and len(key) % width == 0,
          "unexpected tensor-parallel layout")
    start = 0 if width == len(key) else tp * width
    return key[start:start+width], width != len(key) or tp == 0


def _indices(data):
    return data["p01_row"].reshape(-1).tolist()


def _source_path(folder):
    attempt = os.environ["D4_MOPD_ATTEMPT"]
    check(attempt and Path(attempt).name == attempt and attempt not in (".", ".."), "unsafe attempt ID")
    return Path(folder) / "routing" / attempt


def _comparison(lhs, rhs, labels, layers, device):
    """Exact set overlap, not order-sensitive. Bounded work arrays on GPU/CPU."""
    check(lhs.shape == rhs.shape == (len(labels), len(layers), K), "route tensor shape mismatch")
    n = len(BINS) * len(DOMAINS)
    bins = np.bincount(labels, minlength=n)
    changed = np.zeros((n, len(layers)), dtype=np.int64)
    swaps = np.zeros_like(changed)
    for off in range(0, len(labels), CHUNK):
        ix = slice(off, off + CHUNK)
        a, b = lhs[ix], rhs[ix]
        if device == "cpu":
            if np.array_equal(a, b):
                continue
            # No allocated GPU is needed on the driver.
            diff = np.zeros(a.shape[:2], dtype=np.uint8)
            for j in range(K):
                diff += ~(a[:, :, j:j+1] == b).any(axis=-1)
        else:
            aa, bb = (torch.from_numpy(v).to(device) for v in (a, b))
            diff = (~(aa[..., None] == bb[..., None, :]).any(-1)).sum(-1, dtype=torch.uint8).cpu().numpy()
        idx = labels[ix, None].astype(np.int32) * len(layers) + np.arange(len(layers), dtype=np.int32)
        for value, target in ((diff > 0, changed), (diff, swaps)):
            target += np.bincount(idx.ravel(), weights=value.ravel(),
                                  minlength=target.size).reshape(target.shape).astype(np.int64)
    # All counts are additive across (DP, PP). A slot appears once, on TP0.
    return dict(layers=layers, domains=list(DOMAINS), positions=list(BINS),
                shape="domain,position,layer", rows=bins.reshape(len(DOMAINS), -1).tolist(),
                changed_sets=changed.reshape(len(DOMAINS), len(BINS), -1).tolist(),
                replacements=swaps.reshape(len(DOMAINS), len(BINS), -1).tolist(),
                layer_positions=len(labels)*len(layers), changed_total=int(changed.sum()),
                replacements_total=int(swaps.sum()))


def _save_side(base, tag, routes, meta):
    base.mkdir(parents=True, exist_ok=True)
    # A restarted natural pass may find old metadata or an interrupted write.
    # Replace each directory entry atomically with a fresh inode.
    def replace(suffix, write):
        with NamedTemporaryFile(dir=base, prefix=tag + ".", delete=False) as stream:
            temp = Path(stream.name)
            try:
                write(stream)
                stream.close()
                temp.replace(base / (tag + suffix))
            finally:
                temp.unlink(missing_ok=True)

    replace(".npy", lambda stream: np.save(stream, routes, allow_pickle=False))
    payload = dict(meta, route_sha=hashlib.sha256(memoryview(routes)).hexdigest())
    replace(".json", lambda stream: stream.write(json.dumps(payload, separators=(",", ":")).encode()))


def compare_sides(folder):
    """Driver after BOTH native passes. Check identical input, PP and DP rows before comparing."""
    base = _source_path(folder)
    reports = {}
    seen = set()
    all_rows = {}
    for dp in range(2):
        for pp in range(2):
            buffers = []
            metadata = []
            for side in ("g", "h"):
                tag = f"{side}_{dp}_{pp}"
                meta = json.loads((base / (tag + ".json")).read_text())
                bank = np.load(base / (tag + ".npy"), mmap_mode="r", allow_pickle=False)
                check(bank.dtype == np.uint8 and meta.pop("route_sha") ==
                      hashlib.sha256(memoryview(bank)).hexdigest(), "corrupt joint probe trace")
                buffers.append(bank)
                metadata.append(meta)
            rows, layers = meta["rows"], meta["layers"]
            check(metadata[0] == metadata[1] and len(rows) == LOCAL and
                  layers == list(range(1+24*pp, 25+24*pp)), "nonmatching h/g row or layer binding")
            if not pp:
                all_rows[dp] = rows
                seen.update(r[0] for r in rows)
            check(rows == all_rows[dp], "PP ranks disagree on row order")
            reports[f"dp{dp}_pp{pp}"] = _comparison(*buffers, _bins(rows), layers, "cpu")
            del buffers, bank
    check(seen == set(range(LOCAL*2)), "incomplete h/g coverage")
    return dict(status="PASS", compared="natural_g_vs_natural_h", shards=reports,
                layer_positions=sum(r["layer_positions"] for r in reports.values()),
                changed_total=sum(r["changed_total"] for r in reports.values()),
                replacements_total=sum(r["replacements_total"] for r in reports.values()))


class _Router:
    """Megatron 0.19.2's router_replay interface on just one TopKRouter instance."""

    def __init__(self, parent, layer):
        self.parent, self.layer = parent, layer
        self.queue = deque()
        self.hits = 0
        self.current = None

    def get_replay_topk(self, scores, topk, num_groups, group_topk, default_compute_topk):
        p = self.parent
        check(topk == K and scores.ndim == 2 and scores.shape[1] == EXPERTS,
              "unexpected router shape")
        values, ids = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
        if p.frame is not None:
            p._partition(len(ids))
            if p.replay:
                target = p.frame["target"][:, self.layer]
                ids = torch.where(p.frame["valid"][:, None], target.long(), ids)
                # PP2, no virtual pipeline stages: checkpoint backward for each
                # individual layer visits microbatches FIFO, not reversed.
                self.queue.append(ids.detach().to(torch.uint8))
            p.frame["indices"][self.layer] = ids.detach().to(torch.uint8)
        elif p.replay:
            check(self.queue, "unexpected recomputation")
            ids = self.queue.popleft().long()
            check(ids.shape == values.shape, "bad recomputation length")
            self.hits += 1
        if not p.replay:
            return values, ids
        self.current = ids
        # Only constrain discrete choices. The native softmax still operates
        # on this pass's scores with intact gradients, including in recompute.
        return scores.gather(1, ids), ids

    @torch.no_grad()
    def verify(self, module, args, output):
        p = self.parent
        mapping = output[1]
        check(mapping.dtype == torch.bool and mapping.ndim == 2 and mapping.shape[1] == EXPERTS,
              "expected boolean router dispatch")
        if p.replay:
            check(self.current is not None, "Megatron bypassed ordered replay callback")
            p.failed.logical_or_(~mapping.gather(1, self.current).all())
            self.current = None
        if p.frame is not None and self.layer not in p.frame["indices"]:
            # Transformer Engine fused native routing skips the callback.
            # Observe its actual post-dispatch map. Replay uses the unfused
            # score function and the same-packing control checks this change.
            check(not p.replay and p.fused, "missing router indices")
            p._partition(len(mapping))
            v, ids = mapping.byte().topk(K, dim=1)
            p.failed.logical_or_(~v.bool().all())
            p.frame["indices"][self.layer] = ids.byte()


class RouteMeter:
    """Shared by the two isolated backward workers; no changes to the production engine."""

    def __init__(self, engine, data, side):
        check(side in ("g", "h"), "unknown worker side")
        self.engine, self.side = engine, side
        self.reference = self.frame = self.pending = None
        self._setup()
        self._load(data)

    def _setup(self):
        from megatron.core import parallel_state as mpu
        from megatron.core.transformer.moe.router import TopKRouter
        self.tp, self.dp, self.pp = (mpu.get_tensor_model_parallel_rank(), mpu.get_data_parallel_rank(),
                                     mpu.get_pipeline_model_parallel_rank())
        self.group = mpu.get_tensor_model_parallel_group()
        self.world = mpu.get_tensor_model_parallel_world_size()
        self.device = torch.device("cuda", torch.cuda.current_device())
        check(self.world == mpu.get_pipeline_model_parallel_world_size() == mpu.get_data_parallel_world_size() == 2
              and mpu.get_context_parallel_world_size() == 1 and len(self.engine.module) == 1, "probe topology")
        self.model = self.engine.module[0]
        self.modules = {int(m.layer_number): m for m in self.model.modules() if isinstance(m, TopKRouter)}
        self.layers = sorted(self.modules)
        check(self.layers == list(range(1 + self.pp*24, 25 + self.pp*24)), "bad global layer mapping")
        cfg = self.engine.tf_config
        self.fused = bool(cfg.moe_router_fusion)
        check(cfg.moe_router_topk == K and cfg.num_moe_experts == EXPERTS and
              cfg.recompute_granularity == "full" and cfg.moe_expert_capacity_factor is None and
              not self.engine.enable_routing_replay and all(
                  m.router_replay is None and m.config.moe_router_fusion == self.fused
                  for m in self.modules.values()), "unsupported routing/activation config")

    def _load(self, data):
        from .p01_rollout import read_row
        self.slots, self.rows, self.ids, self.logp = {}, [], {}, {}
        rows = _indices(data)
        domains = data["di_domain"].reshape(-1).tolist()
        check(len(rows) == len(set(rows)) == LOCAL, "bad DP row assignments")
        total, parts = 0, []
        digest = hashlib.sha256()
        for row, code in sorted(zip(rows, domains, strict=True)):
            entry = read_row(row)
            ids, probs = entry["ids"], entry["log_probs"]
            prompt = int(entry["prompt_len"])
            n = len(ids) - 1
            check(0 <= row < LOCAL*2 and 0 <= code < len(DOMAINS)
                  and entry["domain"] == DOMAINS[code] and 0 < prompt < len(ids) <= 65536 and len(probs) == len(ids)-prompt
                  and np.isfinite(probs).all() and entry["routes"].shape == (n, LAYERS, K)
                  and entry["routes"].dtype == np.uint8, "invalid vLLM output")
            routes = np.ascontiguousarray(entry["routes"][:, self.layers[0]-1:self.layers[-1]])
            check(routes.max() < EXPERTS, "unknown vLLM expert")
            self.rows.append([row, code, prompt, len(probs)])
            # read_row returns views into the full request bytes. Copy the small
            # vectors so retaining them does not pin another 48-layer route table.
            self.ids[row], self.logp[row] = ids.copy(), probs.copy()
            self.slots[row] = (total, total + n)
            total += n
            parts.append(routes)
            digest.update(ids.tobytes())
            digest.update(memoryview(routes))
        self.rollout = np.concatenate(parts)
        self.labels = _bins(self.rows)
        self.meta = dict(rows=self.rows, layers=self.layers, input_hash=digest.hexdigest())
        # Pre-GPU validation occurs before the first variable size TP exchange.
        signature = torch.tensor(list(hashlib.sha256(json.dumps(self.meta).encode()).digest()),
                                 dtype=torch.uint8, device=self.device)
        peers = [torch.empty_like(signature) for _ in range(self.world)]
        dist.all_gather(peers, signature, group=self.group)
        check(all(torch.equal(a, signature) for a in peers), "TP peer route identity mismatch")

    @contextmanager
    def capture(self, mode):
        check(mode in MODES and (mode == "natural" or self.reference is not None), "missing route reference")
        if mode == "natural":
            self.reference = None
        self.mode, self.replay = mode, mode in REPLAY
        self.target = self.rollout if mode in _VLLM else self.reference
        self.actual = np.zeros_like(self.rollout)
        self.owned = np.zeros(len(self.labels), dtype=np.uint8)
        self.failed = torch.zeros((), dtype=torch.bool, device=self.device)
        self.seen, self.lp_seen = set(), set()
        self.lp = np.zeros((len(DOMAINS), 5), dtype=np.float64)
        self.microbatches = 0
        self._pack = hashlib.sha256()
        self.proxies = [_Router(self, i) for i in range(len(self.layers))]
        old_in, old_out = self.engine.prepare_model_inputs, self.engine.prepare_model_outputs
        previous = {name: vars(self.engine).get(name) for name in ("prepare_model_inputs", "prepare_model_outputs")}

        def observe_inputs(batch, *args, **kwargs):
            output = old_in(batch, *args, **kwargs)
            check(self.pending is None, "overlapping microbatch")
            self.pending = batch
            return output

        def observe_outputs(output, data):
            model_output = old_out(output, data)
            if self.tp == 0 and self.pp == 1:
                self._logprobs(data, model_output["log_probs"])
            return model_output

        handles, adjusted = [], []
        try:
            self.engine.prepare_model_inputs = observe_inputs
            self.engine.prepare_model_outputs = observe_outputs
            handles.append(self.model.register_forward_pre_hook(self._start, with_kwargs=True))
            handles.append(self.model.register_forward_hook(self._end))
            for proxy, layer in zip(self.proxies, self.layers, strict=True):
                router = self.modules[layer]
                if self.replay and router.config.moe_router_fusion:
                    adjusted.append(router.config)
                    router.config.moe_router_fusion = False
                router.router_replay = proxy
                handles.append(router.register_forward_hook(proxy.verify))
            yield
        finally:
            for handle in handles:
                handle.remove()
            for cfg in adjusted:
                cfg.moe_router_fusion = True
            for router in self.modules.values():
                router.router_replay = None
            for key, value in previous.items():
                if value is None:
                    vars(self.engine).pop(key, None)
                else:
                    setattr(self.engine, key, value)

    def _start(self, module, args, kwargs):
        data = self.pending
        check(self.frame is None and data is not None, "unexpected model call")
        self.pending = None
        rows = _indices(data)
        actual = data["input_ids"]
        # Dynamic packing may reorder whole sequences, never truncate them.
        offsets = actual.offsets().tolist()
        ids = actual.values().detach().cpu().numpy()
        for j, row in enumerate(rows):
            check(np.array_equal(ids[offsets[j]:offsets[j+1]], self.ids[row]), "input token alignment")
        cu = kwargs["packed_seq_params"].cu_seqlens_q_padded.tolist()
        key = _placed(rows, self.slots, cu, self.seen)
        # Every rank fingerprints the observed ordered row IDs and padded
        # boundaries, so equal microbatch counts cannot mask a repartition.
        self._pack.update(json.dumps([rows, cu], separators=(",", ":")).encode() + b"\n")
        self.frame = dict(key=key, indices={})
        self.microbatches += 1

    def _partition(self, width):
        frame = self.frame
        if "width" in frame:
            check(width == frame["width"], "layout changed between layers")
            return
        key, owner = _slice(frame["key"], width, self.tp, self.world)
        valid = key >= 0
        frame.update(width=width, owner=owner, key=key, mask=valid)
        if self.replay:
            padded = np.zeros((width, len(self.layers), K), dtype=np.uint8)
            padded[valid] = self.target[key[valid]]
            frame["target"] = torch.from_numpy(padded).to(self.device)
            frame["valid"] = torch.from_numpy(valid).to(self.device)

    @torch.no_grad()
    def _end(self, module, args, output):
        frame = self.frame
        check(len(frame["indices"]) == len(self.layers), "missing MoE layer")
        if frame["owner"]:
            values = torch.stack([frame["indices"][i] for i in range(len(self.layers))], 1).cpu().numpy()
            mask = frame["mask"]
            idx = frame["key"][mask]
            self.actual[idx] = values[mask]
            self.owned[idx] = 1
        self.frame = None

    @torch.no_grad()
    def _logprobs(self, data, lp):
        values = (lp.values() if lp.is_nested else lp).detach().float().cpu().numpy().reshape(-1)
        offsets = data["input_ids"].offsets().tolist()
        check(len(values) == offsets[-1], "training output packing mismatch")
        for i, (row, code) in enumerate(zip(_indices(data), data["di_domain"].tolist(), strict=True)):
            check(row not in self.lp_seen, "duplicate training logits")
            self.lp_seen.add(row)
            expected = self.logp[row]
            # vLLM stores the sampled token's log-prob at the PRECEDING hidden state.
            end = offsets[i+1] - 1
            delta = values[end-len(expected):end].astype(np.float64) - expected
            check(np.isfinite(delta).all(), "non-finite training logits")
            self.lp[code, :4] += (len(delta), delta.sum(), np.abs(delta).sum(), np.square(delta).sum())
            self.lp[code, 4] = max(self.lp[code, 4], np.abs(delta).max())

    def finish(self):
        check(self.frame is None and self.pending is None and self.seen == set(self.slots)
              and not self.failed.item(), "incomplete or incorrect routing pass")
        if self.replay:
            check(all(not p.queue and p.hits == self.microbatches and p.current is None for p in self.proxies),
                  "incomplete backward replay")
        if self.tp == 0 and self.pp == 1:
            check(self.lp_seen == self.seen, "incomplete training log-prob collection")
        if self.world > 1:
            owners = torch.from_numpy(self.owned).to(self.device)
            dist.all_reduce(owners, group=self.group)
            check(owners.min().item() == owners.max().item() == 1, "bad TP ownership")
            for off in range(0, len(self.labels), CHUNK*4):
                part = torch.from_numpy(self.actual[off:off+CHUNK*4])
                received = part.to(self.device)
                dist.all_reduce(received, group=self.group)
                part.copy_(received)
        else:
            check(np.all(self.owned == 1), "unobserved route")
        if self.replay:
            check(np.array_equal(self.actual, self.target), "forward did not replay exact targets")
        # Hash after TP assembly, in original row/position order, including
        # top-k order. The existing reference_sha instead binds input/vLLM.
        actual_sha = hashlib.sha256(memoryview(self.actual)).hexdigest()
        if self.mode == "natural":
            self._natural_sha = actual_sha
        target_sha = None
        if self.replay:
            target_sha = hashlib.sha256(memoryview(self.target)).hexdigest()
            check(actual_sha == target_sha and (self.mode in _VLLM or target_sha == self._natural_sha),
                  "wrong replay source or altered grouped reference")
        report = dict(mode=self.mode, side=self.side, dp=self.dp, pp=self.pp, tp=self.tp,
                      status="PASS", rows=len(self.rows), layers=self.layers, topk=K,
                      microbatches=self.microbatches, positions=len(self.labels), replay=self.replay,
                      native_fused=self.fused, replay_recomputes=sum(p.hits for p in self.proxies),
                      pack_sha=self._pack.hexdigest(), actual_route_sha=actual_sha,
                      natural_route_sha=self._natural_sha, target_route_sha=target_sha,
                      reference_sha=self.meta["input_hash"])
        if self.tp == 0:
            if self.pp == 1:
                report.update(logp_columns=["count", "delta_sum", "abs_sum", "square_sum", "max_abs"],
                              logp={k: list(map(float, row)) for k, row in zip(DOMAINS, self.lp, strict=True)})
            report["vs_rollout"] = _comparison(self.actual, self.rollout, self.labels, self.layers, self.device)
            if self.reference is not None:
                report["vs_natural"] = _comparison(self.actual, self.reference, self.labels, self.layers, self.device)
            if self.mode == "natural":
                base = _source_path(os.environ["DIRECT_P01_DIR"])
                _save_side(base, f"{self.side}_{self.dp}_{self.pp}", self.actual, self.meta)
        if self.mode == "natural":
            self.reference = self.actual
        self.actual = None
        return report
