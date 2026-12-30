"""Isolated P0/P1 student rollout, keyed by the original full-draw index.

Never pass the 48 x 8 route matrix to the padding/concatenation path. Persist
a per-request, checksum-bound ragged record before publishing the answer. A
new attempt verifies the current prompt, case, sampling recipe and policy
version before consuming one of these records. A corrupt record is an error:
do not mix a partially regenerated answer with previously computed gradients.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from d3_mopd.curriculum import digest, encode, publish
from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import FIELDS
from d4_teachers.common import need

BATCH = 2048
LAYERS, TOP, EXPERTS = 48, 8, 128
SCHEMA = "direct-p01-vllm-v1"
# Bound to the successful A10 P0/P1 run (3316363.pbs1). H35 consumes hard
# links to its inputs and must never update or republish any of those files.
H35_ROLLOUT_SHA = "08ad47e833d9255a55cb8429c24d7269b5a57d88d84c2285e18c87ff24cf0ecc"
DRAWS = {
    "a0": "7cac1bf5d8150c19acba77ac1895964db3a3c51081b6192d5cc666ae9c961776",
    "a10": "03c744d0866f38300c04c348f988eff7a98e17dd121bc32e78889dae675911b0",
    "a55": "080d13499e1d5016ad268b489633fb5c30cb4d16fc024d36054e115c0eaccb1f",
    "b50": "9da61567b7ad6e8098cce2fb3d597b6444ae404e06524c8222d85ddde47628a3",
}
VERSIONS = ("global_steps", "min_global_steps", "max_global_steps")


def _h35():
    """Only the legacy A10 run consumes an externally supplied read-only archive."""
    root = Path(os.environ["DIRECT_P01_DIR"])
    flag = root / "h35.json"
    enabled = flag.is_file()
    need(not flag.is_symlink() and (enabled or not any(x.startswith(("direct_h35_", "direct_pack22_")) for x in root.parts)),
         "Missing or unsafe H35 binding")
    if enabled:
        need(os.environ["DIRECT_P01_CASE"] == "a10" and not (root / "rollout").is_symlink(),
             "H35 requires the original A10 cache")
    return enabled


def _context():
    root = Path(os.environ["DIRECT_P01_DIR"])
    case = os.environ["DIRECT_P01_CASE"]
    need(case in DRAWS and root.is_absolute() and root.is_dir() and ".." not in root.parts,
         "Unbound P01 rollout cache")
    if case == "a0":
        need(root.name == case and root.parent.name.startswith("direct_pack0_")
             and root.parent.parent.name == "diagnostics" and not root.is_symlink()
             and not (root / "rollout").is_symlink() and not _h35(),
             "Unsafe initial-weight draw or imported archive")
    return root / "rollout", case, int(case[1:])


def _file(row):
    need(type(row) is int and 0 <= row < BATCH, "Invalid P01 rollout index")
    return _context()[0] / f"{row:04d}.bin"


def _commit(file, meta, *arrays):
    # An uncompressed, little-endian payload with one short JSON header.
    # No pickle, padding, duplicate sequence IDs or inter-request dependencies.
    body = b"".join([encode(meta), b"\n", *(memoryview(x).cast("B") for x in arrays)])
    sig = hashlib.sha256(body).digest()
    publish(file, sig + body)
    return sig.hex()


def _read(file):
    need(not file.is_symlink(), "Unsafe P01 cache file")
    raw = file.read_bytes()
    body = memoryview(raw)[32:]
    need(hashlib.sha256(body).digest() == raw[:32], f"Corrupt P01 cache file {file.name}")
    pos = raw.index(b"\n", 32, 32 + 8192)
    return json.loads(raw[32:pos]), memoryview(raw)[pos+1:], raw[:32].hex()


def read_row(row):
    """Unpadded row, with one route per input position BEFORE the last token."""
    meta, data, sig = _read(_file(row))
    _, case, version = _context()
    p, r = meta["prompt_len"], meta["response_len"]
    n = p + r
    need(meta["schema"] == SCHEMA and meta["case"] == case and meta["version"] == version
         and meta["row"] == row and 0 < p < n <= 65536 and r <= meta["params"]["max_tokens"]
         and len(data) == 4 * (n+r) + (n-1)*LAYERS*TOP, "Inconsistent rollout metadata")
    # RouteMeter retains all IDs and scores but only its local layer slice.
    # Detach both short views so they do not pin the entire routes file.
    ids = np.frombuffer(data, dtype="<i4", count=n).copy()
    lp = np.frombuffer(data, dtype="<f4", count=r, offset=4*n).copy()
    routes = np.frombuffer(data, dtype=np.uint8, offset=4*(n+r)).reshape(n-1, LAYERS, TOP)
    return dict(meta, ids=ids, routes=routes, log_probs=lp, sha256=sig)


def _answer(meta, response, sig, cached):
    # Do not feed vLLM log probs to the actor as the old policy log probabilities.
    # The latter must be computed by the same Megatron path as formal Direct.
    fields = {key: meta["version"] for key in VERSIONS}
    fields.update(p01_cache_row=meta["row"], p01_cache_sha=sig, p01_cache_hit=int(cached))
    return SimpleNamespace(token_ids=response, extra_fields=fields, num_preempted=meta["preemptions"],
                           routed_experts=None, log_probs=None)


def _load(meta, ids):
    row = meta["row"]
    if not _file(row).exists():
        return None
    item = read_row(row)
    p = item["prompt_len"]
    need(all(item[key] == value for key, value in meta.items()) and
         np.array_equal(item["ids"][:p], ids), f"Foreign cached prompt {row}")
    return _answer(item, item["ids"][p:].tolist(), item["sha256"], True)


def _store(meta, ids, result):
    need(not _h35(), "Cannot write an H35 rollout")
    need(result.stop_reason == "completed" and
         all(result.extra_fields.get(k) == meta["version"] for k in VERSIONS),
         "Incomplete rollout or stale student version")
    p, r = len(ids), len(result.token_ids)
    need(0 < r <= meta["params"]["max_tokens"] and p+r <= 65536,
         "Invalid P01 rollout length")
    tokens = np.asarray([*ids, *result.token_ids])
    need(tokens.shape == (p+r,) and tokens.dtype.kind in "iu" and
         tokens.min() >= 0 and tokens.max() < 2**31, "Invalid P01 token IDs")
    lp = np.asarray(result.log_probs, dtype="<f4")
    need(lp.shape == (r,) and np.isfinite(lp).all() and lp.max() <= 1e-4,
         "Missing or invalid vLLM sampled-token log probabilities")
    routes = np.asarray(result.routed_experts)
    need(routes.shape == (p+r-1, LAYERS, TOP) and routes.dtype.kind in "iu",
         f"Expected vLLM routes ({p+r-1}, {LAYERS}, {TOP}), received {routes.shape}")
    need(routes.min() >= 0 and routes.max() < EXPERTS, "Invalid rollout expert IDs")
    # Catch zero-filled rows, unwritten layers and duplicate experts. A fixed
    # staging chunk avoids building an extra context-sized sorting buffer.
    routes = np.ascontiguousarray(routes, dtype=np.uint8)
    for i in range(0, p+r-1, 4096):
        ordered = np.sort(routes[i:i+4096], axis=-1)
        need((ordered[..., 1:] != ordered[..., :-1]).all(), "Incomplete vLLM Top-8")
    meta = dict(meta, response_len=r, preemptions=result.num_preempted,
                num_cached_tokens=result.extra_fields.get("num_cached_tokens"))
    sig = _commit(_file(meta["row"]), meta, tokens.astype("<i4"), lp, routes)
    return _answer(meta, result.token_ids, sig, False)


async def generate(client, request_id, ids, params, row, extra):
    """Cache hits still occupy and release one logical slot in SlotRouter."""
    folder, case, version = _context()
    cache_only = _h35() or (case == "a0" and (folder / "complete.json").exists())
    need(extra["domain"] in DOMAINS and extra["split"] == "train"
         and 0 < len(ids) < len(ids) + int(params["max_tokens"]) <= 65536
         and params["temperature"] == params["top_p"] == params["repetition_penalty"] == 1
         and params["top_k"] == -1, "Unexpected P01 student sampling parameters")
    params = dict(params, logprobs=True)
    meta = dict(schema=SCHEMA, case=case, version=version, row=row, params=params, prompt_len=len(ids),
                sample_id=extra["sample_id"], domain=extra["domain"], source=extra["source"])
    cached = await asyncio.to_thread(_load, meta, ids)
    if cached is not None:
        await client.restore_p01(request_id, row, ids, params, len(cached.token_ids), version)
        return cached
    need(not cache_only, f"Missing frozen H35 rollout row {row}")
    result = await client.generate(request_id=request_id, priority=row, prompt_ids=ids, sampling_params=params)
    return await asyncio.to_thread(_store, meta, ids, result)


def _freeze(batch, order, binding):
    """Preserve exact old-policy and teacher scores across preemptions.

    Keep native teacher and verifier lineage checks on every attempt. If the
    batch is already committed, use its original floating-point scores in
    the diagnostic backward and require the current tokens and rewards to match.
    """
    import torch

    info, data = batch.non_tensor_batch, batch.batch
    path = _context()[0] / "scores.bin"
    p = data["prompts"].shape[1]
    lengths = [(int(info[FIELDS[3]][i]), int(info[FIELDS[4]][i])) for i in order]
    positions = sum(l+r for l, r in lengths)
    total = sum(r for _, r in lengths)
    specs = (("teacher_ids", "<i4", positions), ("teacher_logprobs", "<f4", positions),
             ("old_log_probs", "<f4", total), ("influence_reward", "<f4", len(order)))
    storage = {}
    saved = path.exists()
    need(not _h35() or saved, "Missing frozen H35 scores")
    if binding["case"] == "a0":
        need(saved or not (path.parent / "complete.json").exists(), "Missing committed initial-weight scores")
    if saved:
        header, payload, sig = _read(path)
        need(header == binding and len(payload) == 4 * (2*positions+total+len(order)),
             "P01 frozen scores are bound to a different rollout")
        offset = 0
        for key, dtype, n in specs:
            storage[key] = torch.from_numpy(np.frombuffer(payload, dtype, n, offset).copy())
            offset += 4*n
    else:
        storage = {k: torch.from_numpy(np.empty(n, dtype)) for k, dtype, n in specs}

    for key, _, _ in specs:
        need(storage[key].dtype == data[key].dtype and data[key].device.type == "cpu",
             f"Unexpected P01 {key} representation")
        if saved and key in ("teacher_logprobs", "old_log_probs"):
            # An RPC result can be backed by read-only Ray shared memory.
            data[key] = data[key].clone()
    pos = rsp = 0
    with torch.no_grad():
        for j, (i, (a, b)) in enumerate(zip(order, lengths, strict=True)):
            for key, _, _ in specs:
                if key == "influence_reward":
                    cur, target = data[key][i], storage[key][j]
                elif key == "old_log_probs":
                    cur, target = data[key][i, :b], storage[key][rsp:rsp+b]
                else:
                    cur, target = data[key][i, p-a:p+b, 0], storage[key][pos:pos+a+b]
                if not saved:
                    target.copy_(cur)
                elif key in ("teacher_ids", "influence_reward"):
                    need(torch.equal(cur, target), f"P01 {key} differs from the frozen batch")
                else:
                    cur.copy_(target)
            pos += a+b
            rsp += b
    need(all(torch.isfinite(storage[k]).all().item() for k, _, _ in specs if k != "teacher_ids"),
         "Nonfinite P01 scoring inputs")
    if not saved:
        sig = _commit(path, binding, *(a.numpy() for a in storage.values()))
    return sig


def attach_rows(batch, step):
    """Called after scoring and before actor-specific DP balancing."""
    import torch

    folder, case, version = _context()
    info, data = batch.non_tensor_batch, batch.batch
    rows = [int(x) for x in info["p01_cache_row"]]
    order = sorted(range(len(rows)), key=rows.__getitem__)
    cache_only = _h35()
    manifest = folder / "complete.json"
    if cache_only:
        need(not manifest.is_symlink() and manifest.is_file()
             and hashlib.sha256(manifest.read_bytes()).hexdigest() == H35_ROLLOUT_SHA,
             "Unverified H35 cache manifest")
        need(list(info["p01_cache_hit"]) == [1] * BATCH, "H35 requires every row from cache")
    if case == "a0":
        need(not manifest.is_symlink() and (not manifest.exists() or list(info["p01_cache_hit"]) == [1] * BATCH),
             "Initial-weight batch changed after publication")
    need(step == version+1 and [rows[i] for i in order] == list(range(BATCH))
         and "p01_row" not in data, "Missing or repeated P01 row")
    ids = [info["extra_info"][i]["sample_id"] for i in order]
    need(digest(ids) == DRAWS[case], "Different prompt draw from formal Direct training")
    hashes = []
    for idx, i in enumerate(order):
        record = read_row(idx)
        extra = info["extra_info"][i]
        need(record["sample_id"] == ids[idx] and record["domain"] == info["data_source"][i]
             and record["source"] == extra["source"] and record["sha256"] == info["p01_cache_sha"][i]
             and record["prompt_len"] == info[FIELDS[3]][i] and record["response_len"] == info[FIELDS[4]][i]
             and hashlib.sha256(record["ids"]).hexdigest() == info[FIELDS[2]][i],
             f"P01 route/response binding failed for sample {idx}")
        hashes.append(record["sha256"])
    summary = dict(schema=SCHEMA, case=case, step=step, rows=BATCH, ordered_ids=digest(ids),
                   batch_sha256=digest(hashes), response_tokens=sum(map(int, info[FIELDS[4]])),
                   prompt_tokens=sum(map(int, info[FIELDS[3]])))
    summary["scores_sha256"] = _freeze(batch, order, summary)
    if cache_only:
        need(digest(summary) == H35_ROLLOUT_SHA, "H35 rows or scores differ from original A10")
    else:
        publish(manifest, encode(summary))
    data["p01_row"] = torch.tensor(rows, dtype=torch.long)
    print("[P01] rollout bound", summary, "reused", sum(map(int, info["p01_cache_hit"])), flush=True)
