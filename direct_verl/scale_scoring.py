"""Concurrent native teacher scoring and frozen Direct reward verification.

Only transport padding and dispatch order change. Each Ray worker still uses
the pinned K1 API, per-sequence checks, teacher router and 16-RPC semaphore.
Training consumes the results after the native trainer has rebalanced its rows.
"""
import asyncio
from collections import Counter, deque
import math
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import FIELDS, TEACHER_RPC_LIMIT_PER_WORKER, await_all, require_same_order
from d4_teachers.common import digest, need, read, write
from . import reward

# Two waves per Ray message. This is independent of the worker's live RPC cap
# and vLLM's 16 sequences / 8192 scheduled tokens per iteration.
_CHUNK = 2 * TEACHER_RPC_LIMIT_PER_WORKER
_BATCH = 2048


def _order(domains, lengths):
    """Queue the longest prefixes first on each independent TP2 endpoint."""
    need(len(domains) == len(lengths) and set(domains) == set(DOMAINS), "Missing teacher domain")
    queues = {d: [] for d in DOMAINS}
    for i in sorted(range(len(domains)), key=lambda i: -lengths[i]):
        queues[domains[i]].append(i)
    return {d: deque(rows[i:i + _CHUNK] for i in range(0, len(rows), _CHUNK))
            for d, rows in queues.items()}


async def _dispatch(workers, domains, lengths, call):
    """Feed idle clients from the most under-served remaining domain.

    Each endpoint gets a client before any gets a second. Fast clients return
    to the shared queue instead of waiting at a barrier for a static slice.
    """
    queues = _order(domains, lengths)
    remaining = Counter()
    for d, n in zip(domains, lengths, strict=True):
        remaining[d] += n
    busy, trace = Counter(), []
    need(len(workers) >= len(DOMAINS), "Too few teacher clients")
    failed = False

    async def serve(index, worker):
        nonlocal failed
        while not failed:
            pending = [d for d in DOMAINS if queues[d]]
            if not pending:
                return
            d = max(pending, key=lambda key: (not busy[key], remaining[key] / (1 + busy[key])))
            rows = queues[d].popleft()
            tokens = sum(lengths[i] for i in rows)
            remaining[d] -= tokens
            busy[d] += 1
            start = monotonic_ns()
            try:
                width = await call(worker, rows)
            except BaseException:
                failed = True
                raise
            finally:
                busy[d] -= 1
            trace.append(dict(worker=index, domain=d, rows=rows, tokens=tokens,
                              width=width, start_ns=start, end_ns=monotonic_ns()))

    await await_all([serve(i, w) for i, w in enumerate(workers)])
    need(not any(remaining.values()), "Dropped teacher work")
    return trace


def _compact(batch, rows, p, r):
    """Send only real text plus each chunk's own left and right padding."""
    import torch
    from tensordict import TensorDict
    from verl import DataProto

    src = batch.batch
    left = src["prompts"].shape[1] - p
    ix = torch.tensor(rows, dtype=torch.long)
    data = {"prompts": src["prompts"][:, left:],
            "responses": src["responses"][:, :r],
            "response_mask": src["response_mask"][:, :r],
            "attention_mask": src["attention_mask"][:, left:left+p+r]}
    return DataProto(batch=TensorDict({k: v.index_select(0, ix) for k, v in data.items()}, batch_size=len(rows)),
                     non_tensor_batch={k: batch.non_tensor_batch[k][rows] for k in FIELDS})


async def _teachers(batch, workers, pad_token_id):
    import torch

    src, meta = batch.batch, batch.non_tensor_batch
    p, r = src["prompts"].shape[1], src["responses"].shape[1]
    n = len(batch)
    pl, rl = ([int(v) for v in meta[k]] for k in FIELDS[3:])
    lengths = [a + b for a, b in zip(pl, rl, strict=True)]
    need(len(lengths) == n and all(0 < a <= p and 0 < b <= r and a+b <= 65536 for a, b in zip(pl, rl))
         and src["attention_mask"].shape == (n, p+r) and src["response_mask"].shape == (n, r),
         "Invalid full teacher input shape or budget")
    # Workers validate the exact compact mask. Checking full counts here
    # prevents a nonzero, discarded padding position from going unnoticed.
    need(torch.count_nonzero(src["attention_mask"], dim=1).tolist() == lengths
         and torch.count_nonzero(src["response_mask"], dim=1).tolist() == rl,
         "Unexpected tokens beyond teacher lengths")
    need(not any(key in src for key in ("teacher_ids", "teacher_logprobs")), "Duplicate teacher call")
    ids = torch.full((n, p+r, 1), pad_token_id, dtype=torch.int32)
    lps = torch.zeros((n, p+r, 1), dtype=torch.float32)

    async def send(worker, rows):
        a, b = max(pl[i] for i in rows), max(rl[i] for i in rows)
        piece = _compact(batch, rows, a, b)
        out = await worker.score_teacher_batch.remote(piece)
        for k in FIELDS:
            require_same_order(piece.non_tensor_batch[k], out.non_tensor_batch[k])
        need(set(out.batch.keys()) == {"teacher_ids", "teacher_logprobs"}, "Unexpected teacher columns")
        ix = torch.tensor(rows, dtype=torch.long)
        for key, target in [("teacher_ids", ids), ("teacher_logprobs", lps)]:
            value = out.batch[key]
            need(value.shape == (len(rows), a+b, 1) and value.dtype == target.dtype,
                 "Teacher shape or precision changed")
            # Original prefix ends at p-1, including when prompts differ in
            # length. Keep the native one-token shift and both padding sides.
            target[:, p-a:p+b].index_copy_(0, ix, value)
        return a+b

    trace = await _dispatch(workers, list(meta[FIELDS[1]]), lengths, send)
    return dict(teacher_ids=ids, teacher_logprobs=lps), trace


def _verifier_input(prompts, batch):
    # The native trainer adds original reward metadata back after generation.
    # Use the same metadata now, in a private view, without modifying the
    # rollout, the trainer's reward column, or the prompt object's dictionary.
    src, meta = batch.batch, batch.non_tensor_batch
    need("influence_reward" not in src and "rm_scores" in src, "Training reward state changed")
    data = {k: src[k] for k in ("prompts", "responses", "response_mask")}
    data["token_level_rewards"] = src["rm_scores"]
    info = {k: prompts.non_tensor_batch[k] for k in ("uid", "data_source", "reward_model", "extra_info")}
    info.update({k: meta[k] for k in (*FIELDS, "raw_completion")})
    require_same_order(info["uid"], info[FIELDS[0]])
    require_same_order(info["data_source"], info[FIELDS[1]])
    return SimpleNamespace(batch=data, non_tensor_batch=info)


async def parallel_score(manager, prompts, batch):
    """Score once on the generated rows, before the trainer reorders them."""
    step = prompts.meta_info["global_steps"]
    folder = Path(manager.scale_folder)
    path = folder / f"scoring_step_{step}.json"
    need(not prompts.meta_info.get("validate") and len(batch) == len(prompts) == _BATCH
         and not path.exists() and not (folder / "influence_verifier" / f"step_{step}" / "scores.json").exists(),
         "Duplicate or non-training scale scoring")
    runtime = manager.phase_runtime
    need(runtime.state == "SCORING" and runtime.teachers.phase_state == "AWAKE"
         and runtime.checkpoint.student_asleep, "Overlapping student and teacher work")
    view = _verifier_input(prompts, batch)
    tokenizer = manager.scale_tokenizer
    workers = manager.agent_loop_workers
    manifest = manager.config.mopd.manifest_path

    def score_cpu():
        start = monotonic_ns()
        summary = reward.attach_rewards(view, tokenizer, manifest, folder, step)
        return start, monotonic_ns(), summary

    async def verify():
        with runtime.recorder.stage("training_verifier", step=step):
            outcome = await asyncio.to_thread(score_cpu)
        # Only the private triple replay installs this callback. The frozen
        # verifier view already carries aligned scores. Do not await teachers
        # or mutate their rollout while dispatching the independent replica.
        early = getattr(runtime, "_triple_early_callback", None)
        if early is not None:
            need(step == 56 and manager.config.mopd.get("triple_probe") is True,
                 "Early reward dispatch outside the three-node replay")
            await early(view)
        return outcome

    cpu, teachers = await await_all([verify(), _teachers(batch, workers, tokenizer.pad_token_id)])
    start, end, summary = cpu
    columns, trace = teachers
    first, last = min(x["start_ns"] for x in trace), max(x["end_ns"] for x in trace)
    overlap = (min(end, last) - max(start, first)) / 1e9
    need(overlap > 0, "Verifier did not overlap teacher scoring")
    stats = dict(status="PASS", step=step, teacher_workers=len(workers), verifier_workers=summary["workers"],
                 rpc_cap=TEACHER_RPC_LIMIT_PER_WORKER, rows=len(batch), records_sha256=summary["records_sha256"],
                 full_width=sum(batch.batch[k].shape[1] for k in ("prompts", "responses")),
                 transported_positions=sum(x["width"] * len(x["rows"]) for x in trace),
                 teacher_seconds=(last-first)/1e9, verifier_seconds=(end-start)/1e9, overlap_seconds=overlap,
                 cpu_start_ns=start, cpu_end_ns=end,
                 domains={d: dict(rows=sum(len(x["rows"]) for x in trace if x["domain"] == d),
                                  tokens=sum(x["tokens"] for x in trace if x["domain"] == d),
                                  elapsed_seconds=(max(x["end_ns"] for x in trace if x["domain"] == d)
                                                   - min(x["start_ns"] for x in trace if x["domain"] == d))/1e9)
                          for d in DOMAINS})
    write(path, dict(stats, calls=trace))
    for k, v in columns.items():
        batch.batch[k] = v
    runtime.recorder.event("scale_scoring", "VERIFIED", **stats)
    return batch


def _verified(folder, step):
    """Validate coverage, actual overlapping intervals and frozen reward binding."""
    folder = Path(folder)
    stats = read(folder / f"scoring_step_{step}.json")
    scores = read(folder / "influence_verifier" / f"step_{step}" / "scores.json")
    summary, records = scores["summary"], scores["records"]
    need(stats["status"] == summary["status"] == "PASS" and stats["step"] == summary["step"] == step
         and stats["rows"] == summary["rows"] == len(records) == len({r["uid"] for r in records}) == _BATCH
         and stats["records_sha256"] == summary["records_sha256"] == digest(records)
         and stats["verifier_workers"] == summary["workers"] == 16
         and stats["rpc_cap"] == TEACHER_RPC_LIMIT_PER_WORKER and stats["teacher_workers"] >= len(DOMAINS),
         "Scale scoring receipt does not match frozen scores")
    calls, seen = stats["calls"], []
    for item in calls:
        rows = item["rows"]
        need(0 < len(rows) <= _CHUNK and 0 <= item["worker"] < stats["teacher_workers"]
             and item["domain"] in DOMAINS and item["start_ns"] < item["end_ns"]
             and 0 < item["width"] <= stats["full_width"]
             and len(rows) <= item["tokens"] <= len(rows)*item["width"]
             and all(type(i) is int and 0 <= i < _BATCH and records[i]["domain"] == item["domain"]
                     and records[i]["step"] == step for i in rows), "Invalid teacher request receipt")
        seen.extend(rows)
    need(sorted(seen) == list(range(_BATCH)) and set(stats["domains"]) == set(DOMAINS)
         and stats["transported_positions"] == sum(c["width"]*len(c["rows"]) for c in calls),
         "Missing, duplicate or unbound teacher work")
    for domain, obs in stats["domains"].items():
        group = [c for c in calls if c["domain"] == domain]
        need(group and obs["rows"] == sum(len(c["rows"]) for c in group)
             and obs["tokens"] == sum(c["tokens"] for c in group)
             and obs["elapsed_seconds"] == (max(c["end_ns"] for c in group)
                                            - min(c["start_ns"] for c in group))/1e9,
             "Invalid per-domain teacher accounting")
    start, end = stats["cpu_start_ns"], stats["cpu_end_ns"]
    first, last = min(c["start_ns"] for c in calls), max(c["end_ns"] for c in calls)
    need(stats["teacher_seconds"] == (last-first)/1e9 and stats["verifier_seconds"] == (end-start)/1e9
         and 0 < stats["overlap_seconds"] == (min(end, last) - max(start, first))/1e9,
         "Invalid teacher and verifier overlap")
    return stats, scores


def verify_receipt(folder, step):
    return _verified(folder, step)[0]


def attach_rewards(batch, tokenizer, manifest_path, folder, step):
    """Revalidate prompt and response lineage after balancing, without rescoring."""
    import torch

    _, scores = _verified(folder, step)
    m = read(manifest_path)
    need(m["verifier_identity"] == scores["summary"]["verifier_identity"] and len(batch) == _BATCH
         and "influence_reward" not in batch.batch and not batch.batch["token_level_rewards"].any().item(),
         "Wrong verifier or leaked task reward")
    path, = m["data"]["train"]
    inventory = reward._inventory(path, m["data_summary"]["train"]["sha256"])
    rows = {row["uid"]: row for row in scores["records"]}
    weights = []
    for req in reward._requests(batch, tokenizer, inventory, step):
        key = req["key"]
        row = rows.pop(key["uid"], None)
        need(row is not None and all(row[k] == v for k, v in key.items())
             and math.isfinite(row["score"]) and 0 <= row["score"] <= 1,
             "Frozen reward no longer matches trajectory")
        weights.append(row["score"])
    need(not rows and len(weights) == _BATCH, "Missing verifier scores after rebalancing")
    batch.batch["influence_reward"] = torch.tensor(weights, dtype=torch.float32, device=batch.batch["responses"].device)
    return scores["summary"]
