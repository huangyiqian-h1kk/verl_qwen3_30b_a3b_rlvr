"""Score training completions with the frozen Mix RL verifier, outside verl's loss.

The subprocess entry point uses the verifier's isolated Python, not the actor
environment. Only diagnostics are redirected. Each reply is bound to its
step, rollout UID, frozen training example and exact generated token IDs.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import contextlib
from functools import lru_cache, partial
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
from selectors import DefaultSelector, EVENT_READ
import signal
import subprocess
import sys
from tempfile import TemporaryFile
import threading
import time

if __package__:
    from . import gol_guard
else:
    # The verifier uses python -I and runs this file as a standalone script.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import gol_guard
    finally:
        sys.path.pop(0)


def _check(ok, message):
    if not ok:
        raise RuntimeError("Direct verifier: " + message)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


async def _worker(manifest_path, diagnostics):
    """One isolated interpreter per worker, sequential async calls per interpreter."""
    path = Path(manifest_path).resolve()
    root = path.parent / "verifier"
    stdout = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        sys.path[:0] = [str(root / "runtime"), str(root)]
        import md_reward_roundoff_0390 as verifier

        _check(Path(verifier.__file__).resolve() == root / "md_reward_roundoff_0390/__init__.py",
               "Wrong verifier module")
        # Keep the exact function and timeout policy, changing only its output directory.
        original = verifier.math_score
        _check(isinstance(original, partial) and original.func is verifier._db_math_score
               and not original.args and original.keywords == {"diagnostics_dir": str(path.parent / "math_diagnostics")},
               "Frozen math binding changed")
        verifier.math_score = partial(original.func, diagnostics_dir=diagnostics)
        guard = gol_guard.Guard()
        print("READY", file=stdout, flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            info = request["extra_info"]
            _check(info["split"] == "train" and request["key"]["sample_id"] == info["sample_id"],
                   "Invalid worker payload")
            guard.prepare(verifier, info, request["ground_truth"])
            result = await verifier.compute_score(data_source=info["domain"], solution_str=info["raw_completion"],
                                                  ground_truth=request["ground_truth"], extra_info=info)
            if guard.recovered:
                result = dict(result, gol_recovery=gol_guard.POLICY)
            print(_encode(dict(key=request["key"], result=result)), file=stdout, flush=True)


def _score(requests, manifest_path, diagnostics, workers):
    """Bound concurrent CPU processes and give each item its own watchdog.

    The original math backend may make up to three attempts (20+60+120 s).
    External timeouts, malformed output or Python failures abort the step.
    """
    _check(type(workers) is int and 1 <= workers <= 16 and requests, "Invalid worker pool or empty batch")
    path = Path(manifest_path).resolve()
    m = json.loads(path.read_text())
    _check(path == Path(m["manifest_path"]) and path.parent not in diagnostics.resolve().parents,
           "Unexpected manifest or diagnostics location")
    diagnostics.mkdir(parents=True, exist_ok=True)
    cmd = [m["verifier_python"], "-I", "-B", str(Path(__file__).resolve()), "--worker", str(path),
           str(diagnostics.resolve())]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    jobs = Queue()
    # Dispatch expensive Math work first, regardless of the trainer's token sorting.
    for request in sorted(requests, key=lambda req: req["key"]["domain"] != "math"):
        jobs.put(request)
    failed = threading.Event()

    def consume():
        records = []
        with TemporaryFile() as err, DefaultSelector() as poll:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                    start_new_session=True, env=env)
            key = None
            try:
                poll.register(proc.stdout, EVENT_READ)

                def receive():
                    _check(poll.select(timeout=300), "Worker timed out")
                    line = proc.stdout.readline()
                    _check(line, "Worker exited without a reply")
                    return line.strip()

                _check(receive() == b"READY", "Unexpected verifier handshake")
                while not failed.is_set():
                    try:
                        req = jobs.get_nowait()
                    except Empty:
                        break
                    key = req["key"]
                    proc.stdin.write((_encode(req) + "\n").encode())
                    proc.stdin.flush()
                    response = json.loads(receive())
                    _check(response["key"] == key, "Misaligned verifier response")
                    records.append(_record(key, response["result"]))
                proc.stdin.close()
                _check(proc.wait(timeout=30) == 0 and not proc.stdout.read(), "Worker protocol or exit error")
            except BaseException as exc:
                failed.set()
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                err.seek(max(0, err.tell() - 3000))
                detail = err.read().decode(errors="replace")
                raise RuntimeError(f"Direct scoring failed at {key}: {exc}\n{detail}") from exc
            finally:
                with contextlib.suppress(BrokenPipeError):
                    proc.stdin.close()
                proc.stdout.close()
        return records

    n = min(workers, len(requests))
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(consume) for _ in range(n)]
        records = [record for future in futures for record in future.result()]
    by_uid = {record["uid"]: record for record in records}
    _check(len(by_uid) == len(records) == len(requests)
           and set(by_uid) == {req["key"]["uid"] for req in requests}, "Incomplete or duplicate scores")
    return [by_uid[req["key"]["uid"]] for req in requests]


def _record(key, result):
    fields = ("score", "acc", "parse_error", "verifier_timeout", "verifier_repaired", "verifier_retry_count")
    _check(all(type(result[k]) in (int, float) and math.isfinite(result[k]) for k in fields),
           "Malformed verifier metrics")
    score, acc, parse, timeout, repaired, retries = (result[k] for k in fields)
    _check(0 <= score <= 1 and score == acc and parse in (0, 1) and timeout in (0, 1)
           and repaired in (0, 1) and retries in (0, 1, 2), "Invalid verifier metrics")
    _check(not (parse or timeout) or score == 0, "Nonzero parse or timeout fallback")
    _check(not timeout or (retries == 2 and not parse and not repaired), "Unexpected timeout fallback")
    _check(not (timeout or repaired or retries) or key["domain"] == "math", "Unexpected math metadata")
    record = dict(key, score=score, parse_error=bool(parse), resolved=not timeout, verifier_timeout=bool(timeout),
                  verifier_repaired=bool(repaired), verifier_retry_count=int(retries))
    if "gol_recovery" in result:
        _check(result["gol_recovery"] == gol_guard.POLICY and key["domain"] == "logic_algorithmic"
               and key.get("source") == "reasoning_gym" and not parse, "Invalid Game of Life recovery")
        record["gol_recovery"] = gol_guard.POLICY
    return record


def _rows(path):
    import pyarrow.parquet as pq
    columns = ["sample_id", "domain", "source", "mopd_split", "prompt_token_hash", "verifier_json"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()


@lru_cache(maxsize=1)
def _inventory(path, file_hash):
    """Bind source and ground truth to each frozen prompt without holding the dataset twice."""
    from d4_teachers.common import file_sha
    _check(file_sha(path) == file_hash, "Training parquet changed")
    table = {}
    for row in _rows(path):
        sample = row["sample_id"]
        _check(row["mopd_split"] == "train" and sample and sample not in table, "Wrong split or duplicate ID")
        table[sample] = (row["domain"], row["source"], row["prompt_token_hash"], _sha(row["verifier_json"]))
    return table


def _requests(batch, tokenizer, inventory, step):
    import torch
    from d4_mopd import DOMAINS
    from d4_mopd.phase_runtime import FIELDS, sequence_digest
    from multidomain.common import digest

    data, meta = batch.batch, batch.non_tensor_batch
    uids = list(meta["uid"])
    b, width = data["response_mask"].shape
    _check(b == len(uids) == len(set(uids)) and all(isinstance(u, str) and u for u in uids),
           "Invalid or duplicate rollout UID")
    _check(set(meta["data_source"]) == set(DOMAINS), "Incomplete domain coverage")
    _check(data["responses"].shape == (b, width)
           and data["responses"].dtype in (torch.int32, torch.int64), "Invalid response tensor")
    payloads = []
    for i, uid in enumerate(uids):
        domain, info = meta["data_source"][i], meta["extra_info"][i]
        sample, source, raw = info["sample_id"], info["source"], meta["raw_completion"][i]
        truth = meta["reward_model"][i]["ground_truth"]
        _check(info["split"] == "train" and domain == info["domain"] == meta[FIELDS[1]][i]
               and uid == meta[FIELDS[0]][i] and isinstance(raw, str), "Wrong split, UID or route")
        _check(inventory.get(sample) == (domain, source, info["prompt_token_hash"], _sha(truth)),
               "Sample or ground truth differs from training inventory")
        p, r = int(meta[FIELDS[3]][i]), int(meta[FIELDS[4]][i])
        _check(0 < p == info["prompt_tokens"] and 0 < r <= width and p+r <= 65536
               and r <= info["generation_max_tokens"], "Invalid prompt or response length")
        mask = data["response_mask"][i]
        _check(bool((mask[:r] == 1).all()) and not bool(mask[r:].any()), "Invalid response mask")
        prompt, response = data["prompts"][i, -p:].tolist(), data["responses"][i, :r].tolist()
        _check(digest(prompt) == info["prompt_token_hash"] and sequence_digest(prompt + response)
               == meta[FIELDS[2]][i], "Student generation lineage changed")
        _check(tokenizer.decode(response, skip_special_tokens=False) == raw, "Raw completion differs from tokens")
        key = dict(step=step, uid=uid, sample_id=sample, domain=domain, source=source,
                   response_sha256=sequence_digest(response))
        payloads.append(dict(key=key, ground_truth=truth, extra_info=dict(info, raw_completion=raw)))
    return payloads


def attach_rewards(batch, tokenizer, manifest_path, folder, step, *, workers=16):
    """Attach one FP32 scalar per rollout in current (possibly reordered) batch order."""
    import torch
    from d4_mopd import DOMAINS
    from d4_teachers.common import read, write, digest
    from d4_mopd.reward import json_scalar

    start = time.monotonic()
    m = read(manifest_path)
    _check(type(step) is int and 1 <= step <= m["spec"]["updates"]
           and batch.batch["responses"].shape[0] == m["spec"]["train_batch_size"] == 2048,
           "Incomplete Direct update")
    _check("influence_reward" not in batch.batch and not bool(batch.batch["token_level_rewards"].any()),
           "Existing reward or nonzero training reward")
    path, = m["data"]["train"]
    inventory = _inventory(path, m["data_summary"]["train"]["sha256"])
    requests = _requests(batch, tokenizer, inventory, step)
    # Normalize numpy fields before crossing into the isolated interpreter.
    for req in requests:
        req["extra_info"] = {k: json_scalar(v) if hasattr(v, "tolist") else v
                             for k, v in req["extra_info"].items()}
    subdir = Path(folder) / "influence_verifier" / f"step_{step}"
    records = _score(requests, manifest_path, subdir / "math_diagnostics", workers)
    _check([r["uid"] for r in records] == list(batch.non_tensor_batch["uid"]), "Rollout order changed")
    by_domain = defaultdict(list)
    for row in records:
        by_domain[row["domain"]].append(row["score"])
    means = {d: math.fsum(by_domain[d]) / len(by_domain[d]) for d in DOMAINS}
    summary = dict(status="PASS", step=step, rows=len(records), verifier_identity=m["verifier_identity"],
                   gol_policy=gol_guard.POLICY, gol_source_sha256=gol_guard.SOURCE_SHA,
                   gol_recoveries=sum("gol_recovery" in r for r in records),
                   records_sha256=digest(records), domain_means=means, macro=math.fsum(means.values()) / 4,
                   parse_errors=sum(r["parse_error"] for r in records),
                   unresolved=sum(r["verifier_timeout"] for r in records),
                   repaired=sum(r["verifier_repaired"] for r in records),
                   retries=sum(r["verifier_retry_count"] for r in records),
                   workers=workers, seconds=time.monotonic() - start)
    write(subdir / "scores.json", dict(summary=summary, records=records))
    batch.batch["influence_reward"] = torch.tensor([r["score"] for r in records], dtype=torch.float32,
                                                    device=batch.batch["responses"].device)
    return summary



def preflight(manifest_path, folder):
    """Use known answers from frozen training rows. No test/validation data are read."""
    from d4_teachers.common import read, write

    m = read(manifest_path)
    path, = m["data"]["train"]
    inventory = _inventory(path, m["data_summary"]["train"]["sha256"])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cases = {}

    def add(name, row, answer, score=1., parse_error=False):
        sample, domain, source = row["sample_id"], row["domain"], row["source"]
        _check(inventory[sample][:2] == (domain, source), "Preflight prompt mismatch")
        answer += "<|im_end|>"
        key = dict(step=0, uid="preflight-" + name, sample_id=sample, domain=domain, source=source,
                   raw_sha256=_sha(answer))
        req = dict(key=key, ground_truth=row["verifier_json"], extra_info=dict(
            split="train", domain=domain, sample_id=sample, source=source, raw_completion=answer))
        cases[name] = req, score, parse_error

    for row in _rows(path):
        domain, source = row["domain"], row["source"]
        if domain == "math":
            if source in cases:
                continue
            gold = json.loads(row["verifier_json"])["expected_answer"].strip()
            if gold.isascii() and gold.isdecimal() and 0 < len(gold) < 9:
                add(source, row, r"\boxed{" + gold + "}")
        elif domain == "if" and "if" not in cases:
            v = json.loads(row["verifier_json"]).get("verifier") or {}
            if v.get("type") == "string_match" and v.get("expected_markers"):
                add("if", row, "\n".join(v["expected_markers"]))
        elif domain == "conversational_pivot" and "tool" not in cases:
            action = json.loads(row["verifier_json"])["expected_action"]
            if action["type"] == "function_call":
                args = action["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                call = _encode(dict(name=action["name"], arguments=args))
                add("tool", row, "<tool_call>" + call + "</tool_call>")
                add("malformed", row, "<tool_call>{bad}</tool_call>", 0., True)
                add("wrong", row, "This is a plain text response.", 0.)
        elif domain == "logic_algorithmic" and "logic" not in cases:
            payload = json.loads(row["verifier_json"])
            answer = str(payload.get("answer"))
            if "rg_entry_json" not in payload and answer.isascii() and answer.isdecimal():
                add("logic", row, "<answer>" + answer + "</answer>")
        if len(cases) == 8:
            break
    required = {"math", "deepmath_l8", "deepmath_l9", "if", "tool", "wrong", "malformed", "logic"}
    _check(set(cases) == required, f"Missing preflight examples: {sorted(required - cases.keys())}")
    results = _score([req for req, _, _ in cases.values()], manifest_path, folder / "math_diagnostics", workers=2)
    write(folder / "scores.json", results)
    for name, record in zip(cases, results, strict=True):
        req, expected, parse = cases[name]
        _check(record["uid"] == req["key"]["uid"] and record["score"] == expected
               and record["parse_error"] == parse and record["resolved"],
               f"Failed real training verifier preflight: {name}, see {folder / 'scores.json'}")
    return dict(status="PASS", scope="frozen training verifier with known answers, no model rollout",
                verifier_identity=m["verifier_identity"], rows=len(results),
                scores={name: row["score"] for name, row in zip(cases, results, strict=True)},
                parse_errors=sum(r["parse_error"] for r in results),
                unresolved=sum(not r["resolved"] for r in results))


if __name__ == "__main__":
    _check(len(sys.argv) == 4 and sys.argv[1] == "--worker", "Invalid worker invocation")
    asyncio.run(_worker(sys.argv[2], sys.argv[3]))
