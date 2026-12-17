"""Frozen D4 validation for synchronous D3 student rollouts.

After pushing student weights and bringing KV memory online, call validate()
before drawing the next training batch. Also call it after the last weight push.
The caller owns the durable checkpoint proof and the active student placement.
A dedicated, unmodified base-model SGLang server can evaluate rollout zero
outside the trainer. Both R settings can reference the same hash-checked
batch records via base_run_dir; no training sample or teacher route is used.
"""
import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, Request

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from d3_mopd import assets
from d4_mopd import DOMAINS, reward
from d4_mopd.metrics import SELECTION_KEY, source_metrics, select_best
from d4_teachers.common import digest, lock, need, now, read, verify_files, write
from multidomain.template import tokenizer_fingerprint

BATCH = 8
SIZE = 1024
SCHEMA = "0390-d3-validation-v1"
SCORER_FIELDS = ("score", "acc", "parse_error", "verifier_timeout", "verifier_repaired", "verifier_retry_count")
GREEDY = dict(temperature=0.0, top_p=1.0, top_k=-1, skip_special_tokens=False,
              no_stop_trim=True, spaces_between_special_tokens=False)


def _inputs(assets_dir):
    info = assets.verify(assets_dir)
    manifest = read(info["vanilla_manifest"])
    need(manifest["identity"] == assets.VANILLA == digest(
        {k: v for k, v in manifest.items() if k != "identity"}), "Vanilla manifest changed")
    need(manifest["manifest_path"] == info["vanilla_manifest"]
         and manifest["verifier_identity"] == info["verifier_identity"]
         and manifest["verifier_python"] == info["verifier_python"]
         and manifest["student"]["path"] == info["student"]
         and digest(manifest["student"]["files"]) == info["student_inventory"]
         and manifest["spec"] == info["vanilla_spec"], "Unexpected validation assets")
    spec = manifest["spec"]
    need(spec["validate_every"] == 10 and spec["max_context_tokens"] == 65536
         and spec["validation_per_domain"] == 256, "Validation recipe changed")
    verify_files(Path(info["vanilla_manifest"]).parent / "verifier", manifest["verifier_files"])
    need(Path(info["verifier_python"]).is_file(), "Verifier environment is unavailable")
    with Path(info["data"]["validation"]).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    ids, counts, sources = [], Counter(), Counter()
    for row in rows:
        md = row["metadata"]
        need(md["split"] == md["mopd_split"] == "validation" and md["data_source"] == md["domain"]
             and md["sample_id"] == md["index"] and isinstance(row["label"], str),
             "Wrong validation sample provenance")
        ids.append(md["sample_id"])
        counts[md["domain"]] += 1
        if md["domain"] == "math":
            sources[md["source"]] += 1
    need(len(ids) == len(set(ids)) == SIZE and counts == {d:256 for d in DOMAINS}
         and sources["math"] == 128 and sources["deepmath_l8"] + sources["deepmath_l9"] == 128
         and digest(ids) == manifest["data_summary"]["validation"]["ids_sha256"],
         "Frozen 1,024-prompt validation split changed")
    return info, rows


def check_verifier(assets_dir):
    """Repeat the original CPU preflight's isolated verifier import in this environment."""
    info, _ = _inputs(assets_dir)
    cmd = [info["verifier_python"], "-I", str(Path(reward.__file__).with_name("verifier_worker.py")),
           info["vanilla_manifest"]]
    proc = subprocess.run(cmd, input='{"import_only":true}', capture_output=True, text=True, timeout=180)
    need(not proc.returncode, "Frozen verifier import failed: " + proc.stderr[-3000:])
    proof = json.loads(proc.stdout)
    need(proof["status"] == "PASS", "Missing verifier import proof")
    return dict(proof, verifier_identity=info["verifier_identity"], assets=info["identity"])


def _http(url, payload=None):
    # Direct requests to the caller's local compute-node SGLang engines only.
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=7200 if payload else 60) as response:
        return json.load(response)


def _check_server(url, student):
    parts = urlsplit(url)
    need(parts.scheme == "http" and parts.hostname and parts.port and not parts.username
         and parts.path in ("", "/") and not parts.query and not parts.fragment,
         "Use SGLang base URL http://host:port")
    try:
        record = _http(url + "/model_info")
    except HTTPError as exc:
        if exc.code != 404:
            raise
        record = _http(url + "/get_model_info")
    need(Path(record["model_path"]).resolve() == Path(student).resolve(),
         "Step zero requires the frozen base student")


def _standalone(info, urls):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(info["student"], local_files_only=True)
    for url in urls:
        _check_server(url, info["student"])

    async def generate(index, row, ids, params):
        payload = dict(input_ids=ids, sampling_params=params, return_logprob=True)
        output = await asyncio.to_thread(_http, urls[index % len(urls)] + "/generate", payload)
        meta = output["meta_info"]
        tokens = [item[1] for item in meta["output_token_logprobs"]]
        need(meta.get("prompt_tokens", len(ids)) == len(ids)
             and meta.get("completion_tokens", len(tokens)) == len(tokens),
             "SGLang token count mismatch")
        return tokens, meta["finish_reason"]["type"], meta.get("weight_version")

    return tok, generate


def _slime(args, info):
    from slime.rollout.sglang_rollout import GenerateState, generate as generate_student
    from slime.utils.types import Sample
    need(Path(args.hf_checkpoint).resolve() == Path(info["student"]).resolve(),
         "Student tokenizer path does not match the frozen base")
    state = GenerateState(args)
    need(not state.aborted and not state.pendings, "Validation requires idle student engines")

    async def generate(index, row, ids, params):
        # Skip generate_and_rm, the teacher path, DP-rank RNG draws, and the D3 sampler.
        sample = Sample(index=index, prompt=row["prompt"], label=row["label"], tokens=ids.copy(),
                        metadata=row["metadata"].copy())
        async with state.semaphore:
            sample = await generate_student(args, sample, params)
        need(sample.tokens[:len(ids)] == ids and len(sample.tokens) == len(ids) + sample.response_length,
             "Slime changed the frozen prompt or response length")
        if sample.weight_versions and hasattr(args, "d3_active_version"):
            need({str(x) for x in sample.weight_versions} == {str(args.d3_active_version)},
                 "Validation used a different student version")
        reason = {Sample.Status.TRUNCATED: "length", Sample.Status.COMPLETED: "stop"}.get(sample.status)
        return sample.tokens[len(ids):], reason, sample.weight_versions[-1] if sample.weight_versions else None

    return state.tokenizer, generate


async def _one(index, row, tok, generate, manifest_path):
    md = row["metadata"]
    ids = tok.encode(row["prompt"], add_special_tokens=False)
    limit = md["generation_max_tokens"]
    need(len(ids) == md["prompt_tokens"] and digest(ids) == md["prompt_token_hash"]
         and 0 < limit <= 65536 - len(ids), "Frozen prompt or generation budget changed")
    tokens, reason, version = await generate(index, row, ids, dict(GREEDY, max_new_tokens=limit))
    need(reason in ("stop", "length") and 0 < len(tokens) <= limit
         and (reason != "length" or len(tokens) == limit),
         "Aborted, empty or over-budget validation response")
    # Match the original agent loop. In particular, preserve tool and end-of-turn markers.
    raw = tok.decode(tokens, skip_special_tokens=False)
    extra = {k: md[k] for k in ("index", "sample_id", "source", "prompt_tokens", "prompt_token_hash",
                                "generation_max_tokens", "domain", "split", "category", "task")}
    extra["raw_completion"] = raw
    result = await reward.compute_score(data_source=md["domain"], solution_str=tok.decode(
        tokens, skip_special_tokens=True), ground_truth=row["label"], extra_info=extra, manifest_path=manifest_path)
    return dict(index=index, response_tokens=len(tokens), token_hash=digest(tokens), raw_completion=raw,
                finish_reason=reason, weight_version=version, result=result)


def _check_batch(batch, binding, start, rows):
    need(batch["binding"] == binding and batch["start"] == start
         and batch["sha256"] == digest({k:v for k,v in batch.items() if k != "sha256"})
         and len(batch["items"]) == len(rows) == BATCH, "Invalid or stale validation batch")
    for index, (row, item) in enumerate(zip(rows, batch["items"]), start):
        md, result = row["metadata"], item["result"]
        score = result["score"]
        need(item["index"] == index and item["finish_reason"] in ("stop", "length")
             and 0 < item["response_tokens"] <= md["generation_max_tokens"]
             and (item["finish_reason"] != "length" or item["response_tokens"] == md["generation_max_tokens"])
             and result["mopd_sample_id"] == md["sample_id"] and result["mopd_domain"] == md["domain"]
             and result["mopd_source"] == md["source"] and 0 <= score <= 1
             and all(math.isfinite(result[key]) for key in SCORER_FIELDS),
             "Invalid validation sample or score")


async def _evaluate(args, urls, info, rows, evidence, binding, *, read_only):
    backend = None
    items, proofs, total_secs = [], [], 0.0
    for start in range(0, SIZE, BATCH):
        path = evidence / f"batch_{start // BATCH:03}.json"
        group = rows[start:start+BATCH]
        if path.exists():
            batch = read(path)
            _check_batch(batch, binding, start, group)
        else:
            need(not read_only, "Missing evidence for completed validation: " + str(path))
            if backend is None:
                backend = _standalone(info, urls) if urls else _slime(args, info)
                need(tokenizer_fingerprint(backend[0]) == info["tokenizer_fingerprint"],
                     "Validation tokenizer differs from frozen assets")
            before = time.monotonic()
            tasks = [asyncio.create_task(_one(i, row, *backend, info["vanilla_manifest"]))
                     for i, row in enumerate(group, start)]
            try:
                results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            batch = dict(binding=binding, start=start, items=results, elapsed_s=time.monotonic()-before, at_utc=now())
            batch["sha256"] = digest(batch)
            _check_batch(batch, binding, start, group)
            write(path, batch)
            print(f"[0390] validation {evidence.name} {start+BATCH}/{SIZE}", file=sys.stderr, flush=True)
        items.extend(batch["items"])
        proofs.append(batch["sha256"])
        total_secs += batch["elapsed_s"]
    versions = {item["weight_version"] for item in items if item["weight_version"] is not None}
    # SGLang's version counter can restart with a fresh allocation. The durable
    # checkpoint binding, not a transient engine counter, scopes cached batches.
    # verl's agent loop stores rm_scores in float32. Its extra fields retain
    # original precision. The selection metric uses the former.
    extra = {key: [item["result"][key] for item in items]
             for key in ("mopd_domain", "mopd_source", "mopd_sample_id", *SCORER_FIELDS)}
    extra["reward"] = [struct.unpack("f", struct.pack("f", x))[0] for x in extra["score"]]
    metrics = source_metrics(extra)
    for domain in DOMAINS:
        indices = [i for i, d in enumerate(extra["mopd_domain"]) if d == domain]
        for key in ("reward", *SCORER_FIELDS):
            tag = "val-core" if key == "acc" else "val-aux"
            metrics[f"{tag}/{domain}/{key}/mean@1"] = math.fsum(extra[key][i] for i in indices) / len(indices)
    # One user turn and one assistant response per original MultiDomainAgentLoop.run.
    metrics.update({"val-aux/num_turns/min": 2, "val-aux/num_turns/max": 2, "val-aux/num_turns/mean": 2.0})
    need(len(items) == SIZE and SELECTION_KEY in metrics, "Incomplete validation")
    return dict(metrics=metrics, samples=len(items), batch_digests=proofs, elapsed_s=total_secs,
                truncated=sum(i["finish_reason"] == "length" for i in items),
                engine_versions=sorted(versions, key=str))


def validate(args, completed_rollouts, *, assets_dir, run_dir, identity, checkpoint=None,
             checkpoint_identity=None, arm=None, base_run_dir=None, urls=()):
    """Evaluate a durable weight boundary. No work on non-validation rollouts.

    Use args=None, urls=[...] for an external base model. To share that baseline,
    set base_run_dir to its completed run directory, and omit URLs, at rollout 0.
    """
    step = completed_rollouts
    need(type(step) is int and step >= 0, "Expected number of completed rollouts")
    if step % 10:
        return None
    need(isinstance(identity, str) and identity.strip(), "Missing experiment identity")
    run = Path(run_dir).resolve()
    arm = arm or run.name
    info, rows = _inputs(assets_dir)
    if isinstance(urls, dict):
        urls = urls.values()  # d3_mopd.teachers.servers returns name -> /generate
    elif isinstance(urls, str):
        urls = [urls]
    urls = tuple(url.rstrip("/").removesuffix("/generate") for url in urls)
    need(not urls or (args is None and not base_run_dir), "Standalone URLs are for fresh base evaluation only")
    if step == 0:
        need(checkpoint is None and checkpoint_identity is None, "Step 0 requires unchanged base weights")
        checkpoint_identity = digest([info["student_inventory"], "base"])
    else:
        need(not urls and checkpoint and Path(checkpoint).exists()
             and isinstance(checkpoint_identity, str) and checkpoint_identity.strip(),
             "Evaluation needs an identified, complete training checkpoint")
        checkpoint = str(Path(checkpoint).resolve())
    if args is not None and hasattr(args, "d3_start"):
        args.d3_active_version = step - args.d3_start + 1
    source = Path(base_run_dir).resolve() if step == 0 and base_run_dir else run
    shared = source != run
    need(args is not None or urls or shared or (run / "validation" / f"step_{step}.json").is_file(),
         "No active student engine for new validation")
    evidence = source / "validation_generations" / f"step_{step}"
    contract = dict(schema=SCHEMA, step=step, checkpoint=checkpoint, checkpoint_identity=checkpoint_identity,
                    assets_identity=info["identity"], verifier_identity=info["verifier_identity"],
                    split="validation", sampling=GREEDY, batch_size=BATCH, n=1, engine="sglang")
    binding = digest(dict(contract, lineage=None if step == 0 else [identity, arm]))
    canonical = run / "validation" / f"step_{step}.json"
    record = dict(contract, binding=binding, identity=identity, arm=arm, status="PASS",
                  generations_dir=str(evidence), test_used_for_selection=False)
    with lock(run / ".validation.lock"):
        cached = read(canonical) if canonical.exists() else None
        if shared:
            parent = source / "validation" / "step_0.json"
            base = read(parent)
            need(base["status"] == "PASS" and base["binding"] == binding
                 and base["generations_dir"] == str(evidence), "Wrong shared baseline")
            record.update(base_receipt=str(parent), base_receipt_sha256=digest(base))
        operation = _evaluate(args, urls, info, rows, evidence, binding, read_only=shared or cached is not None)
        if args is None:
            stats = asyncio.run(operation)
        else:
            from slime.utils.async_utils import run as run_async
            stats = run_async(operation)
        if shared:
            need(all(base[k] == v for k,v in stats.items()), "Shared baseline evidence mismatch")
        record.update(stats)
        if cached is not None:
            need(cached == dict(record, at_utc=cached["at_utc"]), "Stale validation receipt")
            record = cached
        else:
            record["at_utc"] = now()
            write(canonical, record)
        select_best(run, identity, arm)
        return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets-dir", required=True)
    p.add_argument("--run-dir")
    p.add_argument("--identity")
    p.add_argument("--arm")
    p.add_argument("--url", action="append", dest="urls", default=[])
    p.add_argument("--base-run-dir")
    p.add_argument("--check-verifier", action="store_true")
    opt = p.parse_args()
    if opt.check_verifier:
        print(json.dumps(check_verifier(opt.assets_dir)))
    else:
        if not opt.run_dir or not opt.identity or not (opt.urls or opt.base_run_dir):
            p.error("provide --run-dir, --identity, and either --url (repeatable) or --base-run-dir")
        print(json.dumps(validate(None, 0, assets_dir=opt.assets_dir, run_dir=opt.run_dir, identity=opt.identity,
                                  arm=opt.arm, urls=opt.urls, base_run_dir=opt.base_run_dir)))
