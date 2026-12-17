"""Render exactly the frozen Vanilla prompts for slime (no second chat template).

CPU only. Run in the Vanilla Python environment with the site GCC runtime.
Writes new, versioned JSONL and references existing HF weights read-only.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from d4_mopd import DOMAINS, TEACHERS
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, file_sha, lock, model_inventory, need, read, verify_files, write
from d4_teachers.exporting import validate_export
from multidomain.template import tokenizer_fingerprint

VANILLA = "57661ece9b4f4bebccd344840d74002b105b1b8d2d1937d89e93b9a4db381c37"
SPLITS = ("train", "validation", "test")
SCHEMA = "0390-d3-prompt-v1"


def source(manifest):
    path = Path(manifest).resolve()
    m = read(path)
    need(m["identity"] == VANILLA == digest({k:v for k,v in m.items() if k != "identity"})
         and m["manifest_path"] == str(path), "Unexpected Vanilla manifest")
    need(m["spec"] == load_spec(), "Vanilla recipe differs from source")
    need(Path(m["verifier_python"]).is_file(), "Missing verifier environment")
    verify_files(path.parent / "verifier", m["verifier_files"])
    need(model_inventory(m["student"]["path"]) == m["student"]["files"], "Student changed")
    for domain, (task, step) in TEACHERS.items():
        teacher = m["teachers"][domain]
        e = validate_export(teacher["export"])
        need((teacher["task"], teacher["step"], e["selected"]["domain"], e["selected"]["step"],
              e["path"], e["weights_identity"]) ==
             (task, step, domain, step, teacher["path"], teacher["weights_identity"]),
             "Wrong teacher " + domain)
    for split in SPLITS:
        path, = m["data"][split]
        need(file_sha(path) == m["data_summary"][split]["sha256"], "Changed data " + split)
    return m


def tokenizers(m):
    from transformers import AutoTokenizer
    student = None
    for record in [m["student"]] + [m["teachers"][d] for d in DOMAINS]:
        path = Path(record["path"])
        need(read(path / "config.json")["model_type"] == "qwen3_moe", "Expected Qwen3 MoE")
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        if student is None:
            student, fingerprint = tok, tokenizer_fingerprint(tok)
        else:
            need(tokenizer_fingerprint(tok) == fingerprint, "Teacher tokenizer differs: " + str(path))
    return student, fingerprint


def check_prompt(tokenizer, prompt, metadata):
    # Mirrors the upstream slime.rollout.sglang_rollout._prepare_prompt_ids text path.
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    need(len(ids) == metadata["prompt_tokens"] and digest(ids) == metadata["prompt_token_hash"],
         "Changed prompt token IDs: " + metadata["sample_id"])
    need(0 < len(ids) < 65536 and 0 < metadata["generation_max_tokens"] <= 65536 - len(ids),
         "Invalid frozen 64K budget: " + metadata["sample_id"])


def convert(row, tok, split):
    need(row["domain"] in DOMAINS and row["mopd_split"] == split, "Invalid split or domain")
    messages, tools = json.loads(row["messages_json"]), json.loads(row["tools_json"])
    kwargs = {"tools": tools} if tools else {}
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False, **kwargs)
    check_prompt(tok, prompt, row)
    metadata = {k:v for k,v in row.items() if k != "verifier_json"}
    metadata.update(data_source=row["domain"], split=split, index=row["sample_id"])
    return dict(prompt=prompt, label=row["verifier_json"], metadata=metadata)


def write_split(rows, tok, split, path, expected, seen):
    ids, counts, math_sources, budgets = [], Counter(), Counter(), Counter()
    longest = 0
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            for key in ("sample_id", "split_group_id", "prompt_token_hash"):
                value = row[key]
                need(isinstance(value, str) and value, "Missing " + key)
                previous = seen.get((key, value))
                need(previous is None or (key != "sample_id" and previous == split),
                     "Duplicate ID or split leakage: " + key)
                seen[key, value] = split
            sample = convert(row, tok, split)
            ids.append(row["sample_id"])
            counts[row["domain"]] += 1
            if row["domain"] == "math":
                math_sources[row["source"]] += 1
            budgets[row["generation_max_tokens"]] += 1
            longest = max(longest, row["prompt_tokens"])
            stream.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    need(len(ids) == expected["rows"] and digest(ids) == expected["ids_sha256"]
         and counts == expected["domains"] and set(counts) == set(DOMAINS), "Split inventory changed")
    if split == "validation":
        need(counts == {d:256 for d in DOMAINS} and math_sources["math"] == 128
             and math_sources["deepmath_l8"] + math_sources["deepmath_l9"] == 128,
             "Validation balance changed")
    if split == "train":
        need(counts == {d:10000 for d in DOMAINS}, "Unexpected training domain counts")
    return dict(rows=len(ids), domains=dict(counts), ids_sha256=digest(ids), sha256=file_sha(path),
                max_prompt_tokens=longest, min_response_budget=min(budgets), max_response_budget=max(budgets))


def verify(output):
    root = Path(output).resolve()
    info = read(root / "assets.json")
    need(info["schema"] == SCHEMA and info["vanilla_identity"] == VANILLA
         and info["identity"] == digest({k:v for k,v in info.items() if k != "identity"}),
         "D3 assets identity mismatch")
    for split in SPLITS:
        path = root / (split+".jsonl")
        need(info["data"][split] == str(path) and file_sha(path) == info["summary"][split]["sha256"],
             "D3 JSONL changed " + split)
    return info


def prepare(manifest, output):
    from pyarrow.parquet import ParquetFile
    m = source(manifest)
    root = Path(output).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with lock(root.parent / ("." + root.name + ".lock")):
        if root.exists():
            return verify(root)
        tok, fingerprint = tokenizers(m)
        data, summary, seen = {}, {}, {}
        with TemporaryDirectory(dir=root.parent, prefix=".d3_assets_") as tmp:
            stage = Path(tmp) / "prepared"
            stage.mkdir()
            for split in SPLITS:
                parquet = ParquetFile(m["data"][split][0])
                rows = (r for b in parquet.iter_batches(batch_size=256, use_threads=False) for r in b.to_pylist())
                name = split + ".jsonl"
                data[split] = str(root / name)
                summary[split] = write_split(rows, tok, split, stage / name, m["data_summary"][split], seen)
                print(json.dumps({split:summary[split]}), file=sys.stderr, flush=True)
            info = dict(schema=SCHEMA, vanilla_identity=VANILLA, vanilla_manifest=m["manifest_path"],
                        student=m["student"]["path"], student_inventory=digest(m["student"]["files"]),
                        teachers={d:m["teachers"][d]["path"] for d in DOMAINS},
                        teacher_ids={d:m["teachers"][d]["weights_identity"] for d in DOMAINS},
                        domains=list(DOMAINS), domain_map="|".join(d+"="+d for d in DOMAINS),
                        tokenizer_fingerprint=fingerprint, data=data, summary=summary,
                        max_prompt_tokens=m["max_prompt_tokens"], verifier_identity=m["verifier_identity"],
                        verifier_python=m["verifier_python"], vanilla_spec=m["spec"],
                        input_key="prompt", label_key="label", metadata_key="metadata", apply_chat_template=False)
            info["identity"] = digest(info)
            write(stage / "assets.json", info)
            stage.rename(root)
    return verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.output), indent=2))
