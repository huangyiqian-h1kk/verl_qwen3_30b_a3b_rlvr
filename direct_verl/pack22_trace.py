"""Torch-free verification of the A10 coefficient × training-route intervention."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import re

from d4_mopd import DOMAINS
from d4_teachers.common import digest, file_sha, need, read
from .h35_math import COUNTS
from .pack22_math import CELLS, ROUNDS

TOKENS = 4_592_273
LAYER_POSITIONS = 375_695_184
FROZEN = ("self", "coef", "both")
REPLAY = ("self", "fixed", "both")


def _sha(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) is not None


def _load(root, row):
    mode = row["mode"]
    names = {f"{mode}_{s}_{i}.json" for s in ("g", "h") for i in range(8)}
    need(names == set(row["routes"]), "Missing rank evidence for " + mode)
    traces = {}
    for name in sorted(names):
        path = root / name
        need(not path.is_symlink() and path.is_file() and file_sha(path) == row["routes"][name],
             "Changed rank evidence " + name)
        t = read(path)
        side, rank = path.stem.split("_")[1:]
        key = side, int(rank)
        need(t["mode"] == mode and t["side"] == side and t["status"] == "PASS"
             and t["rows"] == 1024 and t["topk"] == 8 and t["microbatches"] > 0
             and t["layers"] == list(range(1+24*t["pp"], 25+24*t["pp"]))
             and all(_sha(t[field]) for field in ("reference_sha", "natural_route_sha", "actual_route_sha", "pack_sha")),
             "Invalid route trace " + name)
        traces[key] = t
    return traces


def _coefs(parts):
    """Aggregate live K1 changes, before substitution, never averaging ratios."""
    rows, tokens, flip, zero = (sum(t[k] for t in parts) for k in
                               ("rows", "tokens", "sign_flip_count", "zero_transition_count"))
    n2, d2 = (math.fsum(t[k] for t in parts) for k in ("reference_squared", "coefficient_delta_squared"))
    mae = math.fsum(t["coefficient_mae"] * t["tokens"] for t in parts)
    need(tokens >= rows > 0 and min(n2, d2, flip, zero, mae) >= 0 and flip + zero <= tokens,
         "Invalid K1 counts or norms")
    return dict(rows=rows, tokens=tokens, coefficient_mae=mae/tokens, sign_flip_count=flip,
                sign_flip_rate=flip/tokens, zero_transition_count=zero, reference_squared=n2,
                coefficient_delta_squared=d2, coefficient_relative_l2=math.sqrt(d2/n2) if n2 else None)


def _k1(mode, current, natural):
    frozen = mode in FROZEN
    records = []
    for key, t in current.items():
        if t["side"] == "h" or not t["pp"]:
            need(not t.get("k1"), "K1 on wrong worker")
            continue
        item, base = t["k1"], natural[key]["k1"]
        need(item["mode"] == mode and item["frozen"] is frozen and item["rows"] == t["rows"]
             and _sha(item["live_sha256"]) and item["reference_sha256"] == base["live_sha256"]
             and item["applied_sha256"] == (base["live_sha256"] if frozen else item["live_sha256"])
             and item["tokens"] == base["tokens"] and set(item["by_domain"]) == set(DOMAINS),
             "Invalid K1 intervention or coverage")
        if t["tp"] == 0:
            need(all(item["by_domain"][d]["tokens"] == t["logp"][d][0] for d in DOMAINS),
                 "K1 tokens differ from sampled response tokens")
            records.append(item)
    by_domain = {d: _coefs([r["by_domain"][d] for r in records]) for d in DOMAINS}
    out = _coefs(records)
    need(tuple(by_domain[d]["rows"] for d in DOMAINS) == COUNTS and out["rows"] == sum(COUNTS)
         and out["tokens"] == sum(v["tokens"] for v in by_domain.values()) == TOKENS
         and out["reference_squared"] > 0, "Incomplete A10 K1 coverage")
    return dict(out, frozen=frozen, by_domain=by_domain)


def _side(mode, side, current, natural, mixed):
    replay = mode in REPLAY
    counts = changed = replaced = tokens = 0
    coordinates = set()
    for key, t in current.items():
        if key[0] != side:
            continue
        ref = natural[key]
        coord = t["dp"], t["pp"], t["tp"]
        coordinates.add(coord)
        need(all(t[k] == ref[k] for k in ("dp", "pp", "tp", "positions", "reference_sha", "native_fused"))
             and t["natural_route_sha"] == ref["actual_route_sha"] and t["replay"] is replay
             and t["replay_recomputes"] == (t["microbatches"] * 24 if replay else 0),
             "Wrong route reference or backward replay")
        if replay:
            need(t["actual_route_sha"] == t["target_route_sha"] == ref["actual_route_sha"],
                 "Training route replay did not match grouped IDs")
        else:
            need(t["target_route_sha"] is None, "Unexpected route target")
        pack = mixed[key] if mode in CELLS else ref
        need(t["pack_sha"] == pack["pack_sha"] and t["microbatches"] == pack["microbatches"]
             and (mode not in CELLS or t["pack_sha"] != ref["pack_sha"]), "Packing control changed")
        if not t["tp"]:
            if t["pp"]:
                tokens += sum(t["logp"][d][0] for d in DOMAINS)
            n = t["positions"] * 24
            need(t["vs_rollout"]["layer_positions"] == n, "Incomplete layer trace")
            counts += n
            if mode != "natural":
                c = t["vs_natural"]
                need(c["layer_positions"] == n and 0 <= c["changed_total"] <= n
                     and c["changed_total"] <= c["replacements_total"] <= 8*c["changed_total"]
                     and (not replay or not c["changed_total"]), "Invalid expert-set differences")
                changed += c["changed_total"]
                replaced += c["replacements_total"]
    need(coordinates == set(itertools.product(range(2), repeat=3)) and tokens == TOKENS
         and counts == LAYER_POSITIONS, "Incomplete A10 TP/PP/DP or token coverage")
    return dict(layer_positions=counts, changed_total=changed, changed_fraction=changed/counts,
                replacements_total=replaced, replacement_fraction=replaced/(8*counts))


def validate(root, rows):
    """Read the seven signed rounds, pairing each with its own grouped reference."""
    root = Path(root)
    need(set(rows) == set(ROUNDS) and all(rows[m]["mode"] == m for m in ROUNDS)
         and len({rows[m]["run"] for m in CELLS}) == 1,
         "Incomplete or split A10 factorial block")
    current = {m: _load(root, rows[m]) for m in ROUNDS}
    natural = rows["natural"]
    refs = {natural["run"]: current["natural"]}
    checksums = {natural["run"]: natural["checksum"]}
    result = {}
    for mode in ROUNDS:
        item = rows[mode]
        run = item["run"]
        need(item["binding"] == natural["binding"], "Unbound A10 trace")
        if run not in refs:
            archive = root / "references" / digest(run)
            old = read(archive / "natural.json")
            need(old["mode"] == "natural" and old["status"] == "PASS" and old["run"] == run
                 and old["binding"] == natural["binding"]
                 and old["checksum"] == digest({k:v for k,v in old.items() if k != "checksum"}),
                 "Unbound archived grouped reference")
            checksums[run] = old["checksum"]
            ref = refs[run] = _load(archive, old)
            for side in ("g", "h"):
                _side("natural", side, ref, ref, None)
            _k1("natural", ref, ref)
        need(mode == "natural" or item["paired_reference"] == checksums[run],
             "Wrong paired A10 natural reference")
        ref, t = refs[run], current[mode]
        result[mode] = dict(run=run, k1=_k1(mode, t, ref),
                            **{s: _side(mode, s, t, ref, current["mixed"]) for s in ("g","h")})
    json.dumps(result, allow_nan=False)
    return result
