"""Paired Direct validation diagnostics. Never update canonical validation files."""
from collections import Counter
import json
import math
from pathlib import Path

from d4_mopd import DOMAINS
from d4_mopd.metrics import SELECTION_KEY, source_metrics
from d4_teachers.common import digest, need


_META = ("mopd_domain", "mopd_source", "input", "gts", "step")
_FLAGS = ("parse_error", "verifier_timeout", "verifier_repaired", "verifier_retry_count")
_METRICS = ("reward", "mopd_source", "mopd_domain", "mopd_sample_id")


def _load(path, per_domain):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            uid = row["mopd_sample_id"]
            need(isinstance(uid, str) and uid and uid not in rows, "Missing or duplicate validation ID")
            need(all(isinstance(row[k], str) for k in ("input", "output", "gts", "mopd_source"))
                 and row["mopd_source"], "Invalid validation text or source")
            need(type(row["step"]) is int and row["step"] >= 0, "Invalid validation step")
            # 'score' and 'acc' come from the verifier. The canonical 'reward'
            # is its value round-tripped through the float32 reward tensor.
            need(all(type(row[k]) in (int, float) and 0 <= row[k] <= 1
                     for k in ("score", "acc", "reward"))
                 and row["score"] == row["acc"] and abs(row["score"] - row["reward"]) <= 1e-7,
                 "Invalid or inconsistent validation scores")
            need(all(row[k] in (0, 1) for k in _FLAGS[:-1]) and row[_FLAGS[-1]] in (0, 1, 2),
                 "Invalid verifier flags")
            rows[uid] = row
    counts = Counter(r["mopd_domain"] for r in rows.values())
    math_sources = Counter(r["mopd_source"] for r in rows.values() if r["mopd_domain"] == "math")
    need(counts == dict.fromkeys(DOMAINS, per_domain) and math_sources["math"] == per_domain // 2
         and math_sources["deepmath_l8"] + math_sources["deepmath_l9"] == per_domain // 2,
         "Incomplete validation or wrong domain/source quotas")
    need(len({r["step"] for r in rows.values()}) == 1, "Mixed validation steps")
    return rows


def _delta(old, new):
    return dict(old=old, new=new, delta=new-old)


def _paired(pairs):
    diff = [b["reward"] - a["reward"] for a, b in pairs]
    flags = {k: dict(old=int(sum(a[k] for a, _ in pairs)), new=int(sum(b[k] for _, b in pairs)),
                     changed=sum(a[k] != b[k] for a, b in pairs)) for k in _FLAGS}
    return dict(n=len(pairs), output_exact=sum(a["output"] == b["output"] for a, b in pairs),
                score_exact=diff.count(0), score_up=sum(d > 0 for d in diff),
                score_down=sum(d < 0 for d in diff), score_mae=math.fsum(map(abs, diff))/len(diff),
                score_changed_same_output=sum(a["output"] == b["output"] and a["reward"] != b["reward"]
                                              for a, b in pairs),
                verifier=flags)


def _compare(old_jsonl, new_jsonl, per_domain):
    old, new = (_load(path, per_domain) for path in (old_jsonl, new_jsonl))
    need(old.keys() == new.keys(), "Validation sample IDs differ")
    pairs = [(a, new[uid]) for uid, a in old.items()]
    need(all(a[k] == b[k] for a, b in pairs for k in _META),
         "Validation input, ground truth, source, domain or step changed")
    # Use exactly the trainer's selection metric, including the two Math families.
    before, after = (source_metrics({k: [rows[uid][k] for uid in old] for k in _METRICS})
                     for rows in (old, new))
    domains = {}
    for domain in DOMAINS:
        key = "val-selection/" + domain
        group = [(a, b) for a, b in pairs if a["mopd_domain"] == domain]
        domains[domain] = dict(**_delta(before[key], after[key]), **_paired(group))
    return dict(step=pairs[0][0]["step"], n=len(pairs), order_equal=list(old) == list(new),
                ids_sha256=digest(list(old)), macro=_delta(before[SELECTION_KEY], after[SELECTION_KEY]),
                overall=_paired(pairs), domains=domains)


def compare(old_jsonl, new_jsonl):
    """Compare all 1,024 samples by ID. Exact output refers to decoded text.

    Scores use [0, 1]. A successful comparison reports differences without
    treating them as equivalent or applying a tolerance to paired scores.
    """
    need(not Path(old_jsonl).samefile(new_jsonl), "Validation outputs must be independent")
    return _compare(old_jsonl, new_jsonl, per_domain=256)
