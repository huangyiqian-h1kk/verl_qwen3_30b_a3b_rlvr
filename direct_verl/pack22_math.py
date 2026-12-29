"""Torch-free A10 K1 coefficient × training expert replay analysis.

g is the MOPD loss gradient. h is the negative-reward gradient. A positive
lr * h·g predicts a reward increase for an SGD step. All projections include
lr and use raw units. The two factors act on mixed micro-batches. Every cell
is compared with its own attempt's grouped, unmodified reference.
"""
from __future__ import annotations

import json
import math

ROUNDS = ("natural", "repeat", "self", "mixed", "coef", "fixed", "both")
CELLS = ROUNDS[3:]


def _check(ok, message):
    if not ok:
        raise RuntimeError("A10 packing 2x2: " + message)


def _number(value):
    _check(type(value) in (int, float) and math.isfinite(value), "invalid scalar")
    return value


def _cos(value):
    _check(abs(_number(value)) <= 1.000001, "invalid cosine")
    return value


def _values(row):
    values = dict(run=row["run"], influence=_number(row["influence"]), cosine=_cos(row["cosine"]))
    for key in ("g_norm", "h_norm"):
        _check(_number(row[key]) > 0, "degenerate gradient")
        values[key] = row[key]
    return values


def _compare(row, ref):
    values = _values(row)
    for side in ("g", "h"):
        r = ref[side]
        l2, ratio, cos = _number(r["relative_l2"]), _number(r["norm_ratio"]), _cos(r["cosine"])
        _check(l2 >= 0 and ratio > 0, "invalid gradient geometry")
        # project() accumulates float32 products in float64. Only check the
        # distance identity, without computing the distance by subtraction.
        _check(math.isclose(l2*l2, 1 + ratio*ratio - 2*ratio*cos, rel_tol=2e-6, abs_tol=2e-6),
               "inconsistent " + side + " gradient geometry")
        values[side] = dict(relative_l2=l2, norm_ratio=ratio, cosine=cos)
    values.update(g_relative_l2_sq=values["g"]["relative_l2"]**2,
                  reference_influence=_number(ref["reference_influence"]),
                  common_h_influence=_number(ref["reference_h_current_g"]),
                  common_g_influence=_number(ref["current_h_reference_g"]))
    values["common_h_delta"] = values["common_h_influence"] - values["reference_influence"]
    return values


def _contrast(cells, key):
    """Differences are frozen minus live, with no sign/benefit assumptions."""
    a, b, c, d = (cells[m][key] for m in CELLS)
    return dict(coef_at_free_routes=b-a, coef_at_fixed_routes=d-c,
                routing_at_live_coef=c-a, routing_at_frozen_coef=d-b,
                coef_main=((b-a)+(d-c))/2, routing_main=((c-a)+(d-b))/2,
                both_minus_free=d-a, interaction=math.fsum((d, -b, -c, a)))


def assess(rows):
    """Validate receipts and return paired effects, including resume provenance."""
    _check(set(rows) == set(ROUNDS), "expected exactly seven rounds")
    try:
        json.dumps(rows, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("A10 packing 2x2: invalid nonfinite receipt") from exc
    reference = _values(rows["natural"])
    per_run = {reference["run"]: reference["influence"]}
    paired = {}
    for mode in ROUNDS:
        row = rows[mode]
        _check(row["mode"] == mode and row["status"] == "PASS" and row["run"]
               and row["binding"] == rows["natural"]["binding"] and row["binding"],
               "invalid receipt " + mode)
        if mode == "natural":
            _check(not row["comparisons"], "unexpected baseline reference")
            continue
        _check(set(row["comparisons"]) == {"natural"}, "unpaired " + mode)
        v = paired[mode] = _compare(row, row["comparisons"]["natural"])
        _check(per_run.setdefault(v["run"], v["reference_influence"]) == v["reference_influence"],
               "different natural projections within one run")
        if v["run"] == reference["run"]:
            for side in ("g", "h"):
                key = side + "_norm"
                _check(math.isclose(v[key]/reference[key], v[side]["norm_ratio"], rel_tol=2e-6),
                       "inconsistent reference norm")
    controls = {k: paired[k] for k in ("repeat", "self")}
    warnings = []
    for side in ("g", "h"):
        repeat = controls["repeat"][side]["relative_l2"]
        replay = controls["self"][side]["relative_l2"]
        # Same repeat/self gates as p01_grad_math.assess. A10 previously
        # measured roughly 0.7–1% on the two sides of these controls.
        _check(repeat <= 0.10, side + " grouped repeat mismatch")
        _check(replay <= min(0.10, max(0.025, 5*repeat)), side + " self-replay mismatch")
        if max(repeat, replay) > 0.025:
            warnings.append(side + " control exceeds 2.5% relative L2")
    cells = {k: paired[k] for k in CELLS}
    same_run = len({v["run"] for v in cells.values()}) == 1
    if not same_run:
        warnings.append("Multiple attempts in factorial cells. Each reference h is local to its attempt.")
    result = dict(reference=reference, controls=controls, cells=cells, single_factorial_run=same_run,
                  warnings=warnings, contrasts={k: _contrast(cells, k) for k in (
                      "g_relative_l2_sq", "common_h_influence", "common_h_delta", "influence")})
    json.dumps(result, allow_nan=False)
    return result
