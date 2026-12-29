"""Exercise the packing contrasts on explicit tiny gradients without a GPU."""
import json
import math

import pytest

from direct_verl.pack22_math import ROUNDS, assess


def tiny():
    # Full 2D coordinates. Reward h also changes under mixed packing, which
    # makes the common-h projection different from the cell's own score.
    g0, h0 = (1., 0.), (1., -1.)
    fixtures = {
        "natural": (g0, h0),
        "repeat": ((1., .006), h0),
        "self": ((1., -.008), h0),
        "mixed": ((1., .5), (1., 0.)),
        "coef": ((1., .3), (1., 0.)),
        "fixed": ((1., .6), (1., -.5)),
        "both": ((1., .1), (1., -.5)),
    }

    def dot(x, y):
        return sum(a*b for a, b in zip(x, y))

    def pair(x, y):
        ratio = math.hypot(*x)/math.hypot(*y)
        return dict(relative_l2=math.dist(x, y)/math.hypot(*y), norm_ratio=ratio,
                    cosine=dot(x, y)/(math.hypot(*x)*math.hypot(*y)))

    def project(name, g, h):
        comparisons = {} if name == "natural" else dict(natural=dict(
            g=pair(g, g0), h=pair(h, h0), reference_influence=1.,
            reference_h_current_g=dot(h0, g), current_h_reference_g=dot(h, g0)))
        return dict(mode=name, run="boot1", binding="abc", status="PASS",
                    influence=dot(h, g), cosine=pair(h, g)["cosine"],
                    h_norm=math.hypot(*h), g_norm=math.hypot(*g),
                    comparisons=comparisons)
    return {k: project(k, g, h) for k, (g, h) in fixtures.items()}


def test_contrasts_against_explicit_vectors_and_replay():
    rows = tiny()
    assert tuple(rows) == ROUNDS
    out = assess(rows)
    assert out == assess(json.loads(json.dumps(rows, sort_keys=True)))
    assert out["single_factorial_run"] and not out["warnings"]
    cells = out["cells"]
    assert cells["fixed"]["common_h_influence"] == pytest.approx(.4)
    assert cells["fixed"]["influence"] == pytest.approx(.7)
    sq = out["contrasts"]["g_relative_l2_sq"]
    assert sq["coef_at_free_routes"] == pytest.approx(.09-.25)
    assert sq["routing_at_frozen_coef"] == pytest.approx(.01-.09)
    assert sq["interaction"] == pytest.approx(.01-.09-.36+.25)
    assert sq["routing_main"]+sq["coef_main"] == pytest.approx(sq["both_minus_free"])
    assert out["contrasts"]["common_h_influence"]["interaction"] == pytest.approx(.9-.7-.4+.5)
    assert out["contrasts"]["influence"]["interaction"] == pytest.approx(.95-1.-.7+1.)


def test_paired_references_survive_run_change():
    rows = tiny()
    for mode in ("repeat", "self"):
        rows[mode]["run"] = "earlier"
        rows[mode]["comparisons"]["natural"]["reference_influence"] = .98
    out = assess(rows)
    assert out["single_factorial_run"]
    assert out["controls"]["repeat"]["reference_influence"] == .98
    rows["mixed"]["run"] = "earlier"
    rows["mixed"]["comparisons"]["natural"]["reference_influence"] = .98
    out = assess(rows)
    assert not out["single_factorial_run"] and out["warnings"]
    assert out["cells"]["mixed"]["common_h_delta"] == pytest.approx(.5-.98)


@pytest.mark.parametrize("defect", [
    "missing", "binding", "status", "mode", "stale", "noise", "replay", "nan",
    "nonfinite", "angle", "unpaired", "geometry", "wrong_norm",
])
def test_validation(defect):
    rows = tiny()
    if defect == "missing":
        del rows["self"]
    elif defect in ("binding", "status", "mode"):
        rows["both"][defect] = "x"
    elif defect == "stale":
        rows["coef"]["comparisons"]["natural"]["reference_influence"] = 1.1
    elif defect in ("noise", "replay"):
        mode = "repeat" if defect == "noise" else "self"
        rows[mode] = dict(rows["mixed"], mode=mode)
    elif defect == "nan":
        rows["natural"]["influence"] = float("nan")
    elif defect == "nonfinite":
        rows["mixed"]["layers"] = {"1": {"g2": float("inf")}}
    elif defect == "angle":
        rows["fixed"]["cosine"] = 1.5
    elif defect == "unpaired":
        rows["coef"]["comparisons"] = {}
    elif defect == "geometry":
        rows["coef"]["comparisons"]["natural"]["g"]["cosine"] = 0.
    elif defect == "wrong_norm":
        rows["both"]["g_norm"] *= 2
    with pytest.raises(RuntimeError):
        assess(rows)
