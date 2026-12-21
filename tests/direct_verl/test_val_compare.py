import json

import pytest

from d4_mopd import DOMAINS
from direct_verl.val_compare import _compare, compare


def sample(n=2):
    rows = []
    for domain in DOMAINS:
        for i in range(n):
            source = "deepmath_l8" if domain == "math" and i >= n//2 else domain
            score = float(i % 2)
            rows.append(dict(step=10, mopd_sample_id=f"{domain}-{i}", mopd_domain=domain,
                             mopd_source=source, input="PRIVATE INPUT", output=f"PRIVATE OUTPUT {i}",
                             gts="PRIVATE LABEL", score=score, reward=score, acc=score,
                             parse_error=0, verifier_timeout=0, verifier_repaired=0, verifier_retry_count=0))
    return rows


def dump(tmp_path, rows, name):
    path = tmp_path / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_complete_reordered_validation(tmp_path):
    rows = sample(256)
    old = dump(tmp_path, rows, "old.jsonl")
    new = dump(tmp_path, rows[::-1], "new.jsonl")
    report = compare(old, new)
    assert report["n"] == 1024 and report["order_equal"] is False
    assert report["step"] == 10 and report["overall"]["output_exact"] == 1024
    assert report["overall"]["score_exact"] == 1024
    assert report["macro"] == dict(old=.5, new=.5, delta=0)
    assert "PRIVATE" not in json.dumps(report, allow_nan=False)
    with pytest.raises(RuntimeError, match="independent"):
        compare(old, old)


def test_paired_differences_and_flags(tmp_path):
    rows = sample()
    old = dump(tmp_path, rows, "old.jsonl")
    rows[0].update(output="changed")
    rows[1].update(score=0, reward=0, acc=0, verifier_timeout=1, verifier_retry_count=2)
    rows[2].update(score=.75, reward=.75, acc=.75, output="changed")
    rows[4].update(parse_error=1)
    new = dump(tmp_path, rows, "new.jsonl")
    with pytest.raises(RuntimeError, match="quotas"):
        compare(old, new)
    report = _compare(old, new, 2)
    assert report["order_equal"] and report["overall"]["output_exact"] == 6
    assert report["macro"]["delta"] == -.25/8
    assert report["domains"]["math"]["new"] == 0
    assert report["domains"]["if"]["delta"] == .375
    assert report["domains"]["math"]["verifier"]["verifier_timeout"] == dict(old=0, new=1, changed=1)
    assert report["overall"]["verifier"]["verifier_retry_count"]["new"] == 2
    assert report["overall"]["verifier"]["parse_error"]["changed"] == 1
    assert report["overall"]["score_exact"] == 6
    assert report["overall"]["score_up"] == report["overall"]["score_down"] == 1
    assert report["overall"]["score_changed_same_output"] == 1
    assert report["overall"]["score_mae"] == 1.75/8


@pytest.mark.parametrize("change", [
    dict(mopd_sample_id="math-1"), dict(mopd_sample_id="other"), dict(step=20),
    dict(gts="changed"), dict(input="changed"), dict(mopd_source="deepmath_l8"),
    dict(mopd_domain="if"), dict(reward=float("nan")), dict(acc=1),
    dict(verifier_retry_count=3), dict(parse_error=2),
])
def test_reject_invalid_pairs(tmp_path, change):
    rows = sample()
    old = dump(tmp_path, rows, "old.jsonl")
    rows[0].update(change)
    new = dump(tmp_path, rows, "new.jsonl")
    with pytest.raises(RuntimeError):
        _compare(old, new, 2)
