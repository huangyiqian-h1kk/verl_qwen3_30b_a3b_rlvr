"""Only missing Game of Life cells may recover a scoring failure."""
import itertools
import json
import sys
from types import SimpleNamespace

import pytest

from direct_verl import gol_guard, reward


INFO = dict(source="reasoning_gym")
TRUTH = json.dumps(dict(metadata=dict(source_dataset="game_of_life")))


def _lookup_2d(*, answer, entry):
    return answer[entry[0]][entry[1]]


# The guard requires the error to originate at the exact 2-D lookup.
_lookup_2d.__code__ = _lookup_2d.__code__.replace(co_firstlineno=134)


def _fixture_score(*, answer, entry):
    grid = json.loads(answer)
    correct = total = 0
    for i, row in enumerate(entry):
        for j, target in enumerate(row):
            total += 1
            try:
                correct += int(_lookup_2d(answer=grid, entry=(i, j)) == target)
            except (IndexError, TypeError):
                pass
    return correct / total


def _install(monkeypatch, scorer=_fixture_score):
    monkeypatch.setattr(gol_guard, "_pinned_code", lambda: _lookup_2d.__code__)
    verifier = SimpleNamespace(reasoning_dataset=lambda task: scorer)
    guard = gol_guard.Guard()
    guard.prepare(verifier, INFO, TRUTH)
    assert guard.installed and verifier.reasoning_dataset("other_task") is scorer
    return guard, verifier, verifier.reasoning_dataset("game_of_life")


def test_all_small_grids_preserve_partial_credit(monkeypatch):
    guard, verifier, score = _install(monkeypatch)
    choices = [None, 0, 1, [], [0], [1], [1, 0], [1, 1], [0, 1], [0, 0], {}, {"0": 1}, ""]
    recovered = unchanged = 0
    for values in itertools.product((0, 1), repeat=4):
        target = [values[:2], values[2:]]
        for rows in itertools.product(choices, repeat=2):
            guard.prepare(verifier, INFO, TRUTH)
            answer = json.dumps(rows)
            try:
                expected = _fixture_score(answer=answer, entry=target)
            except KeyError:
                clean = [[] if isinstance(row, dict) else row for row in rows]
                expected = _fixture_score(answer=json.dumps(clean), entry=target)
                recovered += 1
                repaired = True
            else:
                unchanged += 1
                repaired = False
            assert score(answer=answer, entry=target) == expected
            assert guard.recovered is repaired
    assert (unchanged, recovered) == (1936, 768)


def test_top_level_object_and_followup(monkeypatch):
    guard, verifier, score = _install(monkeypatch)
    target = [[1, 0], [1, 0]]
    assert score(answer="{}", entry=target) == 0.0 and guard.recovered
    guard.prepare(verifier, INFO, TRUTH)
    assert score(answer=json.dumps(target), entry=target) == 1.0 and not guard.recovered


@pytest.mark.parametrize("error", [KeyError(0), RuntimeError("backend failure"), ValueError("bad entry")])
def test_unrelated_failure_stays_fatal(monkeypatch, error):
    def failing(*, answer, entry):
        raise error
    guard, _, score = _install(monkeypatch, failing)
    with pytest.raises(type(error)) as exc:
        score(answer="[{}]", entry=[[1, 1]])
    assert exc.value is error and not guard.recovered


def test_no_other_route_is_patched():
    guard = gol_guard.Guard()
    verifier = SimpleNamespace()
    guard.prepare(verifier, {"source": "math"}, TRUTH)
    guard.prepare(verifier, INFO, json.dumps(dict(metadata=dict(source_dataset="sudoku"))))
    guard.prepare(verifier, INFO, json.dumps(dict(json.loads(TRUTH), rg_entry_json="{}")))
    assert not guard.installed and not hasattr(verifier, "reasoning_dataset")


def test_mismatched_sha_is_fatal(monkeypatch):
    monkeypatch.setitem(sys.modules, "reasoning_gym.algorithmic.game_of_life",
                        SimpleNamespace(GameOfLifeDataset=SimpleNamespace(score_answer=_fixture_score)))
    gol_guard._pinned_code.cache_clear()
    with pytest.raises(RuntimeError, match="Unrecognized"):
        gol_guard.Guard().prepare(SimpleNamespace(), INFO, TRUTH)


def test_recovery_marker_is_scoped():
    key = dict(domain="logic_algorithmic", source="reasoning_gym")
    result = dict(score=0.5, acc=0.5, parse_error=0, verifier_timeout=0, verifier_repaired=0,
                  verifier_retry_count=0, gol_recovery=gol_guard.POLICY)
    row = reward._record(key, result)
    assert row["score"] == 0.5 and row["gol_recovery"] == gol_guard.POLICY
    assert not row["verifier_repaired"]
    with pytest.raises(RuntimeError, match="Invalid Game of Life"):
        reward._record(dict(key, domain="math"), result)
