"""CPU-only checks of the two-ticket A55 recovery policy."""
from itertools import product
from pathlib import Path
import runpy

import pytest

choose = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/a55_race_policy.py"))["choose"]


def decide(r, s, **kwargs):
    options = dict(reserved_ready=False, spot_ready=False, halfway=False, first=None)
    return choose(r, s, **{**options, **kwargs})


@pytest.mark.parametrize("queued", ["Q", "W", "H"])
def test_keep_queued_spot_until_reserved_halfway(queued):
    assert decide("Q", queued) == "wait"
    assert decide("R", queued, reserved_ready=True) == "wait"
    assert decide("R", queued, halfway=True) == "wait"
    assert decide("R", queued, reserved_ready=True, halfway=True) == "cancel_spot"


@pytest.mark.parametrize("queued", ["Q", "W", "H"])
def test_only_release_queued_reserved_after_spot_boot(queued):
    assert decide(queued, "R") == "wait"
    assert decide(queued, "R", spot_ready=True) == "cancel_reserved"


@pytest.mark.parametrize("first,halfway,interrupted,action", [
    ("spot", False, False, "cancel_reserved"),
    ("reserved", False, False, "cancel_spot"),
    ("reserved", False, True, "cancel_reserved"),
    ("reserved", True, True, "cancel_spot"),
    ("spot", True, False, "cancel_spot"),
    (None, False, False, "review"),
])
def test_concurrent(first, halfway, interrupted, action):
    assert decide("R", "R", first=first, halfway=halfway, reserved_ready=True,
                  spot_ready=True, repeated_admin=interrupted) == action


def test_early_overlap():
    assert decide("R", "R", first="spot", spot_ready=True) == "cancel_reserved"
    assert decide("R", "R", first="reserved", spot_ready=True) == "wait"
    assert decide("R", "R", first="reserved", reserved_ready=True) == "wait"
    assert decide("R", "R", first="spot", spot_ready=True, halfway=True) == "wait"


def test_ambiguous_and_terminal():
    for bad in (None, "T", "", "UNKNOWN"):
        assert decide(bad, "R", spot_ready=True) == "review"
        assert decide("R", bad, reserved_ready=True, halfway=True) == "review"
    assert decide("R", "Q", reserved_ready="yes", halfway=True) == "review"
    assert decide("R", "R", reserved_ready=True, spot_ready=True, halfway=None) == "review"
    for r, s in product(("F", "C"), repeat=2):
        assert decide(r, s) == "both_terminal"


def test_only_cancel_in_favor_of_a_ready_running_sibling():
    for r, s in product("QHWRESFC", repeat=2):
        for first, rr, sr, half, kills in product(("spot", "reserved", None), *([(False, True)] * 4)):
            action = choose(r, s, first=first, reserved_ready=rr, spot_ready=sr,
                            halfway=half, repeated_admin=kills)
            if action == "cancel_reserved":
                assert s == "R" and sr and r in "QHWR" and not half
            elif action == "cancel_spot":
                assert r == "R" and rr and s in "QHWR"
                assert half or (s == "R" and first == "reserved" and not kills and sr)
            else:
                assert action in ("wait", "review", "both_terminal")
