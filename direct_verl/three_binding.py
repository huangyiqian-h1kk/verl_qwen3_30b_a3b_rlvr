"""Read-only calibration import for the two three-node queue-race training arms.

Anchor the exact prior GPU probe and the corresponding preflight. The original
campaign remains independent: no alias, copied result or imported model state.
"""
from pathlib import Path

from d3_mopd.pbs import check, read, sha
from d4_teachers.common import digest

PREFIX = "direct_three_spot_race_"
SOURCE = "ad630ae22e6cb498d0465733bd7e5e17e463cfe6"
SOURCE_FILES = "f23f227fe5d7b5dc0fc9d0f11074ef987a2e1d2de7d9f9b264ae9542de20085a"
SOURCE_PLANS = {
    "probe": "5f587647aae5763b57947bbce87dbaa86aeaed1c0640cb09dd3300ac9a5f02a4",
    "a": "48a56729543291f569b13bfab63c1232660b443ead257c1986e3bca67d09e35a",
    "b": "d7ef3978d4e9e8fcf4b78108ba2e8fbe64cff28aa434c26cb0a0a905a31eb0d1",
}
PROBE_IDENTITY = "d651373f414597ef0e405a794ababbf93e5822312084a1db443ca41bb9de52b4"
PROBE_RESULT = "5c1e6e4a48360d883f1dbdda25586257061e3c52a3e4b7cee651636e0cba9fcf"
PROBE_JOB = "3253965.pbs1"
TAU = 4.730652070189475e-05
COMMON = ("manifest", "manifest_id", "manifest_sha", "peer_root", "upstream", "python", "verl_src")


def is_race(plan):
    path = Path(plan.get("root") or ".")
    if not path.parent.name.startswith(PREFIX):
        return False
    check(path.is_absolute() and ".." not in path.parts and path.name in ("a", "b")
          and path.name == plan.get("arm"), "Foreign three-node queue race")
    return True


def _canonical(path):
    path = Path(path)
    check(path.resolve() == path, "Indirect three-node source or destination")
    return path


def _source_arm(base, arm, release):
    from . import plan as recipe
    from .control_worker import three_spot
    root = _canonical(base / arm)
    path = _canonical(root / "plan.json")
    check(sha(path) == SOURCE_PLANS[arm], "Unrecognized three-node source plan")
    old = read(path)
    check(three_spot(old) and old["root"] == str(root) and old["arm"] == arm
          and old["identity"] == digest({k: v for k, v in old.items() if k != "identity"})
          and old["revision"] == SOURCE and old["release"] == str(release)
          and old["sources"] == SOURCE_FILES, "Invalid source plan identity")
    cpu = read(_canonical(root / "cpu_preflight.json"))
    replay = cpu["replay"]
    check(cpu["identity"] == old["identity"] and cpu["status"] == cpu["reward"]["status"]
          == replay["status"] == "PASS" and replay["arm"] == arm
          and replay["sampler_identity"] == old["sampler_identity"]
          and replay["steps"] == (2 if arm == "probe" else 41), "Missing original CPU proof")
    recipe.validate_three_configs(cpu["configs"], arm)
    return old, cpu


def _source(root, *, preflight=False):
    from . import plan as recipe
    from .control import _proof, _tau
    from .control_worker import THREE_PREFIX
    root = _canonical(root)
    arm = root.name
    check(arm in ("a", "b") and root.parent.name == PREFIX + recipe.RELEASE.name
          and root.parents[1] == recipe.RELEASE.parents[1] / "campaigns",
          "Unexpected three-node queue campaign")
    base = _canonical(root.parents[1] / (THREE_PREFIX + SOURCE))
    release = _canonical(recipe.RELEASE.parent / SOURCE)
    check((release / "RELEASE_SHA").read_text().strip() == SOURCE,
          "Three-node probe release drift")
    probe, cpu = _source_arm(base, "probe", release)
    state = read(_canonical(base / "probe/guardian/state.json"))
    check(state and state["identity"] == probe["identity"] == PROBE_IDENTITY
          and state["plan_sha"] == SOURCE_PLANS["probe"] and state["stage"] == "probe"
          and state["status"] == "DONE" and not state.get("job") and state["checkpoint"] == 0
          and set(state["passed"]) == {"probe"}, "Three-node calibration not confirmed")
    proof = state["passed"]["probe"]
    folder = _canonical(proof["folder"])
    check(proof["start"] == proof["checkpoint"] == 0 and proof["limit"] == 2
          and proof["job"]["id"] == PROBE_JOB and proof["job"]["queue"] == "spot"
          and proof["result_sha"] == PROBE_RESULT and folder.parent == base / "probe/attempts",
          "Foreign three-node calibration")
    result = _proof(base / "probe", probe, state["plan_sha"], "probe", proof)
    check(_tau(result) == TAU, "Unexpected three-node calibration scale")
    if preflight:
        # Re-verify the archived code and full GPU traces before preparing the
        # new plan. Later ticks use only the pinned receipts, never archived
        # executable code or raw data from the 4,096 scored responses.
        from .receipts import verify_pass
        check(recipe.sources(release) == SOURCE_FILES, "Three-node probe source drift")
        verify_pass(read(folder / "request.json"))
    old, old_cpu = _source_arm(base, arm, release)
    check(all(old[k] == probe[k] for k in COMMON) and old["probe_result_sha"] == PROBE_RESULT
          and old["tau"] == TAU and cpu["pins"] == old_cpu["pins"],
          "Original arm and probe differ")
    return old, old_cpu


def binding(root):
    old, _ = _source(root, preflight=True)
    return {key: old[key] for key in ("tau", "probe_result_sha")}


def validate_source(plan):
    """Confirm new release preflight against the corresponding immutable A or B."""
    from . import plan as recipe
    from .control_worker import three_spot
    check(is_race(plan) and three_spot(plan) and plan["revision"] == recipe.RELEASE.name
          and plan["release"] == str(recipe.RELEASE), "Invalid three-node race release")
    root = Path(plan["root"])
    old, previous = _source(root)
    check(all(plan[k] == old[k] for k in (*COMMON, "arm", "tau", "probe_result_sha",
                                          "sampler_identity", "reserve_bytes")),
          "Three-node training inputs differ from original")
    current = read(_canonical(root / "cpu_preflight.json"))
    check(current["identity"] == plan["identity"] and current["status"] == "PASS"
          and current["reward"]["status"] == "PASS"
          and all(current[k] == previous[k] for k in ("configs", "pins", "versions", "replay")),
          "Three-node recipe, upstream code, environment or sampler changed")
