"""Transition the two December 23 Direct lineages to Reserved without forking data."""
from pathlib import Path
from d3_mopd.pbs import check, read, sha
from . import priority_worker as pw, dual_gate

PREVIOUS = "f53e79dca5a765ceec4eabfd8af5e49a9c6295e6"
OPERATOR = "685471095bba0b87dffe17697f686cbe8ad46663"
LAYOUT = "076d7a6f3ae321809b3713e2294034a503ab50d4a15ad7ba1449ac89c4c2b636"
SOURCE = {"a": "3270788.pbs1", "b": "3277832.pbs1"}
ATTEMPT = {"a": "a4e9a7b8b39843b5b0e9c11415d86ebb", "b": "5c3240e15d5348478617c83d58f35b8e"}
TARGET = {"a": 95, "b": 80}
MODE = "dual_reserved_only"
OLD = pw.EXEC.parent / ("fast_validation_" + PREVIOUS)


def route(a):
    return pw.EXEC / a / "dual_route.json"


def admission(a):
    # Preserve the exact scope of the old private A55 -> 56 test. B has its
    # own CPU proof and must independently verify its first live restore.
    check(a in TARGET, "Unrecognized Direct arm")
    previous = OLD / "a" / "dual_admission.json"
    cert = read(previous)
    check(
        sha(previous) == LAYOUT
        and cert["revision"] == PREVIOUS
        and cert["execution_sha"] == sha(previous.parent / "execution.json")
        and cert["job"] == dual_gate.job_info()
        and cert["accepted_sha"] == dual_gate.acceptance(dual_gate.test_dir()),
        "A55 evidence changed",
    )
    dual_gate.terminal(cert["pbs"])
    proof = pw.authorized(a)
    pw.ve._check_dual_config(proof["config"], proof.get("dual_config"))
    check(
        proof["arm"] == a
        and proof["root"] == str(pw.ROOT / a)
        and proof["plan_sha"] == sha(pw.ROOT / a / "plan.json"),
        "Crossed execution",
    )
    return dict(
        arm=a,
        revision=pw.REV,
        mode=MODE,
        source_id=SOURCE[a],
        target=TARGET[a],
        source_attempt=ATTEMPT[a],
        execution_sha=sha(pw.EXEC / a / "execution.json"),
        layout_test=dual_gate.TEST_JOB,
        layout_sha=LAYOUT,
        layout_test_arm="a",
        identity=proof["identity"],
        val_batch_size=1024,
    )


def require(a):
    path = route(a)
    check(path.is_file() and not path.is_symlink() and read(path) == admission(a), "Changed dual route")
    return sha(path)


def dependency(a, folder):
    p = Path(folder) / "wait_for.json"
    if p.exists():
        check(read(p) == dict(arm=a, id=SOURCE[a], revision=pw.REV), "Foreign dependency")
        return dict(after=SOURCE[a])
    return {}
