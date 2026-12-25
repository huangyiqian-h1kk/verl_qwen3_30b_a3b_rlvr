"""Bind the optimized A/B SPOT release to both existing runs and the reviewed A55 test."""
from functools import lru_cache
import importlib
import importlib.util
import sys
from d3_mopd.pbs import check, read, sha, write
from . import priority_worker as pw, receipts

PRIOR = "9a9c31168ad58e4bd2dbb49359c2400bb4d1891a"
OPERATOR = "d60f85680f4f5db5aacf9e1a08c6c9aec06027b7"
OP_SHA = "d58157b3c61b645d756fd84d6228b61e3124e20ed853abe9cdc41477f8c9481b"
PRIOR_EXEC = pw.EXEC.parent / ("fast_validation_" + PRIOR)
OP_DIR = PRIOR_EXEC / "operators" / OPERATOR
TEST = "eb2b294724fd88d1eac2c052fd36a389b7ce33fb"
TEST_SHA = "47e8ef8c793e3e1c03b2daf476d4811cfdbc93fd6be5d02c699a3a9727e12c5e"
TEST_DIR = pw.FOLDER / "diagnostics" / ("dual_recovery_" + TEST) / "a/attempts" / ("restore_" + TEST[:12])
FLOOR = {"a": 95, "b": 85}
SAMPLER = {
    "a": "ea18808ee90fb15cbddb88baa347377b6cd67d7cad2844e43e5e1cf1bf569ef7",
    "b": "45c244f4c98aa619e5c21d86298c83a1f6fb6f38bfb6ad29e20fa783b087b12d",
}


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(None)
def legacy():
    """Keep the old controller's exact Reserved checks until each SPOT grant."""
    release = pw.cw.RELEASE.parent / PRIOR
    source = OP_DIR / "direct_dual_signal.py"
    check(
        (release / "RELEASE_SHA").read_text().strip() == PRIOR
        and release.resolve() == release
        and source.resolve() == source
        and sha(source) == OP_SHA,
        "Reserved operator changed",
    )
    name = "_direct_reserved_9a9c311"
    _module(name, release / "direct_verl/__init__.py")
    old = importlib.import_module(name + ".dual_reserved")
    check(
        old.BASE == pw.BASE
        and old.ROOT == pw.ROOT
        and old.EXEC == PRIOR_EXEC
        and old.REV == PRIOR
        and old.pw.APPROVAL == pw.APPROVAL
        and old.DELAY == 1200,
        "Unexpected source controller",
    )
    old.pw.original = pw.original
    op = _module(name + "_operator", source)
    check(op.REV == OPERATOR and op.TRAIN == PRIOR and op.OP == OP_SHA, "Wrong signal operator")
    op.dr, op.HANDLE = old, old.handle
    old.handle = op.reconcile
    old.dual_retry.socket_exit._delete_time = op.delete_time
    return old


def certificate(a):
    return pw.EXEC / a / "optimized_dual.json"


def proof(a):
    rec = pw.authorized(a)
    pw.ve._check_dual_config(rec["config"], rec["optimized_config"])
    test = read(TEST_DIR / "accepted.json")
    check(
        sha(TEST_DIR / "accepted.json") == TEST_SHA
        and test["revision"] == TEST
        and test["id"] == "3294366.pbs1"
        and test["status"] == "PASS"
        and test["step"] == 56
        and test["sampler_match"]
        and sha(TEST_DIR / "result.json") == test["result_sha"]
        and rec["arm"] == a
        and rec["plan_sha"] == pw.ve.PLAN_SHA[a]
        and rec["root"] == str(pw.ROOT / a)
        and rec["optimized_config"]["config_digest"] != rec["dual_config"]["config_digest"],
        "Unbound optimized training path",
    )
    return dict(
        arm=a,
        identity=rec["identity"],
        revision=pw.REV,
        initial_step=FLOOR[a],
        initial_sampler=SAMPLER[a],
        previous=PRIOR,
        test_arm="a",
        test_sha=TEST_SHA,
        test_job=test["id"],
        execution_sha=sha(pw.EXEC / a / "execution.json"),
    )


def require(a):
    f = certificate(a)
    check(f.is_file() and f.resolve() == f and read(f) == proof(a), "Changed optimized route")
    return sha(f)


def handoff_slot(root, job, queue):
    a = root.name
    check(
        a in FLOOR
        and root == pw.ROOT / a
        and job["arm"] == a
        and job["queue"] == queue
        and job.get("dual_training") is True
        and queue in ("spot", "reserved"),
        "Foreign sibling",
    )
    if queue == "spot":
        check(
            job.get("optimized_dual") is True
            and job["revision"] == pw.REV
            and read(pw.EXEC / a / "spot.json")["job"] == job,
            "Wrong SPOT successor",
        )
        return pw.bound(a, job)
    check(
        job["revision"] == PRIOR and read(pw.BASE / a / "reserved.json")["job"] == job,
        "Unexpected Reserved source",
    )
    return legacy().pw.bound(a, job)


def verify_history(a, step):
    root = pw.ROOT / a
    plan = read(root / "plan.json")
    check(step >= FLOOR[a] and pw.ve.PLAN_SHA[a] == sha(root / "plan.json"), "Checkpoint regression")
    s = receipts.boundary(root, plan, step)["sampler"]
    if step == FLOOR[a]:
        check(s["sha256"] == SAMPLER[a], "Sampler changed")
    history = {}
    for i in range(0, FLOOR[a] + 1, 10):
        p = root / "validation" / f"step_{i}.json"
        row = read(p)
        check(
            row["status"] == "PASS"
            and row["step"] == i
            and row["identity"] == plan["identity"]
            and row["arm"] == "direct_" + a
            and row["split"] == "validation",
            "Validation changed",
        )
        history[str(i)] = sha(p)
    return dict(step=step, sampler=s["sha256"], cursor=s["cursor"], history=history)


def prepare(a, step):
    # Validate both requests against the exact same native state, with no write to either arm.
    f = pw.ROOT / a / "attempts" / ("0" * 32)
    old = legacy().pw.ve.request(PRIOR_EXEC / a, f, step, queue="reserved", dual_training=True)
    req = pw.ve.request(pw.EXEC / a, f, step, queue="spot", dual_training=True, optimized_dual=True)
    pw.ve.verify_request(req)
    diff = {
        "revision",
        "sources",
        "release",
        "execution",
        "execution_sha",
        "optimized_dual",
        "queue",
        "job_name",
    }
    check(
        {k: v for k, v in old.items() if k not in diff} == {k: v for k, v in req.items() if k not in diff}
        and pw.cw.allocation(req) == (2, 24),
        "Unexpected recipe change",
    )
    record = proof(a)
    if not certificate(a).exists():
        write(certificate(a), record)
    require(a)
    history = verify_history(a, step)
    f = pw.EXEC / a / "preserved_validation.json"
    if not f.exists():
        write(f, history["history"])
    check(read(f) == history["history"], "Prior validation differs")
    return history
