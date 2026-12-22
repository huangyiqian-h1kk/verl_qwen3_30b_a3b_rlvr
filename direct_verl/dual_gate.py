"""Direct A admission. No code here submits a job or writes a checkpoint."""

from d3_mopd.pbs import check, nodes_for, read, sha, write, lock
from . import priority_worker as pw, val_execution as ve

TEST_REV = "01bbe33a805f3f210cf4936121a67876e64b9b4a"
TEST_JOB = "3275991.pbs1"
REQUEST = "bb2ce7d9cd99203358929d95ef02b58dd502c33b05e9514771011b0a289ba3bf"
SNAPSHOT = "b077ace52a92c7833b24aa76c8a84b3b44d13d94bee264f9e8f619008639200d"
SAMPLER = "f196ecb094675d4b8b26d5b2d418c651361ab4fbca0a6a7abc73a1926a4250b5"
ORDER = "080d13499e1d5016ad268b489633fb5c30cb4d16fc024d36054e115c0eaccb1f"


def test_dir():
    return pw.FOLDER / "diagnostics" / ("dual_recovery_" + TEST_REV) / "a" / "attempts" / ("restore_" + TEST_REV[:12])


def certificate():
    return pw.EXEC / "a" / "dual_admission.json"


def job_info():
    folder = test_dir()
    ledger = read(pw.FOLDER / "diagnostics/direct_a55_recovery.json")
    job = ledger["job"]
    check(folder.resolve(strict=True) == folder and job["revision"] == TEST_REV
          and job["queue"] == "spot" and job["name"] == "0390_di_a2test"
          and job["folder"] == str(folder) and job["request_sha"] == REQUEST == sha(folder / "request.json")
          and sha(folder.parents[1] / "dual_snapshot.json") == SNAPSHOT
          and job["script_sha"] == sha(folder / "stage.pbs")
          and read(folder / "intent.json")["job"] == job
          and read(folder / "submitted.json")["id"] == TEST_JOB, "Different recovery attempt")
    return dict(job, id=TEST_JOB)


def terminal(row):
    check(row.get("job_state") == "F" and str(row.get("Exit_status")) == "0"
          and nodes_for(row) == 2, "Two-node A55 test has not exited successfully")


def acceptance(folder):
    accepted = read(folder / "accepted.json") or {}
    check(accepted.get("id") == TEST_JOB and accepted.get("status") == "PASS"
          and accepted.get("revision") == TEST_REV and accepted.get("step") == 56
          and accepted.get("sampler_match") is True and accepted.get("result_sha") == sha(folder / "result.json")
          and not (folder / "worker_error.json").exists(), "Missing A55 test acceptance")
    return sha(folder / "accepted.json")


def qualify(client):
    """Re-evaluate the test from private receipts after PBS has settled, before enabling any slot."""
    job = job_info()
    row = client.observe(job)
    terminal(row)
    f = test_dir()
    proof = acceptance(f)
    req = read(f / "request.json")
    meta = pw.authorized("a")
    ve._check_dual_config(meta["config"], meta["dual_config"])
    check(req["identity"] == job["identity"] == meta["identity"]
          and req["sampler_identity"] == meta["sampler_identity"] and req["tau"] == meta["tau"]
          and req["arm"] == "a" and req["dual_recovery"] is True and req["start"] == 55
          and req["limit"] == 56 and req["nodes"] == 2 and req["queue"] == "spot"
          and req["folder"] == str(f) and req["root"] == str(f.parents[1]), "Recovery lineage mismatch")
    obs = read(f / "update_56.json")["curriculum"]
    check(read(f / "curriculum_resume.json")["sampler"] == SAMPLER
          and obs["ordered_ids"] == ORDER and obs["counts"] == {
              "math": 348, "if": 618, "conversational_pivot": 511, "logic_algorithmic": 571},
          "A56 order or controller state differs from the CPU replay")
    # Reverify against the *test* source tree, never relabel an old receipt.
    import importlib.util
    import importlib
    import sys
    name = "_a55_qualified_recovery"
    path = pw.cw.RELEASE.parent / TEST_REV
    spec = importlib.util.spec_from_file_location(name, path / "direct_verl/__init__.py")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    trial = importlib.import_module(name + ".dual_recovery")
    check(trial.inputs()[1] == req, "Diagnostic source has changed")
    trial.receipts.verify_pass(req)
    record = dict(revision=pw.REV, job=job, accepted_sha=proof,
                  pbs=dict(job_state=row["job_state"], Exit_status=row["Exit_status"],
                           Resource_List={"nodect": nodes_for(row)}),
                  execution_sha=sha(pw.EXEC / "a/execution.json"))
    dest = certificate()
    with lock(dest.parent / "dual_admission.lock"):
        if not dest.exists():
            write(dest, record)
        return require()


def require():
    path = certificate()
    record = read(path) or {}
    check(record.get("revision") == pw.REV and record.get("job") == job_info()
          and record.get("execution_sha") == sha(pw.EXEC / "a/execution.json")
          and record.get("accepted_sha") == acceptance(test_dir()), "Two-node training has no matching GPU acceptance")
    terminal(record["pbs"])
    return sha(path)


def rearm(client):
    """Consume precisely the earlier no-progress pause, only once, under watch.lock."""
    from .priority_control import latest
    gate = require()
    path = pw.BASE / "a/reserved.json"
    prev = read(path)
    if ((prev or {}).get("last") or {}).get("id") != "3275638.pbs1" or prev.get("status") != "PAUSED":
        return
    check(prev.get("consecutive") == 4 and not prev.get("job")
          and prev["last"]["reason"] == "EXTERNAL_ROOT" and prev["last"]["checkpoint"] == 55,
          "Unexpected A pause")
    spot = read(pw.BASE / "a/state.json") or {}
    if spot.get("status") != "STANDBY" or not spot.get("job"):
        return
    job = spot["job"]
    folder = pw.bound("a", job)
    if ((folder / "grant.json").exists()
            or (folder / "training_binding.json").exists() or client.observe(job)["job_state"] != "Q"):
        return
    root = pw.ROOT / "a"
    with lock(root / "guardian/writer.lock"), lock(root / "writer.lock"):
        check(latest("a") >= 55 and read(path) == prev and read(pw.BASE / "a/state.json") == spot
              and not (folder / "grant.json").exists(), "A changed while reopening Reserved")
        archive = pw.EXEC / "a/paused_three_node.json"
        if not archive.exists():
            write(archive, prev)
        check(read(archive) == prev, "Previous A pause changed")
        write(path, dict(status="PENDING", consecutive=0, last=prev["last"], qualification_sha=gate))
