"""Direct A admission. No code here submits a job or writes a checkpoint."""

from d3_mopd.pbs import check, nodes_for, read, sha, write, lock
from . import priority_worker as pw, val_execution as ve

TEST_REV = "01bbe33a805f3f210cf4936121a67876e64b9b4a"
TEST_JOB = "3275991.pbs1"
REQUEST = "bb2ce7d9cd99203358929d95ef02b58dd502c33b05e9514771011b0a289ba3bf"
SNAPSHOT = "b077ace52a92c7833b24aa76c8a84b3b44d13d94bee264f9e8f619008639200d"
RESERVED_REV = "3b0a65a5b09ff755909aa1166e88b4a3e191688a"
RESERVED_JOB = "3276173.pbs1"
RESERVED_REQUEST = "a78022f149654577d0c357de7b23838ad8c39786ecbd389f280051266fceada0"
RESERVED_SNAPSHOT = "fb49661eb3edc7ea1242a2cd50d8178eb2dd684afeaa730bf5eb2401eea74344"
SAMPLER = "f196ecb094675d4b8b26d5b2d418c651361ab4fbca0a6a7abc73a1926a4250b5"
ORDER = "080d13499e1d5016ad268b489633fb5c30cb4d16fc024d36054e115c0eaccb1f"


def test_dir(reserved=False):
    check(type(reserved) is bool, "Unknown A55 test selector")
    rev = RESERVED_REV if reserved else TEST_REV
    return pw.FOLDER / "diagnostics" / ("dual_recovery_" + rev) / "a" / "attempts" / ("restore_" + rev[:12])


def certificate():
    return pw.EXEC / "a" / "dual_admission.json"


def job_info(reserved=False):
    folder = test_dir(reserved)
    if reserved:
        revision, jid, request, snapshot = RESERVED_REV, RESERVED_JOB, RESERVED_REQUEST, RESERVED_SNAPSHOT
        queue, name, source = "reserved", "0390_di_a2tr", "direct_a55_reserved.json"
    else:
        revision, jid, request, snapshot = TEST_REV, TEST_JOB, REQUEST, SNAPSHOT
        queue, name, source = "spot", "0390_di_a2test", "direct_a55_recovery.json"
    ledger = read(pw.FOLDER / "diagnostics" / source)
    check(ledger and ledger.get("job"), "Missing A55 diagnostic ledger")
    job = ledger["job"]
    check(folder.resolve(strict=True) == folder and job["revision"] == revision
          and job["queue"] == queue and job["name"] == name
          and job["folder"] == str(folder) and job["request_sha"] == request == sha(folder / "request.json")
          and sha(folder.parents[1] / "dual_snapshot.json") == snapshot
          and job["script_sha"] == sha(folder / "stage.pbs")
          and read(folder / "intent.json")["job"] == job
          and read(folder / "submitted.json")["id"] == jid, "Different recovery attempt")
    return dict(job, id=jid)


def terminal(row):
    check(row.get("job_state") == "F" and str(row.get("Exit_status")) == "0"
          and nodes_for(row) == 2, "Two-node A55 test has not exited successfully")


def acceptance(folder, reserved=False):
    accepted = read(folder / "accepted.json") or {}
    check(accepted.get("id") == (RESERVED_JOB if reserved else TEST_JOB) and accepted.get("status") == "PASS"
          and accepted.get("revision") == (RESERVED_REV if reserved else TEST_REV) and accepted.get("step") == 56
          and accepted.get("sampler_match") is True and accepted.get("result_sha") == sha(folder / "result.json")
          and not (folder / "worker_error.json").exists(), "Missing A55 test acceptance")
    return sha(folder / "accepted.json")


def qualify(client, reserved=False):
    """Re-evaluate the test from private receipts after PBS has settled, before enabling any slot."""
    job = job_info(reserved)
    row = client.observe(job)
    terminal(row)
    f = test_dir(reserved)
    proof = acceptance(f, reserved)
    req = read(f / "request.json")
    meta = pw.authorized("a")
    ve._check_dual_config(meta["config"], meta["dual_config"])
    check(req["identity"] == job["identity"] == meta["identity"]
          and req["sampler_identity"] == meta["sampler_identity"] and req["tau"] == meta["tau"]
          and req["arm"] == "a" and req["dual_recovery"] is True and req["start"] == 55
          and req["limit"] == 56 and req["nodes"] == 2 and req["queue"] == job["queue"]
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
    name = "_a55_qualified_reserved" if reserved else "_a55_qualified_recovery"
    path = pw.cw.RELEASE.parent / job["revision"]
    spec = importlib.util.spec_from_file_location(name, path / "direct_verl/__init__.py")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[name] = pkg
    spec.loader.exec_module(pkg)
    trial = importlib.import_module(name + ".dual_recovery")
    source_job, source_req = trial.inputs()
    check(dict(source_job, id=job["id"]) == job and source_req == req, "Diagnostic source has changed")
    trial.receipts.verify_pass(req)
    record = dict(revision=pw.REV, job=job, accepted_sha=proof,
                  pbs=dict(job_state=row["job_state"], Exit_status=row["Exit_status"],
                           Resource_List={"nodect": nodes_for(row)}),
                  execution_sha=sha(pw.EXEC / "a/execution.json"))
    dest = certificate()
    with lock(dest.parent / "dual_admission.lock"):
        if not dest.exists():
            write(dest, record)
        else:
            check(read(dest).get("job") == job, "Admission already pinned to another A55 test")
        return require()


def require():
    path = certificate()
    record = read(path) or {}
    job = record.get("job") or {}
    check(job.get("id") in (TEST_JOB, RESERVED_JOB), "Unknown A55 diagnostic job")
    reserved = job["id"] == RESERVED_JOB
    check(record.get("revision") == pw.REV and job == job_info(reserved)
          and record.get("execution_sha") == sha(pw.EXEC / "a/execution.json")
          and record.get("accepted_sha") == acceptance(test_dir(reserved), reserved),
          "Two-node training has no matching GPU acceptance")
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
