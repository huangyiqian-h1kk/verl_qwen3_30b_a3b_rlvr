"""Continue a winning original SPOT trajectory when the other arm migrated.

The old guardian waits forever for a retired sibling's original PBS ID. At a
job-free boundary, let the old guardian and supervisor exit normally. Each new
guardian tick then runs a single tick in the old interpreter and release.
The only admission change is to account for the sibling's replacement.
"""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

# When run as a script with -I, import only the original release from cwd.
if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from d3_mopd import pbs
from d3_mopd.pbs import check, event, lock, read, sha, stamp, write

MARKER = "spot_continuation.json"


def _exclusive_link(marker, target):
    if not target.exists():
        os.link(marker, target)
    check(not target.is_symlink() and target.samefile(marker), "Existing operator halt")


def _sync(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _boundary(g, root, contract):
    """Serialize the initial STOP against both old and new admission paths."""
    directory = root / "guardian"
    marker = directory / MARKER
    stop = root / "STOP"
    supervisor = root / "SUPERVISOR_STOP"
    peer_lock = g.peer / "controller.lock"
    check(peer_lock.is_file(), "Missing admission lock")
    with lock(peer_lock):
        if marker.is_file():
            check(not marker.is_symlink() and read(marker)["contract"] == contract,
                  "Changed continuation binding")
            if (directory / "spot_takeover.json").is_file():
                check(supervisor.is_file() and not supervisor.is_symlink() and supervisor.samefile(marker),
                      "Lost original supervisor fence")
                # A child launched just before the fence could acquire run.lock
                # late. Re-issue our STOP only at another job-free boundary.
                if not pbs.active(directory / "run.lock"):
                    return True
        if not marker.exists():
            check(not any(p.exists() for p in (stop, supervisor)), "Original operator halt")
        check(not g.stopped() and not (root.parent / "STOP").exists()
              and not (directory / "SUPERVISOR_STOP").exists(), "Operator halt")
        state = read(directory / "state.json")
        check(state["plan_sha"] == contract["old_plan_sha"] and state["identity"] == contract["identity"],
              "Unknown original state")
        if (state["status"] != "READY" or state.get("job") or state.get("slots")
                or pbs.active(directory / "writer.lock") or pbs.active(root / "writer.lock")):
            return False
        if not marker.exists():
            write(marker, dict(contract=contract, checkpoint=state["checkpoint"],
                               stage=state["stage"], **stamp()))
            event(g.log, "ORIGINAL_SPOT_TAKEOVER", marker=str(marker), checkpoint=state["checkpoint"])
        _exclusive_link(marker, supervisor)
        _exclusive_link(marker, stop)
        _sync(root)
    return True


def _check_contract(root, digest):
    """Used in the original interpreter, including immediately before admission."""
    marker = root / "guardian" / MARKER
    check(sha(marker) == digest and not marker.is_symlink(), "Original takeover marker drift")
    c = read(marker)["contract"]
    current = Path(c["current"])
    sibling = current.parent / ("b" if root.name == "a" else "a")
    peer = root.parent / sibling.name
    proof = sibling / "guardian/legacy_retired.json"
    check(current.name == root.name and current.parents[1] == root.parents[1]
          and sha(root / "plan.json") == c["old_plan_sha"]
          and sha(current / "plan.json") == c["current_plan_sha"]
          and not any(p.exists() for p in (root.parent / "STOP", root / "guardian/SUPERVISOR_STOP",
                                            current / "STOP", current.parent / "STOP",
                                            current / "SUPERVISOR_STOP", current / "guardian/SUPERVISOR_STOP"))
          and (root / "SUPERVISOR_STOP").samefile(marker) and not (root / "SUPERVISOR_STOP").is_symlink(),
          "Controller no longer owns original continuation")
    winner = read(current / "guardian/state.json")
    check(winner.get("legacy_won") is True and not winner.get("job") and not winner.get("slots")
          and winner["checkpoint"] == 0 and winner["plan_sha"] == c["current_plan_sha"]
          and winner["status"] == "READY", "Original trajectory has an active replacement")
    check(sha(proof) == c["sibling_proof_sha"] and sha(peer / "STOP") == read(proof)["stop_sha"]
          and not pbs.active(peer / "guardian/writer.lock") and not pbs.active(peer / "writer.lock")
          and not (Path(read(proof)["binding"]["job"]["folder"]) / "owner.json").exists(),
          "Retired sibling changed")
    return sibling


def _other_usage(root, digest, live):
    sibling = _check_contract(root, digest)
    proof = read(sibling / "guardian/legacy_retired.json")
    job = proof["binding"]["job"]
    check(job["id"] not in live or live[job["id"]]["job_state"] in pbs.TERMINAL,
          "Retired prior SPOT still active")
    state = read(sibling / "guardian/state.json")
    plan = read(sibling / "plan.json")
    check(state and state["plan_sha"] == sha(sibling / "plan.json")
          and state["identity"] == plan["identity"] == proof["binding"]["destination"]
          and plan["root"] == str(sibling), "Unbound replacement sibling")
    for candidate in [*state.get("slots", {}).values(), state.get("job")]:
        if not candidate:
            continue
        if candidate.get("id") not in live:
            return 0, "sibling_submission_unresolved"
        pbs.validate(candidate, live[candidate["id"]])
    reserve = plan["reserve_bytes"]
    if any(row["Job_Name"] == "0390_di_pack2" for row in live.values()):
        from direct_verl.plan import RESERVE
        reserve += RESERVE["probe"]
    return reserve, None


def _tick(root, digest):
    """Run under both original process leases, never alongside an old guardian."""
    from direct_verl.control import Guardian

    class ContinueSpot(Guardian):
        def sibling(self, live):
            return _other_usage(self.root, digest, live)

    directory = root / "guardian"
    with lock(directory / "supervisor.lock"), lock(directory / "run.lock"):
        _check_contract(root, digest)
        controller = ContinueSpot(root)
        state = controller.load()
        marker = directory / MARKER
        receipt = directory / "spot_takeover.json"
        stop = root / "STOP"
        if not receipt.is_file():
            record = read(marker)
            check(state["status"] == "READY" and not state.get("job") and not controller.writing()
                  and (state["stage"], state["checkpoint"]) == (record["stage"], record["checkpoint"])
                  and stop.samefile(marker) and not stop.is_symlink(), "Original handover boundary changed")
            write(receipt, dict(marker_sha=digest, **stamp()))
        check(read(receipt)["marker_sha"] == digest, "Changed original takeover receipt")
        if stop.exists():
            check(not stop.is_symlink() and stop.samefile(marker) and sha(marker) == digest,
                  "Operator STOP must remain")
            stop.unlink()
            _sync(root)
        return controller.tick()


def advance(g, s):
    """Caller drains the losing candidates before attempting a handover."""
    from . import three_legacy as legacy

    check(s.get("legacy_won") is True and not s.get("job") and s["checkpoint"] == 0
          and s["status"] == "READY" and not g.stopped(), "Unbound legacy winner")
    if s.get("slots"):
        return dict(reason="draining_original_spot_candidates")
    old, _, token = legacy._bound(g)
    state = legacy._state(old, token)
    info = dict(reason="original_spot_running", original_status=state["status"],
                original_stage=state["stage"], original_checkpoint=state["checkpoint"],
                original_job_id=(state.get("job") or {}).get("id"))
    marker = old / "guardian" / MARKER
    if state["status"] in ("DONE", "BLOCKED") or (state["status"] != "READY" and not marker.exists()):
        return info
    other = g.root.parent / ("b" if g.root.name == "a" else "a")
    proof = other / "guardian/legacy_retired.json"
    if not proof.is_file() and not marker.exists():
        return info
    legacy.assert_retired(SimpleNamespace(root=other, plan=read(other / "plan.json")))
    g.verify()
    contract = dict(current=str(g.root), current_plan_sha=g.plan_sha, old_plan_sha=token["plan_sha"],
                    identity=token["identity"], sibling_proof_sha=sha(proof))
    if not _boundary(g, old, contract):
        return info
    if any(pbs.active(old / "guardian" / name) for name in ("run.lock", "supervisor.lock")):
        return dict(info, reason="waiting_for_original_guardian_exit")
    plan = read(old / "plan.json")
    release = Path(plan["release"])
    check(sha(old / "plan.json") == token["plan_sha"] and plan["python"] == g.plan["python"]
          and release == Path(g.plan["release"]).parent / legacy.binding.SOURCE
          and release.resolve() == release, "Changed original execution paths")
    argv = [plan["python"], "-B", "-I", str(Path(__file__).resolve()), str(old), sha(marker)]
    event(g.log, "ORIGINAL_SPOT_TICK_START", argv=argv, cwd=str(release), revision=plan["revision"])
    try:
        result = subprocess.run(argv, cwd=release, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=480)
    except Exception as exc:
        event(g.log, "ORIGINAL_SPOT_TICK_ERROR", argv=argv, error=repr(exc))
        raise
    event(g.log, "ORIGINAL_SPOT_TICK_END", argv=argv, rc=result.returncode, stderr=result.stderr[-1500:])
    check(result.returncode == 0, "Original SPOT tick failed, see controller log")
    return dict(info, reason="original_spot_continuation", tick=read(old / "guardian/heartbeat.json"))


if __name__ == "__main__":
    os.umask(0o077)
    target = Path(sys.argv[1])
    origin = read(target / "plan.json")
    check(target.name in ("a", "b") and target.resolve() == target
          and target.parent.name == "direct_three_spot_" + Path.cwd().name
          and Path.cwd() == Path(origin["release"]) and sys.executable == origin["python"],
          "Wrong original interpreter path")
    _tick(target, sys.argv[2])
