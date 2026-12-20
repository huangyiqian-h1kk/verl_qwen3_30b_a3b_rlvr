"""One frozen Direct scale for A/B, with separate GPU approval per layout."""
from datetime import datetime
from pathlib import Path

from d3_mopd.pbs import check, lock, read, sha, write
from d4_teachers.common import digest
from . import plan as recipe

# Revision and plan.sources() of the original diagnostic archive. Never infer
# either one from the currently running training code.
PROBE_RELEASES = {
    "fc2aebd0aa4d32594a36723f85323cc8f7ecd3f6":
        "5cbe74b3ef753b4dbe37a37a2dc98253a524556a1b8dc808f56fa70fb58214db",
}
LEGACY_SPOT_RELEASES = {
    "b6985b7bea2ca8cd9ea218180907aff19c3e4970":
        "347ac046b7bbe44627a9b8274db54585481e99be8765bf107a0f0418f205c563",
}
REPAIR = "repair_v1"
LAYOUTS = {"single_probe": 1, "probe": 2}
# Keys are the only permitted paths relative to the shared campaign. The
# layout name stays independent of which queue provided its GPU evidence.
SOURCES = {**{arm: arm for arm in LAYOUTS}, **{"spot/" + arm: arm for arm in LAYOUTS},
           REPAIR + "/single_probe": "single_probe", REPAIR + "/spot/single_probe": "single_probe"}
COMMON = ("manifest", "manifest_sha", "manifest_id", "peer_root", "upstream", "python", "verl_src")
FILE = "flex_calibration.json"


def _canonical(path):
    path = Path(path).absolute()
    check(path.resolve() == path, "Indirect Direct campaign path")
    return path


def _payload(record):
    return {k: record[k] for k in ("tau", "probe_result_sha")}


def _diagnostic(base, source):
    """Verify the exact release, CPU checks and native GPU receipt for a candidate."""
    from .control import _proof, _tau
    from .receipts import verify_pass

    check(source in SOURCES, "Unknown diagnostic source")
    arm = SOURCES[source]
    spot = Path(source).parent.name == "spot"
    repaired = source.startswith(REPAIR + "/")
    root = _canonical(base / source)
    state = read(root / "guardian" / "state.json")
    if not state or state["status"] != "DONE":
        return None
    plan = read(root / "plan.json")
    revision = plan["revision"]
    release = _canonical(plan["release"])
    if spot and not repaired and revision in LEGACY_SPOT_RELEASES:
        check(release == recipe.RELEASE.parent / revision
              and plan["sources"] == LEGACY_SPOT_RELEASES[revision],
              "Unapproved legacy SPOT diagnostic release")
    elif spot or repaired:
        check(plan["release"] == str(recipe.RELEASE) and release == recipe.RELEASE
              and revision == recipe.RELEASE.name and plan["sources"] == recipe.sources(),
              "Unapproved SPOT or repaired diagnostic release")
    else:
        check(revision in PROBE_RELEASES and plan["sources"] == PROBE_RELEASES[revision],
              "Unapproved Direct diagnostic release")
    check(release.name == revision and (release / "RELEASE_SHA").read_text().strip() == revision,
          "Diagnostic release marker mismatch")
    check(plan["arm"] == arm and plan["root"] == str(root) and plan["schema"] == recipe.schema(arm)
          and all(plan[k] == v for k, v in recipe.roots(root.parent, arm).items())
          and digest({k: v for k, v in plan.items() if k != "identity"}) == plan["identity"]
          and plan["tau"] is None and plan["probe_result_sha"] is None
          and plan["reserve_bytes"] == recipe.RESERVE[arm]
          and (root / "agent.yaml").read_text() == recipe.joint.AGENT, "Foreign diagnostic plan")
    manifest = read(plan["manifest"])
    check(plan["manifest_id"] == recipe.joint.MANIFEST_ID == manifest["identity"]
          and digest({k: v for k, v in manifest.items() if k != "identity"}) == manifest["identity"]
          and manifest["manifest_path"] == plan["manifest"] and sha(plan["manifest"]) == plan["manifest_sha"]
          and all(plan[k] == manifest[k] for k in ("python", "verl_src")), "Changed diagnostic inputs")
    cpu = read(root / "cpu_preflight.json")
    replay = cpu["replay"]
    check(cpu["status"] == cpu["reward"]["status"] == replay["status"] == "PASS"
          and cpu["identity"] == plan["identity"] and cpu["pins"] == recipe.pins(plan["verl_src"])
          and replay["sampler_identity"] == plan["sampler_identity"] and replay["arm"] == "probe"
          and (replay["steps"], replay["training_rows"], replay["validation_rows"]) == (2, 40000, 1024),
          "Unbound diagnostic CPU preflight")
    check(state["stage"] == "probe" and not state.get("job") and state["checkpoint"] == 0
          and state["identity"] == plan["identity"] and state["plan_sha"] == sha(root / "plan.json")
          and set(state["passed"]) == {"probe"}, "Incomplete Direct diagnostic")
    proof = state["passed"]["probe"]
    check(proof["start"] == proof["checkpoint"] == 0 and proof["limit"] == 2
          and _canonical(proof["folder"]).parent == root / "attempts", "Wrong diagnostic segment")
    result = _proof(root, plan, state["plan_sha"], "probe", proof)
    folder = Path(proof["folder"])
    request = read(folder / "request.json")
    check(request["nodes"] == LAYOUTS[arm] and result["start"] == 0, "Wrong diagnostic layout")
    if spot:
        grant = read(folder / "spot_grant.json")
        check(request["queue"] == "spot" and grant and grant["id"] == proof["job"]["id"]
              and grant["request_sha"] == proof["job"]["request_sha"]
              and not (folder / "revoked.json").exists() and not (folder / "spot_exit.json").exists(),
              "Missing or revoked SPOT diagnostic grant")
    verify_pass(request)
    record = dict(schema="direct-flex-calibration-v1", base=str(base), arm=arm,
                  revision=revision, plan_sha=state["plan_sha"], cpu_sha=sha(root / "cpu_preflight.json"),
                  terminal_sha=sha(folder / "terminal.json"), terminal_utc=proof["utc"],
                  job_id=proof["job"]["id"], tau=_tau(result), probe_result_sha=proof["result_sha"])
    if spot:
        record.update(schema="direct-flex-calibration-v2", source=source, queue="spot",
                      grant_sha=sha(folder / "spot_grant.json"))
    elif repaired:
        check(request["queue"] == "reserved", "Wrong repaired diagnostic queue")
        record.update(schema="direct-flex-calibration-v2", source=source, queue="reserved")
    check(datetime.fromisoformat(record["terminal_utc"]).tzinfo is not None, "Missing terminal timezone")
    return record, plan


def _frozen(base):
    path = base / FILE
    check(not path.is_symlink(), "Indirect Direct calibration")
    if not path.exists():
        return None
    saved = read(path)
    check(saved and saved["arm"] in LAYOUTS and saved["base"] == str(base), "Foreign Direct calibration")
    # v1 is already in use. Its arm is the exact relative source path.
    accepted = _diagnostic(base, saved.get("source", saved["arm"]))
    check(accepted and accepted[0] == saved, "Frozen Direct calibration evidence changed")
    return accepted


def _approved(base):
    candidates = [x for source in SOURCES if (x := _diagnostic(base, source))]
    for _, second in candidates[1:]:
        first = candidates[0][1]
        check(all(first[k] == second[k] for k in (*COMMON, "sampler_identity")),
              "Diagnostic layouts used different inputs")
    return candidates


def source_plan(base):
    """Return the verified plan that supplied the scale, never a later arrival."""
    selected = _frozen(_canonical(base))
    check(selected, "Missing frozen calibration")
    return selected[1]


def choose(base):
    """Atomically freeze the first approved scale, returning None while pending."""
    base = _canonical(base)
    with lock(base / "flex_calibration.lock", wait=True):
        saved = _frozen(base)
        if saved:
            return _payload(saved[0])
        check(not any((base / a / "plan.json").exists() for a in ("a", "b")),
              "Missing frozen calibration for existing training")
        approved = _approved(base)
        if not approved:
            return None
        record, _ = min(approved, key=lambda pair: datetime.fromisoformat(pair[0]["terminal_utc"]))
        write(base / FILE, record)
        return _payload(record)


def eligible(base):
    """Return the set of node counts with their own verified PASS."""
    base = _canonical(base)
    approved = _approved(base)
    path = base / FILE
    if path.exists() or path.is_symlink():
        check(not path.is_symlink() and read(path) in [r for r, _ in approved],
              "Missing or changed selected GPU evidence")
    return {LAYOUTS[r["arm"]] for r, _ in approved}


def binding(probe_root):
    """Legacy campaigns have no flex calibration and retain their original verifier."""
    root = _canonical(probe_root)
    check(root.name in LAYOUTS, "Expected a Direct diagnostic path")
    base = root.parent.parent if root.parent.name == "spot" else root.parent
    if base.name == REPAIR:
        check(root.name == "single_probe", "Unknown repaired layout")
        base = base.parent
    saved = _frozen(base)
    return _payload(saved[0]) if saved else None


def validate_training(plan):
    """Compare A/B inputs with the selected diagnostic across the release boundary."""
    root = _canonical(plan["root"])
    arm = plan["arm"]
    check(arm in ("a", "b") and root.name == arm and plan["schema"] == recipe.schema(arm)
          and all(plan[k] == v for k, v in recipe.roots(root.parent, arm).items()),
          "Foreign Direct training campaign")
    saved = _frozen(root.parent)
    check(saved, "Missing Direct flex calibration")
    record, probe = saved
    check(all(plan[k] == probe[k] for k in COMMON) and _payload(plan) == _payload(record),
          "Training inputs or scale differ from approved diagnostic")
    if "source" in record:
        # The old SPOT monitor can still finish its original two-node job.
        # Its pinned scale can initialize the current reviewed training code.
        check(plan["release"] == str(recipe.RELEASE) and plan["revision"] == recipe.RELEASE.name
              and plan["sources"] == recipe.sources(), "Unapproved Direct training release")
