"""Exercise three-node SPOT requests and supervision without PBS or GPUs."""
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, write
from direct_verl import campaign, control, control_worker as worker, plan
from direct_verl.control_supervisor import Supervisor
from test_control_direct import PBS


@pytest.fixture
def run(tmp_path):
    base = tmp_path.resolve() / "direct_three_spot_test"
    peer = base.parent / "peer" / "guardian"
    peer.mkdir(parents=True)
    (peer / "controller.lock").touch()
    client = PBS(base)
    client.enabled = ("spot", "reserved")
    common = dict(schema=worker.THREE_SCHEMA, release=str(worker.RELEASE), revision=worker.RELEASE.name,
                  sources="source", python=sys.executable, upstream="/upstream", verl_src="/verl",
                  manifest="/data", manifest_sha="input", peer_root=str(peer.parent), **plan.roots(base))

    def register(arm, **overrides):
        root = base / arm
        binding = (dict(tau=None, probe_result_sha=None) if arm == "probe"
                   else control.probe_binding(base / "probe"))
        values = dict(common, arm=arm, root=str(root), identity=arm, reserve_bytes=plan.RESERVE[arm], **binding)
        write(root / "plan.json", {**values, **overrides})
        runtime = Mock()
        runtime.latest.return_value = 0
        return control.Guardian(root, client, runtime)

    return SimpleNamespace(base=base, peer=peer, client=client, register=register, probe=register("probe"))


def submit(g, stage, start, limit):
    result = g.tick()
    assert result["admission"]["reason"] == "submitted", result
    state = g.load()
    req, job = g.request(state), state["job"]
    hours = 6 if stage == "probe" else 24
    assert (req["stage"], req["start"], req["limit"]) == (stage, start, limit)
    assert (req["queue"], req["nodes"], req["hours"]) == ("spot", 3, hours)
    assert Decimal(result["admission"]["spot"]["candidate_ceiling"]) == pbs.RATE * 3 * hours
    assert req["job_name"] == job["name"] == worker.THREE_NAMES[g.arm][stage]
    script = Path(req["folder"]) / "stage.pbs"
    text = script.read_text()
    subprocess.run(["bash", "-n", str(script)], check=True)
    assert "#PBS -q rt_HF\n" in text and "#PBS -l select=3\n" in text
    assert f"#PBS -l walltime={hours:02d}:00:00\n" in text and "RTYPE=" not in text
    assert "direct_verl.control worker" in text and "standby" not in text
    assert pbs.validate(job, g.client.jobs[job["id"]])["job_state"] == "Q"
    return req


def complete(g, req, *, blocked=False):
    job = g.load()["job"]
    folder = Path(job["folder"])
    g.client.jobs[job["id"]].update(job_state="F", Exit_status=0)
    write(folder / "owner.json", dict(id=job["id"], request_sha=job["request_sha"]))
    result = dict(identity=req["identity"], step=req["limit"], status="PASS")
    if g.arm == "probe":
        result.update(tau=1.25e-5)
    else:
        g.runtime.latest.return_value = req["limit"]
    write(folder / "result.json", result)
    write(folder / "outcome.json", dict(id=job["id"], rc=0, signals=[], result_sha=sha(folder / "result.json")))
    summary = g.tick()
    expected = "DONE" if req["stage"] in ("train", "probe") else "READY"
    assert summary["status"] == ("BLOCKED" if blocked else expected), summary
    g.runtime.verify_pass.assert_called_with(req)


def prime(run):
    req = submit(run.probe, "probe", 0, 2)
    complete(run.probe, req)
    return req


def test_three_joint_campaign_and_distinct_names(run):
    with pytest.raises(pbs.Unknown):
        run.register("a")
    prime(run)
    old = {v for stages in worker.NAMES.values() for v in stages.values()} | set(worker.SPOT_NAMES.values())
    names = [name for stages in worker.THREE_NAMES.values() for name in stages.values()]
    assert len(set(names)) == 7 and not old.intersection(names)
    assert all(n.startswith("0390_di_") and len(n) <= 15 for n in names)
    a, b = run.register("a"), run.register("b")
    assert b.tick()["admission"]["reason"] == "a_priority"
    for stage, start, end in (("qualify4", 0, 4), ("qualify8", 4, 8), ("train", 8, 200)):
        req_a = submit(a, stage, start, end)
        req_b = submit(b, stage, start, end)
        assert req_a["tau"] == req_b["tau"] == 1.25e-5
        assert req_a["probe_result_sha"] == req_b["probe_result_sha"]
        assert req_a["root"] != req_b["root"]
        complete(a, req_a)
        complete(b, req_b)
        a, b = (control.Guardian(g.root, g.client, g.runtime) for g in (a, b))
    assert len(run.client.calls) == 7
    assert a.load()["checkpoint"] == b.load()["checkpoint"] == 200
    assert Supervisor(a).tick()["status"] == "DONE"
    assert not (run.base / "flex_calibration.json").exists()


def test_three_probe_identity_handoff_supervises_both_arms(run, monkeypatch):
    controllers = {"probe": run.probe}
    started = []

    def preflight(argv, **kwargs):
        assert run.probe.load()["status"] == "DONE"
        assert "direct_verl.runtime" in argv and "prepare" in argv
        arm = Path(argv[argv.index("--root") + 1]).name
        controllers[arm] = run.register(arm)
        return SimpleNamespace(returncode=0)

    def advance(g, log):
        state = g.load()
        if state["status"] == "OPEN":
            complete(g, g.request(state))
        else:
            assert g.tick()["status"] == "OPEN"
            started.append((g.arm, state["stage"]))

    # The campaign loop is real. Simulate CPU preflight and individual
    # supervisor ticks, ending the test if the loop stalls.
    cycles = iter(range(12))
    monkeypatch.setattr(campaign, "Guardian", lambda root: controllers[root.name])
    monkeypatch.setattr(campaign.subprocess, "run", preflight)
    monkeypatch.setattr(campaign, "spawn", advance)
    monkeypatch.setattr(campaign.time, "sleep", lambda _: next(cycles))
    campaign.run(run.base, run.probe.plan["identity"])
    assert started == [("probe", "probe")] + [
        (arm, stage) for stage in ("qualify4", "qualify8", "train") for arm in ("a", "b")]
    summary = read(run.base / "campaign.json")
    assert summary["status"] == "DONE" and summary["stages"] == dict.fromkeys(controllers, "DONE")


def test_three_binding_and_script_reject_foreign_allocations(run):
    req = prime(run)
    for edit in (dict(schema="direct-verl-flex-r1-v2"), dict(queue="reserved"), dict(nodes=2),
                 dict(nodes=4), dict(hours=24), dict(flex=True), dict(preflight_race=True),
                 dict(job_name=worker.SPOT_NAMES["probe"]), dict(start=1), dict(limit=8),
                 dict(folder=str(run.base / "a" / "attempts/x")), dict(root="/other/probe")):
        with pytest.raises(pbs.Unknown):
            worker.render({**req, **edit})
    with pytest.raises(pbs.Unknown):
        run.register("a", sources="other")
    with pytest.raises(pbs.Unknown):
        run.register("b", schema="direct-verl-flex-r1-v2")
    with pytest.raises(pbs.Unknown):
        campaign.flexible(run.base)
    write(run.base / "flex_calibration.json", {})
    with pytest.raises(pbs.Unknown):
        control.probe_binding(run.probe.root)


def test_three_points_peer_and_queue_admission(run):
    g, c = run.probe, run.client
    c.enabled = ("reserved",)
    assert g.tick()["admission"]["reason"] == "queues_unavailable"
    c.enabled = ("spot", "reserved")
    c.jobs["410.pbs1"] = dict(job_state="R", Job_Name="another", queue=pbs.QUEUES["spot"],
                              Resource_List=dict(nodect=4, walltime="02:00:00"))
    c.spent = pbs.POINT_LIMIT - pbs.RATE * (3*6 + 4*2) + 1
    admission = g.tick()["admission"]
    assert admission["choices"] == {"spot": "points"} and not c.calls
    c.spent -= 1
    c.group = pbs.RATE * (3*6 + 4*2) - 1
    assert g.tick()["admission"]["choices"] == {"spot": "points"}
    c.group += 1
    reserve = plan.RESERVE["probe"]
    peer = run.peer / "tasks/other.json"
    item = dict(folder="/other")
    write(peer, dict(spec=dict(reserve_bytes=reserve), jobs={"spot": item}))
    assert g.tick()["admission"]["reason"] == "peer_submission_unresolved"
    item["id"] = "410.pbs1"
    write(peer, dict(spec=dict(reserve_bytes=reserve), jobs={"spot": item}))
    c.headroom = 2 * reserve - 1
    assert g.tick()["admission"]["reason"] == "storage_reserve"
    c.headroom += 1
    submit(g, "probe", 0, 2)


def test_three_ambiguous_qsub_and_external_resume(run):
    prime(run)
    a = run.register("a")
    run.client.ambiguous = True
    assert "timeout" in a.tick()["error"]
    assert a.tick()["status"] == "OPEN" and len(run.client.calls) == 2
    job = a.load()["job"]
    run.client.ambiguous = False
    run.client.jobs[job["id"]].update(job_state="F", Exit_status=-29, comment="exceeded resource walltime")
    a.runtime.latest.return_value = 4
    assert a.tick()["status"] == "READY"
    state = a.load()
    state.pop("retry_after")
    a.save(state)
    with pbs.lock(a.directory / "writer.lock"):
        assert a.tick()["admission"]["reason"] == "writer_lock_held"
    complete(a, submit(a, "qualify4", 4, 4))
    req = submit(a, "qualify8", 4, 8)
    a.runtime.verify_pass.side_effect = RuntimeError("missing native save")
    job = a.load()["job"]
    complete(a, req, blocked=True)
    assert a.load()["status"] == "BLOCKED"
    assert read(Path(job["folder"]) / "terminal.json")["reason"] == "INVALID_EVIDENCE"


def test_three_single_submission_worker_binding(run, monkeypatch):
    req = submit(run.probe, "probe", 0, 2)
    folder = Path(req["folder"])
    job = run.probe.load()["job"]
    nodefile = folder / "nodefile"
    write(nodefile, "h1\nh2\nh2\nh3\n")
    for key, val in dict(PBS_JOBID=job["id"], PBS_JOBNAME=job["name"], PBS_QUEUE="rt_HF",
                         PBS_NODEFILE=str(nodefile), PBS_O_LOGNAME=pbs.ACCOUNT).items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(worker.pwd, "getpwuid", lambda _: SimpleNamespace(pw_name=pbs.ACCOUNT))
    monkeypatch.setattr(worker.socket, "gethostname", lambda: "h1.example")

    def no_mpi(path, request, lease, client):
        assert pbs.active(run.probe.directory / "writer.lock")
        assert path == folder and request == req
        assert read(path / "owner.json")["id"] == job["id"]
        assert (path / "hosts").read_text() == "h1\nh2\nh3\n"
        assert not (path / "spot_grant.json").exists()
        return 0

    monkeypatch.setattr(worker, "run_mpi", no_mpi)
    assert worker.worker(run.probe, folder) == 0
    with pytest.raises(pbs.Unknown):
        worker.worker(run.probe, folder)
