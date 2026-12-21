"""Exercise fast-validation succession with local locks and fake PBS, never real MPI."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, stamp, write
from direct_verl import val_continue as vc
from test_control_direct import PBS


class StandbyPBS(PBS):
    enabled = ("spot",)

    def register(self, job, status):
        self.jobs[job["id"]] = dict(
            Job_Owner=pbs.ACCOUNT + "@login1", Job_Name=job["name"], queue=pbs.QUEUES["spot"],
            Submit_arguments=str(Path(job["folder"]) / "stage.pbs"), job_state=status,
            Resource_List=dict(nodect=3, walltime="24:00:00"))

    def command(self, args, timeout=None):
        self.calls.append(args)
        if args[0] == "qdel":
            assert args[1] in vc.OLD.values()
            return ""
        assert args[0] == "qsub"
        folder = Path(args[1]).parent
        # Submission deliberately does not pin a training step.
        assert not (folder / "request.json").exists()
        if self.reject:
            raise pbs.Rejected("queue disabled")
        job = read(folder / "intent.json")["job"]
        jid = f"{100 + len(self.calls)}.pbs1"
        self.register(dict(job, id=jid), "Q")
        if self.ambiguous:
            raise pbs.Unknown("lost qsub response")
        return jid


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setattr(vc.cw, "RELEASE", home / "releases" / ("c" * 40))
    base, old, race, replay = vc.paths()
    peer = home / "peer"
    write(peer / "guardian/controller.lock", "")
    client = StandbyPBS(base)
    steps = dict(a=20, b=25)
    monkeypatch.setattr(vc.receipts, "latest", lambda root, req: steps[root.name])

    # Omit the actual dataset and framework checks, covered by test_val_execution.
    def request(execution, folder, start):
        root = old / execution.name
        binding = dict(execution=str(execution), revision=vc.cw.RELEASE.name, release=str(vc.cw.RELEASE),
                       sources="fast", plan_sha=sha(root / "plan.json"))
        return vc.val_execution._build(read(root / "plan.json"), binding, folder, start)

    monkeypatch.setattr(vc.val_execution, "request", request)
    locks = {}
    for a, jid in vc.OLD.items():
        root = old / a
        write(base / a / "execution.json", dict(arm=a, status="PASS"))
        write(race / a / "guardian/state.json", dict(legacy_won=True))
        write(root / "plan.json", dict(arm=a, schema=vc.cw.THREE_SCHEMA, root=str(root), identity=a,
              peer_root=str(peer), reserve_bytes=2 * 10**12))
        folder = root / "attempts" / ("1" * 32)
        name = vc.cw.THREE_NAMES[a]["train"]
        req = dict(arm=a, stage="train", job_name=name, queue="spot", nodes=3, start=8, limit=200,
                   identity=a, revision=vc.SOURCE, plan_sha=sha(root / "plan.json"),
                   root=str(root), folder=str(folder))
        write(folder / "stage.pbs", "original")
        write(folder / "submitted.json", dict(id=jid))
        write(folder / "request.json", req)
        job = dict(id=jid, queue="spot", name=name, folder=str(folder),
                   script_sha=sha(folder / "stage.pbs"), request_sha=sha(folder / "request.json"))
        write(folder / "owner.json", dict(id=jid, request_sha=job["request_sha"], **vc.cw.process()))
        write(folder / "result.json", dict(identity=a, status="RUNNING"))
        write(root / "guardian/state.json", dict(job=job, status="OPEN", stage="train", checkpoint=8,
              identity=a, plan_sha=req["plan_sha"], passed=dict(qualify4={}, qualify8={})))
        client.register(job, "R")
        locks[a] = ExitStack()
        for p in ("writer.lock", "guardian/writer.lock"):
            locks[a].enter_context(pbs.lock(root / p))

    owner = dict(id=vc.JOB, folder=str(replay), name="0390_replay", queue="spot")
    write(replay / "owner.json", owner)
    client.register(owner, "F")
    client.jobs[vc.JOB].update(Exit_status=0)
    write(replay / "paired.json", dict(job=vc.JOB, original_job=vc.OLD["a"], n=1024, step=10,
          order_equal=True, overall=dict(score_changed_same_output=0), speedup=3.0))
    digest = sha(replay / "paired.json")
    write(replay / "result.json", dict(status="PASS", revision=vc.REPLAY, step=10,
          optimizer_steps=0, scheduler_steps=0, paired_sha=digest))
    write(replay / "outcome.json", dict(rc=0))

    def tick(a="a"):
        state = vc.tick(base / a, client)
        write(base / a / "state.json", state)
        return state

    def ready(state):
        job = state["job"]
        client.jobs[job["id"]].update(job_state="R")
        write(Path(job["folder"]) / "standby.json", dict(id=job["id"], **stamp()))

    def grant(a="a"):
        state = tick(a)
        ready(state)
        client.jobs[vc.OLD[a]].update(job_state="F", Exit_status=-29, comment="exceeded resource walltime")
        assert tick(a)["waiting"]["reason"] == "source_writer_releasing"
        locks[a].close()
        state = tick(a)
        assert state["status"] == "GRANTED"
        return state

    try:
        yield SimpleNamespace(**locals())
    finally:
        for lease in locks.values():
            lease.close()


def test_approve_once_and_recheck_reviewed_evidence(campaign):
    c = campaign
    with pytest.raises(pbs.Unknown):
        vc.approve("unreviewed", c.client)
    assert not (c.base / "admission.json").exists()
    vc.approve(c.digest, c.client)
    receipt = sha(c.base / "admission.json")
    with pytest.raises(pbs.Unknown):
        vc.approve(c.digest, c.client)
    assert sha(c.base / "admission.json") == receipt
    write(c.replay / "paired.json", {})
    with pytest.raises(pbs.Unknown):
        c.tick()
    assert not c.client.calls


def test_ambiguous_submit_and_early_start_do_not_interrupt_formal(campaign):
    c = campaign
    vc.approve(c.digest, c.client)
    before = {p: sha(p) for p in c.old.rglob("*") if p.is_file()}
    c.client.ambiguous = True
    with pytest.raises(pbs.Unknown, match="lost qsub"):
        c.tick()
    state = c.tick()
    job, folder = state["job"], Path(state["folder"])
    script = (folder / "stage.pbs").read_text()
    assert "#PBS -l select=3" in script and "#PBS -q rt_HF" in script
    assert read(folder / "submitted.json")["recovered"]
    assert c.tick()["pbs"] == "Q"
    c.client.jobs[job["id"]]["job_state"] = "R"
    assert c.tick()["waiting"] == "standby boot"
    assert c.client.calls == [["qsub", str(folder / "stage.pbs")]]
    assert not any((p / "STOP").exists() for p in (c.old, c.race, c.old / "a", c.old / "b"))
    assert not (folder / "request.json").exists() and not (folder / "grant.json").exists()
    assert before == {p: sha(p) for p in before}
    assert all(p.is_relative_to(folder) for p in c.old.rglob("*") if p.is_file() and p not in before)


def test_wait_for_budget_then_arm_specific_launch(campaign):
    c = campaign
    vc.approve(c.digest, c.client)
    cost = 3 * 24 * pbs.RATE
    c.client.spent = pbs.POINT_LIMIT - cost
    c.client.headroom = 100
    assert c.tick()["waiting"] == "points or storage" and not c.client.calls
    c.client.headroom = 10**13
    assert c.tick()["status"] == "STANDBY"
    assert c.tick("b")["waiting"] == "points or storage"
    c.client.spent -= cost
    assert c.tick("b")["job"]["name"] == vc.cw.THREE_NAMES["b"]["train"]
    assert len(c.client.calls) == 2


def test_explicit_rejection_blocks_without_reconciliation_loop(campaign):
    c = campaign
    vc.approve(c.digest, c.client)
    c.client.reject = True
    assert c.tick()["status"] == c.tick()["status"] == "BLOCKED"
    assert len(c.client.calls) == 1
    assert (Path(c.client.calls[0][1]).parent / "rejected.json").is_file()
    assert not (c.old / "STOP").exists()


def test_storage_drop_while_queued_must_not_fence_or_retire(campaign):
    c = campaign
    vc.approve(c.digest, c.client)
    state = c.tick()
    c.ready(state)
    c.client.headroom = 0
    assert c.tick()["status"] == "BLOCKED"
    assert [args[0] for args in c.client.calls] == ["qsub"]
    assert not any((p / "STOP").exists() for p in (c.old, c.race))
    assert not (Path(state["folder"]) / "grant.json").exists()


@pytest.mark.parametrize("after_retirement", [False, True])
def test_confirmed_external_standby_exit_preserves_recovery_boundary(campaign, after_retirement):
    c = campaign
    vc.approve(c.digest, c.client)
    if after_retirement:
        previous = c.grant()
        c.steps["a"] += 5
        c.client.jobs[previous["job"]["id"]].update(job_state="F", Exit_status=-29,
                                                    comment="exceeded resource walltime")
        assert c.tick()["status"] == "PENDING"
    state = c.tick()
    c.client.jobs[state["job"]["id"]].update(job_state="F", Exit_status=271,
                                             comment="terminated by root@login2")
    assert c.tick()["status"] == "PENDING"
    assert not (Path(state["folder"]) / "grant.json").exists()
    replacement = c.tick()
    assert replacement["folder"] != state["folder"]
    c.ready(replacement)
    if not after_retirement:
        assert c.tick()["status"] == "STANDBY"
        c.client.jobs[vc.OLD["a"]].update(job_state="F", Exit_status=-29,
                                         comment="exceeded resource walltime")
        c.locks["a"].close()
    grant = c.tick()
    assert grant["status"] == "GRANTED" and grant["start"] == c.steps["a"]
    assert all(args[0] == "qsub" for args in c.client.calls)


@pytest.mark.parametrize("file", ["gpu_node_2.json", "cuda_runtime_2.json"])
def test_third_rank_failure_not_hidden_by_pbs_termination(campaign, file):
    c = campaign
    vc.approve(c.digest, c.client)
    state = c.grant()
    folder = Path(state["folder"])
    write(folder / "owner.json", dict(id=state["job"]["id"], request_sha=sha(folder / "request.json")))
    write(folder / file, dict(status="FAIL", error="OOM"))
    c.client.jobs[state["job"]["id"]].update(job_state="F", Exit_status=271,
                                             comment="terminated by root@login2")
    assert c.tick()["status"] == c.tick()["status"] == "BLOCKED"
    assert len(c.client.calls) == 1


@pytest.mark.parametrize("arm", ["a", "b"])
def test_late_binding_and_single_worker_launch(campaign, arm, monkeypatch):
    c = campaign
    vc.approve(c.digest, c.client)
    c.steps[arm] += 5
    state = c.grant(arm)
    folder, job = Path(state["folder"]), state["job"]
    req = read(folder / "request.json")
    assert req["fast_validation"] and req["identity"] == arm
    assert req["start"] == c.steps[arm] and req["limit"] == 200
    assert c.tick(arm)["status"] == "GRANTED"
    hosts = c.home / "pbs_hosts"
    write(hosts, "h01\nh02\nh03\n")
    monkeypatch.setenv("PBS_NODEFILE", str(hosts))
    monkeypatch.setenv("PBS_JOBID", job["id"])
    monkeypatch.setenv("PBS_JOBNAME", job["name"])
    monkeypatch.setenv("PBS_QUEUE", pbs.QUEUES["spot"])
    monkeypatch.setattr(vc.socket, "gethostname", lambda: "h01")
    monkeypatch.setattr(vc.pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name=pbs.ACCOUNT))
    mpi = Mock(return_value=0)
    monkeypatch.setattr(vc.cw, "run_mpi", mpi)
    assert vc.worker(folder, c.client) == 0
    assert mpi.call_count == 1 and mpi.call_args.args[:2] == (folder, req)
    assert read(folder / "owner.json")["id"] == job["id"]
    write(folder / "resume.json", dict(step=req["start"]))
    assert c.tick(arm)["status"] == "TRAINING"
    assert all(args[0] == "qsub" for args in c.client.calls)


@pytest.mark.parametrize("code,comment", [(-29, "exceeded resource walltime"),
                                          (271, "terminated by root@login2")])
def test_external_exit_requeues_once_from_newest_checkpoint(campaign, code, comment):
    c = campaign
    vc.approve(c.digest, c.client)
    first = c.grant()
    c.steps["a"] += 5
    c.client.jobs[first["job"]["id"]].update(job_state="F", Exit_status=code, comment=comment)
    with pbs.lock(c.old / "a/writer.lock"):
        assert c.tick()["waiting"] == "release writer locks"
    assert c.tick()["status"] == "PENDING"
    retry = c.tick()
    assert retry["folder"] != first["folder"] and c.tick()["pbs"] == "Q"
    c.ready(retry)
    second = c.tick()
    assert second["status"] == "GRANTED" and second["start"] == c.steps["a"]
    assert [args[0] for args in c.client.calls] == ["qsub", "qsub"]
    write(Path(second["folder"]) / "worker_error.json", dict(error="OOM"))
    c.client.jobs[second["job"]["id"]].update(job_state="F", Exit_status=code, comment=comment)
    assert c.tick()["status"] == c.tick()["status"] == "BLOCKED"
    assert len(c.client.calls) == 2


def test_only_retry_external_termination_with_bounded_no_progress(campaign):
    c = campaign
    vc.approve(c.digest, c.client)
    state = c.grant()
    for count in range(1, 5):
        c.client.jobs[state["job"]["id"]].update(job_state="F", Exit_status=271,
                                                  comment="terminated by root@login2")
        state = c.tick()
        if count == 4:
            assert state["status"] == c.tick()["status"] == "BLOCKED"
        else:
            assert state["status"] == "PENDING" and state["consecutive"] == count
            c.ready(c.tick())
            state = c.tick()
            assert state["status"] == "GRANTED" and state["start"] == c.steps["a"]
    assert len(c.client.calls) == 4


def test_step_200_requires_terminal_verification_and_does_not_requeue(campaign, monkeypatch):
    c = campaign
    vc.approve(c.digest, c.client)
    state = c.grant("b")
    job, folder = state["job"], Path(state["folder"])
    write(folder / "owner.json", dict(id=job["id"], request_sha=sha(folder / "request.json")))
    write(folder / "result.json", dict(status="PASS", identity="b", step=200))
    write(folder / "outcome.json", dict(id=job["id"], rc=0, signals=[],
          result_sha=sha(folder / "result.json")))
    c.client.jobs[job["id"]].update(job_state="F", Exit_status=0)
    verify = Mock()
    monkeypatch.setattr(vc.receipts, "verify_pass", verify)
    c.steps["b"] = 200
    assert c.tick("b")["status"] == c.tick("b")["status"] == "DONE"
    verify.assert_called_once_with(read(folder / "request.json"))
    assert read(folder / "terminal.json")["checkpoint"] == 200
    assert len(c.client.calls) == 1


def test_rolling_resume_storage_is_incremental(campaign, monkeypatch):
    c = campaign
    c.client.headroom = 8707580555264
    peer = 7500000000000
    assert not vc.budget(c.old / "a", c.client, {}, peer)["allowed"]
    monkeypatch.setattr(vc,"incremental_storage",lambda arm:vc.SAVE_SLOT)
    b = vc.budget(c.old / "a", c.client, {}, peer)
    assert b["needed"] == 8500000000000 and b["allowed"]
    assert b["peer"] == peer and b["incremental"] == 10**12
    c.client.headroom = b["needed"] - 1
    assert not vc.budget(c.old / "b", c.client, {}, peer)["allowed"]
    assert vc.budget(c.old / "a", c.client, {}, 0)["needed"] == 2 * 10**12


def test_complete_private_rolling_states_only(campaign,monkeypatch):
    from d4_mopd import checkpoints
    c = campaign
    r = c.old / "a"
    plan = read(r/"plan.json")
    plan.update(manifest=str(c.home/"manifest.json"),sampler_identity="a1")
    write(c.home/"manifest.json",dict(spec=dict(checkpoint_keep_recent=2)))
    write(r/"plan.json",plan)
    write(r/"retention.json",dict(status="PASS",identity="a",arm="direct_a",keep_recent=2,final_step=200,
                                   retained_steps=[20,25,30]))
    monkeypatch.setattr(vc.receipts, "boundary", Mock())
    monkeypatch.setattr(checkpoints, "evaluation_reference", Mock())
    real_stat = Path.stat
    def stat(path,*args,**kwargs):
        result = real_stat(path,*args,**kwargs)
        if path.name=="weights" and not kwargs:
            return SimpleNamespace(st_blocks=835335152,st_nlink=result.st_nlink,st_mode=result.st_mode)
        return result
    for step in [20,25,30]:
        write(r/f"checkpoints/global_step_{step}/weights","fake")
    monkeypatch.setattr(Path,"stat",stat)
    assert vc.incremental_storage(r)==vc.SAVE_SLOT
    (r/"diagnostic_reference").hardlink_to(r/"checkpoints/global_step_20/weights")
    assert vc.incremental_storage(r)==plan["reserve_bytes"]
    (r/"diagnostic_reference").unlink()
    (r/"checkpoints/global_step_35").mkdir()
    assert vc.incremental_storage(r)==plan["reserve_bytes"]
