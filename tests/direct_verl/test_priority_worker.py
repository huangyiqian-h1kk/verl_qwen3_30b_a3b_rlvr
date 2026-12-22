"""CPU-only checks for the two-release SPOT launcher and bound Reserved worker."""
import os
from pathlib import Path
import pwd
import re
import shlex
import shutil
import socket
import subprocess
import sys
from unittest.mock import Mock

import pytest

from d3_mopd.pbs import active, read, sha, stamp, write
from direct_verl import priority_worker as pw, runtime, val_execution as ve
from test_val_execution import evidence


def test_interpreter_dispatch(tmp_path):
    # Replay the exact node.sh commands against a recorder, never launch Ray.
    old, new = tmp_path.resolve() / pw.LAUNCH, tmp_path.resolve() / ("a" * 40)
    spy, wrapper = tmp_path.resolve() / "venv/bin/python", new / "direct_verl/priority_python.sh"
    old.mkdir()
    spy.parent.mkdir(parents=True)
    wrapper.parent.mkdir(parents=True)
    spy.write_text(
        """#!/bin/bash
printf '%s\\n' "$PWD" "$PYTHONPATH" "${PATH%%:*}" "$*" >> "$RECORD"
exit "${FAIL:-0}"
"""
    )
    spy.chmod(0o700)
    script, n = re.subn(r"^py=.+$", "py=" + shlex.quote(str(spy)), pw.LAUNCHER.read_text(), flags=re.M)
    assert n == 1 and os.access(pw.LAUNCHER, os.X_OK)
    wrapper.write_text(script)
    log = tmp_path / "dispatch"
    folder = tmp_path.resolve() / ("b" * 32)
    src = "/src/verl"
    env = dict(
        os.environ,
        RECORD=str(log),
        PBS_JOBID="1.pbs1",
        D4_MOPD_ATTEMPT=folder.name,
        PYTHONPATH=f"{old}:{src}",
        FAIL="0",
    )

    def dispatch(args, expected=0, cwd=old, **extra):
        log.write_text("")
        proc = subprocess.run(["bash", str(wrapper), *args], env={**env, **extra}, cwd=cwd)
        assert proc.returncode == expected
        lines = log.read_text().splitlines()
        return [lines[i : i + 4] for i in range(0, len(lines), 4)]

    def call(release, args):
        return [str(release), f"{release}:{src}", str(spy.parent), " ".join(args)]

    for args in (["-I", "-c", "check"], ["-I", "cuda_runtime.py", "probe"], ["-c", "ip"]):
        assert dispatch(args) == [call(old, args)]
    flags = ["-s", "-B", "-m"]
    gpu = [
        *flags,
        "direct_verl.runtime",
        "gpu-node",
        "--request",
        str(folder / "request.json"),
        "--rank",
        "2",
    ]
    proof = [*flags, "direct_verl.priority_worker", "proof", "--attempt", str(folder), "--rank", "2"]
    assert dispatch(gpu) == [call(old, gpu), call(new, proof)]
    assert dispatch(gpu, 41, FAIL="41") == [call(old, gpu)]
    train = [*flags, "direct_verl.runtime", "execute", "--request", str(folder / "request.json")]
    target = [*flags, "direct_verl.priority_worker", "train", "--attempt", str(folder)]
    assert dispatch(train) == [call(new, target)]
    for action in ("start", "stop"):
        ray = ["-m", "ray.scripts.scripts", action]
        assert dispatch(ray) == [call(new, ray)]
    assert dispatch(train, 1, D4_MOPD_ATTEMPT="wrong") == []
    assert dispatch(train, 1, cwd=new) == []
    assert dispatch(train, 1, PYTHONPATH="/wrong:/src/verl") == []


@pytest.fixture(params=["a", "b"])
def campaign(tmp_path, monkeypatch, request):
    # Separate packages and receipts exercise the real alias import, request
    # validators and script hashes. No checkout or ABCI files are touched.
    a = request.param
    root, execution, f = evidence(tmp_path, a, monkeypatch)
    new = ve.plan.RELEASE
    old = new.parent / pw.LAUNCH
    old.mkdir()
    write(old / "RELEASE_SHA", pw.LAUNCH)
    shutil.copytree(pw.LAUNCHER.parent, old / "direct_verl", ignore=shutil.ignore_patterns("__pycache__"))
    launcher = new / "direct_verl" / pw.LAUNCHER.name
    launcher.parent.mkdir()
    shutil.copy2(pw.LAUNCHER, launcher)
    base = execution.parent.with_name("fast_validation_" + pw.LAUNCH)
    write(base / "admission.json", {"test": True})
    for key, value in dict(
        REV=new.name,
        BASE=base,
        ROOT=root.parent,
        EXEC=execution.parent,
        LAUNCHER=launcher,
        APPROVAL=sha(base / "admission.json"),
    ).items():
        monkeypatch.setattr(pw, key, value)
    monkeypatch.setattr(pw.cw, "RELEASE", new)
    write(root.parent / "STOP", dict(replacement=str(base), approval_sha=pw.APPROVAL))
    prefix = "_direct_original_4bfed76"
    saved = {k: v for k, v in sys.modules.items() if k.startswith(prefix)}
    pw.original.cache_clear()
    try:
        vc = pw.original()
        first = vc.val_execution
        monkeypatch.setattr(vc, "approved", lambda _: True)
        monkeypatch.setattr(first, "PLAN_SHA", ve.PLAN_SHA)
        monkeypatch.setattr(first, "_preflight", ve._preflight)
        monkeypatch.setattr(first.plan, "pins", ve.plan.pins)
        monkeypatch.setattr(first.control, "_proof", ve.control._proof)
        first.prepare(root, base / a)
        ve.prepare(root, execution)
        monkeypatch.setenv("PBS_JOBID", "1.pbs1")
        monkeypatch.setenv("D4_MOPD_ATTEMPT", f.name)
        step = {"a": 55, "b": 50}[a]
        yield a, vc, root, f, step
    finally:
        pw.original.cache_clear()
        for name in tuple(sys.modules):
            if name.startswith(prefix):
                del sys.modules[name]
        sys.modules.update(saved)


def register(f, info, script):
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    write(f / "stage.pbs", script)
    slot = dict(info, script_sha=sha(f / "stage.pbs"))
    write(f / "intent.json", dict(job=slot))
    write(f / "submitted.json", dict(id="1.pbs1"))
    return dict(slot, id="1.pbs1")


def grant(f, req):
    write(f / "request.json", req)
    write(
        f / "grant.json",
        dict(
            id="1.pbs1",
            request_sha=sha(f / "request.json"),
            approval_sha=pw.APPROVAL,
            start=req["start"],
            revision=req["revision"],
        ),
    )


def test_spot_binding_and_rank_checks(campaign, monkeypatch):
    a, vc, root, f, step = campaign
    i = vc.slot(pw.BASE / a, f)
    job = register(f, i, vc.render(i))
    write(pw.BASE / a / "state.json", dict(job=job))
    write(f / "python.txt", sys.executable + "\n")
    write(f / "standby.json", dict(id=job["id"], **stamp()))
    old = vc.val_execution.request(pw.BASE / a, f, step)
    req = pw.arm_launcher(job, step)
    assert (f / "python.txt").read_text().strip() == str(pw.LAUNCHER)
    assert pw.arm_launcher(job, step) == req
    assert req["revision"] == pw.REV and old["revision"] == pw.LAUNCH
    assert req["start"] == old["start"] == step
    for change in (dict(tau=9), dict(fast_validation=False), dict(start=step + 5), dict(queue="reserved")):
        with pytest.raises(RuntimeError):
            pw.same_training(old, dict(req, **change))
    grant(f, old)
    write(f / "owner.json", dict(id=job["id"], request_sha=sha(f / "request.json")))
    with pytest.raises(RuntimeError):
        pw.arm_launcher(job, step)
    assert pw.spot_check(f) == req
    monkeypatch.chdir(pw.cw.RELEASE)
    monkeypatch.setenv("PYTHONPATH", str(pw.cw.RELEASE) + ":" + req["verl_src"])
    execute = Mock()
    monkeypatch.setattr(runtime, "execute", execute)

    def run(role, *args):
        monkeypatch.setattr(sys, "argv", ["worker", role, "--attempt", str(f), *args])
        return pw.main()

    write(f / "gpu_node_0.json", dict(status="FAIL"))
    with pytest.raises(RuntimeError):
        run("proof", "--rank", "0")
    for i in range(3):
        write(f / f"gpu_node_{i}.json", dict(status="PASS"))
        assert run("proof", "--rank", str(i)) == 0
    assert run("train") == 0
    execute.assert_called_once_with(req)
    write(f / "training_version_1.json", {"binding": {}})
    with pytest.raises(RuntimeError):
        run("train")
    execute.assert_called_once()
    write(f / "training_binding.json", dict(read(f / "training_binding.json"), start=step + 5))
    with pytest.raises(RuntimeError):
        pw.spot_check(f)


def test_reserved_waits_for_bound_lease(campaign, monkeypatch):
    a, vc, root, f, step = campaign
    info = pw.info(a, f)
    script = pw.render(info)
    for flag in (
        "-q " + pw.pbs.QUEUES["reserved"],
        "-l select=3",
        "-l walltime=24:00:00",
        "-N 0390_di_" + a + "3r",
        "-v RTYPE=rt_HF",
    ):
        assert "#PBS " + flag + "\n" in script
    job = register(f, info, script)
    write(pw.BASE / a / "reserved.json", dict(job=job))
    spot = f.with_name("e" * 32)
    write(pw.BASE / a / "state.json", dict(job={"folder": str(spot)}))
    monkeypatch.setattr(pw.pbs, "ACCOUNT", pwd.getpwuid(os.getuid()).pw_name)
    hosts = f / "nodes"
    write(hosts, socket.gethostname() + "\nnode002\nnode002\nnode003\n")
    monkeypatch.setenv("PBS_NODEFILE", str(hosts))
    monkeypatch.setenv("PBS_QUEUE", pw.pbs.QUEUES["reserved"])
    monkeypatch.setenv("PBS_JOBNAME", info["name"])
    req = ve.request(pw.EXEC / a, f, step, queue="reserved")
    grant(f, req)
    monkeypatch.setattr(pw.receipts, "latest", lambda *_: step)
    launched = []

    def mpi(folder, request, lease, client):
        assert active(root / "guardian/writer.lock")
        assert read(folder / "owner.json")["request_sha"] == sha(f / "request.json")
        launched.append(request)
        return 0

    monkeypatch.setattr(pw.cw, "run_mpi", mpi)
    assert pw.reserved(f) == 0
    assert launched == [req]
    assert not active(root / "guardian/writer.lock")
    assert (f / "python.txt").read_text().strip() == sys.executable
    with pytest.raises(RuntimeError):
        pw.verify_grant(dict(req, start=step + 5))
    write(spot / "grant.json", dict(id="2.pbs1"))
    with pytest.raises(RuntimeError):
        pw.verify_grant(req)
    (spot / "grant.json").unlink()
    write(f / "revoked.json", {})
    with pytest.raises(RuntimeError):
        pw.verify_grant(req)


def test_live_spot_grant_uses_checkpoint_at_standby(campaign, monkeypatch):
    # Simulate the legacy worker receiving a grant while another allocation
    # has already advanced to a more recent saved checkpoint.
    a, vc, root, f, initial_step = campaign
    step = initial_step + 5
    slot = vc.slot(pw.BASE / a, f)
    job = register(f, slot, vc.render(slot))
    write(pw.BASE / a / "state.json", dict(job=job))
    monkeypatch.setattr(pw.pbs, "ACCOUNT", pwd.getpwuid(os.getuid()).pw_name)
    hosts = f / "nodes"
    write(hosts, socket.gethostname() + "\nnode002\nnode003\n")
    monkeypatch.setenv("PBS_NODEFILE", str(hosts))
    monkeypatch.setenv("PBS_QUEUE", pw.pbs.QUEUES["spot"])
    monkeypatch.setenv("PBS_JOBNAME", slot["name"])
    monkeypatch.setattr(vc.receipts, "latest", lambda *_: step)

    def standby(_):
        assert not (f / "grant.json").exists()
        pw.arm_launcher(job, step)
        grant(f, vc.val_execution.request(pw.BASE / a, f, step))

    def mpi(folder, request, lease, client):
        assert folder == f and request["revision"] == pw.LAUNCH
        assert active(root / "guardian/writer.lock")
        assert (f / "python.txt").read_text().strip() == str(pw.LAUNCHER)
        bound = pw.spot_check(f)
        assert bound["revision"] == pw.REV and bound["start"] == request["start"] == step
        return 0

    monkeypatch.setattr(vc.time, "sleep", standby)
    monkeypatch.setattr(vc.cw, "run_mpi", mpi)
    assert vc.worker(f, None) == 0
