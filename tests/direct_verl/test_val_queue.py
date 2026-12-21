"""Validation-only queue arbitration without running a scheduler or touching live files."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from d3_mopd import pbs
from direct_verl import val_queue as v
from test_control_direct import PBS


class LocalPBS(PBS):
    def command(self, args, timeout=None):
        if args[0] == "qdel":
            self.calls.append(args)
            self.jobs[args[1]]["job_state"] = "F"
            return ""
        return super().command(args, timeout)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    release = base / "releases" / ("a" * 40)
    pbs.write(release / "RELEASE_SHA", release.name)
    monkeypatch.setattr(v.cw, "RELEASE", release)
    monkeypatch.setattr(v.pwd, "getpwuid", lambda _: SimpleNamespace(pw_name=pbs.ACCOUNT))
    monkeypatch.setattr(v.socket, "gethostname", lambda: "hnode1")
    root = base / "diagnostics/val1024_a10_20261221/replay"
    client = LocalPBS(root)
    paths, digests = {}, {}
    for q in ("reserved", "spot"):
        folder = paths[q] = root / "attempts" / (release.name[:8] + "_" + q)
        path = folder / "request.json"
        pbs.write(path, dict(root=str(root), folder=str(folder), python=sys.executable, queue=q,
                             job_name="0390_val1024_" + q[0], nodes=3, hours=3, identity="direct",
                             revision=release.name, release=str(release), reserve_bytes=50_000_000_000,
                             validation_only=True))
        digests[q] = pbs.sha(path)
    pbs.write(root / "preflight_aaaaaaaa.json", dict(status="PASS", request_sha=digests))
    pbs.write(base / "nodes", "hnode1\nhnode2\nhnode3\n")
    monkeypatch.setenv("PBS_NODEFILE", str(base / "nodes"))
    monkeypatch.setenv("PBS_O_LOGNAME", pbs.ACCOUNT)
    calls = []

    def mpi(folder, req, lease, c, *, on_heartbeat=None):
        assert not lease.closed and c == client
        assert (folder / "hosts").read_text() == (base / "nodes").read_text()
        assert (folder / "python.txt").read_text().strip() == sys.executable
        assert pbs.read(folder / "owner.json") == pbs.read(root / "winner.json")
        calls.append(req["queue"])
        return 0

    monkeypatch.setattr(v.cw, "run_mpi", mpi)

    def start(q, jid):
        monkeypatch.setenv("PBS_QUEUE", pbs.QUEUES[q])
        monkeypatch.setenv("PBS_JOBID", jid)
        monkeypatch.setenv("PBS_JOBNAME", "0390_val1024_" + q[0])
        return v.worker(root, q, client)

    return root, client, paths, calls, start


@pytest.mark.parametrize("first,other", [("reserved", "spot"), ("spot", "reserved")])
@pytest.mark.parametrize("state", ["Q", "R", "mismatch"])
def test_one_winner(replay, first, other, state):
    root, client, paths, calls, start = replay
    ids = v.submit(root, client, spot_only=False)
    assert ids == v.submit(root, client, spot_only=False)
    assert len(client.calls) == 2
    for q, path in paths.items():
        script = path / "stage.pbs"
        subprocess.run(["bash", "-n", str(script)], check=True)
        text = script.read_text()
        assert ("RTYPE=rt_HF" in text) == (q == "reserved")
        assert "#PBS -l select=3" in text and "#PBS -l walltime=03:00:00" in text
        assert "direct_verl.val_queue worker" in text
    if state == "mismatch":
        client.jobs[ids[other]]["Job_Name"] = "0390_di_a3"
    else:
        client.jobs[ids[other]]["job_state"] = state
    assert start(first, ids[first]) == 0
    assert start(other, ids[other]) == 0 and calls == [first]
    assert not (paths[other] / "owner.json").exists()
    assert client.calls[2:] == ([["qdel", ids[other]]] if state == "Q" else [])
    with pytest.raises(pbs.Unknown):
        v.submit(root, client, spot_only=False)


def test_preflight_and_budget(replay):
    root, client, paths, calls, start = replay
    client.spent = pbs.POINT_LIMIT - 1
    with pytest.raises(pbs.Unknown):
        v.inputs(root.parent)
    assert not client.calls
    ids = v.submit(root, client, spot_only=False)
    assert len(client.calls) == 1 and "headroom" in ids["spot"]
    with pytest.raises(pbs.Unknown):
        start("reserved", "777.pbs1")
    pbs.write(paths["reserved"] / "request.json", {})
    with pytest.raises(pbs.Unknown):
        start("reserved", ids["reserved"])
    assert not calls


def test_qsub_reconciliation(replay):
    root, client, _, _, _ = replay
    client.ambiguous = True
    with pytest.raises(pbs.Unknown):
        v.submit(root, client, spot_only=False)
    client.ambiguous = False
    ids = v.submit(root, client, spot_only=False)
    assert set(ids.values()) == set(client.jobs) and len(client.calls) == 2


def test_spot_only(replay):
    root, client, paths, calls, start = replay
    ids = v.submit(root, client)
    assert set(ids) == {"spot"} and not (paths["reserved"] / "intent.json").exists()
    assert start("spot", ids["spot"]) == 0
    assert calls == ["spot"] and len(client.calls) == 1


def test_wait_for_halfway_before_retiring_spot(replay, monkeypatch):
    root, client, paths, calls, start = replay
    ids = v.submit(root, client, spot_only=False)

    def mpi(folder, req, lease, c, *, on_heartbeat):
        on_heartbeat()
        assert len(c.calls) == 2
        for n in [64, 448, 512, 1024]:
            (folder / "pbs.log").write_text(f"[val1024] decoded={n} queued=0")
            on_heartbeat()
            assert len(c.calls) == (2 if n < 512 else 3)
        return 0
    monkeypatch.setattr(v.cw, "run_mpi", mpi)
    assert start("reserved", ids["reserved"]) == 0
    assert client.calls[2:] == [["qdel", ids["spot"]]]


@pytest.mark.parametrize("case", ["external", "busy", "failed", "outputs", "live", "no_root"])
def test_spot_replaces_only_confirmed_loss(replay, monkeypatch, case):
    root, client, paths, calls, start = replay
    ids = v.submit(root, client, spot_only=False)

    def mpi(folder, req, lease, c, *, on_heartbeat):
        calls.append(req["queue"])
        on_heartbeat()
        assert len(c.calls) == 2
        return 143 if req["queue"] == "reserved" else 0
    monkeypatch.setattr(v.cw, "run_mpi", mpi)
    assert start("reserved", ids["reserved"]) == 143
    old = pbs.read(root / "winner.json")
    job = client.jobs[ids["reserved"]]
    job.update(job_state="R" if case == "live" else "F",
               Exit_status=1 if case == "failed" else 271,
               comment="" if case == "no_root" else "terminated by root@login2")
    if case == "outputs":
        pbs.write(paths["reserved"] / "driver_done.json", {"step": 10})
    if case == "busy":
        with pbs.lock(root / "val_mpi.lock"):
            assert start("spot", ids["spot"]) == 0
    else:
        assert start("spot", ids["spot"]) == 0
    if case == "external":
        assert calls == ["reserved", "spot"]
        assert pbs.read(paths["spot"] / "replaced_reserved.json") == old
        assert pbs.read(root / "winner.json")["id"] == ids["spot"]
    else:
        assert calls == ["reserved"]
        assert pbs.read(root / "winner.json") == old
