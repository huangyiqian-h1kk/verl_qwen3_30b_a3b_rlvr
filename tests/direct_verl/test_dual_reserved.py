from datetime import timedelta
from unittest.mock import Mock
import pytest
from d3_mopd import pbs
from direct_verl import dual_reserved as dr, dual_route as route, priority_worker as worker


@pytest.mark.parametrize("a,step", [("a", 95), ("b", 80)])
def test_transition(a, step, tmp_path, monkeypatch):
    root = tmp_path / a
    folder = root / "attempts" / ("f" * 32)
    old = route.SOURCE[a]
    monkeypatch.setattr(dr, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "EXEC", tmp_path / "exec")
    monkeypatch.setattr(route, "admission", lambda x: dict(arm=x))
    pbs.write(route.route(a), dict(arm=a))
    pbs.write(worker.EXEC / a / "execution.json", dict(arm=a))
    pbs.write(folder / "wait_for.json", dict(arm=a, id=old, revision=worker.REV))
    job = worker.info(a, folder, dual=True)
    body = worker.render(job)
    assert "#PBS -q R9920261000" in body and "#PBS -l select=2" in body
    assert f"#PBS -N 0390_di_{a}2r" in body
    assert "#PBS -W depend=afterany:" + old in body
    assert "depend" not in worker.render(worker.info(a, folder.parent / ("b" * 32), dual=True))
    pbs.write(
        folder / "wait_for.json",
        dict(arm=a, id=route.SOURCE["b" if a == "a" else "a"], revision=worker.REV),
    )
    with pytest.raises(pbs.Unknown):
        worker.info(a, folder, dual=True)
    assert route.TARGET[a] == step
    monkeypatch.setattr(dr, "active", lambda p: True)
    monkeypatch.setattr(dr.pc, "latest", lambda a: step - 5)
    pbs.write(folder / "result.json", dict(status="RUNNING"))
    req = dict(start=50)
    assert dr.safe(a, folder, req) is None
    monkeypatch.setattr(dr.pc, "latest", lambda a: step)
    monkeypatch.setattr(dr.hand, "_generation", lambda *args: None)
    assert dr.safe(a, folder, req) is None
    monkeypatch.setattr(dr.hand, "_generation", lambda *args: dict(completed=step + 1))
    assert dr.safe(a, folder, req) is None
    monkeypatch.setattr(dr.hand, "_generation", lambda *args: dict(completed=step))
    monkeypatch.setattr(
        dr.receipts,
        "boundary",
        lambda *args: dict(source_attempt=folder.name, loaded_step=50, sampler=dict(sha256="x")),
    )
    pbs.write(folder / f"update_{step}.json", dict(optimizer_updates_per_rollout_batch=1))
    pbs.write(root / "checkpoints" / f"global_step_{step}" / "mopd_complete.json", {})
    pbs.write(root / "validation" / f"step_{step//10*10}.json", {})
    assert dr.safe(a, folder, req)["checkpoint"] == step
    pbs.write(folder / "worker_error.json", {})
    assert dr.safe(a, folder, req) is None


@pytest.mark.parametrize("n", [1, 4, 100])
def test_unlimited_admin_requeue(n):
    def paused(delta):
        return dict(
            status="PAUSED",
            consecutive=n,
            last=dict(reason="EXTERNAL_ROOT", utc=(pbs.now() - timedelta(seconds=delta)).isoformat()),
        )

    assert not dr.due(paused(1195))
    assert dr.due(paused(1201))


def test_one_retirement_per_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(dr, "BASE", tmp_path / "base")
    monkeypatch.setattr(dr, "EXEC", tmp_path / "exec")
    monkeypatch.setattr(dr, "ROOT", tmp_path / "root")
    f = dr.ROOT / "b" / "attempts" / "bjob"
    state = dict(job=dict(id=route.SOURCE["b"]))
    pbs.write(dr.BASE / "b" / "state.json", state)
    pbs.write(f / "request.json", {})
    monkeypatch.setattr(dr, "allowed", lambda a: True)
    monkeypatch.setattr(dr, "source", lambda *args: (f, {}))
    monkeypatch.setattr(dr, "safe", lambda *args: dict(checkpoint=80))
    client = Mock()
    row = dict(job_state="R", Resource_List=dict(nodect=3))
    client.observe.return_value = row
    client.command.side_effect = pbs.Unknown("uncertain transport")
    with pytest.raises(pbs.Unknown):
        dr.drain("b", state, client, row)
    assert not dr.drain("b", state, client, row)
    client.command.assert_called_once_with(["qdel", route.SOURCE["b"]])


def test_early_allocation_never_grants_before_release(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "allowed", lambda a: True)
    monkeypatch.setattr(worker, "bound", lambda a, j: tmp_path)
    monkeypatch.setattr(dr.pc, "ack", lambda j: True)
    grant = Mock()
    monkeypatch.setattr(dr, "grant", grant)
    client = Mock()
    client.observe.return_value = dict(job_state="R", Resource_List=dict(nodect=2))
    rs = dict(status="STANDBY", job=dict(dual_training=True))
    dr.handle("b", rs, client, dict(id=route.SOURCE["b"]))
    grant.assert_not_called()
    dr.handle("b", rs, client, None)
    grant.assert_called_once()
