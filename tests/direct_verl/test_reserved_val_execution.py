"""Direct A/B Reserved and SPOT must bind the same trajectory and distinct grants."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d4_teachers.common import file_sha, write
from direct_verl import control_worker as cw, plan, runtime, val_continue, val_execution as ve
from test_val_execution import evidence


@pytest.mark.parametrize("arm", ("a", "b"))
def test_reserved_continues_same_trajectory(tmp_path, monkeypatch, arm):
    root, execution, folder = evidence(tmp_path, arm, monkeypatch)
    ve.prepare(root, execution)
    for step in (8, 50, 55, 60, 195, 200):
        spot = ve.request(execution, folder, step)
        reserved = ve.request(execution, folder, step, queue="reserved")
        assert reserved == dict(spot, queue="reserved", job_name=f"0390_di_{arm}3r")
        assert cw.allocation(reserved) == (3, 24)
        assert plan.request_nodes(reserved) == 3
        ve.verify_request(reserved)
        ve.verify_request(spot)
    for edit in (dict(queue="spot"), dict(queue="other"), dict(job_name=spot["job_name"]),
                 dict(nodes=2), dict(hours=23), dict(stage="qualify8"), dict(fast_validation=1),
                 dict(probe_result_sha="wrong"), dict(execution_sha="wrong"), dict(sampler_identity="wrong")):
        with pytest.raises(RuntimeError):
            ve.verify_request(dict(reserved, **edit))
    for step in (0, 4, 51, 56, 205):
        with pytest.raises(RuntimeError):
            ve.request(execution, folder, step, queue="reserved")
    with pytest.raises(RuntimeError):
        ve.request(execution, folder, 55, queue="other")


def test_reserved_excludes_legacy_and_non_training(tmp_path, monkeypatch):
    root, execution, folder = evidence(tmp_path, "b", monkeypatch)
    ve.prepare(root, execution)
    req = ve.request(execution, folder, 50, queue="reserved")
    probe = root.parent / "probe"
    for edit in (dict(fast_validation=False), dict(fast_validation=1), dict(flex=True),
                 dict(preflight_race=True), dict(queue="spot", job_name="0390_di_b3r", nodes=2),
                 dict(nodes=4), dict(hours=8), dict(job_name="0390_di_a3r"),
                 dict(stage="qualify4", start=0, limit=4, job_name="0390_di_b3q1r"),
                 dict(stage="qualify8", start=4, limit=8, job_name="0390_di_b3q2r"),
                 dict(arm="probe", stage="probe", start=0, limit=2, hours=6, root=str(probe),
                      folder=str(probe / "attempts" / folder.name), job_name="0390_di_3prober")):
        for check in (cw.allocation, plan.request_nodes):
            with pytest.raises(RuntimeError):
                check(dict(req, **edit))


@pytest.mark.parametrize("queue", ("spot", "reserved"))
def test_runtime_checks_queue_specific_grant(tmp_path, monkeypatch, queue):
    root, execution, folder = evidence(tmp_path, "a", monkeypatch)
    ve.prepare(root, execution)
    req = ve.request(execution, folder, 55, queue=queue)
    script = folder / "request.json"
    write(script, req)
    write(folder / "owner.json", dict(id="12.pbs1", request_sha=file_sha(script)))
    monkeypatch.setenv("PBS_JOBID", "12.pbs1")
    monkeypatch.setenv("D4_MOPD_ATTEMPT", folder.name)
    monkeypatch.setattr(sys, "argv", ["runtime", "execute", "--request", str(script)])
    spot, reserved, execute = Mock(), Mock(), Mock()
    monkeypatch.setattr(val_continue, "verify_grant", spot)
    monkeypatch.setitem(sys.modules, "direct_verl.priority_worker", SimpleNamespace(verify_grant=reserved))
    monkeypatch.setattr(runtime, "execute", execute)
    runtime.main()
    correct, other = (spot, reserved) if queue == "spot" else (reserved, spot)
    correct.assert_called_once_with(req)
    other.assert_not_called()
    execute.assert_called_once_with(req)
    correct.side_effect = RuntimeError("unbound grant")
    with pytest.raises(RuntimeError, match="unbound grant"):
        runtime.main()
    other.assert_not_called()
    execute.assert_called_once_with(req)
