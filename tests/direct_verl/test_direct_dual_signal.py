from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
from unittest.mock import Mock
import pytest

spec=importlib.util.spec_from_file_location("dual_signal",Path(__file__).resolve().parents[2]/"scripts/direct_dual_signal.py")
op=importlib.util.module_from_spec(spec)
spec.loader.exec_module(op)
op._kill=datetime(2026,12,23,11,7,37,tzinfo=timezone.utc)
def ts(seconds):
    return (op._kill+timedelta(seconds=seconds)).isoformat()

@pytest.fixture
def case():
    return dict(reason=op.INTERRUPTED, identity="test", killed=op._kill,
                events=[dict(stage="teacher_init", event="START", utc=ts(-180)),
                        dict(stage="teacher_init",event="ERROR",utc=ts(1.8),error_type="SystemExit",error="1")],
                outcome=dict(rc=1,signals=[15],utc=ts(4),result_sha="ok",id="123.pbs1"),
                result=dict(status="RUNNING",identity="test",at_utc=ts(-200)),digest="ok")

@pytest.fixture
def shutdown(case):
    case["reason"]=op.SHUTDOWN
    for item in case["events"]:
        item.update(stage="student_update",step=96)
    case["outcome"].update(signals=[15,15],utc=ts(1.9))
    case["result"].update(status="FAIL",error="[Errno 32] Broken pipe",at_utc=ts(2.5),traceback=(
        "Traceback (most recent call last):\n  ray.get(runner.run.remote(config))\n"
        "  CoreWorker.get_objects check_status raise_sys_exit_with_custom_error_message\nSystemExit: 1\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "Traceback (most recent call last):\n  ray.shutdown()\n  in disconnect\n  in print_worker_logs\n"
        "BrokenPipeError: [Errno 32] Broken pipe\n"))
    return case

def test_positive(case):
    assert op.verify_cause(**case)=="DRIVER_INTERRUPTED"

def test_shutdown(shutdown):
    assert op.verify_cause(**shutdown)=="RAY_SHUTDOWN_PIPE"

def test_archived_a_hashes(shutdown):
    shutdown["outcome"].update(id="3282195.pbs1",result_sha="a3b849aea20048fa109272463bffdc00b7b7503a3da6d15983731379dafe2b50")
    shutdown["digest"]="b7b109cc0240202e8a0c7772d6e14251a4668ca22c0075c496b60b5938c13bc1"
    assert op.verify_cause(**shutdown)=="RAY_SHUTDOWN_PIPE"
    shutdown["outcome"]["id"]="123.pbs1"
    with pytest.raises(RuntimeError):
        op.verify_cause(**shutdown)

@pytest.mark.parametrize("change",["identity","digest","signal","missing","prior","ambiguous","late","wrong","order","other"])
@pytest.mark.parametrize("kind",["case","shutdown"])
def test_negative(change,kind,request):
    c=request.getfixturevalue(kind)
    if change=="identity":c["identity"]="other"
    if change=="digest":c["digest"]="other"
    if change=="signal":c["outcome"]["signals"]=[15,9]
    if change=="missing":c["outcome"]["signals"]=[]
    if change=="prior":c["events"].insert(0,dict(event="ERROR"))
    if change=="ambiguous":c["events"][-1]["utc"]=ts(0.5)
    if change=="late":c["outcome"]["utc"]=ts(31)
    if change=="wrong":c["events"][-1]["stage"]="other"
    if change=="order":c["events"][0]["utc"]=ts(1)
    if change=="other":c["events"][-1]["error_type"]="RuntimeError"
    with pytest.raises(RuntimeError):
        op.verify_cause(**c)

@pytest.mark.parametrize("error",["ray.shutdown()","in disconnect","CoreWorker.get_objects","SystemExit: 1","BrokenPipeError"])
def test_different_failure(shutdown,error):
    r=shutdown["result"]
    r["traceback"]=r["traceback"].replace(error,"RuntimeError")
    with pytest.raises(RuntimeError):
        op.verify_cause(**shutdown)

@pytest.mark.parametrize("stage",["BLOCKED","TRAINING","STANDBY","PAUSED","PENDING","GRANTED","DONE"])
def test_ordinary_handling(monkeypatch,stage):
    handle=Mock(return_value={"status":stage})
    monkeypatch.setattr(op,"HANDLE",handle)
    r=dict(status=stage,reason="unrelated")
    assert op.reconcile("a",r,None,None)=={"status":stage}
    handle.assert_called_once_with("a",r,None,None)
