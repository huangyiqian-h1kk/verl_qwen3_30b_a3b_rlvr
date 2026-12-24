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


def fixture_trace(first=26, signal=26, last=27):
    return (f"Job: 3293759.pbs1\n12/24/2026 16:21:{first:02d}  S    delete job request received\n"
            f"12/24/2026 16:21:{signal:02d} S Job sent signal TermJob on delete\n"
            f"12/24/2026 16:21:{last:02d} S Job to be deleted at request of root@login4\n")


def parsed(trace, **updates):
    row=dict(job_state="F", Exit_status=271, comment="Job run at Thu Dec 24 and terminated by root@login4")
    row.update(updates)
    return op.delete_time(row,trace,"3293759.pbs1")


@pytest.mark.parametrize("signal,last",[(26,26),(26,27),(27,27)])
def test_root_termjob_clock_tick(signal,last):
    killed,lines=parsed(fixture_trace(signal=signal,last=last))
    assert killed.isoformat()==f"2026-12-24T16:21:{signal}+09:00"
    assert len(lines)==3 and lines[-1].startswith(f"12/24/2026 16:21:{last}")


def test_termjob_across_midnight():
    trace=fixture_trace().replace("12/24/2026 16:21:26","12/24/2026 23:59:59")
    trace=trace.replace("12/24/2026 16:21:27","12/25/2026 00:00:00")
    assert parsed(trace)[0].isoformat()=="2026-12-24T23:59:59+09:00"


@pytest.mark.parametrize("trace",[
    fixture_trace(26,25,26),fixture_trace(26,27,26),fixture_trace(25,26,27),
    fixture_trace().replace("login4","login3"),fixture_trace().replace("root","user"),
    fixture_trace().replace("3293759","3293758"),fixture_trace().replace("Job: 3293759.pbs1",""),
    fixture_trace().replace("TermJob","Suspend"),fixture_trace()*2,
    fixture_trace()+"12/24/2026 16:21:27 S delete job request received\n",
    fixture_trace()+"Job: 1234.pbs1\n",fixture_trace().replace(" S Job"," Q Job"),
])
def test_root_sequence_rejects_ambiguous_trace(trace):
    with pytest.raises(RuntimeError):
        parsed(trace)


@pytest.mark.parametrize("kwargs",[
    dict(job_state="R"),dict(Exit_status=0),dict(comment="terminated by someone@login4"),
    dict(comment="terminated by root@login1"),dict(comment="terminated by root@node1")
])
def test_root_sequence_rejects_ambiguous_state(kwargs):
    with pytest.raises(RuntimeError):
        parsed(fixture_trace(),**kwargs)


@pytest.mark.parametrize("status",["STANDBY","PENDING","BLOCKED","GRANTED","TRAINING"])
def test_no_rotation_at_startup_or_pending_ticket(tmp_path,monkeypatch,status):
    monkeypatch.setattr(op.dr,"ROOT",tmp_path)
    monkeypatch.setattr(op.dr,"BASE",tmp_path)
    monkeypatch.setattr(op.dr,"allowed",lambda a: True)
    monkeypatch.setattr(op,"read",lambda p:{})
    monkeypatch.setattr(op,"active",lambda p:False)
    with pytest.raises(RuntimeError):
        op.check_peer({"status":status})


@pytest.mark.parametrize("age,permit",[(0,True),(1019,True),(1020,False),(1200,False),(-10,False)])
def test_rotation_during_cooldown(tmp_path,monkeypatch,age,permit):
    monkeypatch.setattr(op.dr,"ROOT",tmp_path)
    monkeypatch.setattr(op.dr,"BASE",tmp_path)
    monkeypatch.setattr(op.dr,"allowed",lambda a: True)
    monkeypatch.setattr(op,"read",lambda p:{})
    monkeypatch.setattr(op,"active",lambda p:False)
    monkeypatch.setattr(op,"now",lambda:op._kill)
    state={"status":"PAUSED","last":{"reason":"EXTERNAL_ROOT","utc":ts(-age)}}
    if permit:
        op.check_peer(state)
    else:
        with pytest.raises(RuntimeError):
            op.check_peer(state)


@pytest.mark.parametrize("change",["ok","wrong_job","no_phase","leftover_result","lost_lease","terminal"])
def test_peer_already_inside_training(tmp_path,monkeypatch,change):
    root=tmp_path/"b"
    root.mkdir()
    f=root/"attempt"
    f.mkdir()
    if change=="terminal":
        (f/"outcome.json").touch()
    jid="3293762.pbs1"
    reads={"state.json":{},"grant.json":{"id":jid},"owner.json":{"id":jid},
           "result.json":{"status":"PASS" if change=="leftover_result" else "RUNNING"}}
    monkeypatch.setattr(op.dr,"ROOT",tmp_path)
    monkeypatch.setattr(op.dr,"BASE",tmp_path)
    monkeypatch.setattr(op.dr,"allowed",lambda a: True)
    monkeypatch.setattr(op.dr.pw,"bound",lambda a,j:f)
    monkeypatch.setattr(op.dr.hand,"_request",lambda *args:{"root":str(root)})
    monkeypatch.setattr(op.dr.hand.vh,"_phases",lambda f:[] if change=="no_phase" else [{"event":"START"}])
    monkeypatch.setattr(op,"read",lambda p:reads[p.name])
    monkeypatch.setattr(op,"active",lambda p:change!="lost_lease" or p.parent!=root)
    state={"status":"GRANTED","job":{"id":"bad" if change=="wrong_job" else jid, "arm":"b", "name":"0390_di_b2r",
                                        "queue":"reserved","revision":op.TRAIN,"dual_training":True}}
    if change=="ok":
        op.check_peer(state)
    else:
        with pytest.raises(RuntimeError):
            op.check_peer(state)


@pytest.fixture
def acquire(case):
    case.update(first=95, reason=op.ACQUIRE)
    for e in case['events']:
        e["stage"]="student_generation"
    case["events"][:0]=[dict(stage="student_weight_sync", event="FINISH", step=i) for i in range(95,99)]
    case["events"][-1].update(error_type="RayTaskError(ActorUnavailableError)", error=(
        'ray::PhasedAgentLoopWorker.generate_sequences() (pid=101)\n'
        '  File "/site/verl/workers/rollout/llm_server.py", line 121, in generate\n'
        '    server_id, server = await self._acquire_server(\n    ^^^^^^^^\n'
        f'  File "{op.dr.pc.cw.RELEASE}/direct_verl/scale_topology.py", line 249, in _acquire_server\n'
        '    rank, handle = await self._load_balancer.acquire.remote(\n    ^^^^^^\n'
        'ray.exceptions.ActorUnavailableError: The actor 721a8f654971b78cab2ac75301000000 is unavailable: '
        'The actor is temporarily unavailable: RpcError: RPC error: Cancelling all calls rpc_code: 14. '
        'The task may or may not have been executed on the actor.'))
    return case


def test_acquire(acquire):
    assert op.verify_cause(**acquire) == "RAY_ACQUIRE_CANCELLED"


@pytest.mark.parametrize("change", ["missing_sync","wrong_origin","other_error","wrong_code","earlier_error",
                                   "wrong_stage","signal","late","before","after_exit","stale","wrong_type"])
def test_ambiguous_acquire(acquire,change):
    c=acquire
    start,err=c["events"][-2:]
    if change=="missing_sync": del c["events"][2]
    if change=="wrong_origin": err["error"]=err["error"].replace("direct_verl/","another/")
    if change=="other_error": err["error"]=err["error"].replace('\n','\n    RuntimeError: failure\n',1)
    if change=="wrong_code": err["error"]=err["error"].replace("rpc_code: 14","rpc_code: 13")
    if change=="earlier_error": c["events"][0]["error"]="CUDA error"
    if change=="wrong_stage": err["stage"]=start["stage"]="validation_generation"
    if change=="signal": c["outcome"]["signals"]=[]
    if change=="late": err["utc"]=ts(17); c["outcome"]["utc"]=ts(20)
    if change=="before": err["utc"]=ts(-1)
    if change=="after_exit": err["utc"]=ts(5)
    if change=="stale": c["outcome"]["result_sha"]="unknown"
    if change=="wrong_type": err["error_type"]="SystemExit"
    with pytest.raises(RuntimeError):
        op.verify_cause(**c)


@pytest.mark.parametrize("change",["ok","role","queue","other","running","lease","boot","grant","parent"])
def test_waiting_peer(tmp_path,monkeypatch,change):
    job=dict(id="3296722.pbs1",arm="b",queue="reserved",dual_training=True,revision=op.TRAIN,name="0390_di_b2r")
    if change=="role": job["arm"]="a"
    if change=="queue": job["queue"]="spot"
    if change=="other": job["id"]="3296723.pbs1"
    if change in ("boot","grant"): (tmp_path/(change+".json")).touch()
    monkeypatch.setattr(op.dr,"allowed",lambda a: True)
    monkeypatch.setattr(op,"read",lambda p:dict(job=job,status="STANDBY",pbs="R" if change=="running" else "Q") if p.name=="reserved.json" or change=="parent" else {})
    monkeypatch.setattr(op,"active",lambda p:change=="lease")
    monkeypatch.setattr(op.dr.pw,"bound",lambda a,j:tmp_path)
    if change=="ok":
        assert op.waiting_peer()==job
    else:
        with pytest.raises(RuntimeError): op.waiting_peer()
