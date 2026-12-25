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


@pytest.fixture
def update_rpc(case):
    case.update(first=80, reason=op.UPDATE_RPC)
    for e in case["events"]:
        e.update(stage="student_update",step=87)
    case["events"][:0]=[dict(stage="student_weight_sync",event="FINISH",step=i) for i in range(80,87)]
    case["events"][-1].update(error_type="ActorUnavailableError",error=(
        "The actor 141d5f712d3ecb9d26e16bc201000000 is unavailable: "
        "The actor is temporarily unavailable: RpcError: RPC error: Socket closed rpc_code: 14. "
        "The task may or may not have been executed on the actor."))
    return case


def test_update_rpc(update_rpc):
    assert op.verify_cause(**update_rpc) == "RAY_UPDATE_CANCELLED"


@pytest.mark.parametrize("change", ["sync_gap","wrong_step","no_step","prior_failure","wrong_code",
                                   "phase","extra","wrong_signal","late","before","after_exit","digest",
                                   "wrong_type","wrong_cause","already_done","wrong_result","too_early"])
def test_update_must_be_isolated_and_after_termjob(update_rpc,change):
    c=update_rpc
    events=c["events"]
    start,err=events[-2:]
    if change=="sync_gap": del events[4]
    if change=="wrong_step": start["step"]=err["step"]=88
    if change=="no_step": start["step"]=err["step"]=0
    if change=="prior_failure": events[1]["error_type"]="SystemExit"
    if change=="wrong_code": err["error"]=err["error"].replace("rpc_code: 14","rpc_code: 13")
    if change=="phase": start["stage"]=err["stage"]="validation_generation"
    if change=="extra": err["error"]+="\nCUDA out of memory"
    if change=="wrong_signal": c["outcome"]["signals"]=[9]
    if change=="late": err["utc"]=ts(17); c["outcome"]["utc"]=ts(18)
    if change=="before": err["utc"]=ts(-1)
    if change=="after_exit": err["utc"]=ts(8)
    if change=="digest": c["digest"]="altered"
    if change=="wrong_type": err["error_type"]="WorkerCrashedError"
    if change=="wrong_cause": c["reason"]=op.INTERRUPTED
    if change=="already_done": start["step"]=err["step"]=86
    if change=="wrong_result": c["result"]["status"]="FAIL"
    if change=="too_early": err["utc"]=ts(.01)
    with pytest.raises(RuntimeError):
        op.verify_cause(**c)


@pytest.mark.parametrize("change",["ok","missing","extra","late","wrong_sync","wrong_id","failed",
                                   "bad_count","bad_verifier","stale","unpublished"])
def test_update_prefix(tmp_path,change):
    req=dict(start=80,identity="run")
    for n in (80,81):
        op.write(tmp_path/f"sync_{n}.json",dict(status="PASS",step=n,identity="run",replicas=4,at_utc=ts(n-85)))
    s=tmp_path/"sync_81.json"
    sync=op.read(s)
    if change=="late": sync["at_utc"]=ts(1)
    if change=="wrong_sync": sync["replicas"]=6
    if change=="stale": sync["step"]=80
    op.write(s,sync)
    u=dict(identity="run",step=81,optimizer_updates_per_rollout_batch=1,direct={"status":"PASS"},verifier={"status":"PASS"})
    if change=="wrong_id": u["identity"]="other"
    if change=="failed": u["direct"]["status"]="FAIL"
    if change=="bad_count": u["optimizer_updates_per_rollout_batch"]=2
    if change=="bad_verifier": u["verifier"]["status"]="FAIL"
    op.write(tmp_path/"update_81.json",u)
    if change=="extra": (tmp_path/"sync_82.json").touch()
    if change=="missing": s.unlink()
    if change=="unpublished": (tmp_path/"update_82.json").touch()
    if change=="ok":
        op.verify_publication(tmp_path,req,81,op._kill)
    else:
        with pytest.raises(RuntimeError):
            op.verify_publication(tmp_path,req,81,op._kill)


@pytest.mark.parametrize("failure",["none","prior_drain","precheck","still_running","halted","new_drain"])
def test_private_rotation(tmp_path,monkeypatch,failure):
    base=tmp_path/"base"
    base.mkdir()
    prior=tmp_path/"operators"/op.PREVIOUS_OPERATOR
    prior.mkdir(parents=True)
    current=tmp_path/"operators"/"current"
    current.mkdir()
    monkeypatch.setattr(op.dr,"BASE",base)
    monkeypatch.setattr(op.dr,"EXEC",tmp_path)
    monkeypatch.setattr(op.dr,"STOP",tmp_path/"old_STOP")
    monkeypatch.setattr(op.dr,"JOURNAL",tmp_path/"journal")
    monkeypatch.setattr(op,"FILE",current/"direct_dual_signal.py")
    monkeypatch.setattr(op.dr.pc,"stopped",lambda: failure=="halted")
    monkeypatch.setattr(op,"active",lambda path:failure=="still_running")
    monkeypatch.setattr(op,"precheck",Mock(side_effect=RuntimeError("blocked") if failure=="precheck" else None))
    monkeypatch.setattr(op.dr,"spawn",Mock())
    op.write(op.dr.STOP,op.dr.POLICY)
    if failure=="prior_drain": (prior/"DRAIN").write_text("keep")
    if failure=="new_drain": (current/"DRAIN").touch()
    if failure=="still_running": monkeypatch.setattr(op.time,"monotonic",Mock(side_effect=[0,211]))
    if failure=="none":
        op.upgrade()
        op.dr.spawn.assert_called_once_with("supervise")
        assert op.read(prior/"DRAIN")["operator"]==op.REV
    else:
        with pytest.raises((FileExistsError,RuntimeError)):
            op.upgrade()
        op.dr.spawn.assert_not_called()
    assert not (tmp_path/"STOP").exists()
    assert not (base/"STOP").exists()
    if failure=="prior_drain": assert (prior/"DRAIN").read_text()=="keep"
    if failure=="precheck": assert not (prior/"DRAIN").exists()


@pytest.fixture
def init_rpc(update_rpc):
    c=update_rpc
    events=[dict(stage=s,event=e,teacher="math",utc=ts(-40+i))
            for i,(s,e) in enumerate([("teacher_init","START"),("teacher_init","FINISH"),
                                       ("teacher_initial_sleep","START"),("teacher_initial_sleep","FINISH")])]
    events.append(dict(stage="teacher_init",event="START",teacher="if",utc=ts(-30)))
    err=c["events"][-1]
    events.append(dict(stage="teacher_init",event="ERROR",teacher="if",utc=ts(3.2),
                       error_type=err["error_type"],error=err["error"].replace("Socket closed","Cancelling all calls")))
    c.update(first=95,events=events)
    return c


@pytest.mark.parametrize("count",[0,1,2,3])
def test_teacher_interrupt(init_rpc,count):
    e=init_rpc["events"]
    domains=op.dr.receipts.DOMAINS
    prefix=[dict(z,teacher=d) for d in domains[:count] for z in e[:4]]
    init_rpc["events"]=prefix+[dict(z,teacher=domains[count]) for z in e[-2:]]
    assert op.verify_cause(**init_rpc)=="RAY_TEACHER_INIT_CANCELLED"


@pytest.mark.parametrize("change", ["missing","prior","changed_teacher","wrong_order","sync","bad_phase","signal",
                                    "too_early","too_late","wrong_error","wrong_driver","training_step","mixed"])
def test_init_is_not_general_actor_retry(init_rpc,change):
    e=init_rpc["events"]
    if change=="missing": del e[1]
    if change=="prior": e[0]["error"]="out of memory"
    if change=="changed_teacher": e[-1]["teacher"]="math"
    if change=="wrong_order": e[0]["teacher"]="if"
    if change=="sync": e[1].update(stage="student_weight_sync",step=95)
    if change=="bad_phase": e[-2]["stage"]=e[-1]["stage"]="teacher_initial_sleep"
    if change=="signal": init_rpc["outcome"]["signals"]=[]
    if change=="too_early": e[-1]["utc"]=ts(-3)
    if change=="too_late": e[-1]["utc"]=ts(16)
    if change=="wrong_error": e[-1]["error"]="CUDA out of memory"
    if change=="wrong_driver": init_rpc["result"]["status"]="FAIL"
    if change=="training_step": e[-1]["step"]=e[-2]["step"]=96
    if change=="mixed": e[-1]["error"]+="\nCUDA error"
    with pytest.raises(RuntimeError):
        op.verify_cause(**init_rpc)


@pytest.mark.parametrize("change",["none","active","prior_job","name","job_id","queue","pbs","boot","owner",
                                   "revision","grant","submitted","arm","folder","dual","outcome","terminal"])
def test_private_rotation_queued_peer(tmp_path,monkeypatch,change):
    monkeypatch.setattr(op.dr,"ROOT",tmp_path)
    monkeypatch.setattr(op.dr,"BASE",tmp_path)
    monkeypatch.setattr(op.dr,"allowed",lambda a:a=="b")
    monkeypatch.setattr(op.dr.pw,"bound",lambda a,j:tmp_path)
    monkeypatch.setattr(op,"active",lambda p:change=="active")
    jid="3305905.pbs1"
    op.write(tmp_path/"submitted.json",dict(id="3305904.pbs1" if change=="submitted" else jid))
    (tmp_path/"b").mkdir()
    op.write(tmp_path/"b"/"state.json",dict(job=change=="prior_job"))
    job=dict(id=jid,arm="b",name="0390_di_b2r",dual_training=True,queue="reserved",revision=op.TRAIN,folder=str(tmp_path))
    if change in ("name","queue","revision","arm","folder"):job[change]="wrong"
    if change=="dual":job["dual_training"]=False
    if change=="job_id":job["id"]="invalid"
    if change in ("grant","owner","boot","terminal","outcome"):(tmp_path/(change+".json")).touch()
    rs=dict(job=job,folder=str(tmp_path),status="STANDBY",pbs="R" if change=="pbs" else "Q")
    if change=="none":
        op.check_peer(rs)
    else:
        with pytest.raises(RuntimeError):
            op.check_peer(rs)
