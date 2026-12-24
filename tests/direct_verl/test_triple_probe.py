"""A separate 3-node non-promotable test, never a new production candidate."""
from pathlib import Path
import os
import sys
import pytest

from direct_verl import dual_recovery as dual, control_worker as cw, plan
from d3_mopd import pbs
from d4_mopd import DOMAINS
from d4_mopd.spec import load_spec

@pytest.fixture
def req(tmp_path, monkeypatch):
    release = tmp_path.resolve() / 'releases' / ('e' * 40)
    release.mkdir(parents=True)
    monkeypatch.setattr(cw,'RELEASE',release)
    monkeypatch.setattr(plan,'sources',lambda: 'hash')
    return dual.build(dict(identity='a', sampler_identity='sampler', manifest='file',
                           manifest_id='id', manifest_sha='sha', python=sys.executable, upstream='ref',
                           verl_src='verl',tau=0.1,probe_result_sha='probe'),triple=True)


def test_render(req):
    assert cw.allocation(req) == (3,3)
    assert plan.request_nodes(req) == 3 and not cw.three_spot(req)
    text = cw.render(req)
    assert '#PBS -q rt_HF\n' in text and '#PBS -l select=3\n' in text
    assert '#PBS -l walltime=03:00:00\n' in text and '#PBS -N 0390_di_3fast\n' in text
    assert 'direct_verl.dual_recovery worker' in text
    assert 'priority_control' not in text and 'qdel' not in text and 'qsub' not in text


@pytest.mark.parametrize('key,value', [
    ('nodes',2),('triple_probe',1),('dual_training',True),('dual_recovery',True),('nodes',4),('hours',24),('start',50),('limit',200),('arm','b'),('queue','reserved'),
    ('stage','train'),('fast_validation',False),('validation_only',True),('flex',True),
    ('job_name','0390_di_b3r'),('root','/private/b'),('folder','/private/b/attempts/x'),
    ('dual_recovery',1),('revision','1'*40),('schema',cw.THREE_SCHEMA)])
def test_recovery_fail_closed(req,key,value):
    with pytest.raises(pbs.Unknown):
        cw.render(dict(req, **{key:value}))


def test_compose_native(req,tmp_path):
    from direct_verl import scale_topology
    from d4_mopd.preflight import validate_native_config
    upstream = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
    sys.path.append(str(upstream))
    manifest = dict(spec=load_spec(), verl_src=str(upstream), max_prompt_tokens=4096,
                    data={s:[str(tmp_path/(s+'.parquet'))] for s in ('train','validation','test')},
                    student={'path':'student'}, teachers={d:{'path':d} for d in DOMAINS},
                    manifest_path=str(tmp_path/'manifest.json'),identity='original')
    with scale_topology.install():
        cfg = plan.compose(manifest,req)
        assert scale_topology.validate_config(cfg) == 3
        assert cfg.mopd.triple_probe and not cfg.mopd.get("dual_recovery")
        assert validate_native_config(cfg)['optimizer_updates_per_rollout_batch'] == 1
        assert cfg.mopd.run_dir == req['root'] == cfg.mopd.control_root
        assert cfg.trainer.default_local_dir == req['root']+'/checkpoints'
        assert cfg.trainer.validation_data_dir == req['folder']+'/validation_generations'
        assert cfg.mopd.direct_arm == 'a' and cfg.mopd.direct_tau == req['tau']
        assert cfg.data.val_batch_size == 1024 and cfg.data.train_batch_size == 2048


def test_duplicate_job_guard(req,monkeypatch):
    class Client:
        def __init__(self,path): pass
        def live(self):
            return {'5.pbs1':{'Job_Name':dual.TRIPLE_NAME}}
        def submit(self,*a,**kw): raise AssertionError('unexpected qsub')
    monkeypatch.setattr(dual.pbs,'PBS',Client)
    monkeypatch.setattr(dual,'inputs',lambda:({'folder':req['folder']},req))
    with pytest.raises(pbs.Unknown,match='active'):
        dual.submit()


def test_three_node_comparison_charges_weight_copy():
    from direct_verl import triple_performance as perf
    m = dict(scale_reference_seconds=440,scale_comparison_seconds=10)
    actual = perf.compare(1500,800,m,6867747,50)
    assert actual["estimated_step_seconds"] == 1100
    assert actual["estimated_update_seconds"] == 350
    assert actual["raw_step_seconds"] == 1550
    assert actual["estimated_node_hours"] == 3300/3600
    assert actual["comparisons"]["3"]["generated_ratio"] == 1
    assert actual["comparisons"]["2"]["node_hours_ratio"] == 3300/(2*1858.481236)
    with pytest.raises(RuntimeError):
        perf.compare(1500,800,m,6867747,0)


def test_triple_placement_and_handoff():
    from direct_verl.scale_topology import _verify_triple_placement
    devices = [(str(i//8),str(i)) for i in range(24)]
    fields = dict(student_devices=devices,teacher_devices=devices[8:16])
    rewards = [dict(node=n,devices=devices[n*8-8:n*8]) for n in (2,3)]
    def row(stage,step=None,node=None,event="VERIFIED"):
        return dict(stage=stage,event=event,step=step,node=node,
                    workers=[dict(rank=i,threads=1,buffers=2,reserved_gib=.1) for i in range(8)])
    events = [row("triple_reward_idle",55,2),row("triple_reward_idle",55,3),
              row("triple_weight_sync",55),row("joint_versions",55),row("student_sleep",event="FINISH"),
              row("teachers_wake",event="FINISH"),row("triple_reward_dispatch",56,3),
              row("teachers_sleep",event="FINISH"),row("triple_reward_dispatch",56,2),
              row("triple_reward_idle",56,2),row("triple_reward_idle",56,3),row("joint_versions",56)]
    _verify_triple_placement(fields,events,rewards)
    with pytest.raises(RuntimeError):
        _verify_triple_placement(fields,events,rewards[:1])
    events[7],events[8] = events[8],events[7]
    with pytest.raises(RuntimeError):
        _verify_triple_placement(fields,events,rewards)
