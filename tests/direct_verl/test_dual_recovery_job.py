"""A separate 2-node non-promotable test, never a new production candidate."""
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
                           verl_src='verl',tau=0.1,probe_result_sha='probe'))


def test_render(req):
    assert cw.allocation(req) == (2,3)
    assert plan.request_nodes(req) == 2 and not cw.three_spot(req)
    text = cw.render(req)
    assert '#PBS -q rt_HF\n' in text and '#PBS -l select=2\n' in text
    assert '#PBS -l walltime=03:00:00\n' in text and '#PBS -N 0390_di_a2test\n' in text
    assert 'direct_verl.dual_recovery worker' in text
    assert 'priority_control' not in text and 'qdel' not in text and 'qsub' not in text


@pytest.mark.parametrize('key,value', [
    ('nodes',3),('hours',24),('start',50),('limit',200),('arm','b'),('queue','reserved'),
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
        assert scale_topology.validate_config(cfg) == 2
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
            return {'5.pbs1':{'Job_Name':dual.NAME}}
        def submit(self,*a,**kw): raise AssertionError('unexpected qsub')
    monkeypatch.setattr(dual.pbs,'PBS',Client)
    monkeypatch.setattr(dual,'inputs',lambda:({'folder':req['folder']},req))
    with pytest.raises(pbs.Unknown,match='active'):
        dual.submit()
