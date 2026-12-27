import os
from pathlib import Path
import pytest
from direct_verl import p01_control as c


@pytest.fixture
def env(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'BASE',tmp_path)
    monkeypatch.setattr(c,'SOURCE',tmp_path/'source')
    monkeypatch.setattr(c,'verify_request',lambda r:None)
    monkeypatch.setattr(c,'verify_inputs',lambda r:True)
    monkeypatch.setattr(c.plan,'sources',lambda:'digest')
    monkeypatch.setattr(c,'admission',lambda cl,q:None)
    c.write(tmp_path/'prepared.json',{})
    c.write(tmp_path/'enabled.json',dict(proof=c.sha(tmp_path/'prepared.json')))
    for arm in 'ab':
        c.write(c.SOURCE/arm/'plan.json',dict(identity=arm,sampler_identity=arm,manifest='/fake',
            manifest_id='manifest',manifest_sha='sum',python='/x',upstream='/up',verl_src='/v',
            tau=1,probe_result_sha='probe'))
    return tmp_path


class Client:
    def __init__(self):
        self.jobs={}
        self.rows={}
        self.retired=[]
    def submit(self,job,continuation):
        assert continuation(job)
        jid=str(len(self.jobs)+1)+'.pbs1'
        self.jobs[jid]=job
        self.rows[jid]=dict(job_state='Q')
        c.write(Path(job['folder'])/'intent.json',dict(job=job))
        c.write(Path(job['folder'])/'submitted.json',dict(id=jid))
        return jid
    def observe(self,job):
        return self.rows[job['id']]
    def reconcile(self,job):
        return c.read(Path(job['folder'])/'submitted.json')['id']
    def cancel_queued(self,job,authorize,held_sibling):
        assert authorize()
        self.retired.append(job['id'])
        c.write(Path(job['folder'])/'revoked.json',dict(id=job['id']))
        self.rows[job['id']]=dict(job_state='F')
    def command(self,cmd):return ''


@pytest.mark.parametrize('case',c.CASES)
@pytest.mark.parametrize('q',c.QUEUES)
def test_script(env,case,q):
    req=c.build(case,q,'a'*32)
    txt=c.cw.render(req)
    assert 'select=2' in txt and '03:00:00' in txt and '0390_dp_'+case+q[0] in txt
    assert ('#PBS -q '+c.pbs.QUEUES[q]) in txt
    assert ('RTYPE=rt_HF' in txt)==(q=='reserved')
    assert 'direct_verl.p01_control worker' in txt and req['limit']==int(case[1:])+1
    assert Path(req['folder']).parents[1]==env/case


def test_routing_requires_vllm_prefix_cache(env, monkeypatch):
    from d4_mopd import DOMAINS, phase_runtime as phase
    from d4_mopd.spec import load_spec
    from direct_verl import scale_topology as top

    verl = os.environ.get("D4_MOPD_VERL_SRC", str(Path(__file__).resolve().parents[3] / "upstream_verl"))
    monkeypatch.syspath_prepend(verl)
    manifest = dict(spec=load_spec(), verl_src=verl, max_prompt_tokens=4096,
                    data={s: [str(env / (s + ".parquet"))] for s in ("train", "validation", "test")},
                    student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
                    manifest_path=str(env / "manifest.json"), identity="original")
    with top.install():
        cfg = c.plan.compose(manifest, c.build("a10", "spot", "a"*32))
        roll = cfg.actor_rollout_ref.rollout
        assert roll.enable_rollout_routing_replay and roll.enable_prefix_caching is True
        assert top.validate_config(cfg) == 2
        roll.enable_prefix_caching = False
        with pytest.raises(phase.PhaseContractError, match="Invalid isolated joint diagnostic"):
            top.validate_config(cfg)


def test_no_duplicate(env):
    cl=Client()
    for _ in range(2):
        for case in c.CASES:c.cycle(case,cl)
    assert [j['case'] for j in cl.jobs.values()]==['a10','a10']
    assert {j['queue'] for j in cl.jobs.values()}==set(c.QUEUES)
    c.write(env/'a10/owner.json',dict(id='1.pbs1',queue='spot'))
    cl.rows['1.pbs1']=dict(job_state='R')
    c.cycle('a10',cl)
    assert cl.retired==['2.pbs1']
    c.cycle('a10',cl)
    assert len(cl.jobs)==2


def test_automatic_fanout(env,monkeypatch):
    cl=Client()
    c.cycle('a10',cl)
    f=Path(cl.jobs['1.pbs1']['folder'])
    c.write(env/'a10/owner.json',dict(id='1.pbs1',queue='spot'))
    c.write(f/'accepted.json',dict(id='1.pbs1',proof='proof'))
    monkeypatch.setattr(c,'verify_results',lambda r:'proof')
    cl.rows['1.pbs1']=dict(job_state='F',Exit_status=0)
    for case in c.CASES:c.cycle(case,cl)
    assert c.passed('a10')
    assert sorted((v['case'],v['queue']) for v in cl.jobs.values())==[(k,q) for k in c.CASES for q in sorted(c.QUEUES)]
    c.write(f/'accepted.json',dict(id='1.pbs1',proof='bad'))
    with pytest.raises(c.pbs.Unknown):c.eligible('a55')


def test_application_failure_stops_children(env):
    cl=Client()
    c.cycle('a10',cl)
    cl.rows['1.pbs1']=dict(job_state='F',Exit_status=1)
    for case in c.CASES:c.cycle(case,cl)
    assert (env/'a10/blocked.json').is_file() and len(cl.jobs)==2 and cl.retired==['2.pbs1']


def test_admin_interrupt_keeps_other_candidate_and_waits(env,monkeypatch):
    cl=Client()
    c.cycle('a10',cl)
    c.write(env/'a10/owner.json',dict(id='2.pbs1',queue='reserved'))
    cl.rows['2.pbs1']=dict(job_state='F',Exit_status=271,comment='terminated by root@login3')
    c.cycle('a10',cl)
    assert len(cl.jobs)==2 and not c.read(env/'a10/owner.json')
    assert (env/'a10/spot.json').exists()
    monkeypatch.setattr(c.time,'time',lambda:c.read(env/'a10/reserved_retry.json')['after']+1)
    c.cycle('a10',cl)
    assert len(cl.jobs)==3 and cl.jobs['3.pbs1']['queue']=='reserved'


def test_loss_of_observation_no_replacement(env):
    cl=Client()
    c.cycle('a10',cl)
    cl.rows.pop('1.pbs1')
    c.cycle('a10',cl)
    assert len(cl.jobs)==2 and 'spot' in c.read(env/'a10/poll.json')['errors']


def test_unknown_cannot_cancel(env):
    cl=Client()
    c.cycle('a10',cl)
    job=cl.jobs['1.pbs1']
    c.write(env/'a10/spot.json',dict(job,folder='/foreign'))
    c.cycle('a10',cl)
    assert not cl.retired and len(cl.jobs)==2 and c.read(env/'a10/poll.json')['errors']


@pytest.fixture
def followup(env,monkeypatch):
    old=env/('direct_p01_'+c.PREDECESSOR)
    new=env/'direct_p01_new'
    monkeypatch.setattr(c,'BASE',new)
    c.write(new/'prepared.json',dict(predecessor=c.PREDECESSOR,revision=c.REV,
                                     cases={'a55':'a','b50':'b'}))
    c.write(new/'enabled.json',dict(proof=c.sha(new/'prepared.json')))
    for case in c.FOLLOWUPS:
        c.write(old/case/'STOP',c.fence(case))
    return old,new


def test_followups_both_queues_before_a10(followup):
    old,new=followup
    cl=Client()
    for _ in range(2):
        for case in c.CASES:c.cycle(case,cl)
    assert [(j['case'],j['queue']) for j in cl.jobs.values()]==[
        (c1,q) for c1 in ('a55','b50') for q in ('spot','reserved')]
    assert not c.enabled('a10') and not c.done()
    assert set(c.snapshot()['cases'])=={'a55','b50'}
    assert not (old/'a10').exists()
    c.write(new/'a55/owner.json',dict(id='1.pbs1',queue='spot'))
    cl.rows['1.pbs1']=dict(job_state='R')
    c.cycle('a55',cl)
    assert cl.retired==['2.pbs1']
    assert (new/'b50/reserved.json').exists()


@pytest.mark.parametrize('bad',['missing','wrong','proof'])
def test_followups_require_both_fences(followup,bad):
    old,new=followup
    stop=old/'a55/STOP'
    if bad=='missing':stop.unlink()
    if bad=='wrong':c.write(stop,c.fence('b50'))
    if bad=='proof':c.write(stop,dict(c.fence('a55'),proof='other'))
    with pytest.raises(c.pbs.Unknown):c.enabled('b50')


def test_followup_no_extra_job_after_done(followup,monkeypatch):
    old,new=followup
    monkeypatch.setattr(c,'passed',lambda case:case in c.FOLLOWUPS)
    for case in c.FOLLOWUPS:c.write(new/case/'pass.json',{})
    assert c.done()
    c.write(new/'b50/spot.json',{'pending':True})
    assert not c.done()


def test_followups_keep_other_queue_after_admin(followup):
    old,new=followup
    cl=Client()
    c.cycle('b50',cl)
    c.write(new/'b50/owner.json',dict(id='2.pbs1',queue='reserved'))
    cl.rows['2.pbs1']=dict(job_state='F',Exit_status=271,comment='Job run at node and terminated by root@login2')
    c.cycle('b50',cl)
    assert len(cl.jobs)==2 and not c.read(new/'b50/owner.json')
    assert (new/'b50/spot.json').exists() and not (new/'b50/reserved.json').exists()
    assert c.read(new/'b50/reserved_retry.json')['after']>c.time.time()+1190
