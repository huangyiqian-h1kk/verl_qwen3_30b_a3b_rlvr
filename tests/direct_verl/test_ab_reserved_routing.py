from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace as NS

import pytest
from direct_verl import reserved_policy as p
from d3_mopd.pbs import PBS, read, write, sha, Unknown

@pytest.fixture
def env(tmp_path, monkeypatch):
    pc = NS(BASE=tmp_path, ROOT=tmp_path/'root', LOG=tmp_path/'log', PRIOR='prior',
            REV='new', stopped=lambda:False, pw=Mock())
    old = Mock(BASE=pc.BASE, ROOT=pc.ROOT)
    old.stopped.return_value = False
    old.latest.return_value = 55
    old.hand.retirement_path.return_value = tmp_path/'retire'
    old.hand._request.return_value = None
    old.hand._slot.side_effect = lambda r,j,q: Path(j['folder'])
    old.pw.bound.side_effect = lambda a,j: Path(j['folder'])
    monkeypatch.setattr(p.gate,'require',lambda:'pass')
    monkeypatch.setattr(p.gate,'certificate',lambda:tmp_path/'cert')
    monkeypatch.setattr(p.gate,'test_dir',lambda res:tmp_path/str(res))
    monkeypatch.setattr(p.gate,'job_info',lambda res:dict(id=str(res)))
    monkeypatch.setattr(p.gate,'qualify',Mock(return_value='pass'))
    def job(queue):
        f=tmp_path/'root/a/attempts'/queue
        write(f/'stage.pbs','script')
        return dict(arm='a',id=queue,queue=queue,folder=str(f),script_sha=sha(f/'stage.pbs'),revision='prior')
    spot,r = job('spot'),job('reserved')
    write(tmp_path/'a/state.json',dict(job=spot,status='STANDBY'))
    write(tmp_path/'a/reserved.json',dict(job=r,status='STANDBY'))
    c=PBS(tmp_path/'events')
    obs={'spot':'Q','reserved':'Q'}
    monkeypatch.setattr(c,'observe',lambda j:dict(job_state=obs[j['queue']]))
    monkeypatch.setattr(c,'command',Mock())
    return NS(pc=pc,old=old,c=c,spot=spot,r=r,obs=obs,rs=tmp_path/'a/reserved.json',root=tmp_path)

@pytest.mark.parametrize('case',['no_receipt','active','fail','spot','reserved'])
def test_gates(env,case,monkeypatch):
    t=env
    if case!='no_receipt':
        write(t.root/str(case=='reserved')/'accepted.json',{})
    t.c.observe=lambda j:dict(job_state='R' if case=='active' else 'F', Exit_status=271 if case=='fail' else 0)
    assert p.admission(t.pc,t.c) == ('pass' if case in ('spot','reserved') else None)
    if case in ('spot','reserved'):
        p.gate.qualify.assert_called_once_with(t.c,case=='reserved')
    else:
        p.gate.qualify.assert_not_called()

@pytest.mark.parametrize('case',['eligible','spotlive','reservedlive','boot','owner','grant','nocert','raced','revoked'])
def test_only_unstarted_reserved_can_yield(env,case):
    t=env
    if case in ('spotlive','reservedlive'):
        t.obs[case[:-4]]='R'
    if case in ('boot','owner','grant','revoked'):
        write(Path(t.r['folder'])/(case+'.json'),{})
    if case=='raced':
        calls=iter(['Q','Q','Q','Q','R'])
        t.c.observe=lambda j:dict(job_state=next(calls))
    p.queued_upgrade(t.pc,t.old,None if case=='nocert' else 'pass',t.c)
    if case=='eligible':
        t.c.command.assert_called_once_with(['qdel','reserved'])
        assert read(t.root/'retire')['qualification_sha']=='pass'
        assert read(Path(t.r['folder'])/'revoked.json')['id']=='reserved'
    else:
        t.c.command.assert_not_called()
        assert not (t.root/'retire').exists()
    assert not (Path(t.spot['folder'])/'revoked.json').exists()

def test_routes_keep_existing_ledger(env):
    t=env
    assert p.route(t.pc,t.old,'a','pass') is t.old
    assert p.route(t.pc,t.old,'b','pass') is t.old
    write(t.rs,dict(status='PAUSED'))
    assert p.route(t.pc,t.old,'a',None) is t.old
    assert p.route(t.pc,t.old,'a','pass') is t.pc
    write(t.rs,dict(status='PENDING',folder=t.r['folder']))
    write(Path(t.r['folder'])/'intent.json',dict(job=t.r))
    assert p.route(t.pc,t.old,'a','pass') is t.old
    write(t.rs,dict(job=dict(t.r,dual_training=True,qualification_sha='pass',revision='new')))
    assert p.route(t.pc,t.old,'a','pass') is t.pc
    with pytest.raises(Unknown):
        p.route(t.pc,t.old,'a',None)

@pytest.mark.parametrize('a',['a','b'])
def test_wiring(env,a,monkeypatch):
    t=env
    runner=Mock()
    monkeypatch.setattr(p.cooldown,'arm_tick',runner)
    p.run(t.pc,t.old,a,t.c)
    runner.assert_called_once_with(t.old,a,t.c)
