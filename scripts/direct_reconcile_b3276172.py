"""Recover only the observed self-retirement of B3276172 and the ungranted SPOT standby exit."""
from pathlib import Path
import sys
from d3_mopd.pbs import PBS, check, lock, read, sha, stamp, write, active
from direct_verl import priority_control as pc

REV = 'f53e79dca5a765ceec4eabfd8af5e49a9c6295e6'
OLD = '3276172.pbs1'
NEXT = '3268192.pbs1'
VAL = 'bdfe4f511581423ec0f4eee446e67f18b0c72523073091d8c0ea420ca3d5091f'

def run(operator, mode):
    check(pc.REV == REV and mode in ('verify','reopen') and Path.cwd()==pc.cw.RELEASE, 'release')
    prior, base, root = pc.previous(),pc.BASE/'b',pc.ROOT/'b'
    client=PBS(pc.BASE/'observation.jsonl')
    st,rs=read(base/'state.json'),read(base/'reserved.json')
    j,sj=rs['job'],st['job']
    check(j['id']==OLD and sj['id']==NEXT and rs['status']==st['status']=='BLOCKED'
          and rs['handoff']==dict(checkpoint=50,decision='BLOCKED',reason='Conflicting Reserved phase failure'),
          'different handoff')
    f,sf=prior.pw.bound('b',j),prior.pw.bound('b',sj)
    path=prior.hand.retirement_path(base,j)
    expected={
        base/'state.json':'8aada542ba14c5ac9cd690f7d24b8bec6c9045a0e59b3d5bf778201648a44033',
        base/'reserved.json':'2c5d810358b7be2665285873ab51d6786a01c515bd2c2161c0426ca7df27e828',
        path:'350178027b1a075c1a82ad14cfe557db2f6348da29c558925f4e8749ed261b55',
        f/'outcome.json':'27183ba1ebf6ff645c4d6a441d1c07f8ed8253b6a177ec649b07b09a7bf9d2e3',
        f/'phase_events.jsonl':'27db7178d3c133575f7f4c05f7838f9a35f31c88ccb0319b723ce4b1d6407080',
        sf/'standby_exit.json':'7e068d3656ec1d4f1b1a2b77c8a255333fe3e6543992216fc79d023c920e18a5',
        root/'validation/step_50.json':VAL,
        f/'pbs.log':'10f47f9b389409e3368efb13dba47c83470d131704c96c37fc40f71ccb18982f'}
    dest=base/'operator_reconcile_3276172.json'
    row,srow=client.observe(j),client.observe(sj)
    trace=client.command(['tracejob','-n','1',OLD])
    deletion='12/23/2026 01:57:05  S    Job to be deleted at request of aci18769hm@login5'
    check(deletion in trace and row['job_state']==srow['job_state']=='F'
          and str(row['Exit_status'])=='271' and str(srow['Exit_status'])=='2'
          and row['comment'].endswith('terminated by aci18769hm@login5'),'unexpected PBS record')
    intent=read(path)
    req=prior.hand._request(root,j,f)
    EV=prior.hand.vh._phases(f)
    err=EV[-1]
    outcome=read(f/'outcome.json')
    check(intent['id']==OLD and intent['successor']==NEXT and intent['checkpoint']==req['start']==50
          and intent['request_sha']==sha(f/'request.json') and intent['generation_utc']==EV[-2]['utc']
          and EV[-2]['event']=='START' and err['stage']==intent['phase']=='student_generation'
          and [e for e in EV if e['event']=='ERROR']==[err]
          and err['error_type']=='RayTaskError(ActorUnavailableError)'
          and 'Socket closed rpc_code: 14' in err['error']
          and intent['utc'] < '2026-12-22T16:57:05' < err['utc']=='2026-12-22T16:57:07.535544+00:00'
          and outcome['id']==OLD and outcome['signals']==[15] and outcome['rc']==1
          and outcome['result_sha']==sha(f/'result.json') and read(f/'result.json')['status']=='RUNNING',
          'different signal sequence')
    check(read(sf/'standby_exit.json')['id']==NEXT and read(sf/'boot.json')['id']==NEXT
          and read(root/'validation/step_50.json')['identity']==req['identity']
          and read(f/'sync_50.json')['status']=='PASS' and read(f/'resume.json')['step']==50,
          'unverified B50')
    with lock(pc.BASE/'launch.lock'),lock(base/'retirement.lock'),lock(root/'guardian/writer.lock'),lock(root/'writer.lock'):
        check(not pc.stopped() and prior.pw.authorized('b') and prior.hand._fenced(root,base)
              and pc.latest('b')==50 and not dest.exists() and not list(f.glob('update_*.json'))
              and not any((folder/name).exists() for folder in (sf,f)
                          for name in ('terminal.json','worker_error.json','driver_done.json'))
              and not any((sf/n).exists() for n in ('owner.json','grant.json','result.json','outcome.json','training_binding.json','request.json'))
              and not any(r['Job_Name'] in (j['name'],sj['name']) for r in client.live().values())
              and all(not p.is_symlink() and sha(p)==h for p,h in expected.items()),'changed files or live B')
        check(active(pc.BASE/'watch.lock') and read(pc.BASE/'heartbeat.json')['revision']==REV,
              'controller changed')
        terminal=dict(decision='READY',reason='retired_for_spot',checkpoint=50,exit_status=271,
                      id=OLD,start=50,revision=prior.REV,**stamp())
        standby=dict(id=NEXT,arm='b',reason='ungranted_standby_exit_after_planned_retirement',
                     exit_status=2,granted=False,**stamp())
        ready=dict(status='PENDING',last=st['last'],retired=st['retired'],standby_exit=standby,consecutive=st['consecutive'])
        retired=dict(status='RETIRED',last=terminal,consecutive=0)
        print(mode,operator,OLD,NEXT,'B50 retained',VAL,flush=True)
        if mode=='verify':return
        write(dest,dict(operator_revision=operator,prior=[st,rs],after=[ready,retired],
                        digests={str(k):v for k,v in expected.items()},deletion=deletion,
                        error=err,rows=[row,srow],**stamp()))
        write(f/'terminal.json',terminal)
        write(sf/'terminal.json',standby)
        write(base/'reserved.json',retired)
        write(base/'state.json',ready)
        print('B handed to supervisor for replacement SPOT and Reserved. No manual qsub.',dest)

if __name__=='__main__':
    run(*sys.argv[1:])
