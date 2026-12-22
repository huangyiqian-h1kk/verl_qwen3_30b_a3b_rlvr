"""Recover only the observed self-retirement of B3277332 and the ungranted SPOT standby exit."""
from pathlib import Path
import sys
from d3_mopd.pbs import PBS, check, lock, read, sha, stamp, write, active
from direct_verl import priority_control as pc

REV = 'f53e79dca5a765ceec4eabfd8af5e49a9c6295e6'
OLD = '3277332.pbs1'
NEXT = '3277331.pbs1'
VAL = 'bdfe4f511581423ec0f4eee446e67f18b0c72523073091d8c0ea420ca3d5091f'

def run(operator, mode, verifier):
    check(pc.REV == REV and mode in ('verify','reopen') and Path.cwd()==pc.cw.RELEASE, 'release')
    prior, base, root = pc.previous(),pc.BASE/'b',pc.ROOT/'b'
    client=PBS(pc.BASE/'observation.jsonl')
    st,rs=read(base/'state.json'),read(base/'reserved.json')
    j,sj=rs['job'],st['job']
    check(j['id']==OLD and sj['id']==NEXT and rs['status']==st['status']=='BLOCKED'
          and rs['handoff']==dict(checkpoint=50,decision='BLOCKED',reason='Unexpected exit during Reserved retirement: UNCLASSIFIED'),
          'different handoff')
    f,sf=prior.pw.bound('b',j),prior.pw.bound('b',sj)
    path=prior.hand.retirement_path(base,j)
    expected={
        base/'state.json':'f987a2bdd6164e97f15b479cd51c5928d4f5c8498e816747e2518ddce08f253c',
        base/'reserved.json':'bd94662385e56c2e0059f38afff34d8b2ac63522aeb1630e6cc539a543f32410',
        path:'b9a3e4e3a94b879c4a5f03fc70957df562bc5caedd779e38b8e4cc912c42f4c2',
        f/'outcome.json':'97278f90b2701913866b08e63a80c5e1b73b4f2828729cd9c1d2be3a82fa8d91',
        f/'phase_events.jsonl':'8abd35d418f1d12f328dddeff9ec9132a4f4f2756f47659050b21b2188ea20c2',
        sf/'standby_exit.json':'8884e0043df4931048dba6594736ef14ef11943cb4782ff095121c3d9f3ce586',
        root/'validation/step_50.json':VAL,
        f/'pbs.log':'60244ba59409150b5734c057d38c9c5658d3fb9482b4f3da283a6b487cc9af14'}
    dest=base/'operator_reconcile_3277332.json'
    row,srow=client.observe(j),client.observe(sj)
    trace=client.command(['tracejob','-n','1',OLD])
    deletion='12/23/2026 05:13:30  S    Job to be deleted at request of aci18769hm@login5'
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
          and err['error_type']=='CancelledError' and err['error']==''
          and intent['completed']==52 and intent['next_save']==55
          and intent['utc'] < '2026-12-22T20:13:30.923592+00:00' < err['utc']=='2026-12-22T20:13:32.010569+00:00'
          and outcome['id']==OLD and outcome['signals']==[15] and outcome['rc']==1
          and outcome['result_sha']==sha(f/'result.json') and read(f/'result.json')['status']=='RUNNING',
          'different signal sequence')
    for pat in ('sync_*.json','update_*.json','scoring_step_*.json','influence_verifier/step_*/scores.json'):
        expected.update({p:sha(p) for p in f.glob(pat)})
    ratios=read(f/'curriculum_resume.json')['ratios']
    import json
    sampler=pc.receipts.boundary(root,read(root/'plan.json'),50)['sampler']
    check(ratios==json.loads(sampler['state_json'])['ratios'], 'B50 ratios changed')
    for step in (51,52):
        ratios=pc.receipts.check_update(f,req,step,ratios)
        sync=read(f/f'sync_{step}.json')
        check(sync['identity']==req['identity'] and sync['step']==step and sync['status']=='PASS'
              and sync['replicas']==6,'invalid sync')
    print('Verified B51/52 and six replicas. No promotion of unsaved steps.', flush=True)
    proof = verifier(prior,'b',j,sj,f,req,intent,row,trace)
    check(proof['qdel_call']=='6a83b60c47474710a31f3f8e86d9fcfe', 'Deletion identity changed')
    check(read(sf/'standby_exit.json')['id']==NEXT and read(sf/'boot.json')['id']==NEXT
          and read(root/'validation/step_50.json')['identity']==req['identity']
          and read(f/'sync_50.json')['status']=='PASS' and read(f/'resume.json')['step']==50,
          'unverified B50')
    with lock(pc.BASE/'launch.lock'),lock(base/'retirement.lock'),lock(root/'guardian/writer.lock'),lock(root/'writer.lock'):
        check(not pc.stopped() and prior.pw.authorized('b') and prior.hand._fenced(root,base)
              and pc.latest('b')==50 and not dest.exists() and {p.name for p in f.glob('update_*.json')}=={'update_51.json','update_52.json'}
              and not any((folder/name).exists() for folder in (sf,f)
                          for name in ('terminal.json','worker_error.json','driver_done.json'))
              and not any((sf/n).exists() for n in ('owner.json','grant.json','result.json','outcome.json','training_binding.json','request.json'))
              and not any(r['Job_Name'] in (j['name'],sj['name']) for r in client.live().values())
              and all(not p.is_symlink() and sha(p)==h for p,h in expected.items()),'changed files or live B')
        check(active(pc.BASE/'watch.lock') and read(pc.BASE/'heartbeat.json')['revision']==REV
              and read(pc.BASE/'heartbeat.json')['handoff_revision']=='8d1effdf615a00094de93d58136fd12c33cc36cf',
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
                        error=err,proof=proof,rows=[row,srow],**stamp()))
        write(f/'terminal.json',terminal)
        write(sf/'terminal.json',standby)
        write(base/'reserved.json',retired)
        write(base/'state.json',ready)
        print('B handed to supervisor for replacement SPOT and Reserved. No manual qsub.',dest)

if __name__=='__main__':
    import hashlib
    source=sys.stdin.buffer.read()
    check(hashlib.sha256(source).hexdigest()=='7f8252ee02a1bbcf0f06bb0f6d97f326022666f3f42fd20a986d32ea7a9cbc4c','verifier changed')
    scope={}
    exec(compile(source,'ab_planned_ray_exit.py','exec'),scope)
    run(*sys.argv[1:],scope['_verify'])
