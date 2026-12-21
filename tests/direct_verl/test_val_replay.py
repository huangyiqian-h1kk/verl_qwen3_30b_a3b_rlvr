import asyncio
from pathlib import Path
import os
import sys
import pytest

from d4_mopd import DOMAINS, phase_runtime
from d4_mopd.spec import load_spec
from direct_verl import plan, scale_topology, val_replay, control_worker
from direct_verl.scale_rollout import SlotRouter

VERL=Path(os.environ.get('D4_MOPD_VERL_SRC', Path(__file__).resolve().parents[3]/'upstream_verl'))
sys.path.append(str(VERL))


def request(tmp_path,q):
    root=tmp_path/'diagnostics'/'val1024_test'/'replay'
    return dict(schema=val_replay.SCHEMA, root=str(root), revision='0'*40, validation_only=True,
                source_job=val_replay.SOURCE_JOB, stage='validation',arm='a',start=10,limit=200,
                upstream='upstream',sampler_identity='sampler',identity='test',tau=1e-5,
                nodes=3,hours=3,queue=q,job_name='0390_val1024_'+q[0],
                folder=str(root/'attempts'/('00000000_'+q)))


@pytest.mark.parametrize('q',['reserved','spot'])
def test_replay_config(tmp_path,q):
    from d4_mopd.preflight import validate_native_config
    manifest=dict(spec=load_spec(),verl_src=str(VERL),max_prompt_tokens=4096,
                  data={s:[str(tmp_path/(s+'.parquet'))] for s in ('train','validation','test')},
                  student={'path':'student'}, teachers={d:{'path':d} for d in DOMAINS},
                  manifest_path=str(tmp_path/'manifest.json'),identity='base')
    req=request(tmp_path,q)
    assert control_worker.allocation(req)==(3,3)
    with scale_topology.install():
        cfg=plan.compose(manifest,req)
        validate_native_config(cfg)
        assert cfg.trainer.val_only and cfg.data.val_batch_size==1024
        assert list(cfg.data.val_files)==manifest['data']['validation']
        assert cfg.actor_rollout_ref.rollout.agent.num_workers==8
        assert cfg.actor_rollout_ref.rollout.max_num_seqs==16
        assert cfg.actor_rollout_ref.rollout.max_num_batched_tokens==8192
        assert not cfg.trainer.del_local_ckpt_after_load
        cfg.trainer.val_only=False
        with pytest.raises(phase_runtime.PhaseContractError):
            scale_topology.validate_config(cfg)


@pytest.mark.parametrize("change",[dict(start=20),dict(stage="train"),dict(nodes=2),
                                  dict(root="/campaigns/a"),dict(arm="b"),dict(folder="/tmp")])
def test_reject_mismatches(tmp_path,change):
    with pytest.raises(RuntimeError):
        val_replay.check_request(dict(request(tmp_path,"spot"),**change))


def test_replenishes_without_waiting_for_longest():
    async def run():
        router=SlotRouter(range(6),10,means=dict.fromkeys(DOMAINS,500),validation_batch=1024)
        router.begin(10,10,list(DOMAINS)*256,True)
        tasks=[asyncio.create_task(router.acquire(str(i),i,32,65504)) for i in range(1024)]
        await asyncio.sleep(0)
        assert len(router.running)==120 and len(router.waiting)==904
        for i in [*range(1,1024),0]:
            rank,_=await tasks[i]
            if i==1023:
                assert '0' in router.running
            router.complete(str(i),rank,i+1,10)
        rows,report=router.finish(10)
        assert [r[1] for r in rows]==list(range(1,1025))
        assert report['queue_peak']==904 and max(r['peak'] for r in report['by_replica'])==20
        assert router.last==10 and router.means==dict.fromkeys(DOMAINS,500)
        for args in [(10,10,list(DOMAINS)*256,True),(11,10,list(DOMAINS)*512,False)]:
            with pytest.raises(phase_runtime.PhaseContractError):
                router.begin(*args)
    asyncio.run(asyncio.wait_for(run(),10))
