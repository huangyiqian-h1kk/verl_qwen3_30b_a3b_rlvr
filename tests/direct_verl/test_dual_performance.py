import json
import pytest
from d4_mopd import DOMAINS
from d4_teachers.common import write
from direct_verl.dual_performance import compare, report, check_draw, COUNTS, ORDER, PROMPT

def test_diagnostic_only_time_excluded():
    m = dict(scale_reference_seconds=600,scale_comparison_seconds=5,scale_receive_seconds=7,scale_sync_seconds=3)
    result=compare(2205,1205,m,6867747)
    assert result['estimated_step_seconds']==1600 and result['estimated_update_seconds']==600
    assert result['estimated_node_hours']==pytest.approx(3200/3600)
    assert result['comparisons']['3']['elapsed_ratio']==pytest.approx(1600/1563.034618)
    assert result['comparisons']['3']['node_hours_ratio']<1
    with pytest.raises(RuntimeError):
        compare(2205,605,m,6867747)
    with pytest.raises(RuntimeError):
        check_draw(dict(ordered_ids='other',counts=COUNTS))

def test_private_replay_cost(tmp_path):
    f = tmp_path
    rows = []
    def event(t,stage,event,**values):
        rows.append(dict(monotonic_ns=t*10**9,stage=stage,event=event,**values))
    event(0,'student_weight_sync','FINISH')
    event(10,'student_generation','START')
    event(100,'joint_dispatch','VERIFIED',by_replica=[dict(prompts=512,
           prompt_tokens=PROMPT//4+int(i==0),response_tokens=1700000) for i in range(4)])
    event(110,'student_generation','FINISH',elapsed_seconds=100)
    event(450,'student_update','FINISH',elapsed_seconds=300)
    event(460,'student_weight_sync','FINISH',elapsed_seconds=10)
    (f/'phase_events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in rows))
    write(f/'dual_forward_56.json',dict(teacher_overlap_seconds=5))
    write(f/'update_56.json',dict(identity='x',direct=dict(metrics=dict(scale_reference_seconds=170,
          scale_comparison_seconds=1,scale_overlap_seconds=50))))
    write(f/'shared_reward_56.json', dict(identity='x',step=56,workers=[dict(rank=r,timings=[
          dict(domain=d,backward_s=1,host_merge_s=1,cpu_threads=1) for d in DOMAINS]) for r in range(8)]))
    assert report(f,dict(ordered_ids=ORDER,counts=COUNTS))['estimated_step_seconds']==279
