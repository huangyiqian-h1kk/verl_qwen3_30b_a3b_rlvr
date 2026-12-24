"""Read-only costing of the isolated A55→56 overlap experiment.

Reference elapsed seconds are from the first student_generation START to
student_weight_sync FINISH, not validation, startup or queue time. Reference
2n is 3275991 and 3n is attempt a4e9a7b8b39843b5b0e9c11415d86ebb.
"""
import json
from pathlib import Path

from d4_mopd import DOMAINS
from d4_teachers.common import need, read

ORDER = '080d13499e1d5016ad268b489633fb5c30cb4d16fc024d36054e115c0eaccb1f'
COUNTS = dict(math=348, **{'if': 618}, conversational_pivot=511, logic_algorithmic=571)
PROMPT = 3392789
REFERENCE = {2: (1858.481236, 6823481), 3: (1563.034618, 6867747)}


def check_draw(row):
    need(row['ordered_ids'] == ORDER and row['counts'] == COUNTS,
         'Expected identical Direct A56 prompts and order')


def compare(elapsed, update, metrics, generated):
    # Charge model sync, gradient transfer, offload, optimizer, and publication.
    # Subtract ONLY the extra serial gradient reference and correctness check.
    control = metrics['scale_reference_seconds']
    comparison = metrics['scale_comparison_seconds']
    need(0 < control and 0 < comparison and 0 < generated and
         control + comparison < update < elapsed, 'Invalid diagnostic timing')
    net = elapsed-control-comparison
    result = dict(raw_step_seconds=elapsed, reference_seconds=control, comparison_seconds=comparison,
                  estimated_step_seconds=net, estimated_node_hours=2*net/3600, raw_node_hours=2*elapsed/3600,
                  estimated_update_seconds=update-control-comparison, generated=generated,
                  prompt_tokens=PROMPT, comparisons={})
    for n, (seconds, tokens) in REFERENCE.items():
        result['comparisons'][str(n)] = dict(
            reference_seconds=seconds, reference_generated=tokens, reference_node_hours=n*seconds/3600,
            elapsed_ratio=net/seconds, node_hours_ratio=2*net/(n*seconds), generated_ratio=generated/tokens,
            node_hours_per_generated_token_ratio=2*net*tokens/(n*seconds*generated))
    return result


def report(folder, obs):
    folder = Path(folder)
    check_draw(obs)
    rows = [json.loads(line) for line in (folder/'phase_events.jsonl').read_text().splitlines()]
    starts = [e['monotonic_ns'] for e in rows if e['stage']=='student_generation' and e['event']=='START']
    need(len(starts) == 1, 'Expected one training rollout')
    def one(stage, event):
        matches = [e for e in rows if e['stage']==stage and e['event']==event and e['monotonic_ns']>=starts[0]]
        need(len(matches) == 1, 'Unexpected phase count '+stage+' '+event)
        return matches[0]
    dispatch = one('joint_dispatch', 'VERIFIED')['by_replica']
    need(len(dispatch)==4 and sum(r['prompts'] for r in dispatch)==2048 and
         sum(r['prompt_tokens'] for r in dispatch)==PROMPT, 'Changed A56 input workload')
    end = one('student_weight_sync','FINISH')['monotonic_ns']
    timings = read(folder/'shared_reward_56.json')
    update = read(folder/'update_56.json')
    need(timings['identity']==update['identity'] and timings['step']==56 and
         [w['rank'] for w in timings['workers']]==list(range(8)), 'Incomplete reward telemetry')
    for worker in timings['workers']:
        need([t['domain'] for t in worker['timings']]==list(DOMAINS) and
             all(t['backward_s']>0 and t['host_merge_s']>=0 and t['cpu_threads']==1
                 for t in worker['timings']), 'Missing per-domain backward or host timing')
    metrics = update['direct']['metrics']
    result = compare((end-starts[0])/1e9,one('student_update','FINISH')['elapsed_seconds'],
                     metrics, sum(r['response_tokens'] for r in dispatch))
    forward = read(folder/'dual_forward_56.json')
    result.update(ordered_ids=ORDER, counts=COUNTS, identity=update['identity'], step=56,
                  student_teacher_overlap_seconds=forward['teacher_overlap_seconds'],
                  backward_overlap_seconds=metrics['scale_overlap_seconds'],
                  generation_seconds=one('student_generation','FINISH')['elapsed_seconds'],
                  sync_seconds=one('student_weight_sync','FINISH')['elapsed_seconds'])
    return result
