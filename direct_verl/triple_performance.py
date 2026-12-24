"""Step-56 cost on the same A55 draw as the original two- and three-node runs.

The two extra model copies are timed before rollout. Charge them in full.
Only the serial reference and correctness comparisons are diagnostic overhead.
"""
import json
import math
from pathlib import Path

from d4_mopd import DOMAINS
from d4_teachers.common import need, read
from .dual_performance import ORDER, COUNTS, REFERENCE, PROMPT, check_draw

# Step A56, attempt a4e9a7b8b39843b5b0e9c11415d86ebb, seconds
ORIGINAL = dict(generation_seconds=704.9448530673981, finish_gap_s=252.57240544306114,
                mean_final_idle_s=102.71428453208262)


def compare(elapsed, update, metrics, generated, publication):
    control = metrics["scale_reference_seconds"]
    comparison = metrics["scale_comparison_seconds"]
    need(0 < control and 0 < comparison and 0 < generated and 0 < publication < math.inf
         and control + comparison < update < elapsed < math.inf, "Invalid diagnostic timing")
    charged = elapsed + publication
    net = charged - control - comparison
    result = dict(raw_rollout_through_sync_seconds=elapsed, reward_weight_copy_seconds=publication,
                  reference_seconds=control, comparison_seconds=comparison,
                  raw_step_seconds=charged, raw_node_hours=charged*3/3600,
                  estimated_step_seconds=net, estimated_node_hours=net*3/3600,
                  estimated_update_seconds=update-control-comparison,
                  generated=generated, prompt_tokens=PROMPT, comparisons={})
    for n, (seconds, tokens) in REFERENCE.items():
        result["comparisons"][str(n)] = dict(
            reference_seconds=seconds, reference_generated=tokens, reference_node_hours=n*seconds/3600,
            elapsed_ratio=net/seconds, node_hours_ratio=3*net/(n*seconds), generated_ratio=generated/tokens,
            node_hours_per_generated_token_ratio=3*net*tokens/(n*seconds*generated))
    return result


def report(folder, obs):
    folder = Path(folder)
    check_draw(obs)
    rows = [json.loads(line) for line in (folder/"phase_events.jsonl").read_text().splitlines()]
    def one(stage, event, start=0):
        matches = [e for e in rows if e["stage"] == stage and e["event"] == event
                   and e["monotonic_ns"] >= start]
        need(len(matches) == 1, "Unexpected phase count "+stage+" "+event)
        return matches[0]
    begin = one("student_generation", "START")["monotonic_ns"]
    publish = one("student_weight_sync", "FINISH", begin)
    dispatch = one("joint_dispatch", "VERIFIED", begin)
    fleet = dispatch["by_replica"]
    need(len(fleet)==6 and sum(r["prompts"] for r in fleet)==2048
         and sum(r["prompt_tokens"] for r in fleet)==PROMPT, "Different Direct A56 input")
    reward = read(folder/"triple_reward_56.json")
    forward = read(folder/"triple_forward_56.json")
    update = read(folder/"update_56.json")
    metrics = update["direct"]["metrics"]
    copy = one("triple_weight_sync", "VERIFIED")
    need(reward["identity"] == update["identity"] == forward["identity"]
         and reward["metrics"] == metrics and copy["seconds"] == reward["sync"]["seconds"]
         and copy["monotonic_ns"] < begin, "Foreign timing evidence")
    result = compare((publish["monotonic_ns"]-begin)/1e9, one("student_update","FINISH")["elapsed_seconds"],
                     metrics, dispatch["response_tokens"], copy["seconds"])
    work = {str(g["node"]): [DOMAINS[i] for i in g["workers"][0]["domains"]] for g in reward["groups"]}
    need(sorted(sum(work.values(), [])) == sorted(DOMAINS), "Missing or duplicated domain")
    result.update(ordered_ids=ORDER, counts=COUNTS, identity=update["identity"], step=56,
                  student_teacher_overlap_seconds=forward["teacher_overlap_seconds"],
                  dispatch_lead_vs_teacher_seconds=forward["dispatch_lead_vs_teacher_seconds"],
                  n3_lead_vs_mopd_seconds=metrics["triple_early_seconds"],
                  n3_lead_vs_n2_seconds=metrics["triple_headstart_seconds"],
                  n2_n3_overlap_seconds=metrics["triple_overlap_seconds"],
                  reward_domains=work, backward_overlap_seconds=metrics["scale_overlap_seconds"],
                  generation_seconds=one("student_generation","FINISH")["elapsed_seconds"],
                  sync_seconds=publish["elapsed_seconds"], original_3n=ORIGINAL,
                  finish_gap_s=dispatch["finish_gap_s"], tail=dispatch["tail"])
    return result
