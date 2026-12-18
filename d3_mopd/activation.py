"""Apply and verify the memory settings that the upstream HF bridge omits."""
from .pbs import check

SETTINGS = {
    "recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 1,
    "hidden_dropout": 0.0, "attention_dropout": 0.0, "moe_aux_loss_coeff": 0.0,
    "moe_router_dtype": "fp32", "moe_router_topk": 8, "moe_router_score_function": "softmax",
}
EXTRA = {"distribute_saved_activations": False, "moe_router_fusion": False,
         "moe_enable_routing_replay": False}  # Use Slime R2, not Megatron native replay.

def configure(provider, args):
    for name, wanted in SETTINGS.items():
        check(getattr(args,name)==wanted, "incompatible launch setting "+name)
        setattr(provider,name,wanted)
    for name, wanted in EXTRA.items():
        setattr(provider,name,wanted)

def verify(config):
    actual = {name:getattr(config,name) for name in {**SETTINGS, **EXTRA}}
    check(actual=={**SETTINGS,**EXTRA}, "Megatron model settings ignored "+str(actual))
    print("D3_EFFECTIVE_CONFIG",actual,flush=True)

def check_counts(entries, counts, done):
    n = sum(counts)
    expected = (n, n if done else 0, n if done else 0)
    actual = [(len(e.top_indices_list),e.forward_index,e.backward_index) for e in entries]
    check(n > 0 and len(actual)==24 and all(item==expected for item in actual),
          "D3 routing replay mismatch "+str((expected,actual)))
    return n

def check_replay(replay, counts, done, rollout):
    import torch
    import os
    from pathlib import Path
    from .pbs import write,stamp
    rank=torch.distributed.get_rank()
    n=check_counts(replay.all_routing_replays,counts,done)
    stage="trained" if done else "recorded"
    data=dict(rank=rank,rollout=rollout,stage=stage,microbatches=n,layers=24,
              allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
              peak=torch.cuda.max_memory_allocated(),**stamp())
    write(Path(os.environ["D3_ATTEMPT"])/"routing_replay"/f"{rollout:04d}-{stage}-{rank}.json",data)
    print("D3_R2",data,flush=True)
