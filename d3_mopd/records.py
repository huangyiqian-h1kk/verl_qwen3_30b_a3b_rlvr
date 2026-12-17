"""Count successful parameter updates across every training rank."""
from pathlib import Path
import os
import math
from .pbs import write,read,stamp,check

def marker(i,j,k):
    return Path(os.environ["D3_ATTEMPT"])/"optimizer"/f"{i:04d}-{j}-{k}.json"

def report_step(i,j,size,norm):
    import torch.distributed as dist
    rank=dist.get_rank()
    check(dist.get_world_size()==8 and size==2048, "D3 trainer world size or batch drift")
    path=marker(i,j,rank)
    check(math.isfinite(float(norm)) and not path.exists(),"invalid or duplicate optimizer update")
    write(path,dict(rollout=i,step=j,rank=rank,size=size,grad_norm=float(norm),**stamp()))

def verify(i,r):
    for j in range(r):
        for k in range(8):
            d=read(marker(i,j,k),{})
            check((d.get("rollout"),d.get("step"),d.get("rank"),d.get("size"))==(i,j,k,2048),
                  "incomplete optimizer step receipt")
    check(len(list(marker(i,0,0).parent.glob(f"{i:04d}-*.json")))==8*r,"unexpected optimizer step")
