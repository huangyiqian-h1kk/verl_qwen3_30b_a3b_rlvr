"""Stage Slime's own teacher calls after releasing colocated rollout engines."""
import asyncio
from collections import Counter
from contextlib import contextmanager
import socket
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

from .pbs import event, write

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def assets():
    return json.loads((Path(os.environ["D3_ASSETS"])/"assets.json").read_text())

def attempt():
    return Path(os.environ["D3_ATTEMPT"])

def log(label, **data):
    event(attempt()/"runtime.jsonl",label,**data)
    print(label, json.dumps(data), flush=True)

def token_check(sample, ids, params):
    m = sample.metadata
    if "prompt_token_hash" not in m:
        raise RuntimeError("missing prompt metadata")
    from d4_teachers.common import digest
    n = int(m["generation_max_tokens"])
    require(len(ids)==m["prompt_tokens"] and digest(ids)==m["prompt_token_hash"],
            "SGLang tokenization drift "+m["sample_id"])
    require(0<n<=65536-len(ids), "64K generation budget drift")
    params = dict(params)
    params["max_new_tokens"]=n
    return params

async def deferred(args, sample, **kwargs):
    # Actual teacher scoring occurs after all generations, on the trainer node.
    return 0.0

def postprocess(args, samples, **kwargs):
    for s in samples:
        require(s.reward==0.0 and len(s.teacher_log_probs)==s.response_length>0, "missing teacher scores")
    return [0.0]*len(samples), [0.0]*len(samples)

def get(url,timeout=5):
    with urlopen(url,timeout=timeout) as r:
        return r.read()

def stop_all(children):
    for proc in children:
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: pass
    end=time.monotonic()+35
    for proc in children:
        try: proc.wait(timeout=max(0,end-time.monotonic()))
        except subprocess.TimeoutExpired: pass
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait(timeout=20)
        log("ENGINE_EXIT",pid=proc.pid,rc=proc.returncode)

@contextmanager
def servers(models,tp,tag):
    """Private loopback engines, only on a verified eight-GPU PBS node."""
    require(tp*len(models)==8 and os.environ.get("D3_GPU_NODE")=="1","invalid placement")
    with socket.socket() as test:
        test.bind(("127.0.0.1",0))
    # Avoid both existing listeners and sockets in TIME_WAIT after a handoff.
    for base in range(44000,59000,1500):
        try:
            for off in [0,1000]:
                for i in range(len(models)):
                    with socket.socket() as test:
                        test.bind(("127.0.0.1",base+100*i+off))
        except OSError:
            continue
        break
    else:
        raise RuntimeError("no engine port range available")
    children=[]
    urls={}
    handles=[]
    try:
        for i,(key,path) in enumerate(models.items()):
            port=base+100*i
            urls[key]=f"http://127.0.0.1:{port}/generate"
            devices=",".join(str(x) for x in range(i*tp,(i+1)*tp))
            a=[sys.executable,"-u","-m","sglang.launch_server","--host","127.0.0.1","--port",str(port),
               "--model-path",str(path),"--tp-size",str(tp),"--dist-init-addr",f"127.0.0.1:{port+1000}",
               "--context-length","65664","--mem-fraction-static","0.5","--max-running-requests","16",
               "--max-prefill-tokens","8192","--chunked-prefill-size","8192",
               "--disable-cuda-graph","--disable-radix-cache","--dtype","bfloat16"]
            fh=open(attempt()/f"engine_{tag}_{key}.log","ab",buffering=0)
            handles.append(fh)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices,OMP_NUM_THREADS="4")
            for k in ("RANK","LOCAL_RANK","MASTER_ADDR","MASTER_PORT","WORLD_SIZE","RAY_ADDRESS"):
                env.pop(k,None)
            log("ENGINE_START",key=key,argv=a,devices=devices)
            children.append(subprocess.Popen(a,env=env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True))
        pending=set(urls)
        deadline=time.monotonic()+1500
        while pending:
            for k,c in zip(urls,children):
                require(c.poll() is None,f"engine {k} exited {c.returncode}")
            for key in list(pending):
                try: get(urls[key].removesuffix("/generate")+"/health",timeout=2)
                except (TimeoutError,OSError): continue
                pending.remove(key)
                log("ENGINE_READY",key=key)
            require(time.monotonic()<deadline,"timed out starting SGLang "+str(pending))
            if pending: time.sleep(3)
        yield urls
    finally:
        stop_all(children)
        for f in handles:f.close()

class Row(SimpleNamespace):
    def get_reward_value(self,args): return self.reward

async def score_rows(rows,urls):
    """Use the author's reward function and postprocessor. Check every returned token."""
    import torch
    os.environ["OPD_DOMAIN_TEACHER_ROUTES"]="|".join(k+"="+u for k,u in urls.items())
    os.environ.pop("OPD_TEACHER_URL",None)
    from slime.rollout import multi_teacher_distillation as opd
    opd._DOMAIN_ROUTES=opd._load_domain_routes()
    require(opd._ROUTE_KEY=="data_source" and not opd._SINGLE_TEACHER_URL,"incorrect teacher routing")
    sem={k:asyncio.Semaphore(16) for k in urls}
    args=SimpleNamespace()
    async def one(row):
        domain,tokens,n=row
        require(0<n<len(tokens)<=65536,"bad sequence length")
        s=Row(tokens=tokens,response_length=n,metadata={"data_source":domain},multimodal_inputs=None)
        require(opd._resolve_teacher_url(args,s)==urls[domain],"teacher mismatch")
        async with sem[domain]:
            s.reward=await opd.reward_func(args,s)
            lp=s.reward["meta_info"]["input_token_logprobs"]
            require(len(lp)==len(tokens) and [v[1] for v in lp[-n:]]==list(tokens[-n:]),
                    "teacher returned different response tokens")
            opd.post_process_rewards(args,[s])
            t=s.teacher_log_probs.clone()
            require(t.numel()==n and bool(torch.isfinite(t).all()),"teacher score mismatch")
            return t.numpy()
    return await asyncio.gather(*(one(row) for row in rows))

def local_scores(rows,tag):
    meta=assets()
    log("TEACHER_START",tag=tag,domains=dict(Counter(x[0] for x in rows)))
    with servers(meta["teachers"],2,tag) as urls:
        result=asyncio.run(score_rows(rows,urls))
    log("TEACHER_DONE",tag=tag,tokens=sum(len(t) for t in result))
    return result

def validate_responses(samples,r,version):
    require(len(samples)==2048*r and len({s.index for s in samples})==2048*r,"rollout count drift")
    counts=Counter(s.group_index for s in samples)
    require(len(counts)==2048 and set(counts.values())=={r},"incomplete prompt groups")
    for s in samples:
        require(s.status.value in ("completed","truncated") and s.reward==0.0 and not s.remove_sample,
                "failed or aborted sample")
        require(len(s.rollout_log_probs or [])==s.response_length and
                all(math.isfinite(p) for p in s.rollout_log_probs),"invalid rollout logprobs")
        require(s.status.value!="truncated" or s.response_length==s.metadata["generation_max_tokens"],
                "generation truncated below the frozen budget")
        require(not s.weight_versions or {str(x) for x in s.weight_versions}=={str(version)},
                "stale rollout weights")

def after_generation(manager,samples,rollout_id):
    import ray
    import torch
    r=int(os.environ["D3_R"])
    validate_responses(samples,r,rollout_id-manager.args.d3_start+1)
    rows=[]
    for s in samples:
        m=s.metadata
        require(m["domain"]==m["data_source"] and len(s.tokens)==m["prompt_tokens"]+s.response_length,
                "teacher sample drift")
        require(0<s.response_length<=m["generation_max_tokens"],"generation length drift")
        rows.append((m["domain"],s.tokens,s.response_length))
    if manager.args.offload_rollout:
        manager.offload()
    # The first 8 sorted placement bundles are the trainer node, including T3/T4.
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    node_id=manager.args.d3_trainer_node_id
    task=ray.remote(num_cpus=1,max_retries=0)(local_scores).options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id,soft=False))
    arrays=ray.get(task.remote(rows,f"r{rollout_id:04d}"))
    require(len(arrays)==len(samples),"partial teacher batch")
    for s,a in zip(samples,arrays,strict=True):
        s.teacher_log_probs=torch.tensor(a,dtype=torch.float32)
        s.reward=0.0
    postprocess(manager.args,samples)
