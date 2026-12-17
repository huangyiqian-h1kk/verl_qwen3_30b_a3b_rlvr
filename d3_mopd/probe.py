"""No optimizer update. Real local TP4 student and routed TP2 teacher inference."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request,urlopen
from .pbs import write,stamp
from .teachers import assets,attempt,servers,token_check,local_scores,require,log

def generate(url,ids,n):
    body=dict(input_ids=ids, sampling_params=dict(temperature=0,max_new_tokens=n),return_logprob=True)
    request=Request(url, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=900) as resp:
        meta=json.load(resp)["meta_info"]
    result=[int(pair[1]) for pair in meta["output_token_logprobs"]]
    require(0<len(result)<=n and meta["prompt_tokens"]==len(ids),"probe generation size")
    return ids+result,len(result)

def main():
    from transformers import AutoTokenizer
    import torch
    import ray
    import sglang
    from d3_mopd import UPSTREAM_COMMIT
    log("PROBE_START",upstream=UPSTREAM_COMMIT,torch=torch.__version__,sglang=sglang.__version__,
        ray=ray.__version__,gpu_count=torch.cuda.device_count())
    require(torch.cuda.device_count()==8,"GPU mapping")
    info=assets()
    require(info["identity"]==os.environ["D3MOPD_IDENTITY"],"asset drift")
    tok=AutoTokenizer.from_pretrained(info["student"],local_files_only=True)
    prompts={}
    with open(info["data"]["train"]) as stream:
        for line in stream:
            row=json.loads(line)
            m=row["metadata"]
            d=m["domain"]
            if d not in prompts:
                ids=tok.encode(row["prompt"],add_special_tokens=False)
                token_check(SimpleNamespace(metadata=m),ids,{})
                prompts[d]=ids
                if len(prompts)==4:break
    require(set(prompts)==set(info["teachers"]),"missing domain")
    # Smoke requests are separate from the sampler, never counted as train data.
    rows=[]
    with servers({"student0":info["student"],"student1":info["student"]},4,"probe") as urls:
        for i,(d,ids) in enumerate(prompts.items()):
            tokens,n=generate(urls["student"+str(i%2)],ids,8)
            rows.append((d,tokens,n))
        ids=prompts["math"]
        long=(ids*((65535+len(ids)-1)//len(ids)))[:65535]
        long_ids,n=generate(urls["student0"],long,1)
        require(len(long_ids)==65536,"64K boundary")
        rows.append(("math",long_ids,n))
    scores=local_scores(rows,"probe")
    evidence=[dict(domain=d,length=len(toks),response=n,scored=len(score))
              for (d,toks,n),score in zip(rows,scores,strict=True)]
    write(attempt()/"routing.json",dict(status="PASS",evidence=evidence,asset=info["identity"],**stamp()))
    write(attempt()/"halfway.json",dict(status="PASS",operation="routing",generation=os.environ["D3_GENERATION"],**stamp()))
    log("PROBE_DONE",rows=evidence)

if __name__=="__main__":
    main()
