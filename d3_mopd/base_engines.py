"""Standalone step-zero student generation, distinct from teacher prefill."""
from contextlib import contextmanager
import os
import subprocess
import sys
import time
from .teachers import attempt,log,get,require,stop_all

ROOT = "base_validation_graph_v1"

def launch_specs(student):
    # Same two TP4 partitions and sampling budgets as the previous step zero.
    # Enable SGLang's decoding graphs. Do not mix responses across engine modes.
    for i in range(2):
        key = "student"+str(i)
        port = 44000+i*100
        devices = ",".join(str(k) for k in range(4*i,4*i+4))
        argv=[sys.executable,"-u","-m","sglang.launch_server","--host","127.0.0.1","--port",str(port),
              "--model-path",str(student),"--tp-size","4","--dist-init-addr",f"127.0.0.1:{port+1000}",
              "--context-length","65664","--mem-fraction-static","0.5","--max-running-requests","16",
              "--max-prefill-tokens","8192","--chunked-prefill-size","8192",
              "--cuda-graph-max-bs","16","--disable-radix-cache","--dtype","bfloat16"]
        yield key, f"http://127.0.0.1:{port}/generate",devices,argv

@contextmanager
def student_servers(student):
    require(os.environ.get("D3_GPU_NODE")=="1","step zero needs a full node")
    urls,children,handles={},{},[]
    try:
        for key,url,devices,argv in launch_specs(student):
            urls[key]=url
            fh=open(attempt()/f"engine_base_{key}.log","ab",buffering=0)
            handles.append(fh)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices,OMP_NUM_THREADS="4")
            for k in ("RANK","LOCAL_RANK","MASTER_ADDR","MASTER_PORT","WORLD_SIZE","RAY_ADDRESS"):
                env.pop(k,None)
            log("ENGINE_START",key=key,argv=argv,devices=devices)
            children[key]=subprocess.Popen(argv,env=env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True)
        pending=set(urls)
        deadline=time.monotonic()+1500
        while pending:
            for key,proc in children.items():
                require(proc.poll() is None,f"engine {key} exited {proc.returncode}")
            for key in list(pending):
                try:
                    get(urls[key].removesuffix("/generate")+"/health",timeout=2)
                except (TimeoutError,OSError):
                    continue
                pending.remove(key)
                log("ENGINE_READY",key=key)
            require(time.monotonic()<deadline,"timed out starting step-zero student")
            if pending: time.sleep(3)
        yield urls
    finally:
        stop_all(list(children.values()))
        for fh in handles:fh.close()
