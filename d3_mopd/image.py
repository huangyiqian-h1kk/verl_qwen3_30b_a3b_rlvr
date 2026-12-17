"""Assemble the pinned image on PBS local scratch from the verified OCI cache."""
import os
import json
import shutil
import subprocess
from pathlib import Path
import uuid
from . import CONTAINER
from .pbs import check,sha,lock,event,write

def execute(args,env):
    log=Path(os.environ["D3_ATTEMPT"])/"runtime.jsonl"
    args=list(map(str,args))
    event(log,"BUILD_START",argv=args)
    r=subprocess.run(args,env=env)
    event(log,"BUILD_END",argv=args,rc=r.returncode)
    r.check_returncode()

def image():
    local=Path(os.environ["PBS_LOCALDIR"]).resolve()
    check("PBS_JOBID" in os.environ and str(local) not in ("/","/tmp") and local.is_dir(),"PBS local disk required")
    root=Path(os.environ["D3_ENV"])
    cache=root/"cache/cache/blob"
    dst=root/"slime0614-abci.sif"
    receipt=dst.with_suffix(".json")
    with lock(root/"image.lock", wait=True):
        if dst.is_file():
            meta=json.loads(receipt.read_bytes())
            check(meta["source"]==CONTAINER and dst.stat().st_size==meta["size"],"unexpected image")
            print("Using sealed image",dst,flush=True)
            return
        digest=CONTAINER.split(":")[-1]
        index=json.loads((cache/"index.json").read_bytes())
        manifest=cache/"blobs/sha256"/digest
        check([m["digest"] for m in index["manifests"]]==["sha256:"+digest] and sha(manifest)==digest,
              "wrong OCI cache")
        rec=json.loads(manifest.read_bytes())
        for blob in [rec["config"]]+rec["layers"]:
            check((manifest.parent/blob["digest"].split(":")[1]).stat().st_size==blob["size"],"incomplete layer")
        check(shutil.disk_usage(local).free>170*10**9,"insufficient local build space")
        temp=local/("build-"+uuid.uuid4().hex)
        temp.mkdir(mode=0o700)
        sandbox=temp/"rootfs"
        env=dict(os.environ,SINGULARITY_CACHEDIR=str(temp/"sc"),SINGULARITY_TMPDIR=str(temp),
                 TMPDIR=str(temp),GOMAXPROCS="12")
        execute(["singularity","build","--disable-cache","--sandbox","--fix-perms",
                 sandbox,"oci:"+str(cache)],env)
        # The upstream image installed editable Megatron under its own /root.
        # Allow traversal of this private image path for unprivileged PBS users.
        check((sandbox/"root/Megatron-LM/megatron").is_dir(),"missing Megatron source")
        check(not (sandbox/"root").is_symlink(),"unexpected image home")
        (sandbox/"root").chmod(0o755)
        out=temp/"slime0614.sif"
        execute(["singularity","build","--disable-cache",out,sandbox],env)
        partial=root/("."+uuid.uuid4().hex+".sif")
        shutil.copyfile(out,partial)
        check(partial.stat().st_size==out.stat().st_size>10**10,"invalid SIF")
        write(receipt,dict(source=CONTAINER,size=partial.stat().st_size,pbs=os.environ["PBS_JOBID"]))
        partial.replace(dst)
        print("Sealed",dst,flush=True)

if __name__=="__main__":
    image()
