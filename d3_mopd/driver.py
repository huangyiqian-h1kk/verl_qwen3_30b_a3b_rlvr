"""Synchronous D3 driver. All model operations use pinned Slime implementations."""
import ipaddress
import os
from pathlib import Path
import time
import ray
from slime.ray.placement_group import create_placement_groups,create_rollout_manager,create_training_models
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger,finish_tracking,init_tracking
from .pbs import check,read,write,stamp
from .teachers import log,attempt,assets

def initialize(args):
    configure_logger()
    ray.init(address=os.environ["RAY_ADDRESS"],log_to_driver=True)
    nodes_expected=1 if os.environ["D3_LAYOUT"]=="T1" else 2
    deadline=time.monotonic()+600
    while True:
        nodes=[n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU")==8]
        if len(nodes)==nodes_expected:break
        check(time.monotonic()<deadline and len(nodes)<nodes_expected,"wrong Ray GPU placement")
        time.sleep(3)
    ordered=sorted(nodes,key=lambda n:ipaddress.ip_address(n["NodeManagerAddress"]))
    args.d3_trainer_node_id=ordered[0]["NodeID"]
    log("PLACEMENT",topology=os.environ["D3_LAYOUT"],ips=[n["NodeManagerAddress"] for n in ordered])
    plan=read(attempt()/"plan.json",{})
    args.d3_start=plan.get("start",0)
    pgs=create_placement_groups(args)
    init_tracking(args)
    manager,_=create_rollout_manager(args,pgs["rollout"])
    actor,critic=create_training_models(args,pgs,manager)
    check(critic is None and not args.use_critic,"unexpected critic")
    check(args.start_rollout_id==args.d3_start,"native actor and sampler resume disagree")
    log("ACTOR_READY",start=args.start_rollout_id)
    return manager,actor

def synchronize(args,manager,actor,index):
    if args.offload_rollout:
        ray.get(manager.onload_weights.remote())
    actor.update_weights()
    if args.check_weight_update_equal:
        ray.get(manager.check_weights.remote(action="compare"))
    if args.offload_rollout:
        ray.get(manager.onload_kv.remote())
    engines=ray.get(manager.get_updatable_engines_and_lock.remote())[0]
    versions=ray.get([e.get_weight_version.remote() for e in engines])
    check(len(versions)==args.rollout_num_gpus//4 and
          {str(v) for v in versions}=={str(index-args.d3_start+1)},"stale student engine")
    log("SYNCHRONIZED",completed=index,versions=versions,compared=bool(args.check_weight_update_equal))

def main():
    args=parse_args()
    env=os.environ["D3_TASK"]=="env"
    args.check_weight_update_equal=env
    manager,actor=initialize(args)
    synchronize(args,manager,actor,args.start_rollout_id)
    if env:
        evidence=read(attempt()/"routing.json")
        check(args.start_rollout_id==0 and evidence["status"]=="PASS" and
              evidence["asset"]==assets()["identity"],"bad env probe")
        result=dict(status="PASS",task="env",initial_sync=True,teacher_routing=evidence)
    else:
        from .training import train
        result=train(args,manager,actor,synchronize)
    ray.get(manager.dispose.remote())
    finish_tracking(args)
    result.update(generation=os.environ["D3_GENERATION"],job=os.environ["PBS_JOBID"],
                  release=Path(os.environ["D3_RELEASE"]).name,**stamp())
    write(attempt()/"result.json",result)
    log("FINISHED",status=result["status"])

if __name__=="__main__":
    main()
