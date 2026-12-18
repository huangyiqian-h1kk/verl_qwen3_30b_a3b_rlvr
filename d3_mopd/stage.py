"""Build an isolated Slime source overlay and verify the pinned patch sites."""
from pathlib import Path
import argparse
import hashlib
import shutil
from . import patch_metrics,patch_no_entropy
from .pbs import check,sha,write

def replace(root, rel, digest, changes):
    src=root/rel
    check(sha(src)==digest,"unexpected upstream content: "+rel)
    data=src.read_text()
    for old,new in changes:
        check(data.count(old)==1, "nonunique hook "+old)
        data=data.replace(old,new)
    compile(data,str(src),"exec")
    src.write_text(data)
    return sha(src)

def stage(upstream,target):
    upstream=Path(upstream).resolve()
    target=Path(target).resolve()
    check(not target.exists() and upstream not in target.parents, "choose a new overlay")
    shutil.copytree(upstream,target,ignore=shutil.ignore_patterns(".git","__pycache__","*.pyc"))
    patch_metrics.patch(target)
    touched={patch_metrics.TARGET:sha(target/patch_metrics.TARGET)}
    patch_no_entropy.patch(target)
    touched[patch_no_entropy.TARGET]=sha(target/patch_no_entropy.TARGET)
    paths={
        'slime/backends/megatron_utils/model_provider.py':('1298d2c3bb29c169db923a01242880c1d9d8e38b76219c1d2c85834e987626af',[
            ('        provider.finalize()\n',
             '        from d3_mopd.activation import configure\n'
             '        configure(provider, args)\n'
             '        provider.finalize()\n'),
            ('        model = original_provider(**provider_kwargs)\n',
             '        model = original_provider(**provider_kwargs)\n'
             '        from d3_mopd.activation import verify\n'
             '        verify(model.config)\n')]),
        # T3 has separate SGLang engines but an offloaded actor on the teachers' GPUs.
        # Distributed sync reads live tensors, so restore them while broadcasting.
        'slime/backends/megatron_utils/actor.py':('46d80aa5ef7fad59cc68450be258f846cc1a75ec0cd1f04b83ccbd38fdf720a0',[
            ('                os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"\n',
             '                from d3_mopd.activation import check_replay\n'
             '                check_replay(RoutingReplay, num_microbatches, False, rollout_id)\n'
             '                os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"\n'),
            ('            RoutingReplay.clear_all()\n',
             '            check_replay(RoutingReplay, num_microbatches, True, rollout_id)\n'
             '            RoutingReplay.clear_all()\n'),
            ('            and self.args.use_critic\n            and not self.args.colocate\n',
             '            and not self.args.colocate\n'),
            ('reconnect_rollout_engines = self.args.offload_train and self.args.use_critic and not self.args.colocate',
             'reconnect_rollout_engines = self.args.offload_train and not self.args.colocate')]),
        'slime/rollout/sglang_rollout.py':("3deadaa4ee25e92d41736ae9f97dab83294fe318638c257fdf435efea79d0a56",[
            ('    prompt_ids = _prepare_prompt_ids(sample, state.tokenizer, state.processor)\n',
             '    prompt_ids = _prepare_prompt_ids(sample, state.tokenizer, state.processor)\n'
             '    from d3_mopd.teachers import token_check\n'
             '    sampling_params = token_check(sample, prompt_ids, sampling_params)\n')]),
        'slime/ray/rollout.py':('939fa218b3b7f3ba13e4255aa6a2f3b1b4f4f94a91fd69efb7349fac18503720',[
            ('        data, metrics = self._get_rollout_data(rollout_id=rollout_id)\n',
             '        data, metrics = self._get_rollout_data(rollout_id=rollout_id)\n'
             '        from d3_mopd.teachers import after_generation\n'
             '        after_generation(self, data, rollout_id)\n'),
            ('    def generate(self, rollout_id):\n',
             '    def d3_validate(self, n, kwargs):\n'
             '        from d3_mopd.validation import validate\n'
             '        self.health_monitoring_resume()\n'
             '        return validate(self.args, n, **kwargs)\n\n'
             '    def generate(self, rollout_id):\n')]),
        'slime/backends/megatron_utils/model.py':('2e8417d0950f5fa5214228be87502e7b562c7c552ca36b710ec364ed2defe8f8',[
            ('        opt_param_scheduler.step(increment=step_global_batch_size)\n',
             '        opt_param_scheduler.step(increment=step_global_batch_size)\n'
             '        from d3_mopd.records import report_step\n'
             '        report_step(rollout_id,step_id,step_global_batch_size,grad_norm)\n'
             '    else:\n'
             '        raise RuntimeError("D3 cannot commit a skipped optimizer step")\n')])}
    for name,(digest,changes) in paths.items():
        touched[name]=replace(target,name,digest,changes)
    write(target/'D3_OVERLAY.json',touched)
    return touched

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("dest")
    a=p.parse_args()
    print(stage(a.source,a.dest))
