"""Run the staged Slime data path on CPU without importing Ray, CUDA or Megatron.

D3MOPD_UPSTREAM must point at the pinned, unpatched checkout. Each rollout
runs in a fresh interpreter so fake modules and device overrides cannot leak.
"""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
from contextlib import nullcontext
import importlib.util
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace as NS
import uuid
import warnings

import pytest


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    if "D3MOPD_UPSTREAM" not in os.environ:
        pytest.skip("D3MOPD_UPSTREAM must point to the reviewed author checkout")
    from d3_mopd.stage import stage

    overlay = tmp_path_factory.mktemp("slime") / "src"
    stage(os.environ["D3MOPD_UPSTREAM"], overlay)
    return overlay


@pytest.mark.parametrize("r", [1, 4])
def test_rollout_teacher_to_actor(staged, tmp_path, r):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is required for the actor CPU check")
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(repo), str(staged))),
               D3MOPD_UPSTREAM=str(staged), D3MOPD_ATTEMPT_DIR=str(tmp_path),
               D3MOPD_IDENTITY="test", D3_R=str(r), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], env=env,
                   cwd=tmp_path, check=True, timeout=120)


def functions(root, scope, path, names, cls=None):
    """Load the exact function bodies, excluding runtime-only decorators and imports."""
    src = (root / path).read_text()
    if path.endswith("/loss.py"):
        # Unused dispatch code below loss_function uses Python 3.10 syntax.
        src = src.split("def loss_function(")[0]
    body = ast.parse(src).body
    if cls:
        body = next(o.body for o in body if isinstance(o, ast.ClassDef) and o.name == cls)
    names = names.split()
    funcs = [o for o in body if isinstance(o, (ast.FunctionDef, ast.AsyncFunctionDef)) and o.name in names]
    assert len(funcs) == len(names), (path, names)
    for o in funcs:
        o.decorator_list = []
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(root / path), "exec"), scope)
    return {name: scope[name] for name in names}


def test_t3_sync_while_awake(staged):
    """Record both initial and subsequent T3 broadcasts, no live GPU access."""
    steps = []
    updater = NS(connect_rollout_engines=lambda *a, **kw: steps.append("connect"),
                 disconnect_rollout_engines=lambda: steps.append("disconnect"),
                 update_weights=lambda: steps.append("broadcast"))
    manager = NS(get_updatable_engines_and_lock=NS(remote=lambda: ([1, 2], None, int(not steps), [4, 4], [0, 4])),
                 clear_updatable_num_new_engines=NS(remote=lambda: None))
    scope = dict(ray=NS(get=lambda x: x), get_gloo_group=lambda: None,
                 dist=NS(barrier=lambda **kw: None, get_rank=lambda: 0),
                 print_memory=lambda *a: None, clear_memory=lambda **kw: None,
                 reload_process_groups=lambda: steps.append("reload"), destroy_process_groups=lambda: steps.append("destroy"),
                 torch_memory_saver=NS(disable=nullcontext, pause=lambda: steps.append("pause"),
                                       resume=lambda: steps.append("resume")))
    Actor = type("Actor", (), functions(staged, scope, "slime/backends/megatron_utils/actor.py",
                                       "sleep wake_up update_weights", "MegatronTrainRayActor"))
    actor = Actor()
    actor.args = NS(offload_train=True, use_critic=False, colocate=False, ci_test=False,
                    debug_train_only=False, debug_rollout_only=False, use_fault_tolerance=False)
    actor.role = "actor"
    actor._switch_model = lambda which: steps.append(which)
    actor.weight_updater = updater
    actor.rollout_manager = manager
    actor.update_weights()
    actor.update_weights()
    assert steps == ["resume", "reload", "actor", "connect", "broadcast", "disconnect", "destroy", "pause"] * 2


def check_flow(root, r):
    import torch
    import numpy as np
    from d3_mopd import curriculum, teachers
    from slime.utils.dp_schedule import build_dp_schedule

    domains = curriculum.DOMAINS
    os.environ["D3MOPD_DOMAIN_MAP"] = "|".join(f"{d}={d}" for d in domains)
    expected = {d: (i + 1) / 8 for i, d in enumerate(domains)}
    urls = {d: "fake:" + d for d in domains}
    events = []
    scope = dict(os=os, torch=torch, np=np, build_dp_schedule=build_dp_schedule, logger=logging.getLogger("flow"),
                 asyncio=asyncio, itertools=itertools, uuid=uuid, time=time, Counter=Counter)
    # Only Sample's data model is needed. The unused update_from_meta_info
    # method needs Python 3.10's pattern matching on legacy 3.9 CPU machines.
    code = (root / "slime/utils/types.py").read_text().split("    def update_from_meta_info(")[0]
    exec(compile(code, "slime/utils/types.py", "exec"), scope)
    Sample = scope["Sample"]
    if sys.version_info < (3, 10):
        def compat_zip(*seqs, strict=False):
            if strict:
                seqs = tuple(list(s) for s in seqs)
                assert len({len(s) for s in seqs}) == 1
            return zip(*seqs)
        scope["zip"] = teachers.zip = compat_zip

    class TeacherHTTP:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def post(self, url, json):
            assert json["sampling_params"]["max_new_tokens"] == 0
            assert json["return_logprob"] and json["logprob_start_len"] == 0
            self.tokens = json["input_ids"]
            self.domain = url.removeprefix("fake:")
            assert self.tokens[0] == domains.index(self.domain)
            return self

        async def json(self):
            scores = [[None, self.tokens[0], None]]
            scores.extend([[-1 - expected[self.domain], token, None] for token in self.tokens[1:]])
            return {"meta_info": {"input_token_logprobs": scores}}

    opd = ModuleType("slime.rollout.multi_teacher_distillation")
    vars(opd).update(os=os, aiohttp=NS(ClientSession=TeacherHTTP), torch=torch, zip=scope.get("zip", zip),
                     _ROUTE_KEY="data_source", _SINGLE_TEACHER_URL="")
    functions(root, vars(opd), "slime/rollout/multi_teacher_distillation.py",
              "_resolve_teacher_url _load_domain_routes reward_func")
    functions(root, vars(opd), "slime/rollout/on_policy_distillation.py", "post_process_rewards")
    sys.modules[opd.__name__] = opd
    sys.modules["slime.rollout"] = NS(multi_teacher_distillation=opd)

    class TeacherTask:
        def options(self, **kwargs):
            assert kwargs["scheduling_strategy"] == dict(node_id="trainer", soft=False)
            return self

        def remote(self, rows, tag):
            events.append("score")
            assert len(rows) == 2048 * r
            return asyncio.run(teachers.score_rows(rows, urls))

    scope["ray"] = sys.modules["ray"] = NS(put=lambda data: data, get=lambda x: x,
                                            remote=lambda **kw: lambda fn: TeacherTask())
    sys.modules["ray.util.scheduling_strategies"] = NS(NodeAffinitySchedulingStrategy=dict)

    # The real async rollout loop handles pending groups and deferred rewards.
    # The simulated inference endpoint returns a partial response on abort.
    sg = "slime/rollout/sglang_rollout.py"
    generation = scope.copy()
    State = type("State", (), functions(root, generation, sg, "reset submit_generate_tasks", "GenerateState"))
    state = State()
    state.reset()
    state.sampling_params = {}
    state.semaphore = asyncio.Semaphore(16)
    state.dp_rank_context = nullcontext

    async def generate(args, sample, params):
        n = 1 + sample.index % 3
        sample.tokens = [sample.group_index % 4, 9] + [11] * n
        sample.response_length = n
        sample.status = Sample.Status.TRUNCATED if n == 3 else Sample.Status.COMPLETED
        sample.weight_versions = ["1"]
        sample.rollout_log_probs = [-1.02] * n
        if aborted and sample.index == 0:
            sample.status = Sample.Status.ABORTED
        return sample

    async def abort(args, rollout_id):
        assert not state.pendings
        events.append("drain")
        return []

    functions(root, generation, sg, "generate_and_rm generate_and_rm_group generate_rollout_async")
    generation.update(
        GenerateState=lambda args: state, generate=generate, abort=abort,
        async_rm=teachers.deferred, trace_span=lambda *a, **kw: nullcontext(),
        call_dynamic_filter=lambda *a: NS(keep=True), MetricGatherer=lambda: NS(collect=dict),
        tqdm=lambda **kw: NS(update=lambda n: None, close=lambda: None), RolloutFnTrainOutput=NS,
    )

    def data_source(n):
        assert n == 2048 and not events, "unexpected rollout prefetch"
        events.append("draw")
        return [[Sample(group_index=i, index=i * r + j, metadata=dict(
            domain=domains[i % 4], data_source=domains[i % 4], sample_id=str(i),
            prompt_tokens=2, generation_max_tokens=3)) for j in range(r)] for i in range(n)]

    def call_rollout_fn(fn, args, rollout_id, source, evaluation):
        assert not evaluation
        result, leftovers = asyncio.run(fn(args, rollout_id, source))
        assert not leftovers
        return result

    rollout = "slime/ray/rollout.py"
    functions(root, scope, rollout, "_validate_rollout_id_annotated")
    Manager = type("Manager", (), functions(
        root, scope, rollout, "generate _get_rollout_data _save_debug_rollout_data "
        "_convert_samples_to_train_data _post_process_rewards _split_train_data_by_dp", "RolloutManager"))
    scope.update(call_rollout_fn=call_rollout_fn, _log_rollout_data=lambda *a: None,
                 Box=lambda data: NS(inner=data), Timer=NS)
    manager = Manager()
    manager.args = args = NS(
        d3_start=0, d3_trainer_node_id="trainer", offload_rollout=True, use_dynamic_batch_size=True,
        max_tokens_per_gpu=65536, balance_data=True, balance_by_flops=False, hidden_size=2048,
        num_attention_heads=32, kv_channels=128, num_query_groups=4, vocab_size=151936,
        ffn_hidden_size=6144, num_experts=128, moe_ffn_hidden_size=768, moe_router_topk=8,
        num_layers=48, moe_layer_freq=[1]*48, global_batch_size=2048, qkv_format="thd",
        use_rollout_logprobs=False, kl_coef=0, custom_advantage_function_path=None,
        advantage_estimator="cispo", opd_kl_coef=1, use_opd=True, normalize_advantages=False,
        data_source_path="d3_mopd.sampler.D3DataSource", log_correct_samples=False, ci_test=False,
        log_passrate=False, log_multi_turn=False, debug_rollout_only=False, load_debug_rollout_data=None,
        save_debug_rollout_data=None, rollout_batch_size=2048, over_sampling_batch_size=2048,
        n_samples_per_prompt=r, dynamic_sampling_filter_path=None, rollout_global_dataset=True,
        rollout_all_samples_process_path=None, rollout_sample_filter_path=None, partial_rollout=False,
        group_rm=False, custom_generate_function_path=None,
    )
    state.args = args
    manager.train_parallel_config = dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    manager.health_monitoring_resume = lambda: None
    manager.offload = lambda: events.append("offload")
    manager.custom_reward_post_process_func = teachers.postprocess
    manager.custom_convert_samples_to_train_data_func = None
    manager.generate_rollout = generation["generate_rollout_async"]
    manager.data_source = data_source
    aborted = True
    with pytest.raises(RuntimeError, match="failed or aborted sample"):
        manager.generate(0)
    assert events == ["draw", "drain"] and not curriculum.journal(0, "observation").exists()
    events.clear()
    aborted = False
    refs = manager.generate(0)
    assert events == ["draw", "drain", "offload", "score"]

    # Run the second DP rank first. Replay its contribution when the source
    # rank gathers metrics, using real Slime reductions and the staged hook.
    base = "slime/backends/megatron_utils/"
    functions(root, scope, "slime/utils/data.py", "process_rollout_data")
    functions(root, scope, base + "actor.py", "_get_rollout_data", "MegatronTrainRayActor")
    functions(root, scope, base + "cp_utils.py", "slice_log_prob_with_cp get_sum_of_sample_mean "
              "rollout_log_metric_contribution gather_and_reduce_log_dict")
    functions(root, scope, base + "data.py", "gather_log_data log_rollout_data")
    functions(root, scope, base + "loss.py", "compute_advantages_and_returns apply_opd_kl_to_advantages")
    functions(root, scope, "slime/utils/ppo_utils.py", "get_grpo_returns")
    torch.cuda.current_device = lambda: "cpu"
    warnings.filterwarnings("ignore", message="To copy construct from a tensor")
    counts = [dict(Counter(v.inner["data_sources"])) for v in refs]
    gathered = [None, None]

    def gather_object(value, dest, **kwargs):
        gathered[rank] = value
        if rank == 0:
            dest[:] = gathered

    def all_gather_object(dest, value, **kwargs):
        assert value == counts[rank]
        dest[:] = counts

    scope.update(
        dist=NS(get_rank=lambda: rank, gather_object=gather_object, all_gather_object=all_gather_object),
        mpu=NS(get_data_parallel_rank=lambda **kw: rank, get_data_parallel_world_size=lambda **kw: 2,
               get_context_parallel_world_size=lambda: 1, get_tensor_model_parallel_rank=lambda: 0,
               is_pipeline_last_stage=lambda: True, get_data_parallel_group_gloo=lambda **kw: None,
               get_data_parallel_src_rank=lambda **kw: 0),
        logging_utils=NS(log=lambda *a, **kw: None), compute_rollout_step=lambda a, i: i)
    published = []
    publish = curriculum.publish

    def capture(path, payload):
        published.append(path)
        publish(path, payload)

    curriculum.publish = capture
    for rank in (1, 0):
        data = scope["_get_rollout_data"](manager, refs)
        assert data["global_batch_sizes"] == [2048] * r
        assert len(data["teacher_log_probs"]) == len(data["data_sources"]) == sum(counts[rank].values())
        assert all(x == 0 for x in data["rewards"])
        data["log_probs"] = [-torch.ones(n) for n in data["response_lengths"]]
        scope["compute_advantages_and_returns"](args, data)
        assert len(data["advantages"]) == len(data["data_sources"])
        for adv, domain in zip(data["advantages"], data["data_sources"]):
            assert torch.all(adv == -expected[domain])
        scope["log_rollout_data"](0, args, data)
    path = curriculum.journal(0, "observation")
    assert published == [path]
    observation = json.loads(path.read_bytes())
    assert observation["kl"] == expected
    assert observation["responses"] == {d: 512 * r for d in domains}


if __name__ == "__main__":
    check_flow(Path(os.environ["D3MOPD_UPSTREAM"]), int(os.environ["D3_R"]))
