"""Verifier bridge checks. Synthetic subprocess tests never call a GPU or the real verifier."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import FIELDS, sequence_digest
from d4_teachers.common import file_sha, read, write
from direct_verl import reward
from multidomain.common import digest

MOCK = r'''
from functools import partial
from pathlib import Path
import json

def _db_math_score(*args, **kwargs):
    raise AssertionError("mock")
math_score = partial(_db_math_score, diagnostics_dir=ORIGINAL)

async def compute_score(data_source, solution_str, ground_truth, extra_info):
    assert extra_info['split'] == 'train'
    assert solution_str == extra_info['raw_completion']
    assert solution_str.endswith('<|im_end|>')
    assert extra_info['domain'] == data_source
    diag = Path(math_score.keywords['diagnostics_dir'])
    assert str(diag) != ORIGINAL
    (diag / 'fixture.txt').write_text('ok')
    if solution_str.startswith("crash"):
        raise RuntimeError("infrastructure failure")
    assert '<tool_call>' in solution_str or data_source != 'conversational_pivot' or solution_str.startswith('This')
    if data_source == 'math':
        assert solution_str.startswith(r'\boxed{')
    malformed = '{bad}' in solution_str
    wrong = solution_str.startswith('This')
    score = 0. if malformed or wrong else json.loads(ground_truth).get("score", 1.)
    print("fixture diagnostic")
    return dict(score=score, acc=score, parse_error=float(malformed), verifier_retry_count=0.,
                verifier_timeout=0., verifier_repaired=0.)
'''


def rows():
    values = []
    for i, (domain, source, payload) in enumerate([
        ("math", "math", dict(expected_answer="7")),
        ("if", "if_citation", dict(verifier=dict(type="string_match", expected_markers=["[1]"]))),
        ("conversational_pivot", "conversational_pivot",
         dict(expected_action=dict(type="function_call", name="tool", arguments='{"a":1}'))),
        ("logic_algorithmic", "reasoning_gym", dict(answer="123")),
        ("math", "deepmath_l8", dict(expected_answer="8")),
        ("math", "deepmath_l9", dict(expected_answer="9")),
    ]):
        values.append(dict(sample_id=f"id-{i}", prompt_token_hash=digest([1, i]), domain=domain, source=source,
                           verifier_json=json.dumps(dict(source=source, **payload)), mopd_split="train"))
    return values


@pytest.fixture()
def frozen(tmp_path):
    root = tmp_path / "frozen"
    mod = root / "verifier/md_reward_roundoff_0390/__init__.py"
    mod.parent.mkdir(parents=True)
    mod.write_text("ORIGINAL = " + repr(str(root / "math_diagnostics")) + "\n" + MOCK)
    data = root / "training.parquet"
    pq.write_table(pa.Table.from_pylist(rows()), data)
    path = root / "manifest.json"
    write(path, dict(manifest_path=str(path), verifier_identity="fixture", verifier_python=sys.executable,
                     spec=dict(train_batch_size=2048, updates=200), data=dict(train=[str(data)]),
                     data_summary=dict(train=dict(sha256=file_sha(data)))))
    return path


def test_isolated_preflight_diagnostics_and_wrong_vs_parse(frozen, tmp_path):
    before = {p: file_sha(p) for p in frozen.parent.rglob("*") if p.is_file()}
    result = reward.preflight(str(frozen), tmp_path / "attempt")
    assert result["status"] == "PASS" and result["rows"] == 8
    assert result["parse_errors"] == 1 and result["unresolved"] == 0
    records = {r["uid"]: r for r in read(tmp_path / "attempt/scores.json")}
    assert records["preflight-malformed"]["parse_error"] and not records["preflight-wrong"]["parse_error"]
    assert (tmp_path / "attempt/math_diagnostics/fixture.txt").is_file()
    assert before == {p: file_sha(p) for p in frozen.parent.rglob("*") if p.is_file()}


def test_worker_failure_is_not_zero(frozen, tmp_path):
    case = dict(key=dict(domain="if", uid="u", sample_id="s"), ground_truth="{}",
                extra_info=dict(sample_id="s", domain="if", split="train", raw_completion="crash<|im_end|>"))
    with pytest.raises(RuntimeError, match="infrastructure failure"):
        reward._score([case], frozen, tmp_path / "attempt", 1)


def test_preserve_training_labels_and_fractional_scores(frozen, tmp_path):
    cases = [dict(key=dict(step=7, domain="logic_algorithmic", uid=str(i), sample_id="s"),
                  ground_truth=json.dumps(dict(score=i/32)), extra_info=dict(
                      sample_id="s", domain="logic_algorithmic", split="train", raw_completion="hi<|im_end|>"))
             for i in reversed(range(32))]
    got = reward._score(cases, frozen, tmp_path / "attempt", 4)
    assert [r["score"] for r in got] == [i / 32 for i in reversed(range(32))]
    with pytest.raises(RuntimeError, match="duplicate scores"):
        reward._score(cases[:1] * 2, frozen, tmp_path / "attempt", 1)
    with pytest.raises(RuntimeError, match="worker payload"):
        reward._score([dict(cases[0], extra_info=dict(cases[0]["extra_info"], split="validation"))],
                      frozen, tmp_path / "attempt", 1)


def metadata():
    return dict(score=0., acc=0., parse_error=0., verifier_timeout=0., verifier_repaired=0.,
                verifier_retry_count=0.)


def test_valid_zero_recovered_and_unresolved_have_different_flags():
    key = dict(domain="math")
    valid = reward._record(key, metadata())
    timeout = reward._record(key, dict(metadata(), verifier_timeout=1., verifier_retry_count=2.))
    recovered = reward._record(key, dict(metadata(), verifier_repaired=1., verifier_retry_count=1.))
    assert valid["resolved"] and not timeout["resolved"] and recovered["resolved"]
    assert recovered["verifier_repaired"] and recovered["verifier_retry_count"] == 1


@pytest.mark.parametrize("change", [dict(score=float("nan")), dict(acc=1), dict(score=-1, acc=-1),
                                    dict(score=.1, acc=.1, parse_error=1.), dict(verifier_timeout=1.),
                                    dict(verifier_repaired=2), dict(verifier_retry_count=3)])
def test_bad_scores(change):
    with pytest.raises(RuntimeError):
        reward._record(dict(domain="math"), dict(metadata(), **change))


class Decoder:
    @staticmethod
    def decode(tokens, *, skip_special_tokens):
        assert not skip_special_tokens
        return ["\\boxed{7}", "[1]", '<tool_call>{"name":"tool","arguments":{"a":1}}</tool_call>',
                "<answer>123</answer>"][tokens[0]] + "<|im_end|>"


def batch(n=4):
    examples = rows()[:4]
    order = [i % 4 for i in reversed(range(n))]
    prompt = torch.tensor([[0, 1, i] for i in order])
    response = torch.tensor([[i, 11, 0] for i in order])
    mask = torch.tensor([[1, 1, 0]] * n)
    selected = [examples[i] for i in order]
    uids = [f"uid-{i}" for i in reversed(range(n))]
    domains = [r["domain"] for r in selected]
    info = [dict(sample_id=r["sample_id"], source=r["source"], domain=r["domain"], split="train",
                 prompt_tokens=np.int64(2), generation_max_tokens=8, prompt_token_hash=r["prompt_token_hash"])
            for r in selected]
    meta = dict(uid=uids, data_source=domains, extra_info=info,
                raw_completion=[Decoder.decode([i, 11], skip_special_tokens=False) for i in order],
                reward_model=[dict(ground_truth=r["verifier_json"]) for r in selected])
    meta.update({FIELDS[0]: uids.copy(), FIELDS[1]: domains.copy(),
                 FIELDS[2]: [sequence_digest([1, i, i, 11]) for i in order],
                 FIELDS[3]: [2] * n, FIELDS[4]: [2] * n})
    return SimpleNamespace(non_tensor_batch=meta, batch=dict(prompts=prompt, responses=response,
                           response_mask=mask, token_level_rewards=torch.zeros_like(mask)))


def test_attach_full_batch_with_repeated_prompt_ids_and_unique_rollouts(frozen, tmp_path):
    data = batch(2048)
    result = reward.attach_rewards(data, Decoder, str(frozen), tmp_path / "attempt", 7, workers=2)
    assert result["rows"] == 2048 and result["macro"] == 1. and result["unresolved"] == 0
    assert data.batch["influence_reward"].dtype == torch.float32
    assert torch.equal(data.batch["influence_reward"], torch.ones(2048))
    assert not data.batch["token_level_rewards"].any()
    saved = read(tmp_path / "attempt/influence_verifier/step_7/scores.json")
    assert digest(saved["records"]) == result["records_sha256"]
    assert [r["uid"] for r in saved["records"]] == data.non_tensor_batch["uid"]
    assert saved["records"][0]["response_sha256"] == sequence_digest([3, 11])
    assert saved["records"][0]["domain"] == DOMAINS[3]
    with pytest.raises(RuntimeError, match="Existing"):
        reward.attach_rewards(data, Decoder, str(frozen), tmp_path, 7)


@pytest.mark.parametrize("change", ["uid", "phase_uid", "id", "raw", "tokens", "prompt", "mask",
                                    "ground_truth", "split", "source", "domain"])
def test_reject_wrong_or_misaligned_inputs(change):
    data = batch()
    meta, d = data.non_tensor_batch, data.batch
    inventory = {r["sample_id"]: (r["domain"], r["source"], r["prompt_token_hash"],
                                  sha256(r["verifier_json"].encode()).hexdigest()) for r in rows()}
    if change == "uid":
        meta["uid"][0] = meta["uid"][1]
    elif change == "phase_uid":
        meta[FIELDS[0]][0] = "another"
    elif change == "id":
        meta["extra_info"][0]["sample_id"] = "id-4"
    elif change == "raw":
        meta["raw_completion"][0] = "missing tool markers"
    elif change == "tokens":
        d["responses"][0, 1] = 90
    elif change == "prompt":
        d["prompts"][0, 1] = 90
    elif change == "mask":
        d["response_mask"][0, 0] = 0
    elif change == "ground_truth":
        meta["reward_model"][0]["ground_truth"] = "{}"
    elif change == "split":
        meta["extra_info"][0]["split"] = "test"
    elif change == "source":
        meta["extra_info"][0]["source"] = "if_freeform"
    elif change == "domain":
        meta["data_source"][0] = "math"
    with pytest.raises(RuntimeError):
        reward._requests(data, Decoder, inventory, 1)


@pytest.mark.parametrize("reward_workers", [False, True])
def test_pinned_verl_training_lineage_across_reorder(reward_workers):
    """Exercise the installed verl metadata path with synthetic CPU model outputs."""
    import asyncio
    from importlib.util import find_spec
    if not find_spec("verl"):
        pytest.skip("Enable the pinned verl checkout via PYTHONPATH to run the native metadata test")
    from d4_mopd.dataset import MOPDDataset
    from d4_mopd.phase_runtime import PhasedAgentLoopWorker
    from verl import DataProto
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopWorker, _InternalAgentLoopOutput
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.dataset.rl_dataset import collate_fn

    dataset = object.__new__(MOPDDataset)
    dataset.qualification = False
    dataset.rows = [dict(r, messages_json='[{"role":"user","content":"fixture"}]', tools_json="[]",
                         prompt_tokens=2, generation_max_tokens=8) for r in rows()[:4]]
    data = DataProto.from_single_dict(collate_fn([dataset[i] for i in range(4)]))
    data.non_tensor_batch["uid"] = np.array([f"uid-{i}" for i in range(4)], dtype=object)
    gen = RayPPOTrainer._get_gen_batch(None, data).repeat(repeat_times=1, interleave=True)
    outputs = []
    phase_worker = SimpleNamespace(distillation_enabled=True, teacher_key="data_source",
                                   config={"mopd": {"execution_profile": "joint_rollout", "d3_joint_rollout": True}})
    for i in range(4):
        prompt, response = [1, i], [i, 11]
        details = SimpleNamespace(extra_fields={"raw_completion": Decoder.decode(response, skip_special_tokens=False),
                                                "reward_extra_info": {"task_reward_disabled": 1.}},
                                  multi_modal_data=None)
        params = {key: values[i] for key, values in gen.non_tensor_batch.items()}
        asyncio.run(PhasedAgentLoopWorker._compute_teacher_logprobs(
            phase_worker, details, prompt, response, False, sample_kwargs=params))
        outputs.append(_InternalAgentLoopOutput(
            prompt_ids=torch.tensor([[0, *prompt]]), response_ids=torch.tensor([[*response, 0]]),
            response_mask=torch.tensor([[1, 1, 0]]), input_ids=torch.tensor([[0, *prompt, *response, 0]]),
            attention_mask=torch.tensor([[0, 1, 1, 1, 1, 0]]), position_ids=torch.arange(6).unsqueeze(0),
            reward_score=0., num_turns=2, multi_modal_inputs={}, metrics=AgentLoopMetrics(),
            extra_fields=details.extra_fields))
    worker = SimpleNamespace(reward_loop_worker_handles=["fixture"] if reward_workers else None)
    generated = AgentLoopWorker._postprocess(worker, outputs, input_non_tensor_batch=gen.non_tensor_batch)
    data = data.repeat(repeat_times=1, interleave=True).union(generated.slice(0, 4))
    data.reorder(torch.tensor([2, 0, 3, 1]))
    table = {r["sample_id"]: (r["domain"], r["source"], r["prompt_token_hash"],
                              reward._sha(r["verifier_json"])) for r in dataset.rows}
    requests = reward._requests(data, Decoder, table, 1)
    assert [req["key"]["sample_id"] for req in requests] == ["id-2", "id-0", "id-3", "id-1"]
    assert requests[0]["extra_info"]["raw_completion"].startswith("<tool_call>")
    assert not data.batch["rm_scores"].any()
    assert not any({"validation", "test"} & set(req["extra_info"].values()) for req in requests)
