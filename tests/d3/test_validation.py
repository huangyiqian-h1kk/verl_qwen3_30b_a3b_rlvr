"""CPU-only validation tests. Use real selection logic and isolated fake engines."""
import asyncio
from contextlib import ExitStack, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from d3_mopd import validation as v
from d4_teachers.common import digest, read, write


class Tokenizer:
    chat_template = "example"
    special_tokens_map = {"eos_token": "<end>"}

    def get_vocab(self):
        return {"x": 12, "stop": 13}

    def encode(self, text, add_special_tokens=True):
        if add_special_tokens:
            raise AssertionError("BOS would alter the frozen prompt")
        return list(text.encode())

    def decode(self, ids, skip_special_tokens):
        if ids != [12, 13] and not (len(ids)>63000 and set(ids)=={12}):
            raise AssertionError("Wrong output token IDs")
        return "x" if skip_special_tokens else "x<end>"


def make_rows():
    for domain in v.DOMAINS:
        for i in range(256):
            sid = f"{domain}-{i}"
            source = domain
            if domain == "math" and i >= 128:
                source = "deepmath_l8" if i < 235 else "deepmath_l9"
            ids = list(sid.encode())
            md = dict(split="validation", mopd_split="validation", domain=domain, data_source=domain,
                      source=source, sample_id=sid, index=sid, category="", task="",
                      prompt_token_hash=digest(ids), prompt_tokens=len(ids), generation_max_tokens=65536-len(ids))
            yield dict(prompt=sid, label="label-" + sid, metadata=md)


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stderr(StringIO()))
        self.root = Path(self.stack.enter_context(TemporaryDirectory())).resolve()
        self.run = self.root/"r1"
        self.rows = list(make_rows())
        manifest = dict(manifest_path=str(self.root/"manifest.json"),
                        data_summary={"validation":dict(ids_sha256=digest([row["prompt"] for row in self.rows]))},
                        spec=dict(validate_every=10, max_context_tokens=65536, validation_per_domain=256),
                        verifier_files={}, verifier_python=str(self.root/"manifest.json"),
                        verifier_identity="scorer", student=dict(path="/hf", files={"x":2}))
        self.stack.enter_context(patch.object(v.assets, "VANILLA", digest(manifest)))
        write(self.root/"manifest.json", dict(manifest, identity=digest(manifest)))
        self.data_path = self.root/"validation.jsonl"
        self.data_path.write_text("".join(json.dumps(row)+"\n" for row in self.rows))
        self.info = dict(identity="frozen", vanilla_manifest=manifest["manifest_path"],
                         verifier_identity=manifest["verifier_identity"], verifier_python=manifest["verifier_python"],
                         student="/hf", student_inventory=digest({"x":2}), vanilla_spec=manifest["spec"],
                         tokenizer_fingerprint=v.tokenizer_fingerprint(Tokenizer()),
                         data={"validation":str(self.data_path)})
        self.stack.enter_context(patch.object(v.assets, "verify", return_value=self.info))
        self.stack.enter_context(patch.object(v.reward, "compute_score", self.score))
        self.standalone = v._standalone
        self.stack.enter_context(patch.object(v, "_standalone", self.backend))
        self.kw = dict(assets_dir=self.root, run_dir=self.run, identity="experiment-R1")
        self.urls = {"first":"http://127.0.0.1:1000/generate"}
        self.calls = []
        self.fail_at = None
        self.aborted = False

    def backend(self, info, urls):
        self.assertEqual(urls, ("http://127.0.0.1:1000",))
        return Tokenizer(), self.generate

    async def generate(self, index, row, ids, params):
        self.calls.append(index)
        self.assertEqual(ids, list(row["prompt"].encode()))
        self.assertEqual(params["temperature"], 0.0)
        self.assertEqual(params["max_new_tokens"], 65536-len(ids))
        self.assertFalse(params["skip_special_tokens"])
        if self.fail_at == index:
            raise RuntimeError("preemption")
        reason = "abort" if self.aborted else "length" if index == 8 else "stop"
        return ([12]*params["max_new_tokens"] if reason=="length" else [12,13]), reason, "v1"

    async def score(self, data_source, solution_str, ground_truth, extra_info, manifest_path):
        self.assertEqual(extra_info["raw_completion"], "x<end>")
        self.assertEqual(solution_str, "x")
        self.assertEqual(ground_truth, "label-" + extra_info["sample_id"])
        self.assertEqual(extra_info["split"], "validation")
        self.assertEqual(data_source, extra_info["domain"])
        self.assertEqual(manifest_path, self.info["vanilla_manifest"])
        value = {"math":1, "if":0.75, "conversational_pivot":0, "logic_algorithmic":1/3}.get(data_source)
        if extra_info["source"].startswith("deepmath"):
            value = 0
        return dict(score=value, acc=value, parse_error=0, verifier_timeout=0, verifier_retry_count=0,
                    verifier_repaired=0, mopd_sample_id=extra_info["sample_id"],
                    mopd_source=extra_info["source"], mopd_domain=data_source)

    def test_full_frozen_validation_and_shared_cache(self):
        receipt = v.validate(None, 0, urls=self.urls, **self.kw)
        self.assertEqual(self.calls, list(range(1024)))
        self.assertEqual(len(receipt["batch_digests"]), 128)
        self.assertEqual(receipt["samples"], 1024)
        self.assertEqual(receipt["truncated"], 1)
        self.assertEqual(receipt["engine_versions"], ["v1"])
        metrics = receipt["metrics"]
        self.assertEqual(metrics["val-source/math/nemotron/n"], 128)
        self.assertEqual(metrics["val-source/math/deepmath/n"], 128)
        self.assertEqual(metrics["val-source/math/deepmath_l8/n"], 107)
        self.assertEqual(metrics["val-source/math/deepmath_l9/n"], 21)
        self.assertEqual(metrics["val-selection/math"], 0.5)
        self.assertEqual(metrics["val-core/logic_algorithmic/acc/mean@1"], 1/3)
        self.assertEqual(metrics["val-aux/logic_algorithmic/reward/mean@1"], 0.3333333432674408)
        self.assertEqual(metrics[v.SELECTION_KEY], (0.5+0.75+0.3333333432674408)/4)
        self.assertEqual(read(self.run/"best_validation.json")["score"], metrics[v.SELECTION_KEY])
        self.assertEqual(v.validate(None, 0, **self.kw), receipt)
        other = v.validate(None, 0, assets_dir=self.root, run_dir=self.root/"r4",
                           identity="experiment-R4", base_run_dir=self.run)
        self.assertEqual(receipt["metrics"], other["metrics"])
        self.assertEqual(other["base_receipt_sha256"], digest(receipt))
        self.assertEqual(receipt["generations_dir"], other["generations_dir"])
        self.assertEqual(other["arm"], "r4")
        self.assertEqual(len(self.calls), 1024)
        self.assertFalse((self.root/"r4"/"validation_generations").exists())
        path = self.run/"validation_generations"/"step_0"/"batch_000.json"
        data = read(path)
        data["items"][0]["raw_completion"] = "tampered"
        write(path, data)
        with self.assertRaisesRegex(RuntimeError, "stale validation batch"):
            v.validate(None, 0, **self.kw)

    def test_interruption_replays_only_unfinished_batches(self):
        self.fail_at = 12
        with self.assertRaisesRegex(RuntimeError, "preemption"):
            v.validate(None, 0, urls=self.urls, **self.kw)
        self.assertFalse((self.run/"validation"/"step_0.json").exists())
        self.assertTrue((self.run/"validation_generations"/"step_0"/"batch_000.json").exists())
        self.calls.clear()
        self.fail_at = None
        v.validate(None, 0, urls=self.urls, **self.kw)
        self.assertEqual(self.calls, list(range(8,1024)))

    def test_training_cadence_and_checkpoint_binding(self):
        for step in (1,2,5,9,11,199):
            self.assertIsNone(v.validate(None, step, assets_dir=None, run_dir=None, identity=None))
        with self.assertRaisesRegex(RuntimeError, "identified"):
            v.validate(None, 10, **self.kw)
        checkpoint = self.root/"saved"
        checkpoint.mkdir()
        args = SimpleNamespace(n_samples_per_prompt=4)
        async_run = SimpleNamespace(run=asyncio.run)
        kwargs = dict(self.kw, checkpoint=checkpoint, checkpoint_identity="saved-model-a")
        with patch.dict("sys.modules", {"slime.utils.async_utils":async_run}), \
                patch.object(v, "_slime", return_value=(Tokenizer(),self.generate)):
            receipt = v.validate(args, 10, **kwargs)
            self.assertEqual(receipt["step"], 10)
            self.assertEqual(receipt["n"], 1)
            self.assertEqual(len(self.calls), 1024)
            self.assertEqual(receipt["checkpoint"], str(checkpoint))
            self.assertEqual(v.validate(args, 10, **kwargs), receipt)
            with self.assertRaisesRegex(RuntimeError, "stale validation batch"):
                v.validate(args, 10, **dict(kwargs, checkpoint_identity="saved-model-b"))
            self.assertEqual(len(self.calls), 1024)

    def test_missing_or_changed_split_refused(self):
        for change in ({"split":"train"}, {"domain":"math","data_source":"if"}, {"source":"deepmath_l9"}):
            rows = list(make_rows())
            rows[0]["metadata"].update(change)
            self.data_path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            with self.assertRaisesRegex(RuntimeError, "provenance|split changed"):
                v.validate(None, 0, urls=self.urls, **self.kw)
        self.assertFalse(self.calls)

    def test_aborted_response_does_not_produce_a_score(self):
        self.aborted=True
        with self.assertRaisesRegex(RuntimeError, "Aborted"):
            v.validate(None, 0, urls=self.urls, **self.kw)
        self.assertFalse((self.run/"validation"/"step_0.json").exists())
        self.assertFalse((self.run/"best_validation.json").exists())

    def test_prompt_and_budget_are_checked_before_inference(self):
        for change in ({"prompt_token_hash":"altered"}, {"generation_max_tokens":65536}):
            row = next(make_rows())
            row["metadata"].update(change)
            with self.assertRaisesRegex(RuntimeError, "prompt or generation"):
                asyncio.run(v._one(0,row,Tokenizer(),self.generate,"unused"))
        self.assertFalse(self.calls)

    def test_slime_engine_uses_no_teacher_or_sampler(self):
        state = SimpleNamespace(tokenizer=Tokenizer(), pendings=set(), aborted=False)

        class Sample(SimpleNamespace):
            Status = SimpleNamespace(COMPLETED="done", TRUNCATED="length")

        async def generate(args, sample, params):
            self.assertEqual(sample.tokens, list(sample.prompt.encode()))
            sample.tokens.extend([12,13])
            sample.response_length=2
            sample.status=Sample.Status.COMPLETED
            sample.weight_versions=["current"]
            return sample

        fake = {"slime.rollout.sglang_rollout":SimpleNamespace(GenerateState=lambda args:state, generate=generate),
                "slime.utils.types":SimpleNamespace(Sample=Sample)}
        with patch.dict("sys.modules", fake):
            tok, fn = v._slime(SimpleNamespace(hf_checkpoint="/hf"), self.info)
            row = self.rows[0]
            ids = list(row["prompt"].encode())
            async def run():
                state.semaphore = asyncio.Semaphore(1)
                return await fn(0, row, ids, {})
            result = asyncio.run(run())
            self.assertEqual(result, ([12,13], "stop", "current"))
            self.assertEqual(ids, list(row["prompt"].encode()))
            tok, fn = v._slime(SimpleNamespace(hf_checkpoint="/hf",d3_active_version=4), self.info)
            with self.assertRaisesRegex(RuntimeError, "different student"):
                asyncio.run(run())
            state.pendings={1}
            with self.assertRaisesRegex(RuntimeError, "idle"):
                v._slime(SimpleNamespace(hf_checkpoint="/hf"), self.info)

    def test_raw_sglang_server_must_match_base_model(self):
        with patch.object(v, "_http", return_value={"model_path":"/other"}):
            with self.assertRaisesRegex(RuntimeError, "frozen base"):
                v._check_server("http://localhost:1234","/hf")

    def test_standalone_sends_ids_to_two_local_engines_in_turn(self):
        urls=["http://127.0.0.1:1010", "http://127.0.0.1:1020"]
        called=[]
        def post(url, payload=None):
            called.append(url)
            if payload is None:
                return dict(model_path="/hf")
            self.assertEqual(payload["input_ids"], [1,2,3])
            self.assertEqual(payload["sampling_params"]["max_new_tokens"], 100)
            self.assertTrue(payload["return_logprob"])
            return dict(meta_info=dict(output_token_logprobs=[[0.1,12], [0.1,13]],
                finish_reason={"type":"stop"}, prompt_tokens=3, completion_tokens=2))

        mock_transformers=SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw:Tokenizer()))
        with patch.object(v, "_http", post), patch.dict("sys.modules", {"transformers":mock_transformers}):
            _, fn=self.standalone(self.info,urls)
            for i in range(2):
                self.assertEqual(asyncio.run(fn(i,{},[1,2,3],{"max_new_tokens":100})), ([12,13],"stop",None))
            self.assertEqual(called[-2:], [url+"/generate" for url in urls])
