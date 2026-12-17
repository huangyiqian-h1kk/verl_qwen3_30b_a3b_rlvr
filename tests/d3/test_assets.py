"""CPU regression tests for D3 prompt preparation. No Transformers/Arrow installation required."""
from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from d3_mopd import assets
from d4_teachers.common import digest, file_sha, files, model_inventory, read, write
from multidomain.template import render


class TextTokenizer:
    """The default encode path introduces BOS, unlike the text-only SGLang path."""

    chat_template = "instruct"
    special_tokens_map = {"bos_token": "<s>"}

    def get_vocab(self):
        return {"<s>": 1, "letter": 2}

    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + list(text.encode("utf-8"))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking, tools=None):
        if enable_thinking or not add_generation_prompt:
            raise AssertionError("Frozen template changed")
        text = "".join(m["content"] for m in messages) + "".join(t["name"] for t in tools or []) + "\n<assistant>"
        return self.encode(text, add_special_tokens=False) if tokenize else text


def make_row(split="train", domain="math", i=0, tools=None):
    key = f"{split}/{domain}/{i}"
    messages = [{"role": "user", "content": "問題 " + key}]
    ids = render(TextTokenizer(), messages, tools)
    source = ("deepmath_l8" if i % 2 else "deepmath_l9") if domain == "math" and i >= 128 else domain
    return dict(domain=domain, sample_id=key, source=source, split_group_id=key + "-group", mopd_split=split,
                verifier_json='{"target":"π"}', tools_json=json.dumps(tools or []),
                messages_json=json.dumps(messages), prompt_tokens=len(ids), generation_max_tokens=65536-len(ids),
                prompt_token_hash=digest(ids), task="test", category="example")


def summary(rows):
    return dict(rows=len(rows), domains=dict(Counter(row["domain"] for row in rows)),
                ids_sha256=digest([row["sample_id"] for row in rows]))


class TestPrompts(unittest.TestCase):
    def test_rendered_text_has_exact_vanilla_token_ids_and_metadata(self):
        row = make_row(tools=[{"name":"search"}])
        tok = TextTokenizer()
        sample = assets.convert(row, tok, "train")
        self.assertIsInstance(sample["prompt"], str)
        self.assertIn("search", sample["prompt"])
        self.assertEqual(sample["label"], row["verifier_json"])
        metadata = sample["metadata"]
        self.assertEqual(metadata["data_source"], "math")
        self.assertEqual(metadata["index"], row["sample_id"])
        self.assertNotIn("verifier_json", metadata)
        for key, value in row.items():
            if key != "verifier_json":
                self.assertEqual(metadata[key], value)
        self.assertNotEqual(digest(tok.encode(sample["prompt"])), metadata["prompt_token_hash"])
        self.assertEqual(digest(tok.encode(sample["prompt"], add_special_tokens=False)), metadata["prompt_token_hash"])

    def test_refuses_changed_tokenization_and_duplicate_bos(self):
        row = make_row()
        for broken in (dict(row, prompt_token_hash="0"*64), dict(row, prompt_tokens=row["prompt_tokens"]+1),
                       dict(row, messages_json='[{"content":"shorter"}]')):
            with self.assertRaisesRegex(RuntimeError, "Changed prompt token IDs"):
                assets.convert(broken, TextTokenizer(), "train")

        class AddsBos(TextTokenizer):
            def encode(self, text, add_special_tokens=True):
                return super().encode(text, add_special_tokens=True)
        with self.assertRaisesRegex(RuntimeError, "Changed prompt token IDs"):
            assets.convert(row, AddsBos(), "train")

    def test_no_budget_clipping_and_no_misrouting(self):
        row = make_row()
        for n in [0, row["generation_max_tokens"]+1]:
            with self.assertRaisesRegex(RuntimeError, "64K budget"):
                assets.convert(dict(row, generation_max_tokens=n), TextTokenizer(), "train")
        self.assertEqual(assets.convert(dict(row, generation_max_tokens=123), TextTokenizer(), "train")
                         ["metadata"]["generation_max_tokens"], 123)
        for changed in [dict(row, mopd_split="test"), dict(row, domain="unexpected")]:
            with self.assertRaisesRegex(RuntimeError, "Invalid split or domain"):
                assets.convert(changed, TextTokenizer(), "train")

    def test_split_leakage_and_duplicate_ids(self):
        row = make_row()
        with TemporaryDirectory() as tmp:
            for key in ("sample_id", "split_group_id", "prompt_token_hash"):
                with self.assertRaisesRegex(RuntimeError, "split leakage"):
                    assets.write_split([row], TextTokenizer(), "train", Path(tmp)/key, {}, {(key,row[key]):"test"})
            with self.assertRaisesRegex(RuntimeError, "Duplicate ID"):
                assets.write_split([row,row], TextTokenizer(), "train", Path(tmp)/"dup", {}, {})

    def test_math_validation_and_order(self):
        rows = [make_row("validation", d, i) for d in assets.DOMAINS for i in range(256)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = summary(rows)
            result = assets.write_split(rows, TextTokenizer(), "validation", root/"ok", expected, {})
            self.assertEqual(result["rows"], 1024)
            self.assertEqual(result["sha256"], file_sha(root/"ok"))
            self.assertEqual(result["domains"], {d:256 for d in assets.DOMAINS})
            with self.assertRaisesRegex(RuntimeError, "inventory"):
                assets.write_split(reversed(rows), TextTokenizer(), "validation", root/"order", expected, {})
            rows[0]["source"] = "deepmath_l9"
            with self.assertRaisesRegex(RuntimeError, "Validation balance"):
                assets.write_split(rows, TextTokenizer(), "validation", root/"wrong", expected, {})


class TestFrozenInputs(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / "manifest.json"
        verifier = self.root / "verifier"
        verifier.mkdir()
        (verifier / "score.py").write_text("pass")
        self.manifest = dict(manifest_path=str(self.path), spec=assets.load_spec(), verifier_identity="frozen",
                             verifier_files=files(verifier), verifier_python=str(verifier/"score.py"),
                             data={}, data_summary={}, student=self.model("student"), teachers={}, max_prompt_tokens=64)
        for d, (task, step) in assets.TEACHERS.items():
            model = self.model(d)
            identity = digest(model["files"])
            export = dict(model, status="PASS", weights_identity=identity,
                          selected=dict(domain=d, step=step, weights_identity=d),
                          load_proof=dict(status="PASS", all_weights_loaded=True, finite_forward=True, selected_identity=d))
            self.manifest["teachers"][d] = dict(path=model["path"], task=task, step=step,
                                                weights_identity=identity, export=export)
        for split in assets.SPLITS:
            path = self.root / (split+".parquet")
            path.write_text(split)
            self.manifest["data"][split] = [str(path)]
            self.manifest["data_summary"][split] = dict(sha256=file_sha(path))

    def model(self, name):
        path = self.root / name
        path.mkdir()
        (path / "model.safetensors").write_text(name)
        write(path / "config.json", dict(model_type="qwen3_moe"))
        return dict(path=str(path), files=model_inventory(path))

    def pin(self):
        identity = digest(self.manifest)
        write(self.path, dict(self.manifest, identity=identity))
        return patch.object(assets, "VANILLA", identity)

    def test_refuses_unknown_or_modified_manifest(self):
        with self.pin():
            self.assertEqual(assets.source(self.path)["identity"], assets.VANILLA)
            write(self.path, dict(read(self.path), verifier_identity="other"))
            with self.assertRaisesRegex(RuntimeError, "Unexpected Vanilla"):
                assets.source(self.path)

    def test_refuses_mismatched_teacher_or_unproven_weights(self):
        teacher = self.manifest["teachers"]["if"]
        teacher["step"] = 40
        with self.pin(), self.assertRaisesRegex(RuntimeError, "Wrong teacher"):
            assets.source(self.path)
        teacher["step"] = 70
        teacher["export"]["load_proof"]["all_weights_loaded"] = False
        with self.pin(), self.assertRaisesRegex(RuntimeError, "Incomplete export"):
            assets.source(self.path)

    def test_checks_real_file_inventory(self):
        with self.pin():
            (self.root/"math"/"model.safetensors").write_text("different weights")
            with self.assertRaisesRegex(RuntimeError, "Exported HF model changed"):
                assets.source(self.path)

    def test_rejects_data_or_recipe_drift(self):
        with self.pin():
            (self.root/"test.parquet").write_text("leaked")
            with self.assertRaisesRegex(RuntimeError, "Changed data test"):
                assets.source(self.path)
        self.manifest["spec"]["train_batch_size"] = 1024
        with self.pin(), self.assertRaisesRegex(RuntimeError, "recipe"):
            assets.source(self.path)

    def test_rejects_different_teacher_tokenizer(self):
        def load(path, *, local_files_only):
            self.assertTrue(local_files_only)
            tok = TextTokenizer()
            if Path(path).name == "math":
                tok.chat_template = "different"
            return tok
        fake = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
        with patch.dict("sys.modules", {"transformers": fake}), self.assertRaisesRegex(RuntimeError, "tokenizer differs"):
            assets.tokenizers(self.manifest)

    def test_atomic_prepare_reuse_and_tamper_detection(self):
        sizes = {"train":10000, "validation":256, "test":2}
        for split, n in sizes.items():
            self.manifest["data_summary"][split].update(rows=n*4, domains={d:n for d in assets.DOMAINS},
                ids_sha256=digest([f"{split}/{d}/{i}" for d in assets.DOMAINS for i in range(n)]))

        class FakeParquet:
            def __init__(self, path):
                self.split = Path(path).stem

            def iter_batches(self, batch_size, use_threads):
                n = sizes[self.split]
                for d in assets.DOMAINS:
                    for start in range(0, n, batch_size):
                        rows = [make_row(self.split, d, i) for i in range(start, min(start+batch_size, n))]
                        yield SimpleNamespace(to_pylist=lambda: rows)

        fake = {"pyarrow.parquet": SimpleNamespace(ParquetFile=FakeParquet)}
        target = self.root/"d3"
        with self.pin(), patch.dict("sys.modules", fake), redirect_stderr(StringIO()):
            with patch.object(assets, "tokenizers", return_value=(TextTokenizer(),"frozen")):
                info = assets.prepare(self.path, target)
            self.assertEqual(info["verifier_identity"], "frozen")
            self.assertEqual(info["domains"], list(assets.DOMAINS))
            self.assertEqual(info["summary"]["train"]["rows"], 40000)
            self.assertFalse(info["apply_chat_template"])
            self.assertEqual(info["student"], str(self.root/"student"))
            self.assertEqual(info["teachers"], {d:str(self.root/d) for d in assets.DOMAINS})
            self.assertEqual(assets.prepare(self.path, target), info)
            (target/"validation.jsonl").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "D3 JSONL changed validation"):
                assets.prepare(self.path, target)

    def test_failed_prepare_publishes_nothing(self):
        output = self.root / "broken"
        fake = {"pyarrow.parquet": SimpleNamespace(ParquetFile=lambda path: None)}
        with self.pin(), patch.dict("sys.modules", fake), patch.object(assets, "tokenizers", return_value=(None, None)):
            with self.assertRaises(AttributeError):
                assets.prepare(self.path, output)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".d3_assets_*")))
