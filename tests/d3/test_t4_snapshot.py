"""Checkpoint fencing, fault injection, and native CPU restoration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d3_mopd import checkpoint as ck, t4_snapshot as t4
from d3_mopd.curriculum import DOMAINS, digest, encode
from d3_mopd.pbs import read, write


class Snapshot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.run, self.shadow = root / "r1", root / "shadow"
        self.init(1)

    def init(self, r):
        recipe = dict(responses=r, arm=f"r{r}", seed=42, prompts=2048, rollouts=200)
        self.binding = dict(identity=digest(recipe), responses=r)
        write(self.run / "recipe.json", recipe)
        self.live = self.begin(self.run, "live")

    def begin(self, run, name):
        save = run / "checkpoints" / name
        ck.begin(run, save, **self.binding)
        return save

    def commit(self, save, n):
        i = n - 1
        write(save / ck._native(i) / "shard.distcp", "optimizer-and-weights")
        write(save / ck._sampler(i), "sampler")
        write(save / ck.TRACKER, str(i))
        meta = dict(sampler_recipe=digest(self.binding), sampler_history=digest(list(range(n))))
        with patch.object(ck, "_check_native"), patch.object(ck, "_check_sampler", return_value=meta):
            return ck.seal(save.parent.parent, save, i, **self.binding)

    def recover(self, run):
        return ck.recover(run, **self.binding)

    def snapshot(self):
        return t4.create_snapshot(self.run, self.shadow, **self.binding)

    def promote(self, old, new):
        return t4.import_candidate(self.shadow, self.run, expected_source=new["checkpoint_identity"],
                                   expected_target=old["checkpoint_identity"], **self.binding)

    def check_links(self, source, target):
        src = Path(source["load"])
        dst = Path(target["load"])
        self.assertNotEqual(source["checkpoint_identity"], target["checkpoint_identity"])
        for key in ("files", "sampler_history", "sampler_recipe", "next_rollout_id", "optimizer_updates"):
            self.assertEqual(source[key], target[key])
        for rel in source["files"]:
            self.assertTrue((src / rel).samefile(dst / rel))
            self.assertTrue((src / rel).samefile(dst.parent.parent / rel))
        for rel in (ck.TRACKER, "COMPLETE.json"):
            self.assertFalse((src / rel).samefile(dst / rel))
        self.assertFalse((src / ck.TRACKER).samefile(dst.parent.parent / ck.TRACKER))

    def test_live_pruning_does_not_invalidate_shadow(self):
        self.commit(self.live, 2)
        old = self.commit(self.live, 5)
        write(self.run / "validation/step_0.json", {"value": 1})
        ledger = self.run / "checkpoints" / ck.LEDGER
        before = ledger.read_bytes()
        self.assertEqual(self.snapshot(), old)
        self.assertEqual(self.snapshot(), old)
        self.assertEqual(before, ledger.read_bytes())
        self.assertFalse((self.shadow / "validation").exists())
        self.assertEqual(read(self.shadow / "recipe.json"), read(self.run / "recipe.json"))
        pinned = self.recover(self.shadow)
        self.check_links(old, pinned)
        self.commit(self.live, 10)
        current = self.commit(self.live, 15)
        self.assertEqual(ck.prune(self.run, **self.binding), [1, 4])
        self.assertEqual(self.recover(self.shadow), pinned)
        candidate = self.commit(self.begin(self.shadow, "dual"), 16)
        with self.assertRaisesRegex(RuntimeError, "formal checkpoint changed"):
            self.promote(old, candidate)
        with self.assertRaisesRegex(RuntimeError, "another checkpoint"):
            self.promote(current, candidate)
        self.assertEqual(current, self.recover(self.run))

    def test_compare_swap_and_retry(self):
        old = self.commit(self.live, 5)
        self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "no new rollout"):
            self.promote(old, self.recover(self.shadow))
        dual = self.begin(self.shadow, "dual")
        first = self.commit(dual, 6)
        self.commit(dual, 7)
        last = self.commit(dual, 8)
        ck.prune(self.shadow, **self.binding)
        with self.assertRaisesRegex(RuntimeError, "wrong candidate"):
            self.promote(old, first)
        new = self.promote(old, last)
        self.assertEqual(self.promote(old, last), new)
        self.assertEqual(self.recover(self.run), new)
        self.assertEqual(new["parent"], old["checkpoint_identity"])
        self.check_links(last, new)
        ledger = read(self.run / "checkpoints" / ck.LEDGER)
        self.assertEqual([entry["rollout_id"] for entry in ledger["commits"]], [4, 7])
        with self.assertRaisesRegex(RuntimeError, "stale writer"):
            self.commit(self.live, 9)
        save = self.begin(self.run, "next")
        self.assertEqual(self.commit(save, 9)["parent"], new["checkpoint_identity"])
        self.commit(save, 10)
        self.assertEqual(ck.prune(self.run, **self.binding), [4, 7])
        self.assertEqual(self.recover(self.shadow), last)

    def test_interrupted_link_and_commit(self):
        old = self.commit(self.live, 2)
        link = t4.os.link
        with patch.object(t4.os, "link", side_effect=[None, OSError("link failed")]), \
                self.assertRaisesRegex(OSError, "link failed"):
            self.snapshot()
        self.assertIsNone(self.recover(self.shadow))
        self.assertEqual(old, self.snapshot())
        new = self.commit(self.begin(self.shadow, "dual"), 3)

        def interrupted(path, data):
            if path.name == ck.LEDGER and len(data["commits"]) == 2:
                raise OSError("before publish")
            write(path, data)

        with patch.object(t4, "write", interrupted), self.assertRaisesRegex(OSError, "before publish"):
            self.promote(old, new)
        self.assertEqual(self.recover(self.run), old)
        with patch.object(t4.os, "link", wraps=link) as calls:
            result = self.promote(old, new)
            calls.assert_not_called()
        self.check_links(new, result)

    def test_no_unbound_or_damaged_snapshot(self):
        with self.assertRaises(RuntimeError):
            self.snapshot()
        old = self.commit(self.live, 2)
        with self.assertRaises(RuntimeError):
            t4.create_snapshot(self.run, self.run, **self.binding)
        with self.assertRaises(RuntimeError):
            t4.create_snapshot(self.run, self.shadow, identity=self.binding["identity"], responses=4)
        write(self.shadow / "recipe.json", dict(responses=4))
        with self.assertRaisesRegex(RuntimeError, "destination recipe"):
            self.snapshot()
        write(self.shadow / "recipe.json", read(self.run / "recipe.json"))
        payload = Path(old["load"]) / ck._sampler(1)
        payload.unlink()
        payload.symlink_to(self.live / ck._sampler(1))
        with self.assertRaisesRegex(RuntimeError, "unsafe checkpoint entry"):
            self.snapshot()

    def test_shadow_cannot_overwrite_existing_run(self):
        self.commit(self.live, 2)
        write(self.shadow / "recipe.json", read(self.run / "recipe.json"))
        original = self.commit(self.begin(self.shadow, "other"), 2)
        with self.assertRaisesRegex(RuntimeError, "non-empty"):
            self.snapshot()
        self.assertEqual(original, self.recover(self.shadow))

    def test_real_r4_sampler_and_distributed_state(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        try:
            import torch.distributed.checkpoint as dcp
        except ImportError:
            import torch.distributed._shard.checkpoint as dcp
        self.run = self.run.with_name("r4")
        self.init(4)
        state = dict(recipe=dict(**self.binding, batch=2048, seed=42), history=[], watcher={"ready": True},
                     offset=dict.fromkeys(DOMAINS, 0), epoch=dict.fromkeys(DOMAINS, 0))

        def commit(save, n):
            i = n - 1
            model = save / ck._native(i)
            model.mkdir()
            dcp.save_state_dict({"layer.weight": torch.ones(4) * n, "optimizer.state": torch.ones(2)},
                                dcp.FileSystemWriter(str(model)), no_dist=True)
            write(model / "metadata.json", dict(sharded_backend="torch_dist"))
            torch.save(dict(iteration=i, opt_param_scheduler={}, rng_state=[]), model / "common.pt")
            for index in range(len(state["history"]), n):
                item = dict(identity=self.binding["identity"], rollout_id=index, responses=dict.fromkeys(DOMAINS, 2048))
                state["history"].append(dict(draw=item, observation=dict(item, kl=dict.fromkeys(DOMAINS, 1.0))))
            state.update(sample_group_index=2048 * n, sample_index=8192 * n)
            (save / "rollout").mkdir(exist_ok=True)
            torch.save(dict(state_json=encode(state).decode(), sha256=digest(state)), save / ck._sampler(i))
            write(save / ck.TRACKER, str(i))
            return ck.seal(save.parent.parent, save, i, **self.binding)

        old = commit(self.live, 2)
        self.assertEqual(old, self.snapshot())
        new = commit(self.begin(self.shadow, "dual"), 3)
        promoted = self.promote(old, new)
        self.assertEqual(promoted["optimizer_updates"], 12)
        reader = dcp.FileSystemReader(str(Path(promoted["load"]) / ck._native(2)))
        dest = {"layer.weight": torch.zeros(4), "optimizer.state": torch.zeros(2)}
        dcp.load_state_dict(dest, reader, no_dist=True)
        self.assertEqual(dest["layer.weight"].sum().item(), 12)
        self.assertEqual(dest["optimizer.state"].sum().item(), 2)
        continued = commit(self.begin(self.run, "next"), 4)
        self.assertEqual(continued["parent"], promoted["checkpoint_identity"])
        self.assertEqual(continued["sampler_history"], digest(state["history"]))

    def private_trial(self):
        self.shadow = self.shadow.parent / "trial" / "shadow"
        old = self.commit(self.live, 2)
        self.snapshot()
        return old

    def retire(self, proof):
        return t4.retire_snapshot(self.shadow, **self.binding, expected_source=proof["checkpoint_identity"])

    def test_retire_private_trial_preserves_promoted_and_original(self):
        old = self.private_trial()
        pinned = self.recover(self.shadow)
        save = self.begin(self.shadow, "dual")
        candidate = self.commit(save, 3)
        new = self.promote(old, candidate)
        write(save / "other.log", "preserve")
        write(save / ck._native(9) / "incomplete.distcp", "preserve")
        with self.assertRaisesRegex(RuntimeError, "shadow checkpoint changed"):
            self.retire(pinned)
        self.assertEqual(self.retire(candidate), [1, 2])
        self.assertEqual(self.retire(candidate), [])
        self.assertIsNone(self.recover(self.shadow))
        self.assertEqual(self.recover(self.run), new)
        for rel in old["files"]:
            self.assertTrue((Path(old["load"]) / rel).is_file())
        for proof in (pinned, candidate):
            view = Path(proof["load"])
            self.assertEqual(read(view / "COMPLETE.json"), proof)
            self.assertTrue((view.parent.parent / ck.OWNER).is_file())
            self.assertTrue((view / ck.TRACKER).is_file())
            for rel in proof["files"]:
                self.assertFalse((view / rel).exists())
                self.assertFalse((view.parent.parent / rel).exists())
        self.assertTrue((save / "other.log").is_file())
        self.assertTrue((save / ck._native(9) / "incomplete.distcp").is_file())
        with self.assertRaisesRegex(RuntimeError, "not a private trial"):
            t4.retire_snapshot(self.run, **self.binding, expected_source=new["checkpoint_identity"])

    def test_retire_rejects_replaced_native_inode(self):
        self.private_trial()
        proof = self.recover(self.shadow)
        view = Path(proof["load"])
        item = view.parent.parent / ck._sampler(1)
        write(item, item.read_text())
        with self.assertRaisesRegex(RuntimeError, "native payload changed"):
            self.retire(proof)
        self.assertEqual(self.recover(self.shadow), proof)
        self.assertTrue(item.is_file())

    def test_resume_partially_retired_pin(self):
        old = self.private_trial()
        proof = self.recover(self.shadow)

        def interrupt(entries):
            entries[0][0].unlink()
            raise OSError("after unlink")

        with patch.object(ck, "_clear", interrupt), self.assertRaisesRegex(OSError, "after unlink"):
            self.retire(proof)
        with self.assertRaisesRegex(RuntimeError, "retirement identity mismatch"):
            self.retire(old)
        self.assertEqual(self.retire(proof), [1])
        self.assertEqual(self.recover(self.run), old)
        self.assertEqual(self.retire(proof), [])
