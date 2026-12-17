"""Local fault injection, including real CPU torch_dist when PyTorch is available."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d3_mopd import checkpoint as ck
from d3_mopd.curriculum import DOMAINS, digest, encode


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.binding = dict(identity="recipe", responses=4)
        self.save = self.run_dir / "checkpoints" / "first"
        self.assertIsNone(ck.begin(self.run_dir, self.save, **self.binding))

    def restart(self):
        previous = self.save
        self.save = self.save.with_name(self.save.name + "-next")
        return previous, ck.begin(self.run_dir, self.save, **self.binding)

    def recover(self):
        return ck.recover(self.run_dir, **self.binding)

    def native(self, i):
        folder = self.save / ck._native(i)
        folder.mkdir()
        (folder / "shard.distcp").write_bytes(b"weights + optimizer")
        sampler = self.save / ck._sampler(i)
        sampler.parent.mkdir(exist_ok=True)
        sampler.write_bytes(b"sampler")
        ck.write(self.save / ck.TRACKER, str(i))
        return folder

    def seal(self, i):
        with patch.object(ck, "_check_native"), patch.object(ck, "_check_sampler", return_value={}):
            return ck.seal(self.run_dir, self.save, i, **self.binding)

    def commit(self, i):
        self.native(i)
        return self.seal(i)

    def test_paired_artifacts_and_no_bulk_copy(self):
        proof = self.commit(1)
        self.assertEqual(self.recover(), proof)
        self.assertEqual(proof["optimizer_updates"], 8)
        self.assertEqual(proof["next_rollout_id"], 2)
        view = Path(proof["load"])
        for rel in proof["files"]:
            self.assertTrue((view / rel).samefile(self.save / rel))
        self.assertFalse((view / ck.TRACKER).samefile(self.save / ck.TRACKER))
        self.native(4)
        self.assertEqual((view / ck.TRACKER).read_text().strip(), "1")
        self.assertEqual(self.recover(), proof)
        self.assertEqual(self.restart()[1], proof)

    def test_missing_sampler_or_wrong_native_tracker(self):
        with self.assertRaises(RuntimeError):
            self.commit(0)
        self.native(1)
        ck.write(self.save / ck.TRACKER, "0")
        with self.assertRaises(RuntimeError):
            self.seal(1)
        ck.write(self.save / ck.TRACKER, "1")
        (self.save / ck._sampler(1)).unlink()
        with self.assertRaises(FileNotFoundError):
            self.seal(1)
        self.assertIsNone(self.recover())

    def test_partial_view_before_atomic_commit(self):
        proof = self.commit(1)
        self.native(4)
        original = ck.write
        def interrupted(path, obj):
            if path.name == ck.LEDGER:
                raise OSError("power lost")
            original(path, obj)
        with patch.object(ck, "write", interrupted), self.assertRaises(OSError):
            self.seal(4)
        old, recovered = self.restart()
        self.assertEqual(proof, recovered)
        deleted = ck.discard_partial(self.run_dir, old, **self.binding)
        self.assertEqual(len(deleted), 4)
        self.assertEqual(self.recover(), proof)
        self.assertTrue((old / ck._sampler(1)).exists())
        self.assertEqual(ck.discard_partial(self.run_dir, old, **self.binding), [])

    def test_only_owned_retired_attempts(self):
        model = self.native(1)
        with self.assertRaises(RuntimeError):
            ck.discard_partial(self.run_dir, self.save, **self.binding)
        old, _ = self.restart()
        with self.assertRaises(RuntimeError):
            ck.seal(self.run_dir, old, 1, **self.binding)
        unknown = old.with_name("foreign")
        unknown.mkdir()
        with self.assertRaises(RuntimeError):
            ck.discard_partial(self.run_dir, unknown, **self.binding)
        link = model / "other.pt"
        link.symlink_to(old / ck.OWNER)
        with self.assertRaises(RuntimeError):
            ck.discard_partial(self.run_dir, old, **self.binding)
        self.assertTrue((model / "shard.distcp").exists())
        link.unlink()
        (model / "unrecognized").touch()
        with self.assertRaises(RuntimeError):
            ck.discard_partial(self.run_dir, old, **self.binding)
        self.assertTrue((model / "shard.distcp").exists())

    def test_corrupt_commit_fails_closed(self):
        self.commit(1)
        latest = self.commit(4)
        Path(latest["load"], ck._sampler(4)).write_bytes(b"bad")
        with self.assertRaises(RuntimeError):
            self.recover()
        with self.assertRaises(RuntimeError):
            self.restart()

    def test_no_mixing_or_path_escape(self):
        for kwargs in (dict(identity="other", responses=4), dict(identity="recipe", responses=1)):
            with self.assertRaises(RuntimeError):
                ck.recover(self.run_dir, **kwargs)
        for name in (self.save, self.run_dir / "foreign", self.save / "../outside"):
            with self.assertRaises(RuntimeError):
                ck.begin(self.run_dir, name, **self.binding)
        self.commit(1)
        with self.assertRaises(RuntimeError):
            self.seal(1)

    def test_recent_two_plus_selected_best(self):
        first = self.commit(1)
        dropped = self.commit(4)
        old, _ = self.restart()
        self.commit(9)
        last = self.commit(14)
        with self.assertRaises(RuntimeError):
            ck.prune(self.run_dir, best=0, **self.binding)
        self.assertEqual(ck.prune(self.run_dir, best=1, **self.binding), [4])
        self.assertEqual(ck.prune(self.run_dir, **self.binding), [])
        self.assertEqual(self.recover(), last)
        self.assertTrue(Path(first["load"], ck._sampler(1)).exists())
        self.assertTrue(Path(dropped["load"], "COMPLETE.json").exists())
        for rel in dropped["files"]:
            self.assertFalse((old / rel).exists())
            self.assertFalse((Path(dropped["load"]) / rel).exists())
        self.assertEqual(ck.prune(self.run_dir, best=14, **self.binding), [1])

    def test_retirement_recovery(self):
        for i in (1,4,9):
            self.commit(i)
        with patch.object(ck, "_clear", side_effect=OSError("lost power")), self.assertRaises(OSError):
            ck.prune(self.run_dir, **self.binding)
        self.assertEqual(self.recover()["rollout_id"], 9)
        self.assertEqual(ck.prune(self.run_dir, **self.binding), [1])

    def test_real_cpu_torch_distributed_checkpoint(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        try:
            import torch.distributed.checkpoint as dcp
        except ImportError:
            import torch.distributed._shard.checkpoint as dcp
        i = 1
        model = self.save / ck._native(i)
        model.mkdir()
        dcp.save_state_dict({"layer.weight": torch.ones(10), "optimizer.state": torch.zeros(10)},
                            dcp.FileSystemWriter(str(model)), no_dist=True)
        ck.write(model / "metadata.json", dict(sharded_backend="torch_dist"))
        torch.save(dict(iteration=i, opt_param_scheduler={}, rng_state=[]), model / "common.pt")
        sampler = self.save / ck._sampler(i)
        sampler.parent.mkdir()
        ck.write(self.save / ck.TRACKER, str(i))
        state = dict(recipe=dict(**self.binding, batch=2048, seed=42),
                     sample_group_index=4096, sample_index=16384,
                     watcher={"ready": True}, offset=dict.fromkeys(DOMAINS,0), epoch=dict.fromkeys(DOMAINS,0),
                     history=[])
        for n in range(i + 1):
            record = dict(identity="recipe", rollout_id=n, responses=dict.fromkeys(DOMAINS,2048))
            state["history"].append(dict(draw=record, observation=dict(record, kl=dict.fromkeys(DOMAINS,1.0))))
        torch.save(dict(state_json=encode(state).decode(), sha256="corrupt"), sampler)
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            ck.seal(self.run_dir, self.save, i, **self.binding)
        torch.save(dict(state_json=encode(state).decode(), sha256=digest(state)), sampler)
        proof = ck.seal(self.run_dir, self.save, i, **self.binding)
        self.assertEqual(proof, self.recover())
        target = {"layer.weight": torch.zeros(10), "optimizer.state": torch.ones(10)}
        view = Path(proof["load"]) / ck._native(i)
        dcp.load_state_dict(target, dcp.FileSystemReader(str(view)), no_dist=True)
        self.assertEqual(target["layer.weight"].sum(), 10)
        self.assertEqual(target["optimizer.state"].sum(), 0)
        next(model.glob("*.distcp")).write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError, "truncated"):
            ck._check_native(model)


if __name__ == "__main__":
    unittest.main()
