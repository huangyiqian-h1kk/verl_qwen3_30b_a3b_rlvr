"""Offline PBS terminal, interruption and shadow hardlink safety checks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from d3_mopd import checkpoint as ck, guardian as g, pbs, t4_snapshot, trial_gc
from d3_mopd.curriculum import digest

try:
    from . import test_guardian as fixture
except ImportError:
    import test_guardian as fixture


class TrialGC(unittest.TestCase):
    def setUp(self):
        fixture.TestGuardian.setUp(self)
        ids = [g.register(self.root, a, self.payload, 1, 2)["registration"] for a in g.FORMAL]
        self.g = g.Guardian(self.root, self.fake, until_complete=ids)
        self.run = self.root / "runs/r4"
        recipe = dict(responses=4, arm="r4", rollouts=200)
        self.binding = dict(identity=digest(recipe), responses=4)
        pbs.write(self.run / "recipe.json", recipe)
        pbs.write(self.g.control / "adoptions/r4.json", self.binding)
        self.live = self.run / "checkpoints/train"
        ck.begin(self.run, self.live, **self.binding)
        self.first = self.seal(self.live, 5)
        pbs.write(self.g.control / "prefer_t4.json", dict(registrations=self.g.registrations,
                  mode="prefer_t4_v1", release=g.RELEASE.name, python=sys.executable,
                  identities=dict(r4=digest(recipe))))
        from d3_mopd import handoff
        self.ch = dict(spec=handoff.spec_for(self.g, "r4", 2), challenge=True, status="READY",
                       jobs={}, registration=ids[1], external_count=0, consecutive=0, segment=0)
        self.g.save(self.ch)
        with patch.object(handoff, "bound_candidate", return_value=self.ch):
            self.g.propose(self.ch, "reserved")
        self.job = self.ch["jobs"]["reserved"]
        self.f = Path(self.job["folder"])
        self.shadow = self.f / "trial/shadow"
        self.owner = dict(task="r4", registration=ids[1], queue="reserved", id=self.job["id"],
                          folder=str(self.f), generation="generation", **pbs.stamp())
        for f in [self.f.parent, self.f, self.f / "trial"]:
            pbs.write(f / "owner.json", self.owner)
        pbs.write(self.f / "trial/request.json", pbs.read(self.f / "request.json"))
        t4_snapshot.create_snapshot(self.run, self.shadow, **self.binding)
        self.pin = ck.recover(self.shadow, **self.binding)
        self.base = self.shadow / "checkpoints"
        self.marker = self.g.control / "trial_gc" / (digest(str(self.f)) + ".json")

    def seal(self, save, n):
        i = n - 1
        pbs.write(save / ck._native(i) / "rank.distcp", "weights")
        pbs.write(save / ck._native(i) / "common.pt", "metadata")
        pbs.write(save / ck._sampler(i), "sampler")
        pbs.write(save / ck.TRACKER, str(i))
        meta = dict(sampler_recipe="same", sampler_history=str(n))
        with patch.object(ck, "_check_native"), patch.object(ck, "_check_sampler", return_value=meta):
            return ck.seal(save.parent.parent, save, i, **self.binding)

    def finish(self):
        self.fake.rows[self.job["id"]].update(job_state="F", Exit_status=271,
                                             comment="terminated by root@login3")
        self.g.reconcile(self.ch)
        self.assertTrue(self.marker.exists())

    def test_terminal_pin_retains_formal_and_metadata(self):
        self.finish()
        self.assertEqual(self.ch["status"], "READY")
        trial_gc.drain(self.g)
        self.assertFalse(self.marker.exists())
        self.assertEqual(ck.recover(self.run, **self.binding), self.first)
        view = Path(self.pin["load"])
        self.assertEqual(pbs.read(view / "COMPLETE.json"), self.pin)
        archived = self.base / "retired_metadata" / view.parent.parent.name / view.name
        for rel, record in self.pin["files"].items():
            self.assertFalse((view / rel).exists())
            if rel.endswith(".distcp"):
                self.assertFalse((archived / rel).exists())
                self.assertEqual((Path(self.first["load"]) / rel).stat().st_nlink, 2)
            else:
                self.assertEqual(ck._file(archived / rel), record)
        self.assertTrue((self.f / "trial_retired.json").exists())

    def test_protect_private_successor_until_covered(self):
        save = self.base / "generation"
        ck.begin(self.shadow, save, **self.binding)
        new = self.seal(save, 6)
        self.finish()
        trial_gc.drain(self.g)
        self.assertEqual(ck.recover(self.shadow, **self.binding), new)
        self.assertTrue(self.marker.exists())
        formal = self.seal(self.live, 6)
        trial_gc.drain(self.g)
        self.assertFalse(self.marker.exists())
        self.assertEqual(ck.recover(self.run, **self.binding), formal)
        self.assertIsNone(ck.recover(self.shadow, **self.binding))

    def test_retry_after_first_unlink(self):
        self.finish()

        def interrupt(entries):
            entries[0][0].unlink()
            raise OSError("injected")

        with patch.object(ck, "_clear", side_effect=interrupt):
            trial_gc.drain(self.g)
        self.assertTrue(self.marker.exists())
        ctrl = g.Guardian(self.root, self.fake, until_complete=list(self.g.registrations.values()))
        trial_gc.drain(ctrl)
        self.assertFalse(self.marker.exists())
        self.assertEqual(ck.recover(self.run, **self.binding), self.first)
        self.assertTrue(pbs.read(self.base / ck.LEDGER)["retired"][0]["cleared"])

    def test_busy_owner_changed_terminal_and_pending_handoff(self):
        self.finish()
        with pbs.lock(g.writer(self.root, "r4_trial")):
            trial_gc.drain(self.g)
        self.assertTrue(self.marker.exists())
        st = self.g.formal_state("r4")
        st["retiring"] = dict(candidate=self.job["id"])
        self.g.save(st)
        trial_gc.drain(self.g)
        self.assertTrue(self.marker.exists())
        del st["retiring"]
        self.g.save(st)
        terminal = pbs.read(self.f / "terminal.json")
        terminal["pbs"]["job_state"] = "R"
        pbs.write(self.f / "terminal.json", terminal)
        trial_gc.drain(self.g)
        self.assertTrue(self.marker.exists())
        self.assertEqual(ck.recover(self.shadow, **self.binding), self.pin)

    def test_symlink_archive_and_replaced_inode_fail_closed(self):
        self.finish()
        target = self.root / "unrelated"
        target.mkdir()
        (self.base / "retired_metadata").symlink_to(target)
        trial_gc.drain(self.g)
        self.assertTrue(self.marker.exists())
        self.assertEqual(list(target.iterdir()), [])
        self.assertEqual(ck.recover(self.shadow, **self.binding), self.pin)
        (self.base / "retired_metadata").unlink()
        shard = Path(self.pin["load"]) / ck._native(4) / "rank.distcp"
        pbs.write(shard, "changed")
        trial_gc.drain(self.g)
        self.assertTrue(self.marker.exists())
        self.assertTrue(shard.exists())
        self.assertEqual(ck.recover(self.run, **self.binding), self.first)
