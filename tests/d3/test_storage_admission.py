"""Storage admission for the registered two-arm Reserved campaign."""
import shutil
import unittest
from unittest.mock import patch

from d3_mopd import guardian as g, handoff, pbs

try:
    from . import test_queue_isolation
except ImportError:
    import test_queue_isolation


class StorageAdmission(unittest.TestCase):
    register = test_queue_isolation.QueueIsolation.register
    tick = test_queue_isolation.QueueIsolation.tick
    submissions = test_queue_isolation.QueueIsolation.submissions

    def setUp(self):
        test_queue_isolation.QueueIsolation.setUp(self)
        self.path = self.g.control / "prefer_t4.json"
        self.policy(admission_mode="d3_formal_only", r1_reserved_only=True)
        for st in self.g.states():
            st["spec"] = handoff.spec_for(self.g, st["spec"]["task"], 1)
            self.g.save(st)
        self.fake.headroom = 5_036_000_000_000

    def policy(self, **fields):
        pbs.write(self.path, dict(pbs.read(self.path), **fields))

    def test_toggle_restores_fallback_without_losing_queue_positions(self):
        self.tick()
        self.assertEqual(self.submissions(), [("r1", 2, "reserved"), ("r4", 2, "reserved")])
        queued = set(self.fake.rows)
        self.policy(storage_admission="per_job")
        self.tick()
        self.tick()
        self.assertEqual(self.submissions(), [(a,n,"reserved") for a in g.FORMAL for n in (1,2)])
        self.assertEqual(len(self.fake.rows), 4)
        self.assertTrue(queued <= self.fake.rows.keys())
        self.assertFalse(self.fake.deleted)
        self.assertTrue(all("admission" not in st for st in self.g.states()))
        self.policy(storage_admission="aggregate")
        self.tick()
        self.assertFalse(self.fake.deleted)
        self.assertEqual(len(self.fake.rows), 4)

    def test_per_job_keeps_actual_capacity_and_handles_recovery(self):
        self.policy(storage_admission="per_job")
        self.fake.headroom = 2_500_000_000_000 - 1
        self.tick()
        self.assertFalse(self.submissions())
        for st in self.g.states():
            self.assertEqual(st["admission"]["reserved"], 0)
            self.assertEqual(st["admission"]["required"], 2_500_000_000_000)
        self.fake.headroom += 1
        self.tick()
        self.assertEqual(len(self.submissions()), 4)

    def test_aggregate_is_default_when_not_formal_only(self):
        self.policy(storage_admission="per_job", admission_mode="other")
        self.tick()
        self.assertEqual(len(self.submissions()), 2)

    def test_unknown_policy_rejected(self):
        self.policy(storage_admission="ignore")
        self.assertTrue(self.g.once()["errors"])
        self.assertEqual(len(self.fake.rows), 0)

    def test_preexisting_worker_and_controller_are_independently_bound(self):
        old = self.root / ("a" * 40)
        new = self.root / ("b" * 40)
        old.mkdir()
        new.mkdir()
        (old/"RELEASE_SHA").write_text(old.name)
        (old/"d3_mopd").mkdir()
        for f in ("payload.sh","guardian.py","pbs.py"):
            shutil.copyfile(g.RELEASE/"d3_mopd"/f,old/"d3_mopd"/f)
        with patch.object(g,"RELEASE",old):
            self.policy(release=old.name)
            self.tick()
            queued = pbs.read(g.record(self.root,"r4",True))
            pinned = handoff.spec_for(self.g,"r4",2)
        with patch.object(g,"RELEASE",new):
            self.policy(release=new.name,worker_release=old.name,storage_admission="per_job")
            self.assertEqual(handoff.spec_for(self.g,"r4",2),pinned)
            self.assertEqual(handoff.bound_candidate(self.g,self.g.formal_state("r4")),queued)
            self.tick()
            self.assertEqual(len(self.fake.rows),4)
            self.assertFalse(self.fake.deleted)
            self.policy(worker_release="../" + old.name)
            with self.assertRaises(pbs.Unknown):
                handoff.spec_for(self.g,"r4",2)
            self.policy(worker_release=old.name)
            (old/"RELEASE_SHA").write_text(new.name)
            with self.assertRaises(pbs.Unknown):
                handoff.spec_for(self.g,"r4",2)
