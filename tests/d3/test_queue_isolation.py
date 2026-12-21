"""Exercise the formal T4/T1 queue selection with other jobs on the account."""

import sys
import unittest
from decimal import Decimal
from unittest.mock import patch

from d3_mopd import guardian as g, handoff, pbs

try:
    from . import test_guardian as fixture
except ImportError:
    import test_guardian as fixture


class QueueIsolation(unittest.TestCase):
    register = fixture.TestGuardian.register
    tick = fixture.TestGuardian.tick

    def setUp(self):
        fixture.TestGuardian.setUp(self)
        ids = [self.register(arm)["registration"] for arm in g.FORMAL]
        self.g = g.Guardian(self.root, self.fake, until_complete=ids)
        pbs.write(self.g.control / "prefer_t4.json", dict(
            registrations=self.g.registrations, python=sys.executable,
            mode="prefer_t4_v1", release=g.RELEASE.name,
            identities={arm: arm for arm in g.FORMAL},
        ))
        latest = patch.object(handoff, "latest", return_value={"next_rollout_id": 33})
        latest.start()
        self.addCleanup(latest.stop)

    def other_job(self, queue, nodes, state="R"):
        self.fake.rows["other-" + queue] = dict(
            queue=pbs.QUEUES[queue], job_state=state,
            Resource_List={"nodect": nodes, "walltime": "24:00:00"},
        )

    def submissions(self):
        return sorted(
            (arm, state["spec"]["nodes"], queue)
            for arm in g.FORMAL
            for challenger in (False, True)
            for state in [pbs.read(g.record(self.root, arm, challenger))]
            for queue in state["jobs"]
        )

    def use_formal_only(self):
        path = self.g.control / "prefer_t4.json"
        pbs.write(path, dict(pbs.read(path), admission_mode="d3_formal_only"))

    def test_formal_only_offers_both_r1_queues_without_listing_account_jobs(self):
        self.use_formal_only()
        with patch.object(self.fake, "live", side_effect=AssertionError("account-wide query")):
            self.tick()
        self.assertEqual(self.submissions(), [
            ("r1", 1, "reserved"), ("r1", 1, "spot"),
            ("r1", 2, "reserved"), ("r1", 2, "spot"),
            ("r4", 1, "reserved"), ("r4", 2, "reserved"),
        ])
        self.tick()
        self.assertEqual(len(self.fake.rows), 6)
        self.assertFalse(self.fake.deleted)

    def test_formal_only_keeps_budget_and_disk_guards(self):
        self.use_formal_only()
        self.fake.user = Decimal("7999")
        self.fake.headroom = 1
        self.tick()
        self.assertEqual(self.submissions(), [])
        self.fake.headroom = 15 * 10**12
        self.tick()
        self.assertEqual(self.submissions(), [
            ("r1", 1, "reserved"), ("r1", 2, "reserved"),
            ("r4", 1, "reserved"), ("r4", 2, "reserved"),
        ])

    def test_spot_over_cap_still_fills_reserved(self):
        self.other_job("spot", 6)
        self.tick()
        self.assertEqual(self.submissions(), [("r1", 1, "reserved"), ("r4", 2, "reserved")])
        self.tick()
        self.assertEqual(len(self.fake.rows), 3)
        self.assertFalse(self.fake.deleted)

    def test_reserved_over_cap_allows_only_r1_on_spot(self):
        self.other_job("reserved", 6, state="Q")
        self.tick()
        self.assertEqual(self.submissions(), [("r1", 1, "spot"), ("r1", 2, "spot")])

    def test_pending_jobs_count_and_capacity_is_rechecked(self):
        self.other_job("reserved", 6)
        self.other_job("spot", 6, state="Q")
        self.tick()
        self.assertEqual(self.submissions(), [])
        self.other_job("reserved", 2, state="Q")
        self.tick()
        self.assertEqual(self.submissions(), [("r1", 1, "reserved")])
        self.assertFalse(self.fake.deleted)
