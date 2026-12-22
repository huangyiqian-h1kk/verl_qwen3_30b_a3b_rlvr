"""Offline checks for a queue change while a qualified T4 job is running."""
import unittest
from unittest.mock import patch

from d3_mopd import guardian as g, handoff, pbs
from d3_mopd.curriculum import digest

try:
    from . import test_handoff, test_queue_isolation
except ImportError:
    import test_handoff
    import test_queue_isolation


class ReservedRoutes(unittest.TestCase):
    setUp = test_queue_isolation.QueueIsolation.setUp
    register = test_queue_isolation.QueueIsolation.register
    tick = test_queue_isolation.QueueIsolation.tick
    submissions = test_queue_isolation.QueueIsolation.submissions

    def test_default_routes_unchanged(self):
        for nodes in (1, 2):
            self.assertEqual(handoff.spec_for(self.g, "r1", nodes)["queues"], ["reserved", "spot"])
            self.assertEqual(handoff.spec_for(self.g, "r4", nodes)["queues"], ["reserved"])

    def test_reserved_only_survives_external_retry_on_each_route(self):
        path = self.g.control / "prefer_t4.json"
        pbs.write(path, dict(pbs.read(path), admission_mode="d3_formal_only", r1_reserved_only=True))
        for state in self.g.states():
            arm = state["spec"]["task"]
            state["spec"] = handoff.spec_for(self.g, arm, 1)
            self.g.save(state)
            for nodes in (1, 2):
                self.assertEqual(handoff.spec_for(self.g, arm, nodes)["queues"], ["reserved"])
        expected = [(arm, n, "reserved") for arm in g.FORMAL for n in (1, 2)]
        with patch.object(self.fake, "points", side_effect=AssertionError("unexpected SPOT route")):
            self.tick()
            self.assertEqual(self.submissions(), expected)
            for row in self.fake.rows.values():
                row.update(job_state="F", Exit_status=271, comment="terminated by root@login1")
            self.tick()
            self.assertEqual(self.submissions(), [])
            for arm in g.FORMAL:
                for challenge in (False, True):
                    st = pbs.read(g.record(self.root, arm, challenge))
                    self.assertEqual(st["last_terminal"]["result"], "EXTERNAL_ROOT")
                    st.pop("next_after")
                    self.g.save(st)
            self.tick()
            self.assertEqual(self.submissions(), expected)
        self.assertEqual(len(self.fake.rows), 8)
        self.assertEqual({row["queue"] for row in self.fake.rows.values()}, {pbs.QUEUES["reserved"]})


class GrantedT4(unittest.TestCase):
    setUp = test_handoff.Switch.setUp
    register = test_handoff.Switch.register
    tick = test_handoff.Switch.tick
    task = test_handoff.Switch.task
    boot = test_handoff.Switch.boot
    dual = test_handoff.Switch.dual
    complete = test_handoff.Switch.complete

    def test_policy_change_accepts_only_the_exact_previous_grant(self):
        folder = self.boot(self.dual("r1"), ready=True)
        self.tick()
        self.complete("r1", folder, 8)
        state = self.task("r1")
        self.assertTrue(handoff.accepted(self.g, state))
        path = self.g.control / "prefer_t4.json"
        cfg = dict(pbs.read(path), admission_mode="d3_formal_only", r1_reserved_only=True)
        pbs.write(path, cfg)
        self.assertFalse(handoff.accepted(self.g, state))
        pin = digest(dict(spec=state["spec"], handoff=state["handoff"]))
        pbs.write(path, dict(cfg, draining_t4={"r1": pin}))
        self.assertTrue(handoff.accepted(self.g, state))
        self.assertFalse(handoff.accepted(self.g, dict(state, spec=dict(state["spec"], hours=12))))
        self.assertFalse(handoff.accepted(self.g, dict(
            state, handoff=dict(state["handoff"], id="999999.pbs1"))))
        self.assertEqual(handoff.spec_for(self.g, "r1", 2)["queues"], ["reserved"])

    def prepare_cutover(self):
        folder = self.boot(self.dual("r1"), ready=True)
        self.tick()
        self.complete("r1", folder, 8)
        state = self.task("r1")
        path = self.g.control / "prefer_t4.json"
        pin = digest(dict(spec=state["spec"], handoff=state["handoff"]))
        pbs.write(path, dict(pbs.read(path), admission_mode="d3_formal_only",
                             r1_reserved_only=True, draining_t4={"r1": pin}))
        self.stub["r1"].update(next_rollout_id=8, checkpoint_identity="linked")
        # The adopted T4 worker holds both the outer trial and the formal writer lease.
        self.leases[state["jobs"]["spot"]["id"]].enter_context(pbs.lock(g.writer(self.root, "r1")))
        return folder, state["jobs"]["spot"]["id"]

    def test_closed_checkpoint_requeues_as_reserved_and_does_not_touch_r4(self):
        folder, jid = self.prepare_cutover()
        other = self.task("r4")["jobs"]["reserved"]["id"]
        rec = handoff.retire_spot(self.g, jid, "linked")
        self.assertEqual(rec["sealed"], 8)
        self.fake.rows[jid].update(Exit_status=271, comment="terminated by "+pbs.ACCOUNT+"@login4")
        self.leases[jid].close()
        self.tick()
        self.assertEqual(self.task("r1")["last_terminal"]["result"], "RESERVED_RETIRE")
        self.assertEqual(self.task("r1")["spec"]["queues"], ["reserved"])
        self.assertEqual(set(self.dual("r1")["jobs"]), {"reserved"})
        self.assertEqual(self.task("r4")["jobs"]["reserved"]["id"], other)
        self.assertNotIn(other, self.fake.deleted)

    def test_stale_or_unsealed_checkpoint_cannot_cancel(self):
        folder, jid = self.prepare_cutover()
        with self.assertRaises(pbs.Unknown):
            handoff.retire_spot(self.g, jid, "stale")
        pbs.write(folder/"optimizer/0008-0-1.json", {})
        with self.assertRaises(pbs.Unknown):
            handoff.retire_spot(self.g, jid, "linked")
        self.assertNotIn(jid, self.fake.deleted)

    def test_never_hide_real_failure(self):
        folder, jid = self.prepare_cutover()
        handoff.retire_spot(self.g, jid, "linked")
        pbs.write(folder/"result.json", dict(status="FAIL"))
        self.fake.rows[jid].update(Exit_status=271, comment="terminated by "+pbs.ACCOUNT+"@login4")
        self.leases[jid].close()
        self.tick()
        self.assertEqual(self.task("r1")["last_terminal"]["result"], "PAYLOAD_FAILURE")
        self.assertEqual(self.task("r1")["status"], "BLOCKED")
