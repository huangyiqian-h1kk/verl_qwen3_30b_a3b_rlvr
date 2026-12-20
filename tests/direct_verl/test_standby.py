"""Local tests of the PBS standby/assignment boundary. No subprocess or scheduler."""
from datetime import timedelta
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from d3_mopd import pbs
from direct_verl import flex, standby as s
from direct_verl.control_worker import RELEASE, render


class StandbyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve() / "a"
        self.folder = root / "attempts" / "candidate"
        self.gate = self.folder.parent / "gate.lock"
        self.jid = "123.pbs1"
        plan = dict(arm="a", root=str(root), python=sys.executable, release=str(RELEASE), identity="di")
        self.c = Mock(root=root, plan=plan, plan_sha="plan", directory=root / "guardian", arm="a")
        self.c.stopped.return_value = False
        self.c.load.return_value = dict(status="OPEN", job=dict(id="122.pbs1", folder="/other"))
        self.slot = dict(plan, stage="train", folder=str(self.folder), flex=True, nodes=1, hours=24,
                         job_name="0390_di_a1s", queue="reserved", plan_sha="plan")
        pbs.write(self.folder / "slot.json", self.slot)
        self.c.load.return_value["slots"] = {
            "1": dict(id=self.jid, folder=str(self.folder), slot_sha=pbs.sha(self.folder / "slot.json"))}
        pbs.write(self.folder / "stage.pbs", render(self.slot))
        pbs.write(self.folder / "submitted.json", dict(id=self.jid))
        self.beat = self.c.directory / "heartbeat.json"
        pbs.write(self.beat, dict(plan_sha="plan", **pbs.stamp()))
        self.hosts = root / "hosts"
        self.hosts.write_text("node1\n" * 8)
        self.use(patch.dict(os.environ, dict(PBS_JOBID=self.jid, PBS_JOBNAME=self.slot["job_name"],
                     PBS_QUEUE=pbs.QUEUES["reserved"], PBS_NODEFILE=str(self.hosts), PBS_O_LOGNAME=pbs.ACCOUNT)))
        self.use(patch.object(s.socket, "gethostname", return_value="node1.cluster"))
        self.user = self.use(patch.object(s.pwd, "getpwuid"))
        self.user.return_value.pw_name = pbs.ACCOUNT
        self.sleep = self.use(patch.object(s.time, "sleep", side_effect=AssertionError("unexpected wait")))
        self.worker = self.use(patch.object(s, "worker", return_value=17))

    def use(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def assign(self):
        self.c.load.return_value = dict(status="OPEN", job=dict(id=self.jid, folder=str(self.folder)))
        self.c.request.return_value = dict(self.slot, stage="qualify8", start=4, limit=8)

    def test_live_standby_does_not_own_training_and_releases_gate_before_handoff(self):
        (self.folder / "submitted.json").unlink()
        heartbeats = []

        def advance(seconds):
            self.assertFalse(pbs.active(self.gate))
            self.assertEqual(pbs.read(self.folder / "boot.json")["id"], self.jid)
            self.assertFalse((self.folder / "owner.json").exists())
            self.assertFalse((self.folder / "request.json").exists())
            if seconds == 1:
                self.assertFalse((self.folder / "standby.json").exists())
                pbs.write(self.folder / "submitted.json", dict(id=self.jid))
                return
            beat = pbs.read(self.folder / "standby.json")
            self.assertEqual(beat["id"], self.jid)
            self.assertEqual(beat["slot_sha"], pbs.sha(self.folder / "slot.json"))
            heartbeats.append(beat["utc"])
            if len(heartbeats) == 2:
                self.assign()

        self.sleep.side_effect = advance
        self.worker.side_effect = lambda *_: self.assertFalse(pbs.active(self.gate)) or 17
        self.c.request.side_effect = lambda *_: self.assertTrue(pbs.active(self.gate)) or self.c.request.return_value
        self.assertEqual(s.standby(self.c, self.folder), 17)
        self.assertEqual(len(heartbeats), 2)
        self.worker.assert_called_once_with(self.c, self.folder)
        self.c.save.assert_not_called()
        self.c.client.cancel_queued.assert_not_called()
        with self.assertRaisesRegex(pbs.Unknown, "duplicate"):
            s.standby(self.c, self.folder)
        self.worker.assert_called_once()

    def test_revocation_wins_against_late_assignment(self):
        def revoke(_):
            with pbs.lock(self.gate):
                pbs.write(self.folder / "revoked.json", dict(id=self.jid))
                self.assign()
        self.sleep.side_effect = revoke
        self.assertEqual(s.standby(self.c, self.folder), 0)
        self.assertTrue((self.folder / "standby_last.json").exists())
        self.assertFalse((self.folder / "standby.json").exists())
        self.assertTrue((self.folder / "standby_exit.json").exists())
        self.worker.assert_not_called()
        self.c.request.assert_not_called()

    def test_real_guardian_grant_publishes_request_after_standby(self):
        state = self.c.load.return_value
        state.pop("job")
        state.update(status="READY", stage="qualify4", checkpoint=0)
        self.c.log = self.c.directory / "commands.jsonl"
        self.c.client.observe.return_value = dict(job_state="R")
        self.c.writing.return_value = False
        self.c.latest.return_value = 0
        self.c.request.side_effect = lambda state: flex.request(self.c, state, state["job"])
        slot = state["slots"]["1"]
        slot.update(queue="reserved", nodes=1, name=self.slot["job_name"],
                    script_sha=pbs.sha(self.folder / "stage.pbs"))

        def handoff(_):
            self.assertTrue(flex.booted(slot))
            self.assertFalse((self.folder / "request.json").exists())
            flex.grant(self.c, state, "1")

        self.sleep.side_effect = handoff
        with patch.object(flex.calibration, "eligible", return_value={1}):
            self.assertEqual(s.standby(self.c, self.folder), 17)
        req = pbs.read(self.folder / "request.json")
        self.assertEqual((req["stage"], req["start"], req["limit"]), ("qualify4", 0, 4))
        self.assertEqual(req["job_name"], self.slot["job_name"])
        self.worker.assert_called_once_with(self.c, self.folder)

    def test_environment_owner_and_hosts_checked_before_advertising(self):
        for env in (dict(PBS_JOBID=""), dict(PBS_JOBNAME="0390_di_a1"),
                    dict(PBS_O_LOGNAME="other"), dict(PBS_QUEUE=pbs.QUEUES["spot"])):
            with self.subTest(env=env), patch.dict(os.environ, env), self.assertRaises(pbs.Unknown):
                s.standby(self.c, self.folder)
        for nodes in ("node2\n", "node1\nnode2\n", ""):
            self.hosts.write_text(nodes)
            with self.assertRaisesRegex(pbs.Unknown, "hosts"):
                s.standby(self.c, self.folder)
        self.user.return_value.pw_name = "wrong-user"
        with self.assertRaisesRegex(pbs.Unknown, "owner"):
            s.standby(self.c, self.folder)
        self.assertFalse((self.folder / "boot.json").exists())
        self.assertFalse((self.folder / "standby.json").exists())

    def test_foreign_slot_or_script(self):
        pbs.write(self.folder / "slot.json", dict(self.slot, identity="other"))
        with self.assertRaisesRegex(pbs.Unknown, "unbound"):
            s.standby(self.c, self.folder)
        pbs.write(self.folder / "slot.json", self.slot)
        pbs.write(self.folder / "stage.pbs", render(self.slot) + "\n")
        with self.assertRaisesRegex(pbs.Unknown, "unbound"):
            s.standby(self.c, self.folder)
        self.assertFalse((self.folder / "standby.json").exists())

    def test_foreign_submission(self):
        pbs.write(self.folder / "submitted.json", dict(id="567.pbs1"))
        with self.assertRaisesRegex(pbs.Unknown, "wrong PBS submission"):
            s.standby(self.c, self.folder)
        self.worker.assert_not_called()
        self.assertFalse((self.folder / "standby.json").exists())

    def test_switch_to_another_layout_rejected(self):
        self.assign()
        self.c.request.return_value.update(nodes=2, job_name="0390_di_a1")
        with self.assertRaisesRegex(pbs.Unknown, "assignment"):
            s.standby(self.c, self.folder)
        self.worker.assert_not_called()

    def test_stop_before_boot(self):
        self.c.stopped.return_value = True
        self.assertEqual(s.standby(self.c, self.folder), 0)
        self.assertFalse((self.folder / "boot.json").exists())
        self.worker.assert_not_called()

    def test_unassigned_candidate_removed_during_handoff(self):
        self.sleep.side_effect = lambda _: self.c.load.return_value["slots"].clear()
        self.assertEqual(s.standby(self.c, self.folder), 0)
        self.assertEqual(pbs.read(self.folder / "standby_exit.json")["reason"], "slot_withdrawn")
        self.assertFalse((self.folder / "standby.json").exists())
        self.worker.assert_not_called()

    def test_durable_terminal_state(self):
        for status in ("DONE", "BLOCKED"):
            self.c.load.return_value = dict(status=status)
            self.assertEqual(s.standby(self.c, self.folder), 0)
            self.assertEqual(pbs.read(self.folder / "standby_exit.json")["reason"], status)
            (self.folder / "boot.json").unlink()
        self.worker.assert_not_called()

    def test_guardian_heartbeat_expired(self):
        old = pbs.now() - timedelta(seconds=s.GUARDIAN_GRACE + 1)
        pbs.write(self.beat, dict(plan_sha="plan", utc=old.isoformat()))
        self.assertEqual(s.standby(self.c, self.folder), 0)
        self.worker.assert_not_called()
        self.assertFalse((self.folder / "standby.json").exists())

    def test_guardian_repeated_pbs_errors_cannot_keep_a_job_idle(self):
        pbs.write(self.beat, dict(plan_sha="plan", error="PBS permission denied", **pbs.stamp()))
        with patch.object(s.time, "monotonic", side_effect=[0, s.GUARDIAN_GRACE + 1]):
            self.assertEqual(s.standby(self.c, self.folder), 0)
        self.worker.assert_not_called()
        self.assertFalse((self.folder / "standby.json").exists())

    def test_no_infinite_wait_for_lost_submission(self):
        (self.folder / "submitted.json").unlink()
        with patch.object(s.time, "monotonic", side_effect=[0, s.SUBMIT_GRACE + 1]):
            with self.assertRaisesRegex(pbs.Unknown, "unconfirmed"):
                s.standby(self.c, self.folder)
        self.worker.assert_not_called()
