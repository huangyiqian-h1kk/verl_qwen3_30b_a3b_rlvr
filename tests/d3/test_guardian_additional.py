"""ABCI admission, race and billing regressions, all scheduler calls simulated."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from d3_mopd import guardian as g, pbs

try:
    from . import test_guardian as fixture
except ImportError:
    import test_guardian as fixture


class TestExtra(unittest.TestCase):
    setUp = fixture.TestGuardian.setUp
    register = fixture.TestGuardian.register
    job = fixture.TestGuardian.job
    tick = fixture.TestGuardian.tick
    start = fixture.TestGuardian.start
    task = fixture.TestGuardian.task

    def test_real_queue_must_match_exact_case(self):
        self.register()
        self.tick()
        path = Path(self.job()["folder"])
        self.assertIn('"${PBS_QUEUE:?}" == R9920261000', (path / "stage.pbs").read_text())
        for actual in ("r9920261000", "rt_HF", ""):
            with patch.dict(os.environ, PBS_QUEUE=actual), self.assertRaisesRegex(pbs.Unknown, "actual PBS"):
                self.start()
        self.assertFalse((path / "owner.json").exists())

    def test_stale_registration_never_starts(self):
        self.register()
        self.tick()
        state = self.task()
        state["registration"] = "changed"
        self.g.save(state)
        with patch.dict(os.environ, PBS_QUEUE="R9920261000"):
            self.assertEqual(self.start(), 0)
        self.assertTrue((Path(self.job()["folder"]) / "skipped.json").exists())

    def test_active_writer_must_prove_generation_and_freshness(self):
        self.register()
        self.tick()
        job, backup = self.job(), self.job("spot")
        path = Path(job["folder"])
        self.fake.rows[backup["id"]]["job_state"] = "H"
        with patch.dict(os.environ, PBS_QUEUE="R9920261000"), patch.object(g, "run_payload", return_value=0):
            self.start()
        owner = g.read(path / "owner.json")
        good = dict(id=owner["id"], generation=owner["generation"], **g.stamp())
        g.write(path / "heartbeat.json", good)
        g.write(path / "halfway.json", dict(status="PASS", generation=owner["generation"]))
        self.tick()  # no live writer
        self.assertFalse(self.fake.deleted)
        with g.lock(g.writer(self.root, "env")):
            for bad in [dict(good, id="other"), dict(good, generation="old"),
                        dict(good, utc=(g.now()-dt.timedelta(minutes=5)).isoformat())]:
                g.write(path / "heartbeat.json", bad)
                self.tick()
                self.assertFalse(self.fake.deleted)
            g.write(path / "heartbeat.json", good)
            g.write(path / "halfway.json", dict(status="PASS", generation="other"))
            self.tick()
            self.assertFalse(self.fake.deleted)
            g.write(path / "halfway.json", dict(status="PASS", generation=owner["generation"]))
            self.tick()
            self.assertEqual(self.fake.deleted, [backup["id"]])

    def test_held_owner_not_revoked(self):
        self.register()
        self.tick()
        with patch.dict(os.environ, PBS_QUEUE="rt_HF"):
            self.start("spot")
        self.fake.rows[self.job("spot")["id"]]["job_state"] = "H"
        self.tick()
        self.assertFalse(self.fake.deleted)

    def test_rejected_candidate_does_not_block_other_queue(self):
        self.register()
        command = self.fake.command
        def reject_reserved(args, timeout=None):
            if args[0] == "qsub" and Path(args[1]).parent.name == "reserved":
                raise pbs.Rejected("qsub: Queue is not enabled")
            return command(args, timeout)
        with patch.object(self.fake, "command", side_effect=reject_reserved):
            self.tick()
        state = self.task()
        self.assertEqual(set(state["jobs"]), {"spot"})
        self.assertIn("reserved", state["refusals"])
        spot = self.job("spot")["id"]
        self.tick()
        self.assertEqual(len(self.fake.rows), 1)
        state["refusals"]["reserved"]["retry_after"] = g.now().isoformat()
        self.g.save(state)
        self.tick()
        self.assertEqual(self.job("spot")["id"], spot)
        self.assertEqual(len(self.fake.rows), 2)

    def test_unknown_and_mixed_output_are_not_refusals(self):
        client = pbs.PBS(self.fake.audit)
        with patch.object(pbs.pwd, "getpwuid") as user, patch.object(subprocess, "run") as run:
            user.return_value.pw_name = pbs.ACCOUNT
            for stderr, stdout, refusal in [
                    ("qsub: Queue is not enabled", "", True),
                    ("qsub: Queue is not enabled", "1234.pbs1", False),
                    ("qsub: Connection timed out", "", False)]:
                run.return_value = subprocess.CompletedProcess([], 1, stdout, stderr)
                with self.assertRaises(pbs.Unknown) as e:
                    client.command(["qsub", "example.pbs"])
                self.assertEqual(isinstance(e.exception, pbs.Rejected), refusal)

    def test_budget_and_terminal_records(self):
        self.register()
        self.tick()
        spot = self.job("spot")
        self.fake.rows[spot["id"]].update(job_state="F", Exit_status=271,
            comment="terminated by root@login1", resources_used=dict(walltime="00:03:01"))
        self.tick()
        rows = [json.loads(row) for row in self.g.log.read_text().splitlines()]
        budget = next(row for row in rows if row["event"] == "SPOT_BUDGET")
        self.assertEqual(budget["user_available"], "6868.1291")
        self.assertEqual(budget["candidate_ceiling"], "32")
        settled = next(row for row in rows if row["event"] == "SPOT_TERMINAL")
        self.assertEqual(settled["job_id"], spot["id"])
        self.assertEqual(settled["walltime"], "00:03:01")
