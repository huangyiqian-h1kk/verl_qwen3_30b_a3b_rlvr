"""Local shadow-probe and qualification tests, without queue or GPU calls."""
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from d3_mopd import pbs
from direct_verl import control_worker as w


def probe(base, arm):
    root = base / "spot" / arm
    return dict(arm=arm, stage="probe", queue="spot", nodes=w.nodes_for_arm(arm),
                hours=w.hours_for_arm(arm), job_name=w.SPOT_NAMES[arm], start=0, limit=2,
                root=str(root), folder=str(root / "attempts" / "id"), python=sys.executable,
                release=str(w.RELEASE))


class SpotScriptTest(unittest.TestCase):
    def test_spot_identity_binds_queue_layout_duration_and_path(self):
        for arm, name, n, hours in (("single_probe", "0390_di_spr_sp", 1, 8),
                                    ("probe", "0390_di_pr_sp", 2, 24)):
            req = probe(Path("/base"), arm)
            script = w.render(req)
            subprocess.run(["bash", "-n"], input=script, text=True, check=True)
            self.assertIn("#PBS -N " + name + "\n", script)
            self.assertIn("#PBS -q " + pbs.QUEUES["spot"] + "\n", script)
            self.assertIn(f"#PBS -l select={n}\n", script)
            self.assertIn(f"#PBS -l walltime={hours:02d}:00:00\n", script)
            self.assertNotIn("#PBS -v RTYPE=", script)
            self.assertIn("direct_verl.control worker", script)
            for change in (dict(job_name=w.NAMES[arm]["probe"]), dict(queue="reserved"),
                           dict(root="/alternate/" + arm), dict(folder="/foreign/attempts/id"),
                           dict(hours=32 - hours), dict(nodes=3 - n), dict(flex=True)):
                with self.subTest(change=change), self.assertRaises(pbs.Unknown):
                    w.render(dict(req, **change))

    def test_flex_b_can_only_race_spot_for_qualification(self):
        for nodes in (1, 2):
            slot = dict(arm="b", flex=True, queue="spot", nodes=nodes, hours=24, root="/base/b",
                        folder="/base/b/attempts/first", release=str(w.RELEASE), python=sys.executable,
                        stage="train", job_name=w.job_name("b", "train", nodes), preflight_race=True)
            script = w.render(slot)
            self.assertIn("direct_verl.flex standby", script)
            self.assertIn("#PBS -q " + pbs.QUEUES["spot"] + "\n", script)
            for stage, start in (("qualify4", 0), ("qualify8", 4)):
                assigned = dict(slot, stage=stage, start=start, limit=start + 4)
                self.assertEqual(script, w.render(assigned))
            for change in (dict(preflight_race=False), dict(preflight_race=1), dict(flex=False),
                           dict(start=8), dict(limit=200), dict(stage="train", start=8, limit=200)):
                with self.subTest(change=change), self.assertRaises(pbs.Unknown):
                    w.render(dict(slot, **change))
        self.assertEqual(w.ROUTES["b"], ("reserved",))
        self.assertEqual(w.ROUTES["single_probe"], ("reserved",))


class SpotWorkerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.req = probe(self.base, "single_probe")
        self.root = Path(self.req["root"])
        self.folder = f = Path(self.req["folder"])
        self.gate = f.parent / "gate.lock"
        pbs.write(f / "request.json", self.req)
        self.jid = "123.pbs1"
        pbs.write(f / "submitted.json", dict(id=self.jid))
        self.identity = dict(id=self.jid, request_sha=pbs.sha(f / "request.json"))
        self.job = dict(self.identity, name=self.req["job_name"], folder=str(f))
        self.c = Mock(root=self.root, directory=self.root / "guardian")
        self.c.load.return_value = dict(job=self.job)
        self.c.request.return_value = self.req
        self.c.latest.return_value = 0
        self.c.stopped.return_value = False
        self.writer = self.c.directory / "writer.lock"
        self.beat = self.base / "queue_race.json"
        pbs.write(self.beat, pbs.stamp())
        self.hosts = self.root / "nodefile"
        self.hosts.write_text("n1\n" * 8)
        self.use(patch.dict(os.environ, dict(PBS_JOBID=self.jid, PBS_JOBNAME=self.job["name"],
                  PBS_NODEFILE=str(self.hosts), PBS_QUEUE=pbs.QUEUES["spot"], PBS_O_LOGNAME=pbs.ACCOUNT)))
        self.use(patch.object(w.socket, "gethostname", return_value="n1.cluster"))
        self.user = self.use(patch.object(w.pwd, "getpwuid"))
        self.user.return_value.pw_name = pbs.ACCOUNT
        self.mpi = self.use(patch.object(w, "run_mpi", return_value=19))
        self.sleep = self.use(patch.object(w.time, "sleep", side_effect=AssertionError("unexpected wait")))

    def use(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_arbiter_grant_required_and_gate_released_during_training(self):
        observations = []

        def advance(seconds):
            self.assertEqual(seconds, 10)
            self.assertFalse(pbs.active(self.gate))
            self.assertFalse(pbs.active(self.writer))
            self.assertFalse((self.folder / "owner.json").exists())
            ready = pbs.read(self.folder / "spot_ready.json")
            self.assertTrue(all(ready[k] == v for k, v in self.identity.items()))
            observations.append(ready["utc"])
            if len(observations) == 2:
                with pbs.lock(self.gate):
                    pbs.write(self.folder / "spot_grant.json", dict(self.identity, **pbs.stamp()))

        def launch(*args):
            self.assertTrue(pbs.active(self.writer))
            self.assertFalse(pbs.active(self.gate))
            self.assertEqual(pbs.read(self.folder / "owner.json")["id"], self.jid)
            self.beat.unlink()
            return 19

        self.sleep.side_effect = advance
        self.mpi.side_effect = launch
        self.assertEqual(w.worker(self.c, self.folder), 19)
        self.assertEqual(len(observations), 2)
        self.mpi.assert_called_once()
        self.assertFalse(pbs.active(self.writer))

    def test_revocation_beats_grant(self):
        def revoke(_):
            with pbs.lock(self.gate):
                for name in ("spot_grant.json", "revoked.json"):
                    pbs.write(self.folder / name, self.identity)
        self.sleep.side_effect = revoke
        self.retired("stopped_or_revoked")
        self.assertTrue((self.folder / "spot_ready_last.json").exists())

    def test_withdrawal_during_final_acquisition(self):
        pbs.write(self.folder / "spot_grant.json", self.identity)

        def last_check():
            if pbs.active(self.writer):
                self.assertTrue(pbs.active(self.gate))
                pbs.write(self.folder / "revoked.json", self.identity)
            return 0

        self.c.latest.side_effect = last_check
        self.retired("grant_withdrawn")

    def retired(self, reason):
        self.assertEqual(w.worker(self.c, self.folder), 0)
        self.assertEqual(pbs.read(self.folder / "spot_exit.json")["reason"], reason)
        self.assertFalse((self.folder / "owner.json").exists())
        self.assertFalse((self.folder / "spot_ready.json").exists())
        self.mpi.assert_not_called()

    def test_stop_and_missing_or_stale_heartbeat(self):
        pbs.write(self.folder / "spot_grant.json", self.identity)
        pbs.write(self.base / "STOP", "stop")
        self.retired("stopped_or_revoked")
        (self.base / "STOP").unlink()
        pbs.write(self.beat, dict(utc=(pbs.now() - timedelta(seconds=301)).isoformat()))
        self.retired("stale_arbiter")
        self.beat.unlink()
        with patch.object(w.time, "monotonic", side_effect=[0, 301]):
            self.retired("missing_arbiter")

    def test_wrong_grant_identity(self):
        for change in (dict(id="124.pbs1"), dict(request_sha="other")):
            pbs.write(self.folder / "spot_grant.json", dict(self.identity, **change))
            with self.assertRaisesRegex(pbs.Unknown, "wrong SPOT grant"):
                w.worker(self.c, self.folder)
        self.mpi.assert_not_called()

    def test_reject_invalid_host_queue_job_owner_or_request_before_readiness(self):
        for env in (dict(PBS_QUEUE=pbs.QUEUES["reserved"]), dict(PBS_JOBNAME="other"),
                    dict(PBS_O_LOGNAME="wrong")):
            with patch.dict(os.environ, env), self.assertRaises(pbs.Unknown):
                w.worker(self.c, self.folder)
        self.hosts.write_text("n2\n")
        with self.assertRaisesRegex(pbs.Unknown, "hosts"):
            w.worker(self.c, self.folder)
        self.hosts.write_text("n1\n")
        pbs.write(self.folder / "request.json", dict(self.req, limit=9))
        with self.assertRaisesRegex(pbs.Unknown, "request"):
            w.worker(self.c, self.folder)
        self.assertFalse((self.folder / "spot_ready.json").exists())
        self.mpi.assert_not_called()
