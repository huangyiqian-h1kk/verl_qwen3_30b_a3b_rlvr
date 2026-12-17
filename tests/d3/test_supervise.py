"""No scheduler, GPU, or actual daemon launches. Exercise real process leases."""
import datetime as dt
import json
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from d3_mopd import guardian as g, supervise as s
from d3_mopd.pbs import lock, read, write


class Supervisor(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.control = self.root / "guardian"
        self.control.mkdir()
        self.release = self.root / ("a" * 40)
        write(self.release / "RELEASE_SHA", self.release.name)
        for name in s.plan.SCIENCE:
            write(self.release / name, "frozen")
        self.assets = self.root / "frozen"
        self.info = {"identity": "validated"}
        write(self.assets / "assets.json", self.info)
        self.mock(g, "RELEASE", self.release)
        self.mock(g, "DEADLINE", g.now() + dt.timedelta(days=1))
        self.mock(g.pbs.PBS, "command", side_effect=AssertionError("no direct scheduler calls"))
        self.spawn = self.mock(subprocess, "Popen")
        self.spawn.return_value.pid = 999
        self.spawn.return_value.poll.return_value = None
        self.preview = dict(eligible=[], waiting={}, existing={}, registered={})
        self.evaluate = self.mock(s.promotion, "evaluate", return_value=self.preview)
        self.verify = self.mock(s.assets, "verify", return_value=self.info)
        self.completed = self.mock(s.promotion, "completed")
        self.completed.return_value = ({"teacher_routing": {"asset": "validated"}}, "digest")
        self.guard = s.Supervisor(self.root, self.release.name, ["11", "r1"], self.assets)
        self.runlock = self.control / "run.lock"

    def mock(self, obj, key, *args, **kw):
        ctx = patch.object(obj, key, *args, **kw)
        self.addCleanup(ctx.stop)
        return ctx.start()

    def beat(self, seconds=0, pid=123, **overrides):
        rec = dict(pid=pid, host=socket.gethostname(), stopped=False, errors={},
                   utc=(g.now() - dt.timedelta(seconds=seconds)).isoformat())
        write(self.control / "heartbeat.json", dict(rec, **overrides))

    def test_healthy_and_stale_locked_guardian_untouched(self):
        with lock(self.runlock):
            self.beat()
            self.assertTrue(self.guard.tick()["guardian"]["healthy"])
            self.evaluate.assert_called_once_with(self.root)
            self.evaluate.reset_mock()
            self.beat(200)
            self.assertTrue(self.guard.tick()["guardian"]["stale"])
            self.beat(errors={"admission": "PBS unknown"})
            self.assertFalse(self.guard.tick()["guardian"]["healthy"])
            self.evaluate.assert_not_called()
        self.spawn.assert_not_called()

    def test_unlocked_but_recent_or_unknown(self):
        self.assertFalse(self.guard.tick()["guardian"]["stale"])
        self.beat(145)
        self.assertFalse(self.guard.tick()["guardian"]["healthy"])
        write(self.control / "heartbeat.json", "not valid json")
        self.assertIn("error", self.guard.tick())
        self.spawn.assert_not_called()
        self.evaluate.assert_not_called()

    def test_second_observation_prevents_restart_race(self):
        self.beat(300)
        with patch.object(s, "active", side_effect=[False,True,True]):
            self.assertFalse(self.guard.tick()["recovery_confirmed"])
        self.spawn.assert_not_called()

    def test_recovery_confirms_fresh_exact_child_and_command(self):
        self.beat(300)
        def start(*args, **kwargs):
            ctx = lock(self.runlock)
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
            self.beat(pid=999)
            return self.spawn.return_value
        self.spawn.side_effect = start
        summary = self.guard.tick()
        self.assertTrue(summary["recovery_confirmed"])
        self.assertTrue(summary["guardian"]["healthy"])
        self.assertEqual(self.spawn.call_args.args[0], [sys.executable,"-B","-E","-s","-m",
                         "d3_mopd.guardian","run","--root",str(self.root),"--interval","40"])
        opts = self.spawn.call_args.kwargs
        self.assertTrue(opts["start_new_session"])
        self.assertEqual(opts["cwd"], self.release)
        self.assertEqual(opts["stdin"], subprocess.DEVNULL)
        self.assertEqual(read(self.control / "supervisor_heartbeat.json"), summary)
        self.spawn.return_value.poll.return_value = 0
        self.guard.tick()
        audit = [json.loads(line) for line in self.guard.audit.read_text().splitlines()]
        self.assertTrue(all(item["utc"] and item["jst"] for item in audit))
        self.assertIn("GUARDIAN_CONFIRMED", [e["event"] for e in audit])
        self.assertIn("GUARDIAN_EXIT", [e["event"] for e in audit])
        self.spawn.assert_called_once()

    def test_wrong_child_early_exit_or_unconfirmed_launch_never_repeated(self):
        self.beat(200)
        def wrong(*args, **kwargs):
            self.beat(pid=456)
            return self.spawn.return_value
        self.spawn.side_effect = wrong
        self.spawn.return_value.poll.side_effect = [None, 1]
        with patch.object(s.time, "sleep"):
            self.assertFalse(self.guard.tick()["recovery_confirmed"])
        self.evaluate.assert_not_called()
        self.beat(300)
        self.spawn.side_effect = None
        self.spawn.return_value.poll.side_effect = None
        with patch.object(s, "START_TIMEOUT", 0):
            self.assertFalse(self.guard.tick()["recovery_confirmed"])
            self.guard.tick()
        self.assertEqual(self.spawn.call_count, 2)
        self.evaluate.assert_not_called()

    def test_lease_operator_stop_and_deadline(self):
        self.beat(300)
        with lock(self.control / "supervisor.lock"), self.assertRaises(BlockingIOError):
            self.guard.run(once=True)
        for marker in (self.root / "SUPERVISOR_STOP", self.control / "SUPERVISOR_STOP", self.root / "STOP"):
            marker.touch()
            self.assertTrue(self.guard.tick()["stopped"])
            marker.unlink()
        with patch.object(g, "DEADLINE", g.now()):
            self.assertTrue(self.guard.tick()["stopped"])
        self.evaluate.assert_not_called()
        self.spawn.assert_not_called()

    def test_bad_release_and_allowlist(self):
        for rev, allow in ((self.release.name, []), ("f" * 40, ["11"]), (self.release.name, ["34"])):
            with self.assertRaises(RuntimeError):
                s.Supervisor(self.root, rev, allow, self.assets)
        self.beat(200)
        write(self.release / "RELEASE_SHA", "changed")
        self.assertIn("error", self.guard.tick())
        self.spawn.assert_not_called()

    def test_allowlist_and_superseding_release(self):
        self.beat()
        self.preview["eligible"] = ["11", "31"]
        with lock(self.runlock):
            self.guard.tick()
            self.evaluate.assert_called_with(self.root, register=True, release=self.release.name,
                                             allow=["11"], step0_on_11=False)
            self.evaluate.reset_mock()
            self.verify.side_effect = lambda *_: ((self.root / "SUPERVISOR_STOP").touch() or self.info)
            self.assertTrue(self.guard.tick()["stopped"])
            self.evaluate.assert_called_once_with(self.root)

    def test_changed_environment_data_blocks_registration(self):
        self.beat()
        self.preview["eligible"] = ["11"]
        self.verify.return_value = {"identity": "different"}
        with lock(self.runlock):
            self.assertIn("11", self.guard.tick()["promotion"]["incompatible"])
        self.evaluate.assert_called_once_with(self.root)

    def test_formal_recomputes_recipe_from_frozen_release(self):
        self.beat()
        self.preview["eligible"] = ["r1"]
        binding = s.plan.recipe(self.info, "r1", 1, self.release)
        write(self.root / "runs/r1/recipe.json", binding)
        results = {"env": {"teacher_routing": {"asset": "validated"}},
                   "11": {"identity": s.digest(binding)}}
        self.completed.side_effect = lambda root, task: (results[task], "digest")
        with lock(self.runlock):
            self.guard.tick()
            self.evaluate.assert_called_with(self.root, register=True, release=self.release.name,
                                             allow=["r1"], step0_on_11=False)
            self.evaluate.reset_mock()
            write(self.release / "d3_mopd/sampler.py", "different")
            self.assertIn("r1", self.guard.tick()["promotion"]["incompatible"])
            self.evaluate.assert_called_once_with(self.root)


if __name__ == "__main__":
    unittest.main()
