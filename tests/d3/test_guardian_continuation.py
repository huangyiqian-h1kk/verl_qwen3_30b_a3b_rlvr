"""Offline formal controller tests, including a handoff after the short window."""
from datetime import timedelta
from pathlib import Path
import unittest
from unittest.mock import patch

from d3_mopd import guardian as g, pbs, supervise as s
from d3_mopd.curriculum import digest
try:
    from . import test_guardian as fixture
except ImportError:
    import test_guardian as fixture


class Formal(unittest.TestCase):
    register = fixture.TestGuardian.register
    job = fixture.TestGuardian.job
    tick = fixture.TestGuardian.tick
    start = fixture.TestGuardian.start
    task = fixture.TestGuardian.task

    def setUp(self):
        fixture.TestGuardian.setUp(self)
        self.ids = [self.register(arm)["registration"] for arm in g.FORMAL]
        for mod in (g, pbs):
            clock = patch.object(mod, "DEADLINE", g.now() - timedelta(days=1))
            clock.start()
            self.addCleanup(clock.stop)
        self.g = g.Guardian(self.root, self.fake, until_complete=self.ids)

    def test_legacy_control_remains_expired_and_scoped_restarts_are_idempotent(self):
        old = g.Guardian(self.root, self.fake)
        self.assertTrue(old.once()["stopped"])
        self.assertEqual(self.fake.rows, {})
        beat = self.g.once()
        self.assertFalse(beat["stopped"])
        self.assertIsNone(beat["deadline"])
        self.assertEqual(beat["until_complete"], dict(zip(g.FORMAL,self.ids)))
        self.assertEqual(set(self.task("r1")["jobs"]), {"reserved","spot"})
        self.assertEqual(set(self.task("r4")["jobs"]), {"reserved"})
        self.g = g.Guardian(self.root, self.fake, until_complete=self.ids)
        self.tick()
        self.assertEqual(len(self.fake.rows), 3)
        with self.assertRaises(pbs.Unknown):
            g.Guardian(self.root,self.fake,until_complete=self.ids[::-1]).once()
        with self.assertRaises(pbs.Unknown):
            self.register("14")
        self.assertFalse(self.fake.deleted)

    def test_interruption_and_backoff_reserved_only(self):
        self.tick()
        for status,comment in [(271,"Job run at Mon and terminated by root@login4"),
                               (-29,"Job exceeded resource walltime")]:
            job = self.job("reserved","r4")
            self.fake.rows[job["id"]].update(job_state="F",Exit_status=status,comment=comment)
            self.tick()
            state = self.task("r4")
            self.assertFalse(state["jobs"])
            self.assertIn("next_after",state)
            state.pop("next_after")
            self.g.save(state)
            self.tick()
            self.assertEqual(set(self.task("r4")["jobs"]),{"reserved"})
            self.assertNotEqual(job["id"],self.job("reserved","r4")["id"])
        self.assertEqual(self.task("r4")["external_count"],2)

    def test_stop_or_registration_change_between_proposal_and_submit(self):
        submit = self.fake.submit
        def stop(job, **kwargs):
            (self.root/"STOP").touch()
            self.assertFalse(kwargs["continuation"](job))
            (self.root/"STOP").unlink()
            state = self.task("r1")
            state["registration"] = "f"*32
            self.g.save(state)
            return submit(job, **kwargs)
        with patch.object(self.fake, "submit", side_effect=stop):
            self.assertIn("admission",self.g.once()["errors"])
        self.assertEqual(self.fake.rows,{})

    def test_takes_over_running_pair_without_submitting(self):
        self.fake.ready_queues = {"reserved"}
        self.tick()
        with patch.object(g,"run_payload",return_value=0):
            for a in g.FORMAL:
                self.start("reserved",a)
        self.fake.ready_queues.add("spot")
        self.g = g.Guardian(self.root,self.fake,until_complete=self.ids)
        self.tick()
        self.assertEqual(len(self.fake.rows),2)
        self.assertFalse(self.fake.deleted)
        for a in g.FORMAL:
            self.assertEqual(set(self.task(a)["jobs"]),{"reserved"})

    def test_real_error_does_not_count_as_completion(self):
        self.tick()
        job = self.job("reserved","r4")
        pbs.write(Path(job["folder"])/"result.json",{"status":"FAIL"})
        self.fake.rows[job["id"]].update(job_state="F", Exit_status=271, comment="terminated by root@login3")
        self.tick()
        self.assertEqual(self.task("r4")["status"], "BLOCKED")
        self.assertFalse(self.g.stopped())
        self.tick()
        self.assertEqual(len(self.fake.rows),3)

    def test_final_validation_resume_then_both_proofs(self):
        # Simulate rollout 200 stored too near walltime for validation.
        self.fake.ready_queues={"reserved"}
        self.payload.write_text(self.payload.read_text().replace('"PASS"', '"RESUME_REQUIRED"'))
        for arm in g.FORMAL:
            st = self.task(arm)
            st["spec"]["payload_sha"] = pbs.sha(self.payload)
            self.g.save(st)
        self.tick()
        self.start("reserved","r4")
        old = self.job("reserved","r4")["id"]
        self.fake.rows[old].update(job_state="F",Exit_status=0)
        self.tick()
        self.assertEqual(self.task("r4")["segment"],1)
        self.assertNotEqual(old, self.job("reserved","r4")["id"])
        self.assertFalse(self.g.stopped())
        for a in g.FORMAL:
            k = int(a[1])
            j = self.job("reserved",a)
            folder = Path(j["folder"])
            self.start("reserved",a)
            run = self.root / "runs" / a
            recipe = dict(arm=a,responses=k,rollouts=200)
            pbs.write(run/"recipe.json",recipe)
            proof = dict(status="PASS",next_rollout_id=200,optimizer_updates=k*200,checkpoint_identity="abc")
            value = dict(status="PASS",task=a,job=j["id"],release=g.RELEASE.name,synchronized=True,
                         responses=k,completed_rollouts=200,optimizer_updates=k*200,
                         identity=digest(recipe),checkpoint_identity="abc")
            pbs.write(folder/"result.json",value)
            outcome = pbs.read(folder/"outcome.json")
            pbs.write(folder/"outcome.json",dict(outcome,status="PASS",result_sha=pbs.sha(folder/"result.json")))
            self.fake.rows[j["id"]].update(job_state="F",Exit_status=0)
            with patch("d3_mopd.checkpoint.recover",return_value=proof):
                self.assertIn(a,self.g.once()["errors"])
                self.assertFalse(self.g.stopped())
                pbs.write(run/"validation"/"step_200.json",dict(status="PASS",step=200,
                          arm=a,identity=digest(recipe),samples=1024,split="validation",checkpoint_identity="abc"))
                self.tick()
                self.assertEqual(self.g.stopped(), a=="r4")
        self.assertEqual(len(self.fake.rows),3)

    def test_supervisor_recovers_only_same_registrations(self):
        rev = self.root/("a"*40)
        pbs.write(rev/"RELEASE_SHA",rev.name)
        pbs.write(self.root/"assets.json",{})
        with patch.object(g,"RELEASE",rev):
            sup=s.Supervisor(self.root, rev.name, ["r1","r4"], self.root, until_complete=self.ids)
            with self.assertRaises(pbs.Unknown):
                s.Supervisor(self.root,rev.name,["11","r4"],self.root,until_complete=self.ids)
            stale=dict(utc=(g.now()-timedelta(hours=1)).isoformat(),pid=123,host="test")
            pbs.write(sup.control/"heartbeat.json",stale)
            with patch.object(s.subprocess,"Popen") as child, patch.object(s,"START_TIMEOUT",0), \
                    patch.object(sup,"promote") as promote:
                child.return_value.pid = 999
                child.return_value.poll.return_value = None
                summary = sup.tick()
                self.assertNotIn("error", summary)
                self.assertFalse(summary["stopped"])
                self.assertEqual(summary["until_complete"], self.g.registrations)
                self.assertEqual(child.call_args.args[0][-3:],["--until-complete",*self.ids])
                promote.assert_not_called()
                (self.root/"STOP").touch()
                self.assertTrue(sup.tick()["stopped"])
                child.assert_called_once()

