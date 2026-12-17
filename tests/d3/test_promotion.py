"""No Ray/PBS/GPU. Simulate real guardian closeout and checkpoint bookkeeping."""
import datetime as dt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d3_mopd import checkpoint as ck, guardian as g, promotion as p
from d3_mopd.pbs import read, sha, write


class Promotion(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.rel = self.root / ("e" * 40)
        self.opts = dict(register=True, release=self.rel.name)
        write(self.rel / "RELEASE_SHA", self.rel.name + "\n")
        for name in ("guardian.py", "pbs.py", "payload.sh"):
            write(self.rel / "d3_mopd" / name, "frozen")
        for ctx in (patch.object(g, "RELEASE", self.rel),
                    patch.object(g, "DEADLINE", g.now() + dt.timedelta(days=1)),
                    patch.object(ck, "_check_native"),
                    patch.object(ck, "_check_sampler", return_value={}),
                    patch.object(g.pbs.PBS, "command", side_effect=AssertionError("no cluster queries"))):
            ctx.start()
            self.addCleanup(ctx.stop)

    def state(self, task):
        return read(g.task_file(self.root, task))

    def advance(self, *tasks, **kwargs):
        return p.evaluate(self.root, allow=tasks, **self.opts, **kwargs)

    def seal(self, task, i):
        run = self.root / "runs" / p.ARMS[task]
        save = run / "checkpoints" / ("attempt" + str(i))
        args = dict(identity="recipe-" + task, responses=int(task[1]))
        ck.begin(run, save, **args)
        write(save / ck.TRACKER, str(i))
        write(save / ck._native(i) / "fake.distcp", "mock")
        write(save / ck._sampler(i), "mock")
        return ck.seal(run, save, i, **args)

    def finish(self, task="env", **overrides):
        state = self.state(task) or g.register(self.root, task, self.rel / "d3_mopd/payload.sh",
                                              g.TESTS[task], 2)
        pair = self.root / "pairs" / task / "one"
        folder = pair / "spot"
        write(folder / "stage.pbs", "test")
        job = dict(folder=str(folder), queue="spot", name=f"0390_d3_{task}_s",
                   script_sha=sha(folder / "stage.pbs"))
        write(folder / "request.json", dict(spec=state["spec"], job=job, registration=state["registration"]))
        obs = dict(job_state="F", Exit_status=0)
        job.update(id="1.pbs1", observation=obs)
        state.update(status="OPEN", pair=str(pair), jobs={"spot": job})
        owner = dict(id=job["id"], generation="gen", registration=state["registration"],
                     queue="spot", folder=str(folder), task=task)
        write(folder / "owner.json", owner)
        write(pair / "owner.json", owner)
        write(folder / "submitted.json", dict(id=job["id"]))
        result = dict(status="PASS", task=task, job=job["id"], generation="gen", release=self.rel.name)
        if task == "env":
            rows = [dict(domain=d, length=128, response=8, scored=8) for d in p.DOMAINS]
            rows.append(dict(domain="math", length=65536, response=1, scored=1))
            route = dict(status="PASS", asset="frozen", evidence=rows)
            write(folder / "routing.json", route)
            result.update(initial_sync=True, teacher_routing=route)
        else:
            proof = self.seal(task, 1)
            result.update(identity=proof["identity"], responses=proof["responses"], layout="T"+task[0],
                          completed_rollouts=2, optimizer_updates=proof["optimizer_updates"],
                          checkpoint_identity=proof["checkpoint_identity"], synchronized=True)
        result.update(overrides)
        write(folder / "result.json", result)
        write(folder / "outcome.json", dict(status="PASS", token=owner, rc=0, signals=[],
                                            result_sha=sha(folder / "result.json")))
        ctl = g.Guardian(self.root)
        ctl.end_job(state, "spot", job, obs)
        ctl.complete(state)
        return folder

    def test_empty_preview_and_explicit_branch(self):
        self.assertEqual(p.evaluate(self.root)["eligible"], [])
        self.finish()
        before = {path for path in self.root.rglob("*")}
        self.assertEqual(p.evaluate(self.root)["eligible"], ["11", "31"])
        self.assertEqual(before, set(self.root.rglob("*")))
        for options in (dict(register=True), self.opts,
                        dict(register=True, allow=["11"], release="d" * 40),
                        dict(register=True, allow=["34"], release=self.rel.name)):
            with self.assertRaises(RuntimeError):
                p.evaluate(self.root, **options)
        self.assertIsNone(self.state("11"))
        out = self.advance("11", step0_on_11=True)
        self.assertEqual(set(out["registered"]), {"11"})
        self.assertEqual(self.state("11")["spec"]["hours"], 5)
        self.assertIsNone(self.state("31"))
        self.assertFalse(self.advance("11")["registered"])

    def test_pipeline_limits_and_formal_order(self):
        self.finish()
        self.advance("11", "31")
        self.assertEqual(self.state("11")["spec"]["hours"], 3)
        self.finish("11")
        preview = p.evaluate(self.root)
        self.assertEqual(preview["eligible"], ["14", "r1"])
        self.assertFalse(p.adoption_path(self.root, "r1").exists())
        self.assertEqual(list(self.advance("r1", "14")["registered"]), ["14", "r1"])
        self.assertEqual(self.state("r1")["spec"]["queues"], ["reserved", "spot"])
        self.assertEqual(self.state("r1")["spec"]["nodes"], 1)
        self.assertEqual(self.state("14")["spec"]["hours"], 8)
        self.finish("14")
        self.assertEqual(list(self.advance("r4")["registered"]), ["r4"])
        self.assertEqual(self.state("r4")["spec"]["queues"], ["reserved"])
        self.assertEqual(self.state("r4")["spec"]["nodes"], 1)
        self.assertTrue(p.adoption_path(self.root, "r4").is_file())
        self.finish("31")
        self.assertEqual(list(self.advance("41")["registered"]), ["41"])
        self.assertEqual(self.state("41")["spec"]["nodes"], 2)

    def test_bad_generation_or_sync(self):
        self.finish(generation="other")
        self.assertFalse(self.advance("11", "31")["registered"])

    def test_tampered_outcome_fails_closed(self):
        folder = self.finish()
        write(folder / "outcome.json", {})
        self.assertFalse(self.advance("11")["registered"])

    def test_wait_for_backup_and_stop(self):
        self.finish()
        state = self.state("env")
        state["jobs"] = {"reserved": {"id": "2.pbs1"}}
        g.Guardian(self.root).save(state)
        self.assertFalse(self.advance("11")["registered"])
        state.update(jobs={}, status="FINISHING")
        g.Guardian(self.root).save(state)
        self.assertFalse(self.advance("11")["registered"])
        g.Guardian(self.root).complete(state)
        (self.root / "STOP").touch()
        self.assertFalse(self.advance("11")["registered"])

    def test_invalid_counts_or_incomplete_bench(self):
        self.finish()
        self.finish("11", optimizer_updates=8)
        self.finish("31", synchronized=False)
        self.assertFalse(self.advance("r1", "14", "41")["registered"])

    def test_no_new_formal_on_missing_native_checkpoint(self):
        self.finish()
        self.finish("11")
        (self.root / "runs/r1/checkpoints/attempt1" / ck._sampler(1)).unlink()
        # Unlinking one name is harmless, but damage to the view must block.
        load = ck.recover(self.root / "runs/r1", identity="recipe-11", responses=1)["load"]
        Path(load, ck._sampler(1)).unlink()
        self.assertFalse(self.advance("r1")["registered"])
        self.assertFalse(p.adoption_path(self.root, "r1").exists())

    def test_receipt_precedes_registration_and_survives_retention(self):
        self.finish()
        self.finish("11")
        path = p.adoption_path(self.root, "r1")
        original = g.register
        def register(*a, **kw):
            self.assertTrue(path.is_file())
            return original(*a, **kw)
        with patch.object(g, "register", register):
            self.advance("r1")
        before = path.read_bytes()
        for i in (4, 9):
            self.seal("11", i)
        self.assertEqual(ck.prune(self.root / "runs/r1", identity="recipe-11", responses=1), [1])
        self.assertIn("14", p.evaluate(self.root)["eligible"])
        self.assertEqual(path.read_bytes(), before)
        write(path, dict(read(path), job="wrong"))
        self.assertFalse(self.advance("14")["registered"])


if __name__ == "__main__":
    unittest.main()
