"""Offline checks. No cluster or GPU calls."""
import datetime as dt
import json
from decimal import Decimal
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

from d3_mopd import pbs, guardian as g


class Fake(pbs.PBS):
    def __init__(self, path):
        super().__init__(path)
        self.rows = {}
        self.ready_queues = set(pbs.QUEUES)
        self.user = Decimal("1131.8709")
        self.headroom = 15 * 10**12
        self.ambiguous = False
        self.deleted = []

    def storage(self):
        return dict(headroom=self.headroom)

    def live(self, history=False, jid=None):
        return {k:v for k,v in self.rows.items() if jid is None or k==jid}

    def command(self, args, timeout=None):
        if args[0]=="qsub":
            script = Path(args[1])
            job = g.read(script.parent / "request.json")["job"]
            jid = str(len(self.rows)+1) + ".pbs1"
            self.rows[jid] = dict(job_state="Q",queue=pbs.QUEUES[job["queue"]],
                                  Job_Owner=pbs.ACCOUNT+"@login3",Job_Name=job["name"],
                                  Submit_arguments=str(script))
            if self.ambiguous:
                self.ambiguous = False
                raise pbs.Unknown("timeout")
            return jid+"\n"
        if args[0]=="qdel":
            self.deleted.append(args[1])
            self.rows[args[1]].update(job_state="F")
            return ""
        raise AssertionError(args)

    def ready(self, q):
        return q in self.ready_queues

    def points(self):
        return self.user, Decimal("69999")


class TestGuardian(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.fake = Fake(self.root / "commands.jsonl")
        self.g = g.Guardian(self.root,self.fake)
        self.payload = self.root / "payload.sh"
        self.payload.write_text("""set -eu
test -f "$D3_ATTEMPT/hosts"
test "$D3_ROOT" = "%s"
echo '{"status":"PASS"}' > "$D3_ATTEMPT/result.json"
""" % self.root)
        for module in [g,pbs]:
            p = patch.object(module, "DEADLINE", dt.datetime.now(dt.timezone.utc)+dt.timedelta(days=1))
            p.start()
            self.addCleanup(p.stop)

    def register(self, name="env", replace=False):
        return g.register(self.root,name,self.payload,g.TESTS.get(name,1),2,replace=replace)

    def tick(self):
        self.assertEqual(self.g.once()["errors"],{})

    def task(self, name="env"):
        return g.read(g.task_file(self.root,name))

    def job(self,q="reserved",name="env"):
        return self.task(name)["jobs"][q]

    def start(self, q="reserved", name="env"):
        job = self.job(q,name)
        jid = job["id"]
        self.fake.rows[jid]["job_state"]="R"
        folder = Path(job["folder"])
        nodefile = self.root / "nodes"
        nodefile.write_text("gpu1\n"*2)
        with patch.dict(os.environ,PBS_JOBID=jid,PBS_JOBNAME=job["name"],PBS_NODEFILE=str(nodefile)), \
             patch.object(g.pbs.PBS,"storage",return_value=self.fake.storage()):
            return g.worker(self.root,folder)

    def test_storage_inputs(self):
        self.assertEqual(pbs.quotas("Filesystem kbytes bquota blimit\n/groups 9837593596 0 0 -","/groups"),
                         (9837593596 * 1024,0))
        with self.assertRaises(pbs.Unknown):
            pbs.quotas("bad","/home")
        self.assertEqual(pbs.point_info("gcg51557 5000 0 6,453,300.9513 6523000 99\n  |- aci18769hm - - 1131.8709 - 0"),
                         (Decimal("1131.8709"),Decimal("69699.0487")))

    def test_env_queue_binding_and_script(self):
        self.register()
        self.tick()
        for q in pbs.QUEUES:
            job=self.job(q)
            path=Path(job["folder"])/"stage.pbs"
            subprocess.run(["bash","-n",str(path)],check=True)
            self.assertIn("#PBS -N 0390_d3_env_"+q[0],path.read_text())
            self.assertEqual("RTYPE=" in path.read_text(),q=="reserved")
            row=self.fake.observe(job)
            for key in ("Job_Name","Job_Owner","queue","Submit_arguments"):
                with self.assertRaises(pbs.Unknown):
                    pbs.validate(job,{**row,key:"not this job"})

    def test_reserve_first_cancel_after_half(self):
        self.register()
        self.tick()
        win=self.job()
        backup=self.job("spot")
        self.assertEqual(self.start(),0)
        self.tick()
        self.assertFalse(self.fake.deleted)
        g.write(Path(win["folder"])/"halfway.json",dict(status="PASS"))
        self.tick()
        self.assertEqual(self.fake.deleted,[backup["id"]])
        self.fake.rows[win["id"]].update(job_state="F",Exit_status=0)
        self.tick()
        self.assertEqual(self.task()["status"],"DONE")
        self.tick()
        self.assertEqual(len(self.fake.rows),2)

    def test_spot_first_cancel_reserve(self):
        self.register()
        self.tick()
        self.assertEqual(self.start("spot"),0)
        loser=self.job()["id"]
        self.tick()
        self.assertEqual(self.fake.deleted,[loser])

    def test_dual_start_and_single_writer(self):
        self.register()
        self.tick()
        self.assertEqual(self.start("spot"),0)
        self.assertEqual(self.start(),0)
        self.assertTrue((Path(self.job()["folder"])/"skipped.json").is_file())
        self.assertFalse((Path(self.job()["folder"])/"result.json").exists())
        self.tick()
        self.assertFalse(self.fake.deleted)

    def test_r4_hard_queue_policy_and_retry(self):
        self.register("r4")
        self.fake.ready_queues = {"spot"}
        self.tick()
        self.assertEqual(self.task("r4")["jobs"],{})
        self.fake.ready_queues.add("reserved")
        self.tick()
        self.assertEqual(set(self.task("r4")["jobs"]),{"reserved"})
        self.fake.rows["1.pbs1"].update(job_state="F",Exit_status=271,comment="terminated by root@login5")
        self.tick()
        t=self.task("r4")
        self.assertEqual(t["status"],"READY")
        self.assertEqual(t["external_count"],1)
        t.pop("next_after")
        self.g.save(t)
        self.tick()
        self.assertEqual(set(self.task("r4")["jobs"]),{"reserved"})
        self.assertEqual(len(self.fake.rows),2)

    def test_spot_backup_survives_root_term(self):
        self.register()
        self.tick()
        res=self.job()
        other=self.job("spot")
        self.assertEqual(self.start(),0)
        self.fake.rows[res["id"]].update(job_state="F",Exit_status=-29,comment="exceeded resource walltime")
        self.tick()
        self.assertEqual(self.job("spot")["id"],other["id"])
        self.assertEqual(self.start("spot"),0)
        self.fake.rows[other["id"]].update(job_state="F",Exit_status=0)
        self.tick()
        self.assertEqual(self.task()["status"],"DONE")

    def test_blocked_and_replace(self):
        self.register()
        self.tick()
        job=self.job()
        self.fake.rows[job["id"]].update(job_state="F",Exit_status=271,comment="terminated by root@login5")
        g.write(Path(job["folder"])/"result.json",{"status":"FAIL"})
        self.tick()
        self.assertEqual(self.task()["status"],"BLOCKING")
        with self.assertRaises(pbs.Unknown):
            self.register(replace=True)
        self.tick()
        self.assertEqual(self.task()["status"],"BLOCKED")
        self.register(replace=True)
        self.tick()
        self.assertEqual(len(self.fake.rows),4)

    def test_quota_cap_and_spot_hard_limit(self):
        self.register()
        self.fake.headroom=10**10
        self.tick()
        self.assertEqual(self.fake.rows,{})
        self.fake.headroom=10**12
        self.fake.user=Decimal("7999")
        self.tick()
        self.assertEqual(set(self.task()["jobs"]),{"reserved"})

    def test_b_limits(self):
        for name in ("11","31","41"):
            self.register(name)
        self.tick()
        self.assertEqual(len(self.fake.rows),4)
        self.assertEqual(self.task("41")["status"],"READY")
        self.assertEqual(g.account(self.fake.rows,self.g.states())[0],{"reserved":3,"spot":3})

    def test_qsub_ambiguity(self):
        self.register()
        self.fake.ambiguous=True
        self.assertIn("admission",self.g.once()["errors"])
        self.assertEqual(len(self.fake.rows),1)
        self.tick()
        self.assertEqual(self.job()["id"],"1.pbs1")
        self.assertEqual(len(self.fake.rows),2)

    def test_unobserved_job_stays(self):
        self.register()
        self.tick()
        del self.fake.rows["1.pbs1"]
        self.assertIn("env",self.g.once()["errors"])
        self.assertEqual(self.job()["id"],"1.pbs1")

    def test_env_reservation_floor(self):
        st = g.register(self.root, "env", self.payload, 1, 2, reserve_bytes=200 * 10**9)
        self.assertEqual(st["spec"]["reserve_bytes"], 500 * 10**9)
        self.fake.headroom = 500 * 10**9 - 1
        self.tick()
        self.assertFalse(self.fake.rows)
        self.fake.headroom += 1
        self.tick()
        self.assertEqual(len(self.fake.rows), 2)
        self.assertEqual(g.account(self.fake.rows, self.g.states())[2], 500 * 10**9)

    def test_other_jobs_charged_before_admission(self):
        self.register("31")
        self.fake.rows["99.pbs1"] = dict(job_state="Q", queue=pbs.QUEUES["spot"],
                                        Resource_List={"nodect":2, "walltime":"04:10:00"})
        self.tick()
        self.assertEqual(set(self.task("31")["jobs"]),{"reserved"})
        self.fake.rows["99.pbs1"]["Resource_List"]["nodect"] = 1
        self.fake.user = Decimal("7900")
        self.tick()
        self.assertEqual(set(self.task("31")["jobs"]),{"reserved"})
        self.fake.user = Decimal("7700")
        self.tick()
        self.assertEqual(set(self.task("31")["jobs"]),{"reserved","spot"})

    def test_storage_budget_shared_across_queues(self):
        self.register("11")
        self.register("31")
        self.fake.headroom = g.reserve_for("11") + g.reserve_for("31") - 1
        self.tick()
        self.assertEqual(set(self.task("11")["jobs"]), {"reserved", "spot"})
        self.assertFalse(self.task("31")["jobs"])
        self.fake.headroom += 1
        self.tick()
        self.assertEqual(set(self.task("31")["jobs"]), {"reserved", "spot"})

    def test_ambiguous_intent_blocks_admission_across_restarts(self):
        self.register()
        self.fake.ambiguous = True
        self.assertIn("admission", self.g.once()["errors"])
        original = self.job()
        self.fake.rows.clear()
        self.register("11")
        for _ in range(3):
            guardian = g.Guardian(self.root,self.fake)
            self.assertIn("env", guardian.once()["errors"])
            self.assertFalse(self.fake.rows)
            self.assertEqual(original, self.job())
            self.assertFalse(self.task("11")["jobs"])
        with self.assertRaises(pbs.Unknown):
            self.register(replace=True)

    def test_queries_never_log_other_accounts_or_environment(self):
        client = pbs.PBS(self.fake.audit)
        payload = {"Jobs": {"1": {"Job_Owner":"private_name@login1", "Variable_List":"secret"},
                            "2": {"Job_Owner":pbs.ACCOUNT+"@login1", "Variable_List":"secret"}}}
        result = subprocess.CompletedProcess([], 0, json.dumps(payload), "private_name")
        with patch.object(pbs.pwd, "getpwuid") as user, patch.object(subprocess, "run", return_value=result):
            user.return_value.pw_name = pbs.ACCOUNT
            self.assertEqual(set(client.live()), {"2"})
            result.returncode = 1
            with self.assertRaises(pbs.Unknown) as error:
                client.live()
        logs = self.fake.audit.read_text() + str(error.exception)
        self.assertNotIn("secret", logs)
        self.assertNotIn("private_name", logs)

    def test_cancel_rechecks_pbs_after_revocation(self):
        self.register()
        self.tick()
        backup = self.job("spot")
        row = self.fake.rows[backup["id"]]
        with patch.object(self.fake, "observe", side_effect=[row,dict(row,job_state="R")]):
            self.fake.cancel_queued(backup)
        self.assertFalse(self.fake.deleted)
        self.assertEqual(self.start("spot"), 0)
        self.assertTrue((Path(backup["folder"])/"skipped.json").is_file())
        self.assertFalse((Path(backup["folder"])/"result.json").exists())

    def test_formal_continuation_cannot_promote_to_spot(self):
        self.payload.write_text(self.payload.read_text().replace("PASS", "RESUME_REQUIRED"))
        self.register("r4")
        self.tick()
        self.assertEqual(self.start("reserved","r4"), 0)
        self.fake.rows["1.pbs1"].update(job_state="F",Exit_status=0)
        self.tick()
        self.assertEqual(self.task("r4")["segment"],1)
        self.assertEqual(set(self.task("r4")["jobs"]),{"reserved"})
        self.assertEqual(self.job("reserved","r4")["id"],"2.pbs1")

    def test_deadline_and_stop(self):
        self.register()
        with patch.object(g,"DEADLINE",dt.datetime.now(dt.timezone.utc)):
            self.tick()
            self.assertEqual(self.fake.rows,{})
        self.tick()
        (self.root/"STOP").touch()
        self.tick()
        self.assertEqual(len(self.fake.deleted),2)
        self.tick()
        self.assertEqual(len(self.fake.rows),2)


if __name__ == "__main__":
    unittest.main()
