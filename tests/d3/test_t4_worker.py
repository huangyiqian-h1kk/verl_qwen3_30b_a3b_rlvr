"""Exercise the same-allocation trial/accept protocol without initializing Ray."""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from d3_mopd import checkpoint as ck, guardian, pbs, plan, t4_worker as worker
from d3_mopd.curriculum import digest
from d3_mopd.pbs import read, write


class Worker(unittest.TestCase):
    def fixture(self, r=1, qualified=False):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name).resolve()
        task = self.task = "r"+str(r)
        queue = "reserved" if r == 4 else "spot"
        self.r = r
        f = self.folder = root / "pairs" / task / "pair" / queue
        self.run = root / "runs" / task
        self.recipe = dict(arm=task, responses=r, rollouts=200)
        self.binding = dict(identity=digest(self.recipe), responses=r)
        self.token = dict(id="123.pbs1", generation="gen", registration="reg")
        owner = self.owner = dict(**self.token, queue=queue, folder=str(f), task=task, **pbs.stamp())
        payload = str(Path.cwd() / "d3_mopd/payload.sh")
        spec = dict(root=str(root), task=task, nodes=2, release=str(Path.cwd()), queues=[queue],
                    hours=24, payload=payload, payload_sha=pbs.sha(payload))
        job = dict(queue=queue, folder=str(f), challenge=True, qualified=qualified)
        self.request = dict(spec=spec, job=job, registration="reg")
        write(f/"request.json", self.request)
        write(f/"hosts", "node1\nnode2\n")
        write(f/"submitted.json", dict(id="123.pbs1"))
        write(f/"storage_start.json", dict(used=3))
        write(f/"owner.json", owner)
        write(f.parent/"owner.json", owner)
        write(root/"assets.json", dict(identity="1004bfef3dc2916ac57860bb92a3f5114cac88795ddbb39f852717cf739228a6"))
        write(self.run/"recipe.json", self.recipe)
        write(root/"guardian/adoptions"/(task+".json"), self.binding)
        self.source = self.run/"checkpoints"/"original"
        ck.begin(self.run, self.source, **self.binding)
        self.orig = self.seal(self.source, 5)
        self.env = dict(D3_ATTEMPT=str(f), D3_ROOT=str(root), D3_TASK=task, D3_ASSETS=str(root),
                        D3_RELEASE=str(Path.cwd()), D3_GENERATION="gen", D3_QUEUE=queue,
                        PBS_JOBID="123.pbs1", PBS_LOCALDIR=str(root/"scratch"), PBS_QUEUE=pbs.QUEUES[queue])
        self.state = dict(spec=spec, registration="reg", jobs={queue:dict(job,id="123.pbs1")},
                          pair=str(f.parent), status="OPEN")

    def seal(self, save, n):
        i = n-1
        write(save/ck._native(i)/"shard", "weights")
        write(save/ck._sampler(i), "sampler")
        write(save/ck.TRACKER, str(i))
        meta = dict(sampler_recipe=digest(self.binding),sampler_history=digest(list(range(n))))
        with patch.object(ck,"_check_native"), patch.object(ck,"_check_sampler",return_value=meta):
            return ck.seal(save.parent.parent, save, i, **self.binding)

    def execute(self, argv, *, env, pass_fds):
        f = self.folder
        if env["D3_ATTEMPT"] == str(f):
            self.assertTrue(pbs.active(guardian.writer(self.root, self.task)))
            self.assertEqual(len(pass_fds),1)
            self.assertEqual(env["PBS_LOCALDIR"].endswith("/d3tmp"), (f/"trial").exists())
            return subprocess.CompletedProcess(argv,0)
        self.assertFalse(pass_fds)
        t = f/"trial"
        self.assertEqual(Path(env["D3_ATTEMPT"]),t)
        self.assertEqual(read(t/"storage_start.json"),dict(used=3))
        write(f/"storage.json",dict(used=4))
        self.assertEqual(read(t/"storage.json"),dict(used=4))
        with patch.dict(os.environ,env), patch.object(plan,"recipe",return_value=self.recipe):
            plan.create()
        cfg = read(t/"plan.json")
        i, n = cfg["start"], cfg["limit"]
        self.assertEqual((i,n,cfg["layout"],cfg["run"]),(5,6,"T4",str(t/"shadow")))
        write(t/"resume.json",dict(status="PASS",checkpoint=cfg["checkpoint_identity"],
              first_rollout=n,completed_rollouts=i,optimizer_updates=i*self.r))
        for j in range(self.r):
            for k in range(8):
                write(t/"optimizer"/f"{i:04d}-{j}-{k}.json",
                      dict(step=j,size=2048,rank=k,rollout=i,grad_norm=1.0))
        for v in (1,2):
            pbs.event(t/"runtime.jsonl","SYNCHRONIZED",completed=i+v-1,versions=[v]*4)
        new = self.seal(Path(cfg["save"]),n)
        write(t/f"rollout_{n:04d}.json",dict(rollout=n,saved=True))
        write(t/"result.json",dict(cfg,status="PASS",start_rollout=i,completed_rollouts=n,
              optimizer_updates=n*self.r,checkpoint_identity=new["checkpoint_identity"],synchronized=True))
        write(t/"ray_finished","0\n")
        return subprocess.CompletedProcess(argv,0)

    def grant(self, _):
        trial = read(self.folder/"trial_pass.json")
        proof = ck.recover(self.run,**self.binding)
        handoff = dict(**self.token,status="PASS",task=self.task,folder=str(self.folder),
                       identity=self.binding["identity"], resume=proof["next_rollout_id"],
                       checkpoint_identity=proof["checkpoint_identity"], direct=not trial,
                       qualification=trial["checkpoint_identity"] if trial else "previous")
        self.state["handoff"] = handoff
        write(guardian.task_file(self.root,self.task), self.state)
        write(self.folder/"handoff.json",handoff)

    def run_job(self, decision, execute=None):
        with patch.dict(os.environ,self.env), patch.object(worker.time,"sleep",side_effect=decision), \
                patch.object(worker.subprocess,"run",side_effect=execute or self.execute):
            return worker.main()

    def test_trial_then_canonical_after_advance(self):
        for r in (1,4):
            with self.subTest(r=r):
                self.fixture(r)
                def grant(_):
                    self.new = self.seal(self.source,10)
                    self.grant(None)
                self.assertEqual(self.run_job(grant),0)
                self.assertEqual(self.new,ck.recover(self.run,**self.binding))
                receipt = worker.verify(self.folder)
                self.assertEqual(receipt["parent"],self.orig["checkpoint_identity"])
                self.assertEqual(receipt["completed_rollouts"],6)
                self.assertEqual(receipt["optimizer_updates"],6*r)
                self.assertFalse(pbs.active(guardian.writer(self.root,self.task)))
                self.assertEqual(read(self.folder/"accepted.json")["generation"],"gen")
                events = [json.loads(line)["event"] for line in (self.folder/"commands.jsonl").read_text().splitlines()]
                self.assertEqual(events,["T4_START","T4_END"]*2)
                (self.folder/"trial/optimizer/0005-0-7.json").unlink()
                with self.assertRaisesRegex(pbs.Unknown,"optimizer updates"):
                    worker.verify(self.folder)

    def test_direct_and_explicit_requalification(self):
        for again in (False,True):
            with self.subTest(again=again):
                self.fixture(4,qualified=True)
                def decide(_):
                    waiting = read(self.folder/"waiting.json")
                    if waiting["direct"] and again:
                        write(self.folder/"qualify.json",{})
                    else:
                        self.grant(None)
                self.assertEqual(self.run_job(decide),0)
                self.assertEqual((self.folder/"trial_pass.json").exists(),again)

    def test_stale_grant_and_wrong_registration(self):
        self.fixture(qualified=True)
        write(self.folder/"handoff.json",dict(self.token,status="PASS",generation="old"))
        with self.assertRaisesRegex(pbs.Unknown,"stale T4 grant"):
            self.run_job(self.grant)
        self.state["registration"]="old"
        self.grant(None)
        with self.assertRaisesRegex(pbs.Unknown,"ownership changed"):
            self.run_job(self.grant)
        self.assertFalse((self.folder/"accepted.json").exists())

    def test_abort_before_direct_and_late_walltime(self):
        self.fixture(qualified=True)
        def abort(_):
            write(self.folder/"abort.json",{})
        self.assertEqual(self.run_job(abort),65)
        self.assertTrue((self.folder/"skipped.json").exists())
        self.fixture(qualified=True)
        with patch.object(worker,"now",return_value=pbs.now()+timedelta(hours=24)):
            self.assertEqual(self.run_job(self.grant),65)
        self.assertFalse((self.folder/"commands.jsonl").exists())

    def test_changed_resume_point(self):
        self.fixture(qualified=True)
        self.grant(None)
        self.seal(self.source,6)
        with self.assertRaisesRegex(pbs.Unknown,"resume point changed"):
            self.run_job(self.grant)
        self.assertFalse((self.folder/"accepted.json").exists())

    def test_failed_trial_never_grants(self):
        self.fixture()
        with self.assertRaisesRegex(pbs.Unknown,"trial failed"):
            self.run_job(self.grant,lambda argv,**k:subprocess.CompletedProcess(argv,1))
        self.assertFalse((self.folder/"trial_pass.json").exists())
        self.assertFalse((self.folder/"accepted.json").exists())
        self.assertEqual(self.orig,ck.recover(self.run,**self.binding))

    def test_changed_sync_or_receipt(self):
        self.fixture()
        self.run_job(self.grant)
        receipt = worker.verify(self.folder)
        write(self.folder/"trial_pass.json",dict(receipt,parent="stale"))
        with self.assertRaisesRegex(pbs.Unknown,"unverified"):
            worker.verify(self.folder)
        pbs.event(self.folder/"trial/runtime.jsonl","SYNCHRONIZED",completed=6,versions=[2,2])
        with self.assertRaisesRegex(pbs.Unknown,"synchronization"):
            worker.verify(self.folder)
