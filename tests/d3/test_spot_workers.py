"""Exercise formal SPOT siblings without changing old Reserved tickets."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from d3_mopd import pbs, plan, t4_worker
from d3_mopd.pbs import read, write

try:
    from . import test_t4_worker
except ImportError:
    import test_t4_worker


class SpotWorkers(unittest.TestCase):
    fixture = test_t4_worker.Worker.fixture
    seal = test_t4_worker.Worker.seal
    execute = test_t4_worker.Worker.execute
    grant = test_t4_worker.Worker.grant
    run_job = test_t4_worker.Worker.run_job

    def setup_spot(self, r=4, nodes=2):
        self.fixture(r)
        self.release = self.root / "releases" / ("a"*40)
        write(self.release/"RELEASE_SHA", self.release.name)
        self.policy = self.root/"guardian/prefer_t4.json"
        write(self.policy, dict(formal_spot=True, release=self.release.name,
                                registrations={self.task: self.token["registration"]}))
        base = self.state["spec"]
        base.update(nodes=nodes, queues=["reserved"], python="/usr/bin/python3",
                    reserve_bytes=2500000000000, release=str(self.release.parent/("b"*40)))
        self.spot = dict(base, queues=["reserved", "spot"], formal_spot=True, hours=12,
                         release=str(self.release))
        job = self.request["job"]
        job.update(queue="spot", name="0390_d3_"+self.task+"_s", challenge=nodes==2, spot_spec=self.spot)
        self.request["spec"] = self.spot
        self.state["jobs"] = {"spot":dict(job, id=self.token["id"])}
        self.owner["queue"] = "spot"
        write(self.folder/"request.json",self.request)
        write(self.folder/"owner.json", self.owner)
        write(self.folder.parent/"owner.json", self.owner)
        self.env.update(PBS_QUEUE="rt_HF", D3_QUEUE="spot", D3_RELEASE=str(self.release))

    def test_render_and_legacy_r4(self):
        self.setup_spot()
        job = self.request["job"]
        script = pbs.render(self.spot, job)
        self.assertIn("#PBS -q rt_HF\n",script)
        self.assertIn("#PBS -l walltime=12:00:00",script)
        self.assertNotIn("RTYPE=",script)
        legacy = self.state["spec"]
        self.assertIs(pbs.effective_spec(self.state,{"queue":"reserved"}),legacy)
        self.assertTrue(pbs.queue_allowed(legacy,"reserved"))
        for bad in (legacy, dict(self.spot,formal_spot=False), dict(self.spot,queues=["spot"])):
            with self.assertRaisesRegex(pbs.Unknown,"queue forbidden"):
                pbs.render(bad,job)

    def test_override_rejects_wrong_sibling(self):
        self.setup_spot()
        job = self.state["jobs"]["spot"]
        self.assertEqual(pbs.effective_spec(self.state,job),self.spot)
        for k,value in (("task","r1"), ("root","other"), ("nodes",1), ("hours",25),
                        ("hours",True), ("hours",0), ("reserve_bytes",0), ("python","other"),
                        ("release",str(self.root / self.release.name)), ("formal_spot",False)):
            with self.subTest(field=k,value=value), self.assertRaises(pbs.Unknown):
                pbs.effective_spec(self.state,dict(job,spot_spec=dict(self.spot,**{k:value})))
        with self.assertRaises(pbs.Unknown):
            pbs.effective_spec(self.state,dict(job,queue="reserved"))
        write(self.release/"RELEASE_SHA","wrong")
        with self.assertRaises(pbs.Unknown):
            pbs.effective_spec(self.state,job)

    def test_t4_trial_and_formal_handoff_both_arms(self):
        for r in (1,4):
            with self.subTest(r=r):
                self.setup_spot(r)
                with patch.object(Path,"cwd",return_value=self.release):
                    self.assertEqual(self.run_job(self.grant),0)
                self.assertEqual(t4_worker.verify(self.folder)["completed_rollouts"],6)
                self.assertEqual(read(self.folder/"accepted.json")["status"],"PASS")
                self.assertEqual(read(self.folder/"trial/plan.json")["queue"],"spot")

    def test_t1_plan_bound_to_live_policy_before_checkpoint_begin(self):
        for r in (1,4):
            self.setup_spot(r,nodes=1)
            cfg = read(self.policy)
            with patch.dict(os.environ,self.env), patch.object(plan,"recipe",return_value=self.recipe):
                for bad in ({},dict(cfg,formal_spot=False),dict(cfg,registrations={self.task:"other"}),
                            dict(cfg,release="wrong")):
                    write(self.policy,bad)
                    with self.assertRaisesRegex(pbs.Unknown,"policy"):
                        plan.create()
                    self.assertFalse((self.folder/"plan.json").exists())
                    self.assertFalse((self.run/"checkpoints"/"gen").exists())
                write(self.policy,cfg)
                plan.create()
                data=read(self.folder/"plan.json")
                self.assertEqual((data["queue"],data["layout"],data["start"],data["hours"]),
                                 ("spot","T1",5,12))
                self.assertEqual(data["identity"],self.binding["identity"])
