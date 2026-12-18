"""Offline exercise of the two active singles, trial admission and fenced cutover."""
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from d3_mopd import guardian as g, pbs, handoff as h, t4_worker
try:
    from . import test_guardian as fixture
except ImportError:
    import test_guardian as fixture


class Switch(unittest.TestCase):
    task = fixture.TestGuardian.task
    job = fixture.TestGuardian.job
    register = fixture.TestGuardian.register
    tick = fixture.TestGuardian.tick

    def setUp(self):
        fixture.TestGuardian.setUp(self)
        ids = [self.register(a)["registration"] for a in g.FORMAL]
        self.g = g.Guardian(self.root,self.fake,until_complete=ids)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.reg = self.g.registrations
        self.tick()
        r1=self.task("r1")
        self.fake.rows.pop(r1["jobs"].pop("reserved")["id"])
        self.g.save(r1)
        self.fake.rows["deleted"] = dict(job_state="F")
        self.single={}
        self.stub={}
        self.leases={}
        for a in g.FORMAL:
            self.single[a]=self.boot(self.task(a))
            self.stub[a]=dict(identity=a,next_rollout_id=7,checkpoint_identity=a+"_parent")
        self.stack.enter_context(patch.object(h,"latest",side_effect=lambda ctrl,name:self.stub[name]))
        self.stack.enter_context(patch.object(t4_worker,"verify",side_effect=lambda f:pbs.read(f/"trial_pass.json")))
        self.stack.enter_context(patch.object(h.t4_snapshot,"import_candidate",
               side_effect=lambda *args,identity,**kw:dict(identity=identity,next_rollout_id=8,checkpoint_identity="linked")))
        self.stack.enter_context(patch.object(h.t4_snapshot,"retire_snapshot",return_value=[6,7]))
        pbs.write(self.g.control/"prefer_t4.json",dict(registrations=self.reg,python=sys.executable,
                  mode="prefer_t4_v1",release=g.RELEASE.name,identities={a:a for a in self.reg}))
        self.tick()

    def boot(self,state,*,ready=False,direct=False):
        name=state["spec"]["task"]
        self.assertEqual(len(state["jobs"]),1)
        q,j=next(iter(state["jobs"].items()))
        f=Path(j["folder"])
        token=dict(task=name, registration=self.reg[name],queue=q,id=j["id"],folder=str(f),
                   generation="generation"+j["id"],**pbs.stamp())
        self.fake.rows[j["id"]].update(job_state="R",Resource_List={"nodect":state["spec"]["nodes"]})
        lease=ExitStack()
        self.stack.callback(lease.close)
        self.leases[j["id"]]=lease
        lease.enter_context(pbs.lock(g.lane_for(self.root,state)))
        for path in (f/"owner.json", f.parent/"owner.json", f/"heartbeat.json"):
            pbs.write(path,token)
        if ready:
            pbs.write(f/"waiting.json",dict(token,status="WAITING",direct=direct))
            if not direct:
                pbs.write(f/"trial_pass.json",dict(token,identity=name,start=7,completed_rollouts=8,
                          release=g.RELEASE.name,status="PASS",parent=name+"_parent",checkpoint_identity="private"))
        return f

    def dual(self,name):
        return pbs.read(g.record(self.root,name,True))

    def test_queue_caps_and_waiting(self):
        self.assertEqual(set(self.dual("r4")["jobs"]),{"reserved"})
        self.assertEqual(set(self.dual("r1")["jobs"]),{"spot"})
        for a in g.FORMAL:
            self.boot(self.dual(a))
        self.tick()
        self.assertEqual(len(self.fake.rows),5)
        self.assertFalse(self.fake.deleted)

    def test_no_cutover_before_checkpoint_and_validation(self):
        f=self.boot(self.dual("r1"),ready=True)
        pbs.write(self.single["r1"]/"rollout_0009.json",{})
        self.tick()
        self.stub["r1"]["next_rollout_id"]=10
        self.stub["r1"]["checkpoint_identity"]="ten"
        self.tick()
        self.assertFalse(self.fake.deleted)
        self.assertFalse((f/"handoff.json").exists())
        pbs.write(self.root/"runs/r1/validation/step_10.json",dict(step=10,identity="r1",arm="r1",
                  status="PASS",checkpoint_identity="ten",samples=1024,split="validation"))
        self.tick()
        self.complete("r1",f,10)

    def complete(self,a,f,step):
        jid=pbs.read(self.single[a]/"owner.json")["id"]
        self.assertEqual(self.fake.deleted,[jid])
        self.assertFalse((f/"handoff.json").exists())
        self.fake.rows[jid].update(Exit_status=271)
        self.leases[jid].close()
        self.tick()
        self.assertEqual(self.task(a)["spec"]["nodes"],2)
        self.assertEqual(pbs.read(f/"handoff.json")["resume"],step)
        self.assertEqual(self.dual(a)["status"],"ADOPTED")
        self.assertEqual(self.task(a)["registration"],self.reg[a])
        self.tick()
        self.assertEqual(self.fake.deleted,[jid])

    def test_verified_handoff_and_external_retry(self):
        f=self.boot(self.dual("r4"),ready=True)
        self.tick()
        self.complete("r4",f,8)
        jid=pbs.read(f/"owner.json")["id"]
        self.leases[jid].close()
        self.fake.rows[jid].update(job_state="F",Exit_status=271,comment="terminated by root@login3")
        self.tick()
        self.assertEqual(self.task("r4")["status"],"READY")
        ch=self.dual("r4")
        self.assertEqual(ch["qualified"],"private")
        self.assertNotIn("spot",ch["spec"]["queues"])
        ch.pop("next_after")
        self.g.save(ch)
        self.tick()
        f2=self.boot(self.dual("r4"),ready=True,direct=True)
        self.tick()
        self.assertTrue(pbs.read(f2/"handoff.json")["direct"])

    def test_worker_progress_and_stale_candidate(self):
        f=self.boot(self.dual("r4"),ready=True)
        pbs.write(self.single["r4"]/"optimizer/0008-0-1.json",{})
        self.tick()
        self.assertFalse(self.fake.deleted)
        (self.single["r4"]/"optimizer/0008-0-1.json").unlink()
        (f/"waiting.json").unlink()
        self.tick()
        self.assertFalse(self.fake.deleted)

    def test_failed_trial_does_not_touch_formal(self):
        f=self.boot(self.dual("r1"))
        jid=pbs.read(f/"owner.json")["id"]
        self.leases[jid].close()
        self.fake.rows[jid].update(job_state="F",Exit_status=1)
        self.tick()
        self.assertEqual(self.dual("r1")["status"],"BLOCKED")
        self.assertEqual(self.task("r1")["status"],"OPEN")
        self.assertFalse(self.fake.deleted)

    def test_cancel_refuses_replaced_identity(self):
        f=self.boot(self.dual("r4"),ready=True)
        token=pbs.read(f/"owner.json")
        pbs.write(f/"owner.json",dict(token,registration="other"))
        self.assertIn("handoff",self.g.once()["errors"])
        self.assertFalse(self.fake.deleted)


    def test_candidate_lost_during_qdel_preserves_future_fallback(self):
        f=self.boot(self.dual("r4"),ready=True)
        old=pbs.read(self.single["r4"]/"owner.json")["id"]
        cid=pbs.read(f/"owner.json")["id"]
        self.tick()
        self.fake.rows[old].update(job_state="E")
        self.fake.rows[cid].update(job_state="F",Exit_status=271,comment="terminated by root@login1")
        self.leases[cid].close()
        self.tick()
        self.fake.rows[old].update(job_state="F",Exit_status=271,comment="terminated by aci18769hm@login2")
        self.leases[old].close()
        self.tick()
        self.assertEqual(self.task("r4")["last_terminal"]["result"],"T4_RETIRE")
        self.assertEqual(self.task("r4")["status"],"OPEN")
        self.assertEqual(set(self.task("r4")["jobs"]),{"reserved"})
        self.assertNotEqual(self.job("reserved","r4")["id"],old)

