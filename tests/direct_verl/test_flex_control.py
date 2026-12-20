"""Stateful, CPU-only PBS race tests based on the deployed guardian protocol."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import tempfile

from d3_mopd import pbs
from d3_mopd.pbs import read, write, sha, stamp
from direct_verl import control, flex, campaign
from direct_verl.control_worker import RELEASE


class Scheduler(pbs.PBS):
    def __init__(self, root):
        super().__init__(root/"log")
        self.rows = {}
        self.submitted = []
        self.cancelled = []
        self.lost = False
        self.cancellation_race = False
        self.scarce = False

    def storage(self):
        return dict(headroom=1 if self.scarce else 10**13)

    def ready(self,q):
        return q=="reserved"

    def live(self,history=False,jid=None):
        return {i:r for i,r in self.rows.items() if i==jid or not jid}

    def command(self,args,timeout=None):
        cmd,a=args
        if cmd=="qdel":
            assert self.rows[a]["job_state"]=="Q"
            self.cancelled.append(a)
            self.rows[a].update(job_state="F",Exit_status=271)
            return ""
        assert cmd=="qsub"
        self.submitted.append(a)
        jobid=f"{3000000+len(self.submitted)}.pbs1"
        data=read(Path(a).parent/"slot.json")
        self.rows[jobid]=dict(job_state="Q",Job_Owner=pbs.ACCOUNT+"@login1",
            Job_Name=data["job_name"],queue=pbs.QUEUES[data["queue"]],Submit_arguments=a,
            Resource_List=dict(nodect=data["nodes"],walltime="24:00:00"))
        if self.lost:
            self.lost=False
            raise pbs.Unknown("response lost")
        return jobid


class FlexTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base=Path(temp.name).resolve()
        self.root=base/"a"
        self.runtime=Mock()
        self.runtime.latest.return_value=0
        self.p=Scheduler(self.root)
        self.layouts={1,2}
        for mock in (patch.object(flex.calibration,"eligible",side_effect=lambda _:self.layouts),
                     patch.object(flex.calibration,"validate_training")):
            mock.start()
            self.addCleanup(mock.stop)
        plan=dict(identity="test",arm="a",root=str(self.root),release=str(RELEASE),
                  schema="direct-verl-flex-r1-v2",python=sys.executable,reserve_bytes=2400*10**9,
                  peer_root=str(base/"peer"),probe_root=str(base/"probe"),
                  a_root=str(self.root),b_root=str(base/"b"),single_probe_root=str(base/"single_probe"))
        write(self.root/"plan.json",plan)
        self.g=control.Guardian(self.root,self.p,self.runtime)
        self.g.peer.mkdir(parents=True)
        (self.g.peer/"controller.lock").touch()

    def tick(self):
        summary=self.g.tick()
        self.assertNotIn("error",summary,summary)
        return self.g.load()

    def boot(self,n):
        j=self.g.load()["slots"][str(n)]
        self.p.rows[j["id"]]["job_state"]="R"
        write(Path(j["folder"])/"standby.json",dict(id=j["id"],slot_sha=j["slot_sha"],**stamp()))
        return j

    def finish(self,step,handoff=False):
        j=self.g.load()["job"]
        f=Path(j["folder"])
        self.p.rows[j["id"]].update(job_state="F",Exit_status=0)
        write(f/"owner.json",dict(id=j["id"],request_sha=j["request_sha"]))
        result=dict(status="PASS",identity="test",step=step)
        if handoff:
            result["handoff_to_nodes"]=2
        write(f/"result.json",result)
        write(f/"outcome.json",dict(rc=0,signals=[],id=j["id"],result_sha=sha(f/"result.json")))
        self.runtime.latest.return_value=step

    def test_queue_even_if_account_already_has_three_plus_nodes(self):
        for i in range(7):
            self.p.rows[str(i)]=dict(Job_Name="unrelated",queue=pbs.QUEUES["reserved"],
                                     Resource_List=dict(nodect=2),job_state="R" if i%2 else "Q")
        s=self.tick()
        self.assertEqual([read(Path(p).parent/"slot.json")["nodes"] for p in self.p.submitted],[1,2])
        self.assertEqual(len(s["slots"]),2)
        self.assertNotIn("job",s)
        for _ in range(3):
            self.tick()
        self.assertEqual(len(self.p.submitted),2)

    def test_single_uses_gpu_while_dual_is_queued(self):
        self.tick()
        one=self.boot(1)
        state=self.tick()
        self.assertEqual(state["job"]["id"],one["id"])
        self.assertEqual(state["slots"]["2"]["pbs"],"Q")
        self.assertEqual(self.g.request(state)["nodes"],1)
        self.assertFalse(self.p.cancelled)
        self.assertFalse((Path(one["folder"])/"handoff.json").exists())

    def test_dual_starts_first_revoke_only_unclaimed_single(self):
        one=self.tick()["slots"]["1"]
        two=self.boot(2)
        state=self.tick()
        self.assertEqual(state["job"]["id"],two["id"])
        self.assertEqual(self.p.cancelled,[one["id"]])
        self.assertEqual(self.tick()["slots"],{})
        self.assertEqual(len(self.p.submitted),2)

    def test_dual_pbs_running_before_worker_boot_preserves_single(self):
        s=self.tick()
        self.p.rows[s["slots"]["2"]["id"]]["job_state"]="R"
        self.assertEqual(len(self.tick()["slots"]),2)
        self.assertFalse(self.p.cancelled)

    def test_simultaneous_boot_one_grant_with_no_qdel_running(self):
        self.tick()
        one=self.boot(1)
        two=self.boot(2)
        state=self.tick()
        self.assertEqual(state["job"]["id"],two["id"])
        f=Path(one["folder"])
        self.assertFalse((f/"request.json").exists())
        self.assertTrue((f/"revoked.json").exists())
        self.assertFalse(self.p.cancelled)

    def test_single_then_joint_resume_checkpoint4(self):
        self.tick()
        self.boot(1)
        self.tick()
        two=self.boot(2)
        self.assertEqual(self.tick()["job"]["nodes"],1)
        self.finish(4)
        with pbs.lock(self.root/"writer.lock"):
            self.assertIn("error",self.g.tick())
            self.assertFalse((Path(two["folder"])/"request.json").exists())
        state=self.tick()
        self.assertEqual(state["job"]["id"],two["id"])
        req=self.g.request(state)
        self.assertEqual((req["start"],req["limit"],req["nodes"]),(4,8,2))
        self.assertEqual(state["passed"]["qualify4"]["job"]["nodes"],1)
        self.assertFalse(self.p.cancelled)

    def test_queued_slot_uses_latest_checkpoint_and_handoff(self):
        self.tick()
        for step in (4,8):
            self.boot(1)
            self.tick()
            self.finish(step)
            self.tick()
        one=self.boot(1)
        self.tick()
        f=Path(one["folder"])
        self.assertFalse((f/"handoff.json").exists())
        two=self.boot(2)
        self.tick()
        self.assertEqual(read(f/"successor.json")["id"],two["id"])
        self.assertTrue((f/"handoff.json").exists())
        self.assertFalse((Path(two["folder"])/"request.json").exists())
        self.finish(10,handoff=True)
        state=self.tick()
        self.assertEqual(state["last_terminal"]["reason"],"HANDOFF")
        self.assertNotIn("train",state["passed"])
        req=self.g.request(state)
        self.assertEqual((req["start"],req["limit"],req["nodes"]),(10,200,2))
        self.finish(200)
        self.assertEqual(self.tick()["status"],"DONE")

    def test_unknown_submission_reconciled_without_duplicate(self):
        self.p.lost=True
        self.assertIn("error",self.g.tick())
        self.assertEqual(len(self.p.submitted),1)
        self.assertEqual(len(self.tick()["slots"]),2)
        self.assertEqual(len(self.p.submitted),2)
        self.assertEqual(len(set(self.p.submitted)),2)

    def test_single_passing_first_does_not_wait_for_second_probe(self):
        self.layouts={1}
        self.tick()
        self.boot(1)
        self.assertEqual(self.tick()["job"]["nodes"],1)
        self.assertEqual(len(self.p.submitted),1)
        self.layouts.add(2)
        self.assertIn("2",self.tick()["slots"])

    def test_no_submission_on_low_storage(self):
        self.p.scarce=True
        self.tick()
        self.assertFalse(self.p.submitted)

    def test_hard_failure_fences_successor(self):
        self.tick()
        one=self.boot(1)
        self.tick()
        two=self.boot(2)
        self.p.rows[one["id"]].update(job_state="F",Exit_status=1)
        state=self.tick()
        self.assertEqual(state["status"],"BLOCKED")
        self.assertTrue((Path(two["folder"])/"revoked.json").exists())
        self.assertFalse((Path(two["folder"])/"request.json").exists())

    def test_controller_uses_only_approved_calibration(self):
        with patch.object(flex.calibration,"choose",return_value=None), patch.object(campaign,"prepare") as pre:
            status,_=campaign.flex_cycle(self.root.parent,self.root/"events.jsonl")
            self.assertEqual(status,"DIAGNOSTICS")
            pre.assert_not_called()
