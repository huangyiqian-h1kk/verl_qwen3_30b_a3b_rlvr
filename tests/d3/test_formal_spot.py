"""In-place upgrade from live Reserved pairs to D3's two formal queues."""
import os
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from d3_mopd import guardian as g, handoff, pbs
try:
    from . import test_queue_isolation
except ImportError:
    import test_queue_isolation


class FormalSpot(TestCase):
    register = test_queue_isolation.QueueIsolation.register
    tick = test_queue_isolation.QueueIsolation.tick
    submissions = test_queue_isolation.QueueIsolation.submissions

    def setUp(self):
        test_queue_isolation.QueueIsolation.setUp(self)
        self.old, self.new = [self.root / (c*40) for c in ("a","b")]
        for rel in self.old,self.new:
            pbs.write(rel/"RELEASE_SHA",rel.name)
            (rel/"d3_mopd").mkdir()
            for fn in ("payload.sh","pbs.py","guardian.py"):
                shutil.copyfile(g.RELEASE/"d3_mopd"/fn,rel/"d3_mopd"/fn)
        self.policy=self.g.control/"prefer_t4.json"
        self.fake.user=Decimal("6123.0672")
        self.fake.headroom=2_830_000_000_000
        self.cfg=dict(pbs.read(self.policy),release=self.old.name,worker_release=self.old.name,
                      admission_mode="d3_formal_only",r1_reserved_only=True,storage_admission="per_job")
        pbs.write(self.policy,self.cfg)
        with patch.object(g,"RELEASE",self.old):
            for st in self.g.states():
                st["spec"]=handoff.spec_for(self.g,st["spec"]["task"],1)
                self.g.save(st)
            self.tick()
        self.original={jid:Path(row["Submit_arguments"]).read_bytes() for jid,row in self.fake.rows.items()}
        self.assertEqual(len(self.original),4)
        new_release=patch.object(g,"RELEASE",self.new)
        new_release.start()
        self.addCleanup(new_release.stop)
        self.cfg.update(release=self.new.name,formal_spot=True,spot_hours=18,r1_reserved_only=False)
        pbs.write(self.policy,self.cfg)

    def states(self):
        return [pbs.read(g.record(self.root,name,ch)) for name in g.FORMAL for ch in (False,True)]

    def test_four_routes_keep_all_reserved_tickets(self):
        self.tick()
        self.tick()
        self.assertEqual(len(self.fake.rows),8)
        self.assertFalse(self.fake.deleted)
        for jid,script in self.original.items():
            self.assertEqual(script,Path(self.fake.rows[jid]["Submit_arguments"]).read_bytes())
        for st in self.states():
            self.assertEqual(set(st["jobs"]),{"spot","reserved"})
            for q,j in st["jobs"].items():
                spec=pbs.effective_spec(st,j)
                self.assertEqual(Path(spec["release"]),self.new if q=="spot" else self.old)
                self.assertEqual(spec["hours"],18 if q=="spot" else 24)
                self.assertEqual(pbs.read(Path(j["folder"])/"request.json")["spec"],spec)
                self.assertEqual((Path(j["folder"])/"stage.pbs").read_text(),pbs.render(spec,j))
        self.assertEqual(g.account({},self.states())[1],1728)

    def test_no_overspend_when_short_or_invalid_policy(self):
        pbs.write(self.policy,dict(self.cfg,spot_hours=25))
        self.assertTrue(self.g.once()["errors"])
        pbs.write(self.policy,self.cfg)
        self.fake.user=Decimal("6272.01")
        self.tick()
        self.assertEqual(len(self.fake.rows),7)
        self.assertEqual(g.account({},self.states())[1],1440)
        self.fake.user=Decimal("6272")
        self.tick()
        self.assertEqual(len(self.fake.rows),8)

    def test_spot_boot_wins_and_revokes_only_its_reserved_sibling(self):
        self.tick()
        st=self.g.formal_state("r4")
        job=st["jobs"]["spot"]
        nf=self.root/"nodefile"
        nf.write_text("node1\n")
        def winner(root,folder,spec,token,lease):
            self.assertEqual(spec["hours"],18)
            self.assertEqual(handoff.owner_job(st)[0],token)
            pbs.write(folder/"heartbeat.json",token)
            self.fake.rows[job["id"]]["job_state"]="R"
            self.tick()
            self.assertEqual(self.fake.deleted,[st["jobs"]["reserved"]["id"]])
            return 0
        with patch.object(g,"run_payload",side_effect=winner), patch.dict(os.environ,
                PBS_QUEUE="rt_HF",PBS_JOBID=job["id"],PBS_JOBNAME=job["name"],PBS_NODEFILE=str(nf)):
            self.assertEqual(g.worker(self.root,Path(job["folder"])),0)

    def test_dual_reserved_grant_cleans_stale_sibling_and_recovers(self):
        self.tick()
        st=self.g.formal_state("r4")
        ch=handoff.bound_candidate(self.g,st)
        for j in st["jobs"].values():
            self.fake.rows[j["id"]].update(job_state="F",Exit_status=271,comment="terminated by root@login1")
        ch["qualified"]="prior"
        win=ch["jobs"]["reserved"]
        win["qualified"]=True
        self.g.save(ch)
        f=Path(win["folder"])
        owner=dict(queue="reserved",id=win["id"],task="r4",registration=ch["registration"],
                   folder=str(f),generation="trial",**pbs.stamp())
        for path in (f/"owner.json",f.parent/"owner.json",f/"heartbeat.json"):
            pbs.write(path,owner)
        pbs.write(f/"waiting.json",dict(owner,direct=True,status="WAITING"))
        self.fake.rows[win["id"]].update(job_state="R",Resource_List={"nodect":2})
        proof=dict(identity="r4",next_rollout_id=59,checkpoint_identity="c59")
        st["qualified"]="prior"
        self.g.save(st)
        with patch.object(handoff,"latest",return_value=proof):
            with pbs.lock(g.lane_for(self.root,ch)):
                self.tick()
                adopted=self.g.formal_state("r4")
                self.assertEqual(adopted["handoff"]["id"],win["id"])
                self.assertFalse(self.g.routes(adopted))
            self.fake.rows[win["id"]].update(job_state="F",Exit_status=271,comment="terminated by root@login1")
            self.tick()
            self.assertEqual(self.fake.deleted,[ch["jobs"]["spot"]["id"]])
            self.tick()
            self.assertEqual(self.g.formal_state("r4")["spec"]["nodes"],1)

    def test_external_spot_retry_keeps_existing_reserved_sibling(self):
        self.tick()
        old=self.g.formal_state("r1")
        j=old["jobs"]["spot"]
        self.fake.rows[j["id"]].update(job_state="F",Exit_status=271,comment="terminated by root@login1")
        self.tick()
        st=self.g.formal_state("r1")
        self.assertEqual(set(st["jobs"]),{"reserved"})
        st.pop("next_after")
        self.g.save(st)
        self.tick()
        new=self.g.formal_state("r1")
        self.assertEqual(new["jobs"]["reserved"]["id"],old["jobs"]["reserved"]["id"])
        self.assertNotEqual(new["jobs"]["spot"]["id"],j["id"])
        self.assertEqual(len(self.fake.rows),9)
