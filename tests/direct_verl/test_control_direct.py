"""No scheduler, SSH, MPI, GPU, or training process is launched by this suite."""
import datetime as dt
import os
from pathlib import Path
from decimal import Decimal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from d3_mopd import pbs
from d3_mopd.pbs import read, sha, stamp, write
from direct_verl import control as c, control_worker as w
from direct_verl.control_supervisor import Supervisor
from d4_mopd.job_exit_v2 import EXIT_SCHEMA, RAY_DRIVER_SIGTERM


class PBS(pbs.PBS):
    ready_now = True
    ambiguous = False
    reject = False
    headroom = 10**13

    def __init__(self, root):
        super().__init__(root / "audit.jsonl")
        self.jobs = {}
        self.calls = []

    def ready(self, queue):
        return self.ready_now and queue in self.enabled

    enabled = ("reserved",)
    spent = Decimal("350")
    group = Decimal("12000")

    def points(self):
        return self.spent, self.group

    def live(self, history=False, jid=None):
        return {i: j for i, j in self.jobs.items() if not jid or jid == i}

    def storage(self):
        return dict(headroom=self.headroom)

    def command(self, args, timeout=None):
        assert args[0] == "qsub"
        self.calls.append(args)
        if self.reject:
            raise pbs.Rejected("queue disabled")
        jobid = str(100 + len(self.calls)) + ".pbs1"
        req = read(Path(args[1]).parent / "request.json")
        self.jobs[jobid] = dict(Job_Owner=pbs.ACCOUNT + "@login2", queue=pbs.QUEUES[req["queue"]],
                                Submit_arguments=args[1], Job_Name=req["job_name"],
                                Resource_List=dict(nodect=req["nodes"], walltime=f'{req["hours"]:02}:00:00'), job_state="Q")
        if self.ambiguous:
            raise pbs.Unknown("qsub timeout")
        return jobid


class ControllerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "space root"
        self.peer = self.root.parent / "peer" / "guardian"
        self.peer.mkdir(parents=True)
        (self.peer / "controller.lock").touch()
        self.probe_root = self.root.parent / "probe"
        self.b_root = self.root.parent / "b"
        self.base_plan = dict(release=str(w.RELEASE), python=sys.executable,
                              reserve_bytes=2400 * 10**9, peer_root=str(self.peer.parent),
                              a_root=str(self.root), probe_root=str(self.probe_root), b_root=str(self.b_root),
                              manifest_sha="dataset")
        self.probe_plan = dict(self.base_plan, arm="probe", root=str(self.probe_root), identity="probe",
                               reserve_bytes=150 * 10**9, tau=None, probe_result_sha=None)
        write(self.probe_root / "plan.json", self.probe_plan)
        self.probe_client = PBS(self.probe_root)
        self.probe_runtime = Mock()
        self.probe_runtime.latest.return_value = 0
        self.probe = c.Guardian(self.probe_root, self.probe_client, self.probe_runtime)
        self.assertEqual(self.probe.tick()["status"], "OPEN")
        self.diagnostic = self.probe.load()["job"]
        self.dfolder = Path(self.diagnostic["folder"])
        jid = self.diagnostic["id"]
        self.drow = self.probe_client.jobs[jid]
        self.drow.update(job_state="F", Exit_status=0)
        write(self.dfolder / "owner.json", dict(id=jid, request_sha=self.diagnostic["request_sha"]))
        write(self.dfolder / "result.json", dict(identity="probe", step=2, status="PASS", tau=1e-5))
        write(self.dfolder / "outcome.json", dict(id=jid, rc=0, signals=[],
                                                 result_sha=sha(self.dfolder / "result.json")))
        self.assertEqual(self.probe.tick()["status"], "DONE")
        self.plan = dict(self.base_plan, root=str(self.root), arm="a", identity="experiment",
                         **c.probe_binding(self.probe_root))
        write(self.root / "plan.json", self.plan)
        self.pbs = PBS(self.root)
        self.runtime = Mock()
        self.runtime.latest.return_value = 0
        self.g = c.Guardian(self.root, self.pbs, self.runtime)

    def submit(self):
        summary = self.g.tick()
        self.assertEqual(summary.get("status"), "OPEN", summary)
        job = self.g.load()["job"]
        self.folder = Path(job["folder"])
        self.jid = job["id"]
        self.row = self.pbs.jobs[self.jid]
        self.req = self.g.request(self.g.load())
        return self.req

    def completion(self, step):
        job = self.g.load()["job"]
        self.row.update(job_state="F", Exit_status=0)
        write(self.folder / "owner.json", dict(id=self.jid, request_sha=job["request_sha"]))
        write(self.folder / "result.json", dict(identity="experiment", step=step, status="PASS"))
        write(self.folder / "outcome.json", dict(id=self.jid, rc=0, signals=[],
                                               result_sha=sha(self.folder / "result.json")))
        self.runtime.latest.return_value = step

    def clear_backoff(self):
        state = self.g.load()
        state.pop("retry_after")
        self.g.save(state)

    def test_full_lineage_three_distinct_allocations(self):
        for stage, first, last in (("qualify4", 0, 4), ("qualify8", 4, 8), ("train", 8, 200)):
            req = self.submit()
            self.assertEqual((req["stage"], req["start"], req["limit"]), (stage, first, last))
            self.assertEqual(req["identity"], self.plan["identity"])
            script = self.folder / "stage.pbs"
            subprocess.run(["bash", "-n", str(script)], check=True)
            for directive in ("#PBS -N 0390_di_a1", "#PBS -q R9920261000", "#PBS -P gcg51557",
                              "#PBS -l select=2", "#PBS -l walltime=24:00:00",
                              "#PBS -v RTYPE=rt_HF", "module load gcc/13.2.0 hpcx/2.20"):
                self.assertIn(directive, script.read_text())
            self.completion(last)
            self.g.tick()
            self.runtime.verify_pass.assert_called_with(req)
            self.g = c.Guardian(self.root, self.pbs, self.runtime)
        self.assertEqual(self.g.tick()["status"], "DONE")
        self.assertEqual(len(self.pbs.calls), 3)
        self.assertEqual(len({a[1] for a in self.pbs.calls}), 3)

    def test_admission_all_account_and_peers(self):
        self.pbs.ready_now = False
        self.assertEqual(self.g.tick()["admission"]["reason"], "queues_unavailable")
        self.pbs.ready_now = True
        with pbs.lock(self.peer / "controller.lock"):
            self.assertEqual(self.g.tick()["admission"]["reason"], "shared_admission_lock_busy")
        for i, state in enumerate(["Q", "R", "H"]):
            self.pbs.jobs[str(i)] = dict(job_state=state, Resource_List=dict(nodect=1),
                                         Job_Name="other", queue=pbs.QUEUES["reserved"])
        self.pbs.headroom = 1
        adm = self.g.tick()["admission"]
        self.assertEqual((adm["reason"], adm["account_nodes"]), ("storage_reserve", {"reserved": 3, "spot": 0}))
        self.pbs.headroom = 10**13
        self.pbs.jobs["1"]["queue"] = "rt_HF"
        self.pbs.jobs["2"]["job_state"] = "F"
        other = self.peer / "tasks/r4.json"
        write(other, dict(jobs={"reserved": dict(folder="old")}, spec=dict(reserve_bytes=10**12)))
        self.assertEqual(self.g.tick()["admission"]["reason"], "peer_submission_unresolved")
        write(other, dict(jobs={"reserved": dict(folder="old", id="0")}, spec=dict(reserve_bytes=10**12)))
        self.pbs.headroom = 3 * 10**12
        self.assertEqual(self.g.tick()["admission"]["reason"], "storage_reserve")
        self.pbs.headroom = 4 * 10**12
        self.submit()
        self.assertEqual(len(self.pbs.calls), 1)

    def test_reconcile_timeout_and_no_duplicate(self):
        self.pbs.ambiguous = True
        self.assertIn("timeout", self.g.tick()["error"])
        self.g = c.Guardian(self.root, self.pbs, self.runtime)
        self.assertEqual(self.g.tick()["job_id"], "101.pbs1")
        self.pbs.jobs.clear()
        self.assertIn("unknown PBS job", self.g.tick()["error"])
        self.assertEqual(len(self.pbs.calls), 1)

    def test_refusal_proof_and_backoff(self):
        self.pbs.reject = True
        self.assertIn("queue disabled", self.g.tick()["error"])
        self.assertEqual(self.g.tick()["status"], "READY")
        self.assertEqual(self.g.tick()["admission"]["reason"], "retry_backoff")
        self.clear_backoff()
        self.pbs.reject = False
        self.submit()
        self.assertEqual(len(self.pbs.calls), 2)

    def test_confirmed_refusal_uses_another_available_queue(self):
        self.pbs.enabled = ("spot", "reserved")
        self.pbs.reject = True
        self.assertIn("queue disabled", self.g.tick()["error"])
        self.assertEqual(self.g.tick()["status"], "READY")
        self.assertEqual(self.g.load()["refused_queue"], "spot")
        self.clear_backoff()
        self.pbs.reject = False
        self.assertEqual(self.submit()["queue"], "reserved")
        self.completion(4)
        self.assertEqual(self.g.tick()["status"], "READY")
        self.assertEqual(self.submit()["queue"], "spot")
        self.completion(8)
        self.assertEqual(self.g.tick()["status"], "READY")
        self.assertIn("SPOT_TERMINAL", self.g.log.read_text())

    def test_no_intent_recovery_and_no_blind_resubmit(self):
        with patch.object(self.pbs, "submit", side_effect=OSError("before intent")):
            self.assertIn("before intent", self.g.tick()["error"])
        self.assertEqual(self.g.tick()["status"], "READY")
        self.clear_backoff()
        self.submit()
        self.assertEqual(len(self.pbs.calls), 1)

    def test_external_interruption_after_save_must_finish_same_stage(self):
        self.submit()
        self.row.update(job_state="F", Exit_status=-29, comment="exceeded resource walltime")
        self.runtime.latest.return_value = 4
        self.assertEqual(self.g.tick()["status"], "READY")
        self.clear_backoff()
        req = self.submit()
        self.assertEqual((req["stage"], req["start"], req["limit"]), ("qualify4", 4, 4))
        self.completion(4)
        self.assertEqual(self.g.tick()["stage"], "qualify8")

    def test_retained_boundary_receipt_is_bound_to_original_pass(self):
        self.submit()
        self.completion(4)
        self.assertEqual(self.g.tick()["stage"], "qualify8")
        write(self.folder / "result.json", {"status": "PASS", "step": 4})
        self.assertIn("damaged stage proof", self.g.tick()["error"])
        self.assertEqual(len(self.pbs.calls), 1)

    def test_no_writer_until_both_locks_clear(self):
        with pbs.lock(self.root / "writer.lock"):
            self.assertEqual(self.g.tick()["admission"]["reason"], "writer_lock_held")
            self.assertTrue(c.status(self.root)["locks"]["driver"])
        self.submit()
        self.completion(4)
        with pbs.lock(self.g.directory / "writer.lock"):
            self.assertIn("writer still active", self.g.tick()["error"])
            self.assertEqual(self.g.load()["status"], "OPEN")
        self.assertEqual(self.g.tick()["stage"], "qualify8")

    def test_reload_preserves_pending_final_validation(self):
        for step in (4, 8):
            self.submit()
            self.completion(step)
            self.g.tick()
        self.submit()
        self.runtime.latest.return_value = 200
        self.row.update(job_state="F", Exit_status=-29, comment="exceeded resource walltime")
        self.assertEqual(self.g.tick()["status"], "READY")
        self.clear_backoff()
        req = self.submit()
        self.assertEqual((req["start"], req["limit"]), (200, 200))
        self.completion(200)
        self.assertEqual(self.g.tick()["status"], "DONE")

    def test_reject_off_schedule_qualification_checkpoint(self):
        self.submit()
        self.completion(4)
        self.g.tick()
        self.submit()
        self.runtime.latest.return_value = 5
        self.row.update(job_state="F", Exit_status=-29, comment="exceeded resource walltime")
        self.assertEqual(self.g.tick()["status"], "BLOCKED")

    def test_walltime_with_verified_ray_sigterm(self):
        self.submit()
        self.completion(4)
        self.row.update(Exit_status=-29, comment="Job run at abc and exceeded resource walltime")
        write(self.folder / "result.json", dict(status="FAIL", identity="experiment", error="1",
              traceback="Traceback (most recent call last):\nCoreWorker.get_objects\n"
                        "check_status\nraise_sys_exit_with_custom_error_message\nSystemExit: 1",
              exit_details=dict(schema=EXIT_SCHEMA, type="SystemExit", code=1,
                                ray_terminate_msg=RAY_DRIVER_SIGTERM)))
        self.assertEqual(self.g.tick()["status"], "READY")
        self.assertIn("captured_ray_sigterm", self.g.load()["last_terminal"]["reason"])

    def test_real_failure_does_not_retry_on_walltime(self):
        self.submit()
        self.completion(4)
        self.row.update(Exit_status=-29, comment="exceeded resource walltime")
        write(self.folder / "result.json", dict(status="FAIL", identity="experiment", error="OOM"))
        self.assertEqual(self.g.tick()["status"], "BLOCKED")
        self.assertEqual(self.g.tick()["status"], "BLOCKED")
        self.assertEqual(len(self.pbs.calls), 1)

    def test_unbound_root_deletion_is_not_a_retry(self):
        self.submit()
        self.row.update(job_state="F", Exit_status=271, comment="terminated by user@login5")
        self.assertEqual(self.g.tick()["status"], "BLOCKED")

    def test_root_deletion_resumes_formal_checkpoint(self):
        for step in (4, 8):
            self.submit()
            self.completion(step)
            self.g.tick()
        self.submit()
        self.runtime.latest.return_value = 45
        self.row.update(job_state="F", Exit_status=271, comment="terminated by root@login5")
        self.assertEqual(self.g.tick()["status"], "READY")
        self.clear_backoff()
        req = self.submit()
        self.assertEqual((req["stage"], req["start"], req["limit"]), ("train", 45, 200))

    def test_invalid_qualification_proof_blocks_promotion(self):
        self.submit()
        self.completion(4)
        self.runtime.verify_pass.side_effect = RuntimeError("resume or synchronization missing")
        self.assertEqual(self.g.tick()["status"], "BLOCKED")
        self.assertIn("synchronization", self.g.load()["error"]["error"])
        self.assertEqual(self.g.load()["passed"], {})

    def test_tampered_receipt_blocks(self):
        self.submit()
        self.completion(4)
        write(self.folder / "result.json", dict(status="PASS", identity="experiment", step=4, changed=1))
        self.assertEqual(self.g.tick()["status"], "BLOCKED")

    def test_foreign_script_stale_controller_or_changed_plan(self):
        self.submit()
        self.row.update(Submit_arguments="/another/stage.pbs", job_state="F", Exit_status=0)
        self.assertIn("PBS absolute script mismatch", self.g.tick()["error"])
        (self.folder / "request.json").write_text("{}")
        self.assertIn("unbound PBS attempt", self.g.tick()["error"])
        write(self.root / "plan.json", dict(self.plan, identity="other"))
        other = c.Guardian(self.root, self.pbs, self.runtime)
        self.assertIn("conflicts", other.tick()["error"])
        self.assertEqual(len(self.pbs.calls), 1)

    def test_worker_and_writer_lock(self):
        self.submit()
        nodes = self.root / "nodes"
        nodes.write_text("n1\nn1\nn2\nn2\n")
        env = dict(PBS_JOBID=self.jid, PBS_JOBNAME=self.req["job_name"], PBS_QUEUE=pbs.QUEUES["reserved"], PBS_NODEFILE=str(nodes))
        with patch.dict(os.environ, env), patch.object(w.pbs.PBS, "storage", return_value=self.pbs.storage()), \
                patch.object(w.subprocess, "Popen") as launch:
            with pbs.lock(self.g.directory / "writer.lock"):
                with self.assertRaises(BlockingIOError):
                    w.worker(self.g, self.folder)
            launch.return_value.poll.return_value = 0
            launch.return_value.returncode = 0
            self.assertEqual(w.worker(self.g, self.folder), 0)
            self.assertEqual((self.folder / "hosts").read_text(), "n1\nn2\n")
            argv = launch.call_args.args[0]
            self.assertEqual(argv[:3], ["mpirun", "-np", "2"])
            self.assertEqual(argv[-1], str(self.folder / "request.json"))
            with self.assertRaisesRegex(pbs.Unknown, "fenced"):
                w.worker(self.g, self.folder)
            self.assertEqual(launch.call_count, 1)

    def test_save_storage_must_be_fresh(self):
        write(self.root / "storage_start.json", dict(headroom=500 * 10**9, **stamp()))
        c.require_save_headroom(self.root)
        write(self.root / "storage.json", dict(headroom=499 * 10**9, **stamp()))
        with self.assertRaises(pbs.Unknown):
            c.require_save_headroom(self.root)
        old = (pbs.now() - dt.timedelta(seconds=181)).isoformat()
        write(self.root / "storage.json", dict(headroom=10**13, utc=old))
        with self.assertRaises(pbs.Unknown):
            c.require_save_headroom(self.root)

    def test_supervisor_held_lock_stale_heartbeat_or_stopped(self):
        watcher = Supervisor(self.g)
        with patch.object(watcher, "launch", return_value=True) as launch:
            watcher.tick()
            launch.assert_called_once()
            launch.reset_mock()
            write(self.g.directory / "heartbeat.json", dict(plan_sha=self.g.plan_sha, **w.process()))
            watcher.tick()
            launch.assert_not_called()
            beat = dict(plan_sha=self.g.plan_sha, **w.process())
            beat["utc"] = (pbs.now() - dt.timedelta(seconds=181)).isoformat()
            write(self.g.directory / "heartbeat.json", beat)
            with pbs.lock(self.g.directory / "run.lock"):
                self.assertFalse(watcher.tick()["guardian"]["recoverable"])
            launch.assert_not_called()
            watcher.tick()
            launch.assert_called_once()
            launch.reset_mock()
            (self.root / "STOP").touch()
            self.assertTrue(watcher.tick()["stopped"])
            self.assertTrue(self.g.tick()["stopped"])
            launch.assert_not_called()
            self.assertEqual(self.pbs.calls, [])



    def test_campaign_stop_fences_all_arms_and_supervisors(self):
        (self.root.parent / "STOP").touch()
        for guardian in [self.g, self.probe]:
            self.assertTrue(c.status(guardian.root)["stopped"])
            self.assertTrue(guardian.tick()["stopped"])
            with patch.object(Supervisor, "launch") as launch:
                self.assertTrue(Supervisor(guardian).tick()["stopped"])
                launch.assert_not_called()
        self.assertEqual(self.pbs.calls, [])

    def test_held_supervisor_lock_cannot_be_taken_over(self):
        watch = Supervisor(self.g)
        with pbs.lock(self.g.directory / "supervisor.lock"), patch.object(watch, "tick") as tick:
            with self.assertRaises(BlockingIOError):
                watch.run()
            tick.assert_not_called()

    def test_probe_evidence_is_required_and_exports_no_checkpoint(self):
        request = read(self.dfolder / "request.json")
        self.assertEqual((request["arm"], request["start"], request["limit"]), ("probe", 0, 2))
        self.assertEqual(self.probe.load()["checkpoint"], 0)
        self.assertEqual(self.probe_runtime.verify_pass.call_args.args, (request,))
        self.assertEqual(c.probe_binding(self.probe_root), dict(tau=1e-5,
                         probe_result_sha=sha(self.dfolder / "result.json")))
        self.assertEqual(request["job_name"], "0390_di_probe")
        self.assertEqual(request["queue"], "reserved")
        state = self.probe.load()
        write(self.probe.state, dict(state, status="BLOCKED"))
        with self.assertRaisesRegex(pbs.Unknown, "no verified GPU probe"):
            c.Guardian(self.root, self.pbs, self.runtime)
        self.assertIn("no verified GPU probe", self.g.tick()["error"])
        write(self.probe.state, state)
        write(self.dfolder / "result.json", dict(identity="probe", step=2, status="PASS", tau=2e-5))
        self.assertIn("damaged stage proof", self.g.tick()["error"])
        self.assertEqual(self.pbs.calls, [])

    def test_stale_probe_digest_or_scale_not_admitted(self):
        for field in ({"tau": 2e-5}, {"probe_result_sha": "wrong"}):
            write(self.root / "plan.json", dict(self.plan, **field))
            with self.assertRaisesRegex(pbs.Unknown, "changed Direct probe"):
                c.Guardian(self.root, self.pbs, self.runtime)
        for value in (0, True, -1.0, float("nan"), float("inf"), None):
            with self.assertRaisesRegex(pbs.Unknown, "calibration"):
                c._tau(dict(tau=value))

    def test_a_prefers_spot_and_uses_only_one_queue(self):
        self.pbs.enabled = ("reserved", "spot")
        req = self.submit()
        self.assertEqual(req["job_name"], "0390_di_a1q1")
        self.assertEqual(req["queue"], "spot")
        self.assertEqual(self.g.tick()["status"], "OPEN")
        self.assertEqual(self.g.tick()["status"], "OPEN")
        self.assertEqual(len(self.pbs.calls), 1)
        file = self.folder / "stage.pbs"
        subprocess.run(["bash", "-n", str(file)], check=True)
        script = file.read_text()
        self.assertIn("direct_verl.control worker", script)
        self.assertIn("#PBS -q rt_HF", script)
        self.assertNotIn("RTYPE", script)
        self.assertNotIn("d3_verl", script)
        self.assertEqual(self.g.load()["checkpoint"], 0)

    def test_spot_limits_include_another_project_queueing(self):
        self.pbs.enabled = ("spot",)
        self.pbs.jobs["90.pbs1"] = dict(job_state="Q", queue="rt_HF", Job_Name="foreign",
                                       Resource_List=dict(nodect=1, walltime="16:30:00"))
        self.pbs.spent = Decimal(8000 - 768 - 264) + Decimal("0.01")
        adm = self.g.tick()["admission"]
        self.assertEqual(adm["choices"]["spot"], "points")
        self.assertEqual(Decimal(adm["spot"]["pending_ceiling"]), 264)
        self.assertEqual(Decimal(adm["spot"]["candidate_ceiling"]), 768)
        self.pbs.spent = Decimal("1000")
        self.pbs.group = Decimal(1031)
        self.assertEqual(self.g.tick()["admission"]["choices"]["spot"], "points")
        self.pbs.group = Decimal(1032)
        self.assertEqual(self.submit()["queue"], "spot")

    def test_spot_missing_budget_evidence_falls_back_to_reserved(self):
        self.pbs.enabled = ("spot",)
        with patch.object(self.pbs, "points", side_effect=pbs.Unknown("missing budget")):
            self.assertEqual(self.g.tick()["admission"]["choices"]["spot"], "points_unknown")
            self.pbs.enabled = ("spot", "reserved")
            self.assertEqual(self.submit()["queue"], "reserved")
        self.assertEqual(len(self.pbs.calls), 1)

    def test_spot_external_hold_counts_towards_points_not_a_private_node_cap(self):
        self.pbs.enabled = ("spot", "reserved")
        self.pbs.jobs["94.pbs1"] = dict(job_state="H", queue="rt_HF", Job_Name="foreign",
                                       Resource_List=dict(nodect=2, walltime="06:00:00"))
        self.pbs.jobs["93.pbs1"] = dict(job_state="Q", queue="R9920261000", Job_Name="another",
                                       Resource_List=dict(nodect=1))
        adm = self.g.tick()["admission"]
        self.assertEqual((adm["queue"], adm["reason"]), ("spot", "submitted"))
        self.assertEqual(Decimal(adm["spot"]["pending_ceiling"]), 192)
        self.assertEqual(len(self.pbs.calls), 1)

    def test_queue_with_two_or_more_nodes_already_claimed(self):
        for i, state in enumerate(("R", "Q", "H")):
            self.pbs.jobs[str(i)] = dict(job_state=state, Resource_List=dict(nodect=2),
                                         Job_Name="foreign", queue=pbs.QUEUES["reserved"])
        summary = self.g.tick()
        self.assertEqual(summary["admission"]["account_nodes"]["reserved"], 6)
        self.assertEqual((summary["admission"]["reason"], summary["job_id"]), ("submitted", "101.pbs1"))
        self.assertEqual(self.g.tick()["job_id"], "101.pbs1")
        self.assertEqual(len(self.pbs.calls), 1)

    def test_single_and_dual_probes_are_independent_no_cross_qualification(self):
        paths = {"single_probe": self.root.parent / "single_probe", "probe": self.root.parent / "second_probe"}
        self.pbs.jobs["70.pbs1"] = dict(job_state="R", Job_Name="foreign",
                                         Resource_List=dict(nodect=2), queue=pbs.QUEUES["reserved"])
        for arm, nodes in (("single_probe", 1), ("probe", 2)):
            root = paths[arm]
            p = dict(self.probe_plan, root=str(root), arm=arm, identity=arm,
                     single_probe_root=str(paths["single_probe"]), probe_root=str(paths["probe"]))
            write(root / "plan.json", p)
            controller = c.Guardian(root, self.pbs, self.runtime)
            summary = controller.tick()
            self.assertEqual(summary["status"], "OPEN", summary)
            req = controller.request(controller.load())
            self.assertEqual((req["nodes"], req["start"], req["limit"]), (nodes, 0, 2))
            self.assertEqual(self.pbs.jobs[summary["job_id"]]["Resource_List"]["nodect"], nodes)
            self.assertEqual(controller.tick()["job_id"],summary["job_id"])
            if nodes == 2:
                self.assertEqual(summary["admission"]["sibling_reserve"],p["reserve_bytes"])
        self.assertEqual(len(self.pbs.calls),2)
        with self.assertRaisesRegex(pbs.Unknown, "no verified GPU probe"):
            c.probe_binding(paths["single_probe"])

    def test_unrelated_task_cannot_take_existing_direct_name(self):
        self.pbs.enabled = ("spot", "reserved")
        self.pbs.jobs["92.pbs1"] = dict(job_state="Q", queue="rt_HF", Job_Name="0390_di_a1",
                                       Resource_List=dict(nodect=2, walltime="06:00:00"))
        self.assertEqual(self.g.tick()["admission"]["reason"], "other_direct_writer")
        self.assertEqual(len(self.pbs.calls), 0)

    def test_missing_or_foreign_queue_and_probe_route(self):
        self.pbs.enabled = ("spot", "reserved")
        req = self.submit()
        self.assertRaises(pbs.Unknown, w.render, dict(req, arm="b", job_name="0390_di_b1q1"))
        self.assertRaises(pbs.Unknown, w.render, dict(req, queue="other"))
        self.assertRaises(pbs.Unknown, w.render, dict(req, job_name="0390_di_b1q2"))
        with patch.dict(os.environ, dict(PBS_JOBID=self.jid, PBS_JOBNAME=req["job_name"],
                                         PBS_QUEUE=pbs.QUEUES["reserved"])):
            with self.assertRaisesRegex(pbs.Unknown, "wrong PBS queue"):
                w.worker(self.g, self.folder)

    def b_controller(self):
        other = dict(self.plan, arm="b", root=str(self.b_root), identity="b")
        write(self.b_root / "plan.json", other)
        return c.Guardian(self.b_root, self.pbs, self.runtime)

    def test_direct_a_priority_and_parallel_b_reserved(self):
        self.pbs.enabled = ("spot", "reserved")
        second = self.b_controller()
        self.assertEqual(second.tick()["admission"]["reason"], "a_priority")
        self.assertEqual(self.submit()["queue"], "spot")
        self.pbs.headroom = 4_200_000_000_000
        adm = second.tick()["admission"]
        self.assertEqual(adm["reason"], "storage_reserve")
        self.assertEqual(adm["sibling_reserve"], self.plan["reserve_bytes"])
        self.pbs.headroom = 5_000_000_000_000
        self.assertEqual(second.tick()["status"], "OPEN")
        req = second.request(second.load())
        self.assertEqual((req["queue"], req["job_name"], req["start"]), ("reserved", "0390_di_b1q1", 0))
        self.assertNotEqual(req["identity"], self.req["identity"])
        self.assertNotEqual(req["root"], self.req["root"])
        self.assertEqual(len(self.pbs.calls), 2)

    def test_unconfirmed_sibling_submission_fences_another_arm(self):
        self.pbs.enabled = ("spot", "reserved")
        self.pbs.ambiguous = True
        self.assertIn("timeout", self.g.tick()["error"])
        other = self.b_controller()
        self.assertEqual(other.tick()["admission"]["reason"], "sibling_submission_unresolved")
        self.assertEqual(len(self.pbs.calls), 1)

    def test_worker_release_bound_and_supervisor_command(self):
        cmd = w.command(self.plan, "guardian")
        self.assertEqual(cmd[-4:], ["direct_verl.control", "guardian", "--root", str(self.root)])
        self.submit()
        self.assertEqual(self.req["release"], str(w.RELEASE))
        self.assertEqual(self.req["probe_result_sha"], sha(self.dfolder / "result.json"))


if __name__ == "__main__":
    unittest.main()
