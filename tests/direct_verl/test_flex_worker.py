"""Direct A/B PBS request tests using local files and a simulated MPI process."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from d3_mopd import pbs
from direct_verl import control_worker as worker


def intent(arm="a", nodes=1, queue="reserved", root=Path("/trial space/a")):
    return dict(arm=arm, nodes=nodes, queue=queue, stage="train", flex=True, hours=24,
                job_name=worker.job_name(arm, "train", nodes), root=str(root),
                folder=str(root / "attempts" / "abc"), python=sys.executable,
                release=str(worker.RELEASE))


class FlexWorkerTest(unittest.TestCase):
    def test_standby_does_not_bake_in_checkpoint_or_stage(self):
        for arm, queue in (("a", "reserved"), ("a", "spot"), ("b", "reserved")):
            for nodes in (1, 2):
                candidate = intent(arm, nodes, queue, root=Path("/trial space") / arm)
                script = worker.render(candidate)
                subprocess.run(["bash", "-n"], input=script, text=True, check=True)
                self.assertIn(f"#PBS -l select={nodes}\n", script)
                self.assertIn("#PBS -l walltime=24:00:00\n", script)
                self.assertIn("#PBS -N 0390_di_" + arm + "1" + ("s" if nodes == 1 else "") + "\n", script)
                self.assertIn("#PBS -q " + pbs.QUEUES[queue] + "\n", script)
                self.assertEqual("#PBS -v RTYPE=rt_HF" in script, queue == "reserved")
                self.assertEqual(shlex.split(script.splitlines()[-1]), [
                    "exec", sys.executable, "-B", "-E", "-s", "-m", "direct_verl.flex", "standby",
                    "--root", candidate["root"], "--attempt", candidate["folder"]])
                for stage, start, limit in (("qualify4", 0, 4), ("qualify8", 4, 8), ("train", 45, 200)):
                    req = dict(candidate, stage=stage, start=start, limit=limit, identity="run")
                    self.assertEqual(worker.render(req), script)

    def test_non_standby_names_are_stage_specific_on_both_layouts(self):
        for arm in ("a", "b"):
            for stage, base in worker.NAMES[arm].items():
                for nodes in (1, 2):
                    name = worker.job_name(arm, stage, nodes)
                    self.assertEqual(name, base + ("s" if nodes == 1 else ""))
                    req = dict(intent(arm, nodes), stage=stage, job_name=name, flex=False)
                    script = worker.render(req)
                    self.assertIn(f"#PBS -N {name}\n", script)
                    self.assertIn("direct_verl.control worker", script)
                    self.assertNotIn("direct_verl.flex", script)
                    self.assertEqual(worker.allocation(req), (nodes, 24))
                    if nodes == 2:
                        legacy = {k: v for k, v in req.items() if k not in ("flex", "nodes", "hours")}
                        self.assertEqual(worker.render(legacy), script)

    def test_reject_malformed_or_unbound_standby(self):
        candidate = intent()
        for changes in (dict(arm="b", queue="spot", job_name="0390_di_b1s"), dict(queue="unknown"),
                        dict(stage="probe"), dict(stage="qualify4", job_name="0390_di_a1q1s"),
                        dict(job_name="0390_di_a1"), dict(flex=1), dict(flex="false"),
                        dict(hours=8), dict(hours=24.0), dict(nodes=True), dict(nodes=1.0),
                        dict(nodes=3), dict(nodes=0), dict(nodes=2), dict(nodes="1"),
                        dict(folder="/other/attempts/abc"), dict(folder=candidate["folder"] + "/.."),
                        dict(python="python"), dict(release="/test\nfolder")):
            with self.subTest(changes=changes), self.assertRaises(pbs.Unknown):
                worker.render(dict(candidate, **changes))
        for key in ("arm", "stage", "queue", "job_name", "nodes", "hours", "root", "folder", "python", "release"):
            with self.subTest(missing=key), self.assertRaises(pbs.Unknown):
                worker.render({k: v for k, v in candidate.items() if k != key})
        for arm, nodes, hours in (("probe", 2, 24), ("single_probe", 1, 8)):
            req = dict(candidate, arm=arm, nodes=nodes, hours=hours, stage="probe",
                       job_name=worker.job_name(arm, "probe", nodes))
            with self.assertRaises(pbs.Unknown):
                worker.render(req)
            with self.assertRaises(pbs.Unknown):
                worker.job_name(arm, "probe", 3 - nodes)

    def test_bound_candidate_starts_one_rank_per_unique_host(self):
        for arm, nodes in (("a", 1), ("b", 2)):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve() / arm
                req = dict(intent(arm, nodes, root=root), stage="qualify8", start=4,
                           limit=8, reserve_bytes=2400 * 10**9)
                folder = Path(req["folder"])
                pbs.write(folder / "request.json", req)
                job = dict(id="123.pbs1", name=req["job_name"], folder=str(folder),
                           request_sha=pbs.sha(folder / "request.json"))
                pbs.write(folder / "submitted.json", dict(id=job["id"]))
                controller = Mock(root=root, directory=root / "guardian")
                controller.load.return_value = dict(job=job)
                controller.request.return_value = req
                controller.latest.return_value = 4
                controller.stopped.return_value = False
                nodefile = root / "nodefile"
                env = dict(PBS_JOBID=job["id"], PBS_QUEUE=pbs.QUEUES["reserved"],
                           PBS_JOBNAME=job["name"], PBS_NODEFILE=str(nodefile))
                with patch.dict(os.environ, env), patch.object(pbs.PBS, "storage", return_value=dict(headroom=10**13)), \
                        patch.object(subprocess, "Popen") as launch:
                    nodefile.write_text("n1\n" * 8 + ("n2\n" * 8 if nodes == 2 else ""))
                    launch.return_value.poll.return_value = launch.return_value.returncode = 0
                    self.assertEqual(worker.worker(controller, folder), 0)
                    self.assertEqual(launch.call_args.args[0][:3], ["mpirun", "-np", str(nodes)])
                    launch.assert_called_once()
