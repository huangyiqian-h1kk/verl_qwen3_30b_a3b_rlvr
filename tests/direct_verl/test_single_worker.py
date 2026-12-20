"""Exercise Direct's one-node PBS path without starting MPI or scheduling a job."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from d3_mopd import pbs
from direct_verl import control_worker as worker


class SingleWorkerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "single_probe"
        self.folder = self.root / "attempts" / "probe1"
        self.folder.mkdir(parents=True)
        self.request = dict(arm="single_probe", stage="probe", queue="reserved", nodes=1, hours=8,
                            job_name="0390_di_sprobe", reserve_bytes=150_000_000_000, start=0,
                            root=str(self.root), folder=str(self.folder), python=sys.executable,
                            release=str(worker.RELEASE))

    def test_single_script_and_pbs_identity(self):
        script = worker.render(self.request)
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        self.assertIn("#PBS -l select=1\n", script)
        self.assertIn("#PBS -l walltime=08:00:00\n", script)
        self.assertIn("#PBS -q " + pbs.QUEUES["reserved"], script)
        self.assertIn("#PBS -v RTYPE=rt_HF", script)
        self.assertIn("#PBS -N 0390_di_sprobe\n", script)
        job = dict(id="123.pbs1", name="0390_di_sprobe", folder=str(self.folder), queue="reserved")
        row = dict(Job_Owner=pbs.ACCOUNT + "@login1", Job_Name=job["name"],
                   Submit_arguments=str(self.folder / "stage.pbs"), queue=pbs.QUEUES["reserved"],
                   job_state="Q", Resource_List=dict(nodect=1, walltime="08:00:00"))
        self.assertEqual(pbs.nodes_for(pbs.validate(job, row)), 1)
        with self.assertRaises(pbs.Unknown):
            pbs.validate(job, dict(row, Job_Name="0390_di_probe"))

    def test_single_request_cannot_mutate_resources_or_queue(self):
        for changes in (dict(queue="spot"), dict(stage="train"), dict(job_name="0390_di_probe"),
                        dict(nodes=2), dict(nodes=True), dict(hours=24), dict(hours=8.0),
                        dict(arm="probe", job_name="0390_di_probe")):
            with self.subTest(changes=changes), self.assertRaises(pbs.Unknown):
                worker.render(dict(self.request, **changes))
        for key in ("nodes", "hours"):
            with self.subTest(missing=key), self.assertRaises(pbs.Unknown):
                worker.render({k: v for k, v in self.request.items() if k != key})

    def test_dual_scripts_unchanged_for_old_and_new_requests(self):
        for arm in ("probe", "a", "b"):
            for stage, name in worker.NAMES[arm].items():
                req = dict(self.request, arm=arm, stage=stage, job_name=name, nodes=2, hours=24)
                script = worker.render(req)
                self.assertEqual(script, worker.render({k: v for k, v in req.items()
                                                        if k not in ("nodes", "hours")}))
                self.assertIn("#PBS -l select=2\n", script)
                self.assertIn("#PBS -l walltime=24:00:00\n", script)

    def test_worker_checks_unique_hosts_and_starts_one_mpi_rank(self):
        nodefile = self.root / "nodefile"
        pbs.write(self.folder / "request.json", self.request)
        job = dict(id="123.pbs1", name=self.request["job_name"], folder=str(self.folder),
                   request_sha=pbs.sha(self.folder / "request.json"))
        pbs.write(self.folder / "submitted.json", dict(id=job["id"]))
        controller = Mock(root=self.root, directory=self.root / "guardian")
        controller.load.return_value = dict(job=job)
        controller.request.return_value = self.request
        controller.stopped.return_value = False
        controller.latest.return_value = 0
        env = dict(PBS_JOBID=job["id"], PBS_QUEUE=pbs.QUEUES["reserved"],
                   PBS_JOBNAME=job["name"], PBS_NODEFILE=str(nodefile))
        with patch.dict(os.environ, env), patch.object(pbs.PBS, "storage", return_value=dict(headroom=10**12)), \
                patch.object(subprocess, "Popen") as launch:
            for invalid in ("", "node1\nnode2\n"):
                nodefile.write_text(invalid)
                with self.assertRaisesRegex(pbs.Unknown, "unique PBS hosts"):
                    worker.worker(controller, self.folder)
                self.assertFalse((self.folder / "owner.json").exists())
                launch.assert_not_called()
            nodefile.write_text("node1\n" * 8)
            launch.return_value.poll.return_value = launch.return_value.returncode = 0
            self.assertEqual(worker.worker(controller, self.folder), 0)
            self.assertEqual((self.folder / "hosts").read_text(), "node1\n")
            launch.assert_called_once()
            argv = launch.call_args.args[0]
            self.assertEqual(argv[:5], ["mpirun", "-np", "1", "--map-by", "ppr:1:node"])
            self.assertEqual(argv[argv.index("--hostfile") + 1], str(self.folder / "hosts"))
            self.assertEqual(argv[-1], str(self.folder / "request.json"))
            self.assertEqual(pbs.read(self.folder / "outcome.json")["rc"], 0)
            with self.assertRaisesRegex(pbs.Unknown, "fenced"):
                worker.worker(controller, self.folder)
            launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
