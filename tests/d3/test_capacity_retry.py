"""Only confirmed low-space refusals may retry a failed R4 payload."""
from pathlib import Path
import unittest
from unittest.mock import patch

from d3_mopd import guardian as g, handoff, pbs
try:
    from . import test_storage_admission as admission
except ImportError:
    import test_storage_admission as admission


class CapacityRetry(unittest.TestCase):
    register = admission.StorageAdmission.register
    tick = admission.StorageAdmission.tick
    policy = admission.StorageAdmission.policy

    def setUp(self):
        admission.StorageAdmission.setUp(self)
        self.policy(storage_admission="per_job")
        self.tick()
        self.st = self.g.formal_state("r4")
        self.job = self.st["jobs"]["reserved"]
        self.f = f = Path(self.job["folder"])
        self.row = self.fake.rows[self.job["id"]]
        self.row.update(job_state="F", Exit_status=1)
        self.owner = dict(id=self.job["id"], queue="reserved", task="r4",
                          registration=self.st["registration"], folder=str(f))
        for path in (f, f.parent):
            pbs.write(path / "owner.json", self.owner)
        pbs.write(f / "storage.json", dict(headroom=1_585_000_000_000, **pbs.stamp()))
        pbs.write(f / "outcome.json", dict(token=self.owner, rc=1, signals=[], status=None, **pbs.stamp()))
        self.trace = ('Traceback (most recent call last):\n  File "/tmp/training.py", line 20, in guard_save\n'
                      'd3_mopd.pbs.Unknown: save blocked by capacity or stale quota\n')
        (f / "container_0.log").write_text(self.trace)

    def detected(self):
        return g.capacity_interruption(self.job, self.row, self.owner, self.st["spec"])

    def test_recovery_rechecks_disk_then_submits_only_once(self):
        self.assertTrue(self.detected())
        with patch.object(handoff, "latest", return_value=dict(checkpoint_identity="checkpoint70", next_rollout_id=70)), \
                patch.object(handoff, "validated", return_value=True):
            self.g.reconcile(self.st)
        self.assertEqual(self.st["last_terminal"]["result"], "EXTERNAL_CAPACITY")
        self.assertEqual(self.st["status"], "READY")
        self.st.pop("next_after")
        self.g.save(self.st)
        self.fake.headroom = 2_499_999_999_999
        self.g.admit([self.st])
        self.assertFalse(self.st["jobs"])
        self.fake.headroom += 1
        self.g.admit([self.st])
        new = self.st["jobs"]["reserved"]["id"]
        self.assertNotEqual(new, self.job["id"])
        self.g.admit([self.st])
        self.assertEqual(self.st["jobs"]["reserved"]["id"], new)

    def test_validation_and_error_controls(self):
        with patch.object(handoff, "validated", return_value=False):
            self.g.reconcile(self.st)
        self.assertEqual(self.st["status"], "BLOCKED")

    def test_unrelated_failure_or_old_quota_still_blocks(self):
        f = self.f
        (f / "container_0.log").write_text(self.trace+"Traceback (most recent call last):\nRuntimeError: CUDA OOM\n")
        self.assertFalse(self.detected())
        (f / "container_0.log").write_text(self.trace)
        pbs.write(f / "storage.json", dict(headroom=1, utc="2019-01-01T00:00:00+00:00"))
        self.assertFalse(self.detected())
        pbs.write(f / "storage.json", dict(headroom=2_400_000_000_000, **pbs.stamp()))
        self.assertFalse(self.detected())
        pbs.write(f / "storage.json", dict(headroom=1, **pbs.stamp()))
        pbs.write(f / "result.json", dict(status="FAIL", error="training failed"))
        self.assertFalse(self.detected())

    def test_start_refusal(self):
        (self.f / "outcome.json").unlink()
        self.row["Exit_status"] = 66
        pbs.write(self.f / "storage_start.json", dict(headroom=1, **pbs.stamp()))
        pbs.write(self.f / "result.json", dict(status="FAIL", error="insufficient storage", **pbs.stamp()))
        self.assertTrue(self.detected())
        self.owner["id"] = "other"
        self.assertFalse(self.detected())
