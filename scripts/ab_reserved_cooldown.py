"""Rate-limit Direct Reserved retries while the existing watch owns watch.lock.

The original controller remains responsible for every PBS submission, grant,
handoff and uncertain-intent reconciliation. The pause only concerns Reserved.
"""
from datetime import datetime, timedelta
from pathlib import Path

COOLDOWN = timedelta(minutes=20)


def _idle_root_exit(rs):
    return (not rs.get("job")
            and rs.get("status") in ("PAUSED", "RETIRED", "PENDING")
            and (rs.get("last") or {}).get("reason") == "EXTERNAL_ROOT"
            and not (rs.get("folder") and (Path(rs["folder"]) / "intent.json").exists()))


def _elapsed(pc, rs):
    last = rs["last"]
    if (last.get("decision") != "READY" or not pc.pbs.ID.fullmatch(str(last.get("id", "")))
            or type(last.get("checkpoint")) is not int or last["checkpoint"] < 8
            or rs.get("reason") or rs.get("handoff")):
        return False
    try:
        at = datetime.fromisoformat(last["utc"].replace("Z", "+00:00"))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return at.utcoffset() is not None and pc.pbs.now() >= at + COOLDOWN


def _ready(pc, a, client, state, rs):
    spot = state.get("job")
    if (state.get("status") != "STANDBY" or not state.get("retired")
            or not spot or spot["queue"] != "spot" or pc.stopped()
            or not pc.pw.original().allowed(a) or not pc.pw.authorized(a)):
        return False
    folder = pc.pw.bound(a, spot)
    if any((folder / name).exists() for name in
           ("grant.json", "owner.json", "training_binding.json", "revoked.json", "worker_error.json")):
        return False
    if client.observe(spot)["job_state"] != "Q":
        return False
    step = pc.latest(a)
    lower = max(rs["last"]["checkpoint"], state["retired"]["checkpoint"],
                (state.get("last") or {}).get("checkpoint", 0))
    return (lower <= step <= 200 and pc.read(pc.BASE / a / "state.json") == state
            and pc.read(pc.BASE / a / "reserved.json") == rs and not (folder / "grant.json").exists())


class _RetryClient:
    """Limit a new Reserved intent to Q, including races with SPOT going R or H."""

    def __init__(self, pc, a, client, state, last):
        self.pc, self.a, self.client, self.state, self.last = pc, a, client, state, last

    def __getattr__(self, name):
        return getattr(self.client, name)

    def submit(self, job, *, continuation=None):
        if job["queue"] != "reserved":
            return self.client.submit(job, continuation=continuation)
        pc, a = self.pc, self.a
        root = pc.ROOT / a
        with pc.lock(root / "guardian/writer.lock"), pc.lock(root / "writer.lock"):
            rs = pc.read(pc.BASE / a / "reserved.json")
            pc.check(rs.get("status") == "PENDING" and rs.get("last") == self.last
                     and rs.get("folder") == job["folder"] and job["arm"] == a
                     and _idle_root_exit(rs) and _elapsed(pc, rs)
                     and _ready(pc, a, self.client, self.state, rs),
                     "Reserved eligibility changed before qsub")
            return self.client.submit(job, continuation=continuation)


def arm_tick(pc, a, client):
    """Call once per arm under watch.lock. A qualified controller delegates B."""
    if a not in ("a", "b"):
        raise ValueError("Only Direct A/B are supported")
    if a == "b" and getattr(pc, "PRIOR", None):
        pc = pc.previous()
    options = {"qualified": True} if getattr(pc, "PRIOR", None) else {}
    ex, root = pc.BASE / a, pc.ROOT / a
    path = ex / "reserved.json"
    rs = pc.read(path, {})
    if _idle_root_exit(rs):
        # Also handles an interrupted controller between retire() and pause.
        if rs["status"] != "PAUSED":
            rs = dict(rs, status="PAUSED")
            pc.write(path, rs)
        state = pc.read(ex / "state.json")
        if _elapsed(pc, rs):
            try:
                with pc.lock(root / "guardian/writer.lock"), pc.lock(root / "writer.lock"):
                    if _ready(pc, a, client, state, rs):
                        pc.write(path, dict(rs, status="PENDING"))
                        client = _RetryClient(pc, a, client, state, rs["last"])
            except BlockingIOError:
                pass  # Keep the pause and let the original controller observe SPOT.
    result = pc.tick(a, client, **options)
    after = pc.read(path, {})
    if _idle_root_exit(after) and after["status"] == "RETIRED":
        # Progress resets the original consecutive counter. It must not
        # shorten this interval, including the first root termination.
        pc.write(path, dict(after, status="PAUSED"))
        priority = result.get("priority")
        if priority and priority.get("reserved_status") == "RETIRED":
            priority["reserved_status"] = "PAUSED"
            pc.write(ex / "priority.json", priority)
    return result
