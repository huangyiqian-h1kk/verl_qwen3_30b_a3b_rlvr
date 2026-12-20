"""Independent watcher. A held guardian lock always fences recovery."""
import datetime as dt
import socket
import subprocess
import time
import uuid

from d3_mopd.pbs import active, check, event, lock, now, read, write
from .control_worker import RELEASE, command, process


class Supervisor:
    def __init__(self, guardian):
        self.guardian = guardian
        self.directory = guardian.directory
        self.log = self.directory / "supervisor.jsonl"
        self.child = None
        self.recent_launch = None

    def stopped(self):
        return (self.guardian.stopped() or (self.guardian.root / "SUPERVISOR_STOP").exists()
                or (self.directory / "SUPERVISOR_STOP").exists())

    def reap(self):
        if self.child is not None:
            proc, token = self.child
            rc = proc.poll()
            if rc is not None:
                event(self.log, "GUARDIAN_EXIT", pid=proc.pid, call=token, rc=rc)
                self.child = None

    def snapshot(self):
        beat = read(self.directory / "heartbeat.json")
        held = active(self.directory / "run.lock")
        age = None
        if beat is not None:
            check(beat["plan_sha"] == self.guardian.plan_sha and beat["host"] and beat["pid"] > 0,
                  "unknown guardian heartbeat")
            age = (now() - dt.datetime.fromisoformat(beat["utc"])).total_seconds()
        return dict(held=held, heartbeat=beat, age_s=age,
                    recoverable=not held and (age is None or age > 180),
                    healthy=bool(held and beat and -30 <= age <= 180 and
                                 not beat.get("error") and not beat.get("stopped")))

    def launch(self):
        g = self.guardian
        g.verify()
        g.load()
        if self.stopped() or self.child or not self.snapshot()["recoverable"]:
            return False
        argv = command(g.plan, "guardian")
        token = uuid.uuid4().hex
        output = self.directory / ("guardian-" + token + ".log")
        event(self.log, "GUARDIAN_START", call=token, argv=argv, cwd=str(RELEASE),
              output=str(output), plan_sha=g.plan_sha)
        start = now()
        self.recent_launch = time.monotonic()
        try:
            with output.open("xb") as stream:
                proc = subprocess.Popen(argv, cwd=RELEASE, stdin=subprocess.DEVNULL,
                                        stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True, close_fds=True)
        except Exception as exc:
            event(self.log, "GUARDIAN_START_ERROR", call=token, error=repr(exc))
            raise
        self.child = proc, token
        event(self.log, "GUARDIAN_SPAWNED", call=token, pid=proc.pid)
        # Avoid probing the lock until the new guardian has actually acquired it.
        while time.monotonic() - self.recent_launch < 120 and not self.stopped():
            self.reap()
            if not self.child:
                return False
            beat = read(self.directory / "heartbeat.json")
            if (beat and beat.get("host") == socket.gethostname() and beat.get("pid") == proc.pid
                    and dt.datetime.fromisoformat(beat["utc"]) >= start):
                event(self.log, "GUARDIAN_CONFIRMED", call=token, pid=proc.pid)
                return True
            time.sleep(2)
        event(self.log, "GUARDIAN_UNCONFIRMED", call=token, pid=proc.pid)
        return False

    def tick(self):
        summary = dict(**process(), plan_sha=self.guardian.plan_sha, stopped=self.stopped())
        try:
            self.reap()
            state = self.guardian.load()
            summary["status"] = state["status"]
            if state.get("legacy_won") and getattr(self.guardian, "dual_queue", False) is True:
                from .three_race import original_terminal
                result=original_terminal(self.guardian,state)
                if result:
                    summary.update(status=result,original_spot=True)
            if not summary["stopped"] and (summary["status"] not in ("DONE", "BLOCKED") or state.get("slots")):
                if state["status"] in ("DONE", "BLOCKED"):
                    summary["status"]="DRAINING"
                snapshot = self.snapshot()
                if (snapshot["recoverable"] and not self.child and
                        (self.recent_launch is None or time.monotonic() - self.recent_launch > 180)):
                    summary["confirmed"] = self.launch()
                    snapshot = self.snapshot()
                summary["guardian"] = snapshot
        except Exception as exc:
            summary["error"] = repr(exc)
        summary.update(process())
        write(self.directory / "supervisor_heartbeat.json", summary)
        event(self.log, "SUPERVISOR_TICK", summary=summary)
        return summary

    def run(self):
        with lock(self.directory / "supervisor.lock"):
            while True:
                summary = self.tick()
                if summary["stopped"] or summary.get("status") in ("DONE", "BLOCKED"):
                    return
                time.sleep(60)
