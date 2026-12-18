"""Watch one approved guardian and promote only its qualified dependants.

Run from a frozen release. SUPERVISOR_STOP fences this supervisor without
retiring existing PBS work. STOP and the delegation deadline also inhibit
recovery. A held run.lock always wins, even with an old heartbeat.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

from . import assets, guardian as g, plan, promotion
from .curriculum import digest
from .pbs import active, check, event, lock, read, write

STALE_SECONDS = 150
START_TIMEOUT = 120


def age(beat):
    when = dt.datetime.fromisoformat(beat["utc"])
    check(when.tzinfo and beat["host"] and type(beat["pid"]) is int and beat["pid"] > 0,
          "malformed guardian heartbeat")
    return (g.now() - when).total_seconds()


# 11 is a scheduling prerequisite for 14, never the origin of R=4 weights.
# The only allowed cross-release difference there is the independently pinned
# port range + bind probe change. Same-arm adoption always requires exact bytes.
TEACHER_FILE = "d3_mopd/teachers.py"
ORIGINAL_PORTS_SHA = "531a6d56f7dfe137f3f56943547e93ea19f3ab676826a38cc7d2b51a71d58d29"
PRIVATE_PORTS_SHA = "77ef0fe15d9289fcf40d56d75245d47d9b9c38236af20cca6cb756556ecd9c91"

def prerequisite_matches(task, parent, recorded, expected, result_hash):
    if not recorded or result_hash != digest(recorded):
        return False
    if recorded == expected:
        return True
    if task not in ("14","r4") or parent != "11":
        return False
    if expected["files"][TEACHER_FILE] != PRIVATE_PORTS_SHA:
        return False
    prior = {**expected, "files":{**expected["files"], TEACHER_FILE:ORIGINAL_PORTS_SHA}}
    return recorded == prior


class Supervisor:
    def __init__(self, root, release, allow, assets_dir, interval=60, step0_on_11=False,
                 until_complete=None):
        self.root = Path(root).resolve(strict=True)
        self.control = self.root / "guardian"
        self.audit = self.control / "supervisor.jsonl"
        self.release = release
        self.allow = list(allow)
        self.guardian = g.Guardian(self.root, until_complete=until_complete)
        if self.guardian.registrations:
            check(self.allow == list(g.FORMAL) and not step0_on_11,
                  "continuation only permits the two existing formal arms")
        self.assets_dir = Path(assets_dir).resolve(strict=True)
        self.interval = interval
        self.step0_on_11 = step0_on_11
        self.missing_since = None
        self.child = None
        check(self.control.is_dir() and (self.assets_dir / "assets.json").is_file(),
              "expected initialized campaign and frozen assets")
        check(15 <= interval <= 300, "interval must be 15 to 300 seconds")
        check(allow and len(set(allow)) == len(allow) and set(allow) <= promotion.DEPENDENCIES.keys(),
              "explicit, nonduplicated task allowlist required")
        promotion.frozen(g.RELEASE, release)

    def stopped(self):
        return (self.guardian.stopped() or (self.root / "SUPERVISOR_STOP").exists()
                or (self.control / "SUPERVISOR_STOP").exists())

    def snapshot(self):
        beat = read(self.control / "heartbeat.json")
        held = active(self.control / "run.lock")
        if held or beat is not None:
            self.missing_since = None
        elif self.missing_since is None:
            self.missing_since = time.monotonic()
        seconds = age(beat) if beat is not None else None
        stale = (seconds > STALE_SECONDS if seconds is not None else
                 not held and time.monotonic() - self.missing_since > STALE_SECONDS)
        healthy = bool(held and beat and 0 <= seconds <= STALE_SECONDS and
                       beat.get("stopped") is False and beat.get("errors") == {})
        return dict(held=held, healthy=healthy, stale=stale, age_s=seconds, heartbeat=beat)

    def reap(self):
        if self.child is not None:
            proc, call = self.child
            rc = proc.poll()
            if rc is not None:
                event(self.audit, "GUARDIAN_EXIT", call=call, pid=proc.pid, rc=rc)
                self.child = None

    def recover(self):
        # A second, independent observation narrows races with manual starts.
        state = self.snapshot()
        if state["held"] or not state["stale"] or self.child or self.stopped():
            return False
        promotion.frozen(g.RELEASE, self.release)
        call = uuid.uuid4().hex
        output = self.control / ("guardian-recovery-" + call + ".log")
        argv = [sys.executable, "-B", "-E", "-s", "-m", "d3_mopd.guardian", "run",
                "--root", str(self.root), "--interval", "40"]
        if self.guardian.registrations:
            argv.extend(["--until-complete", *self.guardian.registrations.values()])
        event(self.audit, "GUARDIAN_START", call=call, argv=argv, cwd=str(g.RELEASE),
              release=self.release, combined_output=str(output), previous=state["heartbeat"])
        try:
            with output.open("xb") as stream:
                if self.stopped():
                    event(self.audit, "GUARDIAN_ABORT", call=call, reason="operator stop or deadline")
                    return False
                started = g.now()
                proc = subprocess.Popen(argv, cwd=g.RELEASE, start_new_session=True,
                                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                        close_fds=True)
        except OSError as exc:
            event(self.audit, "GUARDIAN_START_ERROR", call=call, error=str(exc))
            raise
        self.child = proc, call
        event(self.audit, "GUARDIAN_SPAWNED", call=call, pid=proc.pid, host=socket.gethostname())
        deadline = time.monotonic() + START_TIMEOUT
        # Do not probe flock while the detached child is acquiring run.lock.
        while time.monotonic() < deadline and not self.stopped():
            self.reap()
            if not self.child:
                return False
            beat = read(self.control / "heartbeat.json")
            if (beat and beat.get("host") == socket.gethostname() and beat.get("pid") == proc.pid
                    and dt.datetime.fromisoformat(beat["utc"]) >= started
                    and 0 <= age(beat) <= STALE_SECONDS and active(self.control / "run.lock")):
                event(self.audit, "GUARDIAN_CONFIRMED", call=call, heartbeat=beat)
                return True
            time.sleep(2)
        event(self.audit, "GUARDIAN_UNCONFIRMED", call=call, pid=proc.pid, timeout_s=START_TIMEOUT,
              stopped=self.stopped())
        return False

    def science(self, task, info):
        """Every antecedent must agree with this release and these data."""
        parent = promotion.DEPENDENCIES[task]
        while True:
            result, _ = promotion.completed(self.root, parent)
            if parent == "env":
                check(result["teacher_routing"]["asset"] == info["identity"], "env data changed")
                return
            arm, responses, _, _ = plan.assignment(parent)
            expected = plan.recipe(info, arm, responses, g.RELEASE)
            recorded = read(self.root / "runs" / arm / "recipe.json")
            check(prerequisite_matches(task, parent, recorded, expected, result["identity"]),
                  "science identity changed for " + parent)
            parent = promotion.DEPENDENCIES[parent]

    def promote(self):
        preview = promotion.evaluate(self.root)
        selected = [name for name in preview["eligible"] if name in self.allow]
        preview["incompatible"] = {}
        if not selected or self.stopped():
            return preview
        # Hash the frozen input splits only when there is something to admit.
        info = assets.verify(self.assets_dir)
        for task in selected:
            try:
                self.science(task, info)
            except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
                preview["incompatible"][task] = str(exc)
                continue
            if self.stopped() or not self.snapshot()["healthy"]:
                break
            event(self.audit, "REGISTRATION_CHECK", task=task, release=self.release,
                  assets=info["identity"])
            applied = promotion.evaluate(self.root, register=True, release=self.release,
                                         allow=[task], step0_on_11=self.step0_on_11)
            preview["registered"].update(applied["registered"])
            if task in applied["registered"]:
                event(self.audit, "REGISTERED", task=task, release=self.release,
                      registration=applied["registered"][task])
        return preview

    def tick(self):
        summary = dict(**g.identity(), release=self.release, allow=self.allow, assets_dir=str(self.assets_dir),
                       until_complete=self.guardian.registrations)
        try:
            promotion.frozen(g.RELEASE, self.release)
            self.reap()
            if not self.stopped():
                if self.guardian.registrations:
                    self.guardian.states()  # Validate bindings before any recovery.
                status = self.snapshot()
                if not status["held"] and status["stale"] and not self.child:
                    summary["recovery_confirmed"] = self.recover()
                    status = self.snapshot()
                summary["guardian"] = status
                if self.guardian.registrations:
                    if status["held"]:
                        check(status["heartbeat"].get("until_complete") == self.guardian.registrations
                              and status["heartbeat"].get("release") == self.release,
                              "active guardian belongs to another controller")
                elif status["healthy"] and summary.get("recovery_confirmed", True) and not self.stopped():
                    summary["promotion"] = self.promote()
        except Exception as exc:
            # An unreadable heartbeat, unknown identity, or inaccessible state
            # is never evidence that it is safe to start another process.
            summary["error"] = repr(exc)
        summary["stopped"] = self.stopped()
        write(self.control / "supervisor_heartbeat.json", summary)
        event(self.audit, "SUPERVISOR_TICK", summary=summary)
        return summary

    def run(self, once=False):
        with lock(self.control / "supervisor.lock"):
            while True:
                summary = self.tick()
                print(json.dumps(summary), flush=True)
                if once or summary["stopped"]:
                    return summary
                deadline = time.monotonic() + self.interval
                while not self.stopped():
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    time.sleep(min(2, left))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--allow", required=True, type=lambda s: s.split(","))
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--step0-on-11", action="store_true")
    parser.add_argument("--until-complete", nargs=2, metavar=("R1_REG", "R4_REG"))
    parser.add_argument("--once", action="store_true")
    args = vars(parser.parse_args())
    once = args.pop("once")
    summary = Supervisor(**args).run(once=once)
    return int("error" in summary)


if __name__ == "__main__":
    sys.exit(main())
