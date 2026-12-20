"""One server-side handoff from an accepted Direct probe to A and B.

The campaign never submits PBS jobs. Each arm has its own controller, durable
receipts and writer leases. An operator STOP is never removed here.
"""
import argparse
import datetime as dt
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

from d3_mopd.pbs import active, check, event, lock, now, read, write
from .control import Guardian, probe_binding
from .control_worker import RELEASE, THREE_PREFIX, command, process, three_spot
from . import calibration


def permitted(base, root):
    return not any(p.exists() for p in (base / "STOP", root / "STOP", root / "SUPERVISOR_STOP",
                                         root / "guardian" / "SUPERVISOR_STOP"))


def spawn(g, log):
    directory = g.directory
    with lock(directory / "operator_launch.lock"):
        check(permitted(g.root.parent, g.root), "Operator halt")
        if active(directory / "supervisor.lock"):
            return "supervised"
        old = read(directory / "supervisor_heartbeat.json")
        if old:
            check(old["plan_sha"] == g.plan_sha, "Unbound supervisor heartbeat")
            if (now() - dt.datetime.fromisoformat(old["utc"])).total_seconds() < 180:
                return "awaiting_lease"
        # A restarted Supervisor cannot submit jobs. Its only child is a guardian,
        # which is separately protected against duplicate launches by run.lock.
        g.verify()
        state = g.load()
        if state["status"] in ("BLOCKED", "DONE") and not state.get("slots"):
            return state["status"]
        token = uuid.uuid4().hex
        output = directory / f"supervisor-{token}.log"
        argv = command(g.plan, "supervise")
        event(log, "START_SUPERVISOR", argv=argv, cwd=str(RELEASE), plan_sha=g.plan_sha,
              checkpoint=state["checkpoint"], job=state.get("job"), output=str(output))
        with output.open("xb") as stream:
            child = subprocess.Popen(argv, cwd=RELEASE, stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        event(log, "SPAWNED", token=token, pid=child.pid)
        for _ in range(85):
            time.sleep(2)
            if child.poll() is not None:
                event(log, "SUPERVISOR_EXIT", token=token, rc=child.returncode)
                check(g.load()["status"] in ("DONE", "BLOCKED"), "Unconfirmed supervisor exit")
                return g.load()["status"]
            beat = read(directory / "supervisor_heartbeat.json")
            if (beat and beat["pid"] == child.pid and beat["host"] == socket.gethostname()
                    and beat["plan_sha"] == g.plan_sha):
                event(log, "CONFIRMED", token=token, pid=child.pid, heartbeat=beat)
                return "started"
        raise RuntimeError("Inspect supervisor and lock before continuing")


def prepare_arm(probe, arm, log):
    probe.verify()
    probe.load()
    bound = probe_binding(probe.root)
    prepare(probe.root.parent, probe.plan, arm, log, bound)


def prepare(base, source, arm, log, bound):
    """Produce an independent receipt with the measured scale and original data."""
    check(arm in ("a", "b"), "Invalid training arm")
    if base.name.startswith(THREE_PREFIX):
        check(three_spot(source) and source["root"] == str(base / "probe")
              and source["release"] == str(RELEASE) and source["revision"] == RELEASE.name
              and probe_binding(base / "probe") == bound, "unbound three-node SPOT preparation")
    root = base / arm
    with lock(root / "prepare.lock"):
        if (root / "plan.json").exists():
            return
        check(permitted(root.parent, root) and not (root / "attempts").exists(), "Existing or stopped arm")
        argv = ["bash", "d4_mopd/cpu_replay.sh", source["python"], "-B", "-s", "-E", "-u",
                "-m", "direct_verl.runtime", "prepare", "--root", str(root),
                "--manifest", source["manifest"], "--upstream", source["upstream"],
                "--peer", source["peer_root"]]
        output = root / ("prepare-" + uuid.uuid4().hex + ".log")
        event(log, "PREPARE_START", arm=arm, argv=argv, cwd=str(RELEASE), binding=bound, output=str(output))
        with output.open("xb") as stream:
            try:
                proc = subprocess.run(argv, cwd=RELEASE, stdin=subprocess.DEVNULL, stdout=stream,
                                      stderr=subprocess.STDOUT, timeout=1200)
            except Exception as exc:
                event(log, "PREPARE_ERROR", arm=arm, error=repr(exc))
                raise
        event(log, "PREPARE_END", arm=arm, rc=proc.returncode)
        check(proc.returncode == 0, "CPU preflight failed for " + arm)


def run(base, expected):
    base = Path(base).resolve(strict=True)
    log = base / "events.jsonl"
    def heartbeat(**details):
        write(base / "campaign.json", dict(probe_identity=expected, revision=RELEASE.name, **process(), **details))
    with lock(base / "campaign.lock"):
        try:
            probe = Guardian(base / "probe")
            check(probe.plan["identity"] == expected and probe.root.parent == base and
                  probe.plan["arm"] == "probe", "Unexpected probe registration")
            event(log, "CAMPAIGN_START", argv=sys.argv, probe_identity=expected,
                  revision=RELEASE.name, plan_sha=probe.plan_sha, host=socket.gethostname(), pid=os.getpid())
            while permitted(base, probe.root):
                probe.verify()
                state = probe.load()
                summary = {"probe": state["status"]}
                heartbeat(status="RUNNING", stages=summary)
                if state["status"] == "BLOCKED":
                    heartbeat(status="BLOCKED", stages=summary, reason="Inspect probe terminal receipt")
                    return
                if state["status"] != "DONE":
                    spawn(probe, log)
                else:
                    bound = probe_binding(probe.root)
                    for arm in ("a", "b"):
                        root = base / arm
                        if not permitted(base, root):
                            summary[arm] = "STOPPED"
                            continue
                        if not (root / "plan.json").is_file():
                            heartbeat(status="PREPARING", arm=arm, stages=summary)
                            prepare_arm(probe, arm, log)
                        g = Guardian(root)
                        check(all(g.plan[k] == v for k,v in bound.items()), "Calibration mismatch")
                        item = g.load()
                        summary[arm] = item["status"]
                        if item["status"] not in ("BLOCKED", "DONE"):
                            spawn(g, log)
                    if all(summary[k] in ("BLOCKED", "DONE", "STOPPED") for k in ("a", "b")):
                        heartbeat(status="DONE" if set(summary.values()) == {"DONE"} else "HALTED", stages=summary)
                        return
                heartbeat(status="RUNNING", stages=summary)
                time.sleep(60)
            heartbeat(status="STOPPED")
        except BaseException as exc:
            heartbeat(status="ERROR", error=repr(exc))
            event(log, "CAMPAIGN_ERROR", error=repr(exc))
            raise


def flex_cycle(base, log):
    check(not base.name.startswith(THREE_PREFIX), "use --probe-identity for three-node SPOT")
    states = {}
    for source in calibration.SOURCES:
        root = base / source
        status = read(root / "guardian" / "state.json") or {}
        pending = "UNREGISTERED" if root.parent != base and not root.parent.exists() else "PENDING"
        state = status.get("status", pending)
        if state not in ("DONE", "BLOCKED") and not permitted(root.parent, root):
            state = "STOPPED"
        states[source.replace("/", "_")] = state
    bound = calibration.choose(base)
    if not bound:
        ended = all(s in ("BLOCKED", "UNREGISTERED", "STOPPED", "CANCELLED") for s in states.values())
        return ("BLOCKED" if ended else "DIAGNOSTICS"), states
    source = calibration.source_plan(base)
    for arm in ("a","b"):
        root = base/arm
        if not permitted(base,root):
            states[arm]="STOPPED"
            continue
        if not (root/"plan.json").exists():
            write(base/"campaign.json",dict(status="PREPARING",arm=arm,stages=states,
                                           revision=RELEASE.name,**process()))
            prepare(base,source,arm,log,bound)
        g=Guardian(root)
        check(g.flexible and all(g.plan[k]==v for k,v in bound.items()),"Unbound flex arm")
        item=g.load()
        states[arm]=item["status"]
        if item["status"] not in ("BLOCKED","DONE") or item.get("slots"):
            spawn(g,log)
            if item.get("slots") and item["status"] in ("BLOCKED","DONE"):
                states[arm]="DRAINING"
    if all(states[a] in ("BLOCKED","DONE","STOPPED") for a in ("a","b")):
        return ("DONE" if states["a"]==states["b"]=="DONE" else "HALTED"),states
    return "RUNNING", states


def flexible(base):
    base=Path(base).resolve(strict=True)
    check(not base.name.startswith(THREE_PREFIX), "use --probe-identity for three-node SPOT")
    log=base/"events.jsonl"
    with lock(base/"campaign.lock"):
        event(log,"FLEX_START",argv=sys.argv,revision=RELEASE.name,host=socket.gethostname(),pid=os.getpid())
        while not (base/"STOP").exists():
            try:
                status,states=flex_cycle(base,log)
                write(base/"campaign.json",dict(status=status,stages=states,revision=RELEASE.name,**process()))
                if status in ("HALTED","BLOCKED","DONE"):
                    return
            except Exception as exc:
                event(log,"FLEX_ERROR", error=repr(exc))
                write(base/"campaign.json",dict(status="ERROR",error=repr(exc),revision=RELEASE.name,**process()))
                # Preserve the failure and any preflight evidence for inspection.
                return
            time.sleep(40)
        write(base/"campaign.json",dict(status="STOPPED",revision=RELEASE.name,**process()))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe-identity")
    mode.add_argument("--flex", action="store_true")
    args = parser.parse_args()
    if args.flex:
        flexible(args.base)
    else:
        run(args.base, args.probe_identity)
