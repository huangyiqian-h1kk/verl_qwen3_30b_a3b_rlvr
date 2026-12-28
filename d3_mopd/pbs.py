"""ABCI client for 0390. No GPU stack imports. Journal commands and bind exact PBS identity."""
import contextlib
import datetime as dt
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import subprocess
import uuid

QUEUES = {"reserved": "R9920261000", "spot": "rt_HF"}
PROJECT = "gcg51557"
ACCOUNT = "aci18769hm"
PROJID = "5155701"
USER_BYTES = 26_000_000_000_000
MARGIN = 200_000_000_000
POINT_LIMIT = Decimal("8000")
# Conservative ordinary priority rate. The development rate can be lower.
RATE = Decimal(16)
DEADLINE = dt.datetime.fromisoformat("2026-12-18T17:40:00+09:00")
ID = re.compile(r"[0-9]+(?:\.[A-Za-z0-9._-]+)?")
TERMINAL = {"F", "C"}


class Unknown(RuntimeError):
    """Observation incomplete. Reconcile without losing the job."""


class Rejected(Unknown):
    """A submission provably failed before starting or PBS explicitly refused it."""


_REFUSAL = re.compile(
    r"qsub: (?:Unknown queue|Queue is not enabled|Maximum number of jobs already in queue"
    r"|Job violates queue and/or server resource limits|Unauthorized Request|Bad UID for job execution)"
)


def check(value, message):
    if not value:
        raise Unknown(message)


def now():
    return dt.datetime.now(dt.timezone.utc)


def stamp():
    t = now()
    return dict(utc=t.isoformat(), jst=t.astimezone(DEADLINE.tzinfo).isoformat())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    data = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, indent=2) + "\n"
    with tmp.open("x") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


@contextlib.contextmanager
def lock(path, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield f


def active(path):
    try:
        with lock(path):
            return False
    except BlockingIOError:
        return True


def event(path, kind, **fields):
    item = json.dumps(dict(event=kind, **stamp(), **fields), sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.write(item + "\n")
        output.flush()
        os.fsync(output.fileno())


def queue_allowed(spec, q):
    """Only an explicitly dual-queue formal R4 request may use SPOT."""
    return (q in QUEUES and q in spec.get("queues", ())
            and (spec["task"] != "r4" or q == "reserved"
                 or (spec.get("formal_spot") is True and spec["queues"] == ["reserved", "spot"])))


def effective_spec(state, job):
    """Keep existing PBS submissions immutable while adding a SPOT sibling."""
    base = state["spec"]
    if "spot_spec" not in job:
        return base
    from .promotion import frozen
    spec = job["spot_spec"]
    check(job["queue"] == "spot" and isinstance(spec, dict)
          and spec.get("task") in ("r1", "r4") and spec.get("formal_spot") is True
          and spec.get("queues") == ["reserved", "spot"]
          and all(k in spec and spec[k] == base[k]
                  for k in ("root", "task", "nodes", "python", "reserve_bytes"))
          and type(spec.get("hours")) is int and 1 <= spec["hours"] <= base["hours"],
          "invalid formal SPOT sibling")
    release = Path(spec["release"])
    check(release.parent == Path(base["release"]).parent and release.resolve() == release,
          "invalid formal SPOT release")
    frozen(release, release.name)
    return spec


def check_spot_policy(root, spec, registration):
    """Bind the SPOT opt-in to the current campaign before GPU work."""
    cfg = read(Path(root) / "guardian/prefer_t4.json", {})
    task = spec["task"]
    check(task in ("r1", "r4") and spec.get("formal_spot") is True
          and spec.get("queues") == ["reserved", "spot"] and str(root) == spec["root"]
          and cfg.get("formal_spot") is True and cfg.get("release") == Path(spec["release"]).name
          and registration and cfg.get("registrations", {}).get(task) == registration,
          "formal SPOT policy or registration changed")


def render(spec, job):
    """Every script has a unique absolute path. PBS generally starts in home."""
    q = job["queue"]
    directory = Path(job["folder"])
    check(job["name"] == "0390_d3_" + spec["task"] + "_" + q[0], "job name mismatch")
    check(queue_allowed(spec, q), "queue forbidden")
    cmd = [spec["python"], "-B", "-E", "-s", "-m", "d3_mopd.guardian",
           "worker", "--root", spec["root"], "--attempt", str(directory)]
    return "\n".join([
        "#!/bin/bash", "#PBS -P " + PROJECT, "#PBS -q " + QUEUES[q],
        *(["#PBS -v RTYPE=rt_HF"] if q == "reserved" else []),
        "#PBS -l select=" + str(spec["nodes"]),
        "#PBS -l walltime=%02d:00:00" % spec["hours"],
        "#PBS -N " + job["name"], "#PBS -r n", "#PBS -c n", "#PBS -j oe", "#PBS -k oe",
        "set -euo pipefail", "umask 077",
        "exec > >(tee -a " + shlex.quote(str(directory / "pbs.log")) + ") 2>&1",
        '[[ "${PBS_QUEUE:?}" == ' + shlex.quote(QUEUES[q]) + ' ]] || exit 64',
        "cd " + shlex.quote(spec["release"]),
        "exec " + " ".join(map(shlex.quote, cmd)), ""])


def validate(job, row):
    check(ID.fullmatch(job["id"]), "invalid PBS ID")
    check(row.get("Job_Owner", "").split("@")[0] == ACCOUNT, "PBS account mismatch")
    check(row.get("queue") == QUEUES[job["queue"]], "PBS queue mismatch")
    check(row.get("Job_Name") == job["name"], "PBS job name mismatch")
    args = str(row.get("Submit_arguments", "")).replace("\n", "").replace("\t", "")
    check(args == str(Path(job["folder"]) / "stage.pbs"), "PBS absolute script mismatch")
    check(row.get("job_state") in ("Q", "H", "R", "E", "B", "S", "T", "W", "F", "C"),
          "missing or unrecognized PBS state")
    return row


def quotas(raw, path):
    line = next((s.split() for s in raw.splitlines() if s.split()[:1] == [path]), None)
    check(line and len(line) >= 4 and 'kbytes' in raw, "incomplete lfs quota for " + path)
    check(all(re.fullmatch(r"[0-9]+\*?", line[i]) for i in (1,3)), "invalid lfs quota")
    return (int(line[1].rstrip("*")) * 1024, int(line[3].rstrip("*")) * 1024)


def point_info(raw):
    data = raw.replace(",", "").splitlines()
    user = next((s.split(ACCOUNT)[1].split() for s in data if ACCOUNT in s.split()), None)
    group = next((s.split() for s in data if s.split()[:1] == [PROJECT]), None)
    check(user and group and len(user) >= 3 and len(group) >= 5, "show_point incomplete")
    used = Decimal(user[2])
    remaining = Decimal(group[4]) - Decimal(group[3])
    check(used.is_finite() and used >= 0 and remaining.is_finite(), "invalid show_point")
    return used, remaining


def nodes_for(row):
    resources = row.get("Resource_List", {})
    nodes = int(resources.get("nodect") or row.get("Resource_List.nodect") or 0)
    check(nodes >= 1, "could not determine number of allocated nodes")
    return nodes


class PBS:
    def __init__(self, audit):
        self.audit = audit

    def command(self, args, timeout=40):
        check(pwd.getpwuid(os.getuid()).pw_name == ACCOUNT, "wrong execution account")
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        env["LC_ALL"] = "C"
        ident = uuid.uuid4().hex
        event(self.audit, "START", call=ident, argv=args)
        try:
            r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            event(self.audit, "ERROR", call=ident, error=str(e))
            if (args[0] == "qsub" and isinstance(e, (FileNotFoundError, PermissionError))
                    and e.filename == args[0]):
                raise Rejected(str(e)) from e
            raise Unknown(str(e)) from e
        # Do not retain Variable_List (may contain credentials) in scheduler logs.
        mutation = args[0] in ("qsub", "qdel")
        error = r.stderr[:500] if mutation else None
        event(self.audit, "FINISH", call=ident, argv=args, rc=r.returncode,
              output=r.stdout[:500] if mutation else None,
              sha256=hashlib.sha256(r.stdout.encode()).hexdigest(), error=error,
              stderr_sha256=hashlib.sha256(r.stderr.encode()).hexdigest())
        if r.returncode:
            if (args[0] == "qsub" and r.returncode > 0 and not r.stdout.strip()
                    and _REFUSAL.fullmatch(r.stderr.strip())):
                raise Rejected(r.stderr.strip())
            raise Unknown("%s returned %d: %s" % (args[0], r.returncode, error or "see audit"))
        return r.stdout

    def storage(self):
        groups, _ = quotas(self.command(["lfs", "quota", "-u", ACCOUNT, "/groups"]), "/groups")
        home, _ = quotas(self.command(["lfs", "quota", "-u", ACCOUNT, "/home"]), "/home")
        used, limit = quotas(self.command(["lfs", "quota", "-p", PROJID, "/groups"]), "/groups")
        check(limit > 0, "no project capacity reported")
        return dict(home=home, groups=groups, used=groups + home,
                    headroom=min(USER_BYTES - groups - home, limit - used) - MARGIN)

    def live(self, history=False, jid=None):
        args = ["qstat", "-xf" if history else "-f", "-F", "json"]
        if jid:
            args.append(jid)
        payload = json.loads(self.command(args, timeout=80))
        check("pbs_server" in payload or "Jobs" in payload, "invalid qstat output")
        rows = payload.get("Jobs", {})
        check(isinstance(rows, dict), "invalid qstat Jobs")
        check(all(isinstance(row, dict) and row.get("Job_Owner") for row in rows.values()),
              "cannot determine job ownership")
        return {k:v for k,v in rows.items() if v["Job_Owner"].split("@")[0] == ACCOUNT}

    def observe(self, job):
        row = self.live(True, job["id"]).get(job["id"])
        check(row is not None, "unknown PBS job " + job["id"])
        return validate(job, row)

    def points(self):
        return point_info(self.command(["show_point", "-g", PROJECT]))

    def ready(self, q):
        output = self.command(["qstat", "-Qf", QUEUES[q]])
        check(re.search(r"^Queue:\s*" + QUEUES[q] + r"\s*$", output, re.M), "wrong queue")
        return all(re.search(r"^\s*" + field + r"\s*=\s*True\s*$", output, re.M | re.I)
                   for field in ("enabled", "started"))

    def reconcile(self, job):
        folder = Path(job["folder"])
        result = read(folder / "submitted.json")
        if result:
            check(ID.fullmatch(result["id"]), "bad durable job id")
            return result["id"]
        check((folder / "intent.json").is_file(), "missing submission intent")
        # Best case the job already started and has reported its ID.
        boot = read(folder / "boot.json")
        rows = self.live(True, boot["id"] if boot else None)
        matches = [jid for jid,row in rows.items()
                   if str(row.get("Submit_arguments", "")).replace("\n","").replace("\t","") ==
                   str(folder / "stage.pbs")]
        check(len(matches) == 1, "ambiguous submission, waiting for confirmation")
        jid = matches[0]
        validate(dict(job, id=jid), rows[jid])
        write(folder / "submitted.json", dict(id=jid, recovered=True, **stamp()))
        return jid

    def submit(self, job, *, continuation=None):
        folder = Path(job["folder"])
        if (folder / "intent.json").exists():
            return self.reconcile(job)
        script = folder / "stage.pbs"
        check(sha(script) == job["script_sha"], "script changed before qsub")
        # Only an explicitly bound formal controller can submit after the
        # original qualification window. Recheck at the last point before intent.
        if continuation is None:
            check(now() < DEADLINE, "past submission deadline")
        else:
            check(continuation(job), "formal continuation no longer authorized")
        write(folder / "intent.json", dict(job=job, **stamp()))
        try:
            output = self.command(["qsub", str(script)], timeout=60)
        except Rejected as e:
            write(folder / "rejected.json", dict(job=job, reason=str(e), **stamp()))
            raise
        jid = output.strip()
        check(ID.fullmatch(jid), "qsub output ambiguous")
        write(folder / "submitted.json", dict(id=jid, **stamp()))
        return jid

    def cancel_queued(self, job, authorize=None, *, held_sibling=False):
        allowed = {"Q", "H"} if held_sibling and authorize is not None else {"Q"}
        row = self.observe(job)
        if row["job_state"] not in allowed:
            return
        # Revoke under the same gate as GPU acquisition before a Q -> R race.
        folder = Path(job["folder"])
        with lock(folder.parent / "gate.lock", wait=True):
            check(not (folder / "owner.json").exists(), "never cancel the writer")
            check(sha(folder / "stage.pbs") == job["script_sha"], "candidate script changed")
            if authorize is not None and not authorize():
                return
            write(folder / "revoked.json", dict(id=job["id"], **stamp()))
        if self.observe(job)["job_state"] in allowed:
            self.command(["qdel", job["id"]])
