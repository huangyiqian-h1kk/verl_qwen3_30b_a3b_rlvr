"""Prefer a dual rollout allocation without admitting a second formal writer.

All methods that change scheduler state run under controller.lock. The PBS
candidate first owns only the trial lease. The normal task record is the sole
commit point of a handoff. A crash before/after it is safe to replay.
"""
import datetime as dt
from pathlib import Path
from . import guardian as g, pbs, checkpoint, t4_snapshot
from .curriculum import digest
from .pbs import active, check, event, lock, now, read, sha, stamp, write


def options(ctrl):
    cfg = read(ctrl.control/"prefer_t4.json")
    check(cfg and cfg["registrations"] == ctrl.registrations and ctrl.registrations
          and cfg["release"] == g.RELEASE.name and cfg["mode"] == "prefer_t4_v1",
          "stale layout policy")
    check(type(cfg.get("r1_reserved_only", False)) is bool, "invalid R1 route")
    check(cfg.get("storage_admission", "aggregate") in ("aggregate", "per_job"),
          "unknown storage admission mode")
    check(type(cfg.get("formal_spot", False)) is bool, "invalid SPOT policy")
    if cfg.get("formal_spot"):
        check(cfg.get("admission_mode") == "d3_formal_only" and not cfg.get("r1_reserved_only")
              and type(cfg.get("spot_hours")) is int and 1 <= cfg["spot_hours"] <= 24,
              "invalid formal SPOT configuration")
    return cfg


def spec_for(ctrl, name, nodes):
    cfg = options(ctrl)
    rel = g.RELEASE
    # Allow a controller-only upgrade without changing pending PBS requests,
    # running grants or the training release used for future attempts.
    if "worker_release" in cfg:
        from .promotion import frozen
        revision = cfg["worker_release"]
        check(isinstance(revision, str) and Path(revision).name == revision,
              "invalid worker release")
        rel = rel.parent / revision
        frozen(rel, revision)
        check(rel.resolve() == rel, "worker release must be a frozen sibling")
    path = rel/"d3_mopd/payload.sh"
    # In paired mode the original Reserved spec stays immutable under the
    # existing PBS request. Only the additional job uses the SPOT release.
    queues = (["reserved"] if name == "r4" or cfg.get("r1_reserved_only") or cfg.get("formal_spot")
              else ["reserved", "spot"])
    check(name in ctrl.registrations and nodes in (1,2), "invalid topology")
    return dict(root=str(ctrl.root), task=name, release=str(rel), nodes=nodes,
                payload=str(path), payload_sha=sha(path), python=cfg["python"], hours=24,
                guardian_sha=sha(rel/"d3_mopd/guardian.py"), pbs_sha=sha(rel/"d3_mopd/pbs.py"),
                reserve_bytes=2500000000000, queues=queues)


def spot_spec(ctrl, state):
    """Derive a sibling request without modifying the queued Reserved script."""
    from .promotion import frozen
    cfg = options(ctrl)
    base = state["spec"]
    name = base["task"]
    check(cfg.get("formal_spot") and state["registration"] == ctrl.registrations[name]
          and base == spec_for(ctrl, name, base["nodes"])
          and (base["nodes"] == 2) == bool(state.get("challenge")),
          "unbound formal SPOT request")
    rel = g.RELEASE
    frozen(rel, cfg["release"])
    path = rel/"d3_mopd/payload.sh"
    return dict(base, release=str(rel), queues=["reserved", "spot"], formal_spot=True,
                hours=cfg["spot_hours"], payload=str(path), payload_sha=sha(path),
                guardian_sha=sha(rel/"d3_mopd/guardian.py"), pbs_sha=sha(rel/"d3_mopd/pbs.py"))


def draining(ctrl, state):
    """Recognize one exact, already granted T4 segment during a control upgrade."""
    name = state["spec"]["task"]
    cfg = options(ctrl)
    grant = state.get("handoff") or {}
    pinned = cfg.get("draining_t4", {}).get(name)
    return bool(pinned and cfg.get("r1_reserved_only") and grant
                and state["spec"]["nodes"] == 2 and not state.get("challenge")
                and grant["registration"] == ctrl.registrations[name] == state["registration"]
                and pinned == digest(dict(spec=state["spec"], handoff=grant))
                and all(j.get("id") == grant["id"] and j["folder"] == grant["folder"]
                        for j in state["jobs"].values()))


def accepted(ctrl, state):
    if not (ctrl.control/"prefer_t4.json").exists():
        return False
    h = state.get("handoff", {})
    name = state["spec"]["task"]
    if (not h or state.get("challenge") or h.get("registration") != state["registration"]
            or h.get("status") != "PASS" or h.get("task") != name
            or (state["spec"] != spec_for(ctrl,name,2) and not draining(ctrl,state))
            or h.get("identity") != options(ctrl)["identities"][name]):
        return False
    if h.get("direct"):
        return bool(h["qualification"] and h["qualification"] == state.get("qualified"))
    receipt = read(Path(h["folder"])/"trial_pass.json",{})
    return (receipt.get("checkpoint_identity") == h["qualification"] and
            receipt.get("generation") == h["generation"] and receipt.get("status") == "PASS")



def bound_candidate(ctrl, state):
    name = state["spec"]["task"]
    ch = read(g.record(ctrl.root,name,True))
    check(ch and ch.get("challenge") and ch["spec"] == spec_for(ctrl,name,2)
          and ch["registration"] == state["registration"] == ctrl.registrations[name]
          and state["spec"]["nodes"] == 1, "stale dual candidate")
    return ch


def fresh(rec, owner, seconds=120):
    return (rec and rec.get("id") == owner["id"] and rec.get("generation") == owner["generation"]
            and 0 <= (now()-dt.datetime.fromisoformat(rec["utc"])).total_seconds() <= seconds)


def owner_job(st):
    if not st["jobs"]:
        return None, None
    pair = Path(st["pair"])
    owner = read(pair/"owner.json")
    if not owner:
        return None,None
    q = owner["queue"]
    job = st["jobs"][q]
    f = Path(job["folder"])
    req = read(f/"request.json")
    check(f.parent == pair and str(f) == owner["folder"] and read(f/"owner.json") == owner
          and job["id"] == owner["id"] == read(f/"submitted.json")["id"]
          and req["registration"] == owner["registration"] == st["registration"]
          and req["spec"] == pbs.effective_spec(st, job) and req["job"]["folder"] == str(f)
          and req["job"]["script_sha"] == job["script_sha"] == sha(f/"stage.pbs")
          and owner["task"] == st["spec"]["task"], "PBS owner changed")
    return owner,job


def live_owner(ctrl, st, owner, job, *, waiting=False):
    f = Path(job["folder"])
    if (job.get("observation",{}).get("job_state") != "R" or
        not active(g.lane_for(ctrl.root,st)) or (f/"outcome.json").exists() or
        (f/"result.json").exists() or not fresh(read(f/"heartbeat.json"),owner)):
        return False
    if waiting:
        w = read(f/"waiting.json",{})
        if (w.get("status") != "WAITING" or not fresh(w,owner)
                or w["registration"] != owner["registration"] or (f/"abort.json").exists()
                or (f/"skipped.json").exists()
                or (now()-dt.datetime.fromisoformat(owner["utc"])).total_seconds() >
                    pbs.effective_spec(st, job)["hours"]*3600 - 1200):
            return False
    return True


def latest(ctrl, name):
    run = ctrl.root/"runs"/name
    ident = options(ctrl)["identities"][name]
    count = int(name[-1])
    check(digest(read(run/"recipe.json")) == ident == read(ctrl.control/"adoptions"/(name+".json"))["identity"],
          "recipe or registration changed")
    proof = checkpoint.recover(run, identity=ident, responses=count)
    check(proof and proof["status"]=="PASS" and proof["next_rollout_id"]*count == proof["optimizer_updates"],
          "invalid latest checkpoint")
    return proof


def validated(ctrl, name, proof):
    step = proof["next_rollout_id"]
    if step%10:
        return True
    v = read(ctrl.root/"runs"/name/"validation"/("step_%d.json"%step),{})
    return (v.get("status") == "PASS" and v["samples"] == 1024 and v["step"] == step
            and v["split"] == "validation" and v["arm"] == name
            and v["identity"] == proof["identity"] and v["checkpoint_identity"] == proof["checkpoint_identity"])


def covered(proof, trial, folder):
    """Wait for the ongoing single to seal if any uncommitted update would be lost."""
    n = proof["next_rollout_id"]
    if trial and trial["parent"] == proof["checkpoint_identity"]:
        check(trial["start"] == n and trial["completed_rollouts"] == n+1, "invalid trial offset")
        n += 1
    return (not any(int(f.stem.split("_")[-1]) > n for f in folder.glob("rollout_*.json"))
            and not any(int(f.name.split("-")[0]) >= n for f in (folder/"optimizer").glob("*.json")))


def retire_spot(ctrl, job_id, checkpoint_id):
    """Operator-only cutover. The ordinary guardian never initiates this cancellation."""
    with lock(ctrl.control/"controller.lock", wait=True):
        st = ctrl.formal_state("r1")
        check(draining(ctrl, st) and st["status"] == "OPEN" and set(st["jobs"]) == {"spot"}
              and not ctrl.stopped(), "not a draining R1 SPOT grant")
        with lock(Path(st["pair"])/"gate.lock", wait=True):
            owner, job = owner_job(st)
            check(owner and owner["id"] == job_id and owner["generation"] == st["handoff"]["generation"]
                  and owner["queue"] == "spot" and job["name"] == "0390_d3_r1_s",
                  "R1 owner changed")
            f = Path(job["folder"])
            marker = f/"reserved_retire.json"
            check(not marker.exists() and ctrl.pbs.ready("reserved"), "already requested or queue unavailable")
            row = ctrl.pbs.observe(job)
            check(row["job_state"] == "R" and pbs.nodes_for(row) == 2
                  and live_owner(ctrl, st, owner, job), "SPOT allocation changed")
            proof = latest(ctrl, "r1")
            check(proof["checkpoint_identity"] == checkpoint_id and validated(ctrl, "r1", proof)
                  and covered(proof, None, f), "unsealed update or checkpoint changed")
            rec = dict(job=job_id, generation=owner["generation"], registration=st["registration"],
                       fallback=checkpoint_id, sealed=proof["next_rollout_id"], **stamp())
            write(marker, rec)
            event(ctrl.log, "R1_RETIRE_SPOT", receipt=rec)
            ctrl.pbs.command(["qdel", job_id])
            write(marker, dict(rec, ack=True))
            return rec


def reserved_retirement(ctrl, st, job, row, owner):
    """Match our explicit PBS cancellation without masking application failures."""
    f = Path(job["folder"])
    rec = read(f/"reserved_retire.json", {})
    if not (draining(ctrl, st) and rec.get("ack") is True
            and owner.get("queue") == job["queue"] == "spot"
            and owner.get("id") == rec.get("job") == job["id"]
            and owner.get("generation") == rec.get("generation") == st["handoff"]["generation"]
            and rec.get("registration") == st["registration"]
            and str(row.get("Exit_status")) in ("265", "271", "143", "-15")
            and ("terminated by " + pbs.ACCOUNT + "@") in (row.get("comment") or "")):
        return False
    proof = latest(ctrl, "r1")
    return (rec.get("fallback") == proof["checkpoint_identity"]
            and rec.get("sealed") == proof["next_rollout_id"] and covered(proof, None, f))


def journal(ctrl, name, state, token):
    path = ctrl.control/"history"/(name+"."+token+".json")
    if not path.exists():
        write(path,state)


def reset(ctrl,st):
    """After a T4 segment give two nodes first refusal on the next allocation."""
    h = st["handoff"]
    name = h["task"]
    journal(ctrl,name,st,h["generation"])
    st["spec"] = spec_for(ctrl,name,1)
    st["qualified"] = h["qualification"]
    st.pop("handoff")
    st["next_after"] = max(st.get("next_after",""),(now()+dt.timedelta(minutes=5)).isoformat())
    ctrl.save(st)


def finish(ctrl,st):
    h = st["handoff"]
    f = Path(h["folder"])
    if not (f/"handoff.json").exists():
        owner,job = owner_job(st)
        check(owner and owner["generation"] == h["generation"] and owner["id"] == h["id"]
              and live_owner(ctrl,dict(st,challenge=True),owner,job,waiting=True)
              and not active(g.writer(ctrl.root,h["task"])) and not ctrl.stopped(),
              "handoff owner changed")
        write(f/"handoff.json",h)
        event(ctrl.log,"T4_AUTHORIZED",**{"handoff":h})
    check(read(f/"handoff.json")==h, "handoff receipt drift")
    if not h["direct"] and not (f/"trial_retired.json").exists():
        try:
            retired=t4_snapshot.retire_snapshot(f/"trial/shadow",identity=h["identity"],
                     responses=int(h["task"][-1]),expected_source=h["qualification"])
            write(f/"trial_retired.json",dict(retired=retired, **stamp()))
        except Exception as exc:
            event(ctrl.log,"TRIAL_RETIRE_DEFERRED",folder=str(f),error=repr(exc))


def adopt(ctrl, st, ch, owner, trial):
    name=st["spec"]["task"]
    f=Path(owner["folder"])
    with lock(g.writer(ctrl.root,name)):
        check(not st["jobs"] and st["status"] in ("RETIRING","READY")
              and not ctrl.stopped() and owner_job(ch)[0] == owner, "writer conflict")
        proof=latest(ctrl,name)
        if trial and trial["parent"]==proof["checkpoint_identity"] and validated(ctrl,name,proof):
            proof=t4_snapshot.import_candidate(f/"trial/shadow",ctrl.root/"runs"/name,
                    identity=proof["identity"], responses=int(name[-1]),
                    expected_source=trial["checkpoint_identity"],expected_target=trial["parent"])
        check(proof["next_rollout_id"] >= (trial["start"] if trial else 2),"checkpoint regression")
        h=dict(task=name, id=owner["id"], folder=str(f), generation=owner["generation"],
               registration=st["registration"], status="PASS", direct=not trial,
               qualification=trial["checkpoint_identity"] if trial else ch["qualified"],
               identity=proof["identity"], resume=proof["next_rollout_id"],
               checkpoint_identity=proof["checkpoint_identity"], **stamp())
        journal(ctrl,name,st,"single_"+owner["generation"])
        st.update(spec=ch["spec"], pair=ch["pair"], status="OPEN", jobs=ch["jobs"],handoff=h,consecutive=0)
        for key in ("retiring","next_after","admission","refusals"):
            st.pop(key,None)
        check(accepted(ctrl,st), "invalid handoff")
        ctrl.save(st)
    finish(ctrl,st)


def restore_single(ctrl,st):
    old=st.pop("retiring",{})
    st["status"]="OPEN" if st["jobs"] else "READY"
    ctrl.save(st)
    event(ctrl.log,"T4_WITHDRAWN",retiring=old,task=st["spec"]["task"])


def advance(ctrl,st,ch):
    from . import t4_worker
    name=st["spec"]["task"]
    if st["status"] in ("BLOCKING","BLOCKED","DONE","FINISHING") or ctrl.stopped():
        ch["status"]="BLOCKING"
        ctrl.save(ch)
        for j in ch["jobs"].values():
            write(Path(j["folder"])/"abort.json",dict(reason=st["status"],**stamp()))
        return
    contender,cj=owner_job(ch)
    if not contender or ch["status"]!="OPEN":
        if st["status"]=="RETIRING":
            restore_single(ctrl,st)
        return
    if not live_owner(ctrl,ch,contender,cj,waiting=True):
        return
    cf=Path(cj["folder"])
    token=contender["generation"]
    if st["status"]=="RETIRING" and st["retiring"]["generation"]!=token:
        restore_single(ctrl,st)
        return
    if read(cf/"waiting.json")["direct"]:
        check(cj.get("qualified") and ch.get("qualified"), "missing prior qualification")
        if (cf/"qualify.json").exists():
            return
        trial=None
    else:
        trial=t4_worker.verify(cf)
        check(trial["identity"]==options(ctrl)["identities"][name] and trial["generation"]==token
              and trial["id"]==cj["id"] and trial["release"]==Path(pbs.effective_spec(ch, cj)["release"]).name,
              "stale qualification")
    gate=Path(st["pair"])/"gate.lock" if st["jobs"] else ctrl.control/(name+".empty.lock")
    with lock(gate,wait=True):
        old,job=owner_job(st)
        if old and not trial:
            write(cf/"qualify.json",dict(task=name,competitor=old["id"],**stamp()))
            return
        if st["status"]!="RETIRING":
            if old:
                if not live_owner(ctrl,st,old,job):
                    return
                proof=latest(ctrl,name)
                if not validated(ctrl,name,proof) or not covered(proof,trial,Path(job["folder"])):
                    return
            if ctrl.stopped():
                return
            st.update(status="RETIRING",retiring=dict(generation=token,candidate=cj["id"],
                      old_job=old["id"] if old else None,**stamp()))
            ctrl.save(st)
            event(ctrl.log,"T4_READY_TO_SWITCH",task=name,intent=st["retiring"],trial=trial)
        if old:
            f=Path(job["folder"])
            check(trial and old["id"]==st["retiring"]["old_job"] and
                  contender["id"]==st["retiring"]["candidate"], "stale handoff intent")
            # Fence and revoke only the precise old job, never a job matched by its name.
            marker=f/"t4_retire.json"
            if marker.exists():
                rec=read(marker)
                check(rec["job"]==old["id"] and rec["candidate"]==cj["id"],"retirement changed")
                if rec.get("ack") or (now()-dt.datetime.fromisoformat(rec["utc"])).total_seconds()<180:
                    return
            if not live_owner(ctrl,st,old,job):
                return
            for item,n in [(job,1),(cj,2)]:
                row=ctrl.pbs.observe(item)
                if row["job_state"]!="R" or pbs.nodes_for(row)!=n:
                    return
            proof=latest(ctrl,name)
            if (not live_owner(ctrl,ch,contender,cj,waiting=True) or not live_owner(ctrl,st,old,job)
                    or not validated(ctrl,name,proof) or not covered(proof,trial,f) or ctrl.stopped()):
                return
            rec=dict(job=old["id"],candidate=cj["id"],trial=trial["checkpoint_identity"],
                     fallback=proof["checkpoint_identity"],sealed=proof["next_rollout_id"],**stamp())
            write(marker,rec)
            event(ctrl.log,"T4_RETIRE_SINGLE",**{"receipt":rec})
            ctrl.pbs.command(["qdel",old["id"]])
            write(marker,dict(rec,ack=True))
            return
        if st["jobs"] or active(g.writer(ctrl.root,name)):
            return
        if ctrl.pbs.observe(cj)["job_state"]=="R" and live_owner(ctrl,ch,contender,cj,waiting=True):
            adopt(ctrl,st,ch,contender,trial)


def tick(ctrl,states):
    options(ctrl)
    extra=[]
    for st in reversed(states):  # Preserve R4 priority for dual-node attempts.
        name=st["spec"]["task"]
        path=g.record(ctrl.root,name,True)
        ch=read(path)
        if st["spec"]["nodes"]==2:
            # A promoted pair is reconciled only as the formal task, even on crash recovery.
            if ch and ch["status"]!="ADOPTED":
                check(ch.get("pair")==st["pair"], "pending foreign contender")
                ch.update(status="ADOPTED",jobs={})
                ctrl.save(ch)
            if st["status"]=="OPEN" and st["jobs"]:
                finish(ctrl,st)
            if st["status"]!="READY":
                continue
            reset(ctrl,st)
        if not ch or ch["status"]=="ADOPTED":
            if st["status"] not in ("OPEN","READY") or ctrl.stopped():
                continue
            proof=latest(ctrl,name)
            if proof["next_rollout_id"]>=199:
                continue
            ch=dict(spec=spec_for(ctrl,name,2),challenge=True,registration=st["registration"],
                    qualified=st.get("qualified"),status="READY",jobs={},created=stamp(),
                    segment=st["segment"],external_count=0,consecutive=0)
            if st.get("next_after") and st.get("last_terminal",{}).get("result","").startswith("EXTERNAL"):
                ch["next_after"]=min(st["next_after"],(now()+dt.timedelta(seconds=30)).isoformat())
            ctrl.save(ch)
        ch=bound_candidate(ctrl,st)
        if ch["status"] not in g.END:
            ctrl.reconcile(ch)
        advance(ctrl,st,ch)
        if st["spec"]["nodes"]!=2:
            extra.append(ch)
        else:
            ch.update(status="ADOPTED",jobs={})
            ctrl.save(ch)
    return extra
