"""CPU contracts for Reserved / SPOT transitions within one timing experiment."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from d4_mopd import DOMAINS
from d4_teachers.common import read, write
from direct_verl import cost_engine as ce, cost_runtime as run, cost_topology as top, scale_topology
from direct_verl.scale_rollout import SlotRouter
from test_cost_runtime import inputs, test_trace_includes_all_publications_and_no_validation as make_trace


def assignment(root, case="dual", method="dual_probe", step=172, queue="spot"):
    m, req = inputs(root, case, method)
    req.update(schema="verl-r1-cost-v2", queue=queue, queue_binding=queue)
    folder = Path(req["folder"])
    name = "b"*32 if step > 170 else ""
    write(folder / "restore.json", dict(step=step, attempt=name, identity=req["identity"]))
    if name:
        prior = folder.parent / name
        for i in range(171, step+1):
            write(prior / f"update_{i}.json",
                  dict(identity="test", case=case, method=method, step=i,
                       metrics={"actor/direct/cost_tolerance":.05,
                                "actor/direct/cost_native_repeat_relative":.01},
                       domains={d:dict(prompts=512, response_tokens=2560) for d in DOMAINS}))
    return m, req


@pytest.mark.parametrize("case,method", [(k, s) for k,v in top.METHODS.items() for s in v])
@pytest.mark.parametrize("queue", ["reserved", "spot"])
def test_restore_all_layouts(tmp_path, case, method, queue):
    step = 172 if method in ce.PROBES else 175
    m, req = assignment(tmp_path, case, method, step, queue)
    cfg = run.compose(m, req)
    c = cfg.mopd
    assert c.cost_resume_step == c.segment_start == step
    assert c.cost_queue == queue
    assert Path(c.cost_resume_folder) == tmp_path / "attempts" / ("b"*32)
    assert ce.schedule(c, method) == (method, step, req["limit"])
    assert ce.resume_tolerance(c, method) == (.05 if method in ce.PROBES else None)
    with top.install(cfg):
        if req["nodes"] == 2:
            means = scale_topology._resume_means(c)
            assert means == dict.fromkeys(DOMAINS, 5)
            router = SlotRouter(range(4), start=step, cost_limit=req["limit"], means=means)
            router.begin(step+1, step, list(DOMAINS)*512)
            assert router.means == means
            with pytest.raises(RuntimeError):
                SlotRouter(range(4), start=step, cost_limit=req["limit"])
    c.segment_start -= 1
    with pytest.raises(RuntimeError):
        ce.schedule(c, method)
    with pytest.raises(RuntimeError):
        top.mode(cfg)


@pytest.mark.parametrize("change", [dict(identity="bad"), dict(step=174), dict(step=0), dict(step=170),
                                    dict(attempt="../foreign"), dict(attempt=""), dict(step=172.)])
def test_reject_foreign_restore(tmp_path, change):
    _, req = assignment(tmp_path)
    path = Path(req["folder"]) / "restore.json"
    write(path, dict(read(path), **change))
    with pytest.raises(RuntimeError):
        top.restore_segment(req)


def test_wrong_queue_or_modified_calibration(tmp_path):
    m, req = assignment(tmp_path)
    with pytest.raises(RuntimeError):
        run.compose(m, dict(req, queue="reserved"))
    c = run.compose(m, req).mopd
    path = Path(c.cost_resume_folder) / "update_171.json"
    row = read(path)
    row["metrics"]["actor/direct/cost_tolerance"] = .1
    write(path, row)
    with pytest.raises(RuntimeError):
        ce.resume_tolerance(c, c.cost_method)


def test_refuse_success_without_restore_record(tmp_path):
    m, req = assignment(tmp_path, step=170, queue="reserved")
    assert run.compose(m, req).mopd.segment_start == 170
    (Path(req["folder"]) / "restore.json").unlink()
    with pytest.raises(FileNotFoundError):
        run.compose(m, req)


@pytest.mark.parametrize("case,method", [("dual", "dual_probe"), ("vanilla", "native"),
                                         ("single", "single_probe")])
def test_partial_and_resumed_trace_validated_separately(tmp_path, case, method):
    make_trace(tmp_path, case, method)
    _, req = assignment(tmp_path, case, method, 170, "reserved")
    folder = Path(req["folder"])
    path = folder / "phase_events.jsonl"
    # Existing fixture writes an intentional invalid trailing event. Split the valid trace.
    events = [json.loads(s) for s in path.read_text().splitlines()[:-1]]
    index = next(i for i, e in enumerate(events)
                 if e["stage"] == "student_weight_sync" and e["step"] == 172)
    path.write_text("".join(json.dumps(e)+"\n" for e in events[:index+1]))
    write(folder/"resume.json", dict(identity="test", step=170))
    assert top.verify_trace(req, end_step=172)["updates"] == 2
    with pytest.raises(RuntimeError):
        top.verify_trace(req)
    _, req = assignment(tmp_path, case, method, 172, "spot")
    rows = events[index:]
    if req["nodes"] == 2:
        rows = [events[0], events[index-1]] + rows
    path.write_text("".join(json.dumps(e)+"\n" for e in rows))
    with pytest.raises(RuntimeError, match="Resume differs"):
        top.verify_trace(req)
    write(folder/"resume.json", dict(identity="test", step=172))
    assert top.verify_trace(req)["updates"] == req["limit"]-172


def test_cooperative_exit_requires_same_attempt(tmp_path, monkeypatch):
    _, req = assignment(tmp_path, step=170, queue="reserved")
    folder = Path(req["folder"])
    saved = dict(attempt=folder.name, step=172)
    fake = SimpleNamespace(latest=lambda req:saved)
    monkeypatch.setitem(sys.modules, "direct_verl.cost_checkpoint", fake)
    write(folder / "yield.json", dict(saved, identity=req["identity"]))
    assert run._yielded(req, folder)["status"] == "YIELDED"
    saved["attempt"] = "another"
    with pytest.raises(RuntimeError):
        run._yielded(req, folder)
