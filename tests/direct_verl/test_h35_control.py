from pathlib import Path
from types import SimpleNamespace as NS
import sys
import os

import pytest
from direct_verl import engine, h35_control as hc, pack22_math as hm, p01_control as c, scale_engine as wire

# Share the PBS and worker simulators used by the original diagnostics.
sys.path.insert(0, str(Path(__file__).parent))
try:
    from test_p01_control import Client, env
    from test_spot2_reward import metrics
finally:
    sys.path.pop(0)


@pytest.fixture
def isolated(env, monkeypatch):
    base = env / ("direct_pack22_" + c.REV)
    monkeypatch.setattr(c, "BASE", base)
    c.write(base / "prepared.json", dict(revision=c.REV, cases=dict(a10="pinned")))
    c.write(base / "enabled.json", dict(proof=c.sha(base / "prepared.json")))
    return base / "a10"


def test_two_queues_single_experiment(isolated, monkeypatch):
    cl = Client()
    for _ in range(2):
        for case in c.CASES:
            c.cycle(case, cl)
    assert c.scheduled_cases() == ("a10",)
    assert len(cl.jobs) == 2
    assert {v["name"] for v in cl.jobs.values()} == {"0390_pc_a10r", "0390_pc_a10s"}
    for job in cl.jobs.values():
        f = Path(job["folder"])
        req = c.read(f / "request.json")
        assert req["schema"] == hc.SCHEMA and req["start"] == 10 and req["limit"] == 11
        assert req["nodes"] == 2 and req["hours"] == 3 and f.parents[1] == isolated
        assert "select=2" in (f / "stage.pbs").read_text()
    with pytest.raises(c.pbs.Unknown):
        c.name("b50", "spot")
    cl.rows["2.pbs1"] = dict(job_state="R")
    c.write(isolated / "owner.json", dict(id="2.pbs1",queue="reserved"))
    for n, mode in enumerate(hm.ROUNDS[:4], 1):
        c.write(isolated / "grad" / f"{mode}.json", {})
        c.cycle("a10", cl)
        assert cl.retired == ([] if n < 4 else ["1.pbs1"])
    cl.rows["2.pbs1"] = dict(job_state="F", Exit_status=271, comment="terminated by root@login3")
    c.cycle("a10", cl)
    assert list(cl.jobs)[-1] == "3.pbs1" and cl.jobs["3.pbs1"]["queue"] == "spot"
    monkeypatch.setattr(c.time, "time", lambda: c.read(isolated / "reserved_retry.json")["after"] + 1)
    c.cycle("a10", cl)
    assert cl.jobs["4.pbs1"]["queue"] == "reserved" and len(c.progress(isolated)["rounds"]) == 4
    assert len(cl.jobs) == 4


def test_foreign_proof_denied(isolated):
    c.write(isolated.parent / "prepared.json", dict(revision=c.REV,cases={"a10":"ok","a55":"foreign"}))
    with pytest.raises(c.pbs.Unknown):
        c.scheduled_cases()


def test_atomic_links_fail_closed(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "cache"
    src.mkdir()
    for k in ["scores.bin","complete.json"] + [f"{i:04d}.bin" for i in range(2048)]:
        (src / k).write_bytes(b"data")
    hc.link_cache(src, dst)
    hc.link_cache(src, dst)
    assert len(list(dst.iterdir())) == 2050 and (dst/"0031.bin").samefile(src/"0031.bin")
    (dst/"0031.bin").unlink()
    (dst/"0031.bin").write_bytes(b"data")
    with pytest.raises(c.pbs.Unknown, match="Replaced"):
        hc.link_cache(src, dst)
    assert (src/"0031.bin").read_bytes() == b"data"


def enable(root, monkeypatch):
    monkeypatch.setenv("DIRECT_P01_DIR", str(root))
    monkeypatch.setenv("DIRECT_P01_CASE", "a10")
    c.write(root / "h35.json", {"schema": hc.SCHEMA})


def diagnostic():
    m = metrics(11)
    m.pop("adam_seconds")
    m.pop("load_optimizer_seconds")
    m.update(h35_no_update=1, h35_natural_norm=.6, optimizer_steps=0, scheduler_steps=0)
    return m


def test_no_optimizer_or_scheduler(isolated, monkeypatch):
    enable(isolated, monkeypatch)
    a = engine.ActorUpdate.__new__(engine.ActorUpdate)
    a.step = 11
    a.details = diagnostic()
    a.advance = a.apply = lambda: pytest.fail("touched optimizer or scheduler")
    with pytest.raises(RuntimeError, match="H35"):
        a.optimizer_step()
    assert a.scheduler_step() is None
    m = a.details
    result = NS(meta_info={"metrics":{engine.PREFIX+k:v for k,v in m.items()}})
    assert engine.read_result(result)["status"] == "PASS"
    assert wire.verify_metrics(m, 11, training=True, optimized_dual=True)
    for bad in ({"adam_seconds":.2},{"scheduler_steps":1},{"optimizer_steps":1},{"h35_no_update":0}):
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**m, **bad}, 11, training=True, optimized_dual=True)
    monkeypatch.delenv("DIRECT_P01_CASE")
    with pytest.raises(RuntimeError):
        engine.read_result(result)


def test_no_sampler_commit(isolated, monkeypatch):
    from contextlib import nullcontext
    import torch
    from omegaconf import OmegaConf
    monkeypatch.syspath_prepend(os.environ.get("D4_MOPD_VERL_SRC", str(Path(__file__).resolve().parents[3] / "upstream_verl")))
    from direct_verl import trainer as tr, scale_reward, scale_scoring
    enable(isolated, monkeypatch)
    t = tr.Trainer.__new__(tr.Trainer)
    t.config = OmegaConf.create(dict(mopd=dict(p01="a10", segment_start=10, segment_limit=11,
            direct_arm="a", arm="direct_a", run_dir=str(isolated), scale_nodes=2, optimized_dual=True,
            dual_training=True, effective_spec={}, identity="a", manifest_path="m")))
    t.folder = isolated / "attempts" / "test"
    t.global_steps, t.expected_cursor = 11, 20480
    t.sampler = NS(pending_ids=list(range(2048)), counts={}, ratios={}, cursor=22528,
                   commit=lambda *_:pytest.fail("committed curriculum"))
    t.phase_runtime = NS(assert_training_ready=lambda:None, recorder=NS(stage=lambda *a,**k:nullcontext()))
    t.tokenizer = object()
    monkeypatch.setattr(tr,"check_batch", lambda *a,**kw:{})
    monkeypatch.setattr(tr,"domain_kl", lambda *a:{})
    monkeypatch.setattr(engine,"prepare_batch", lambda *a,**kw:None)
    monkeypatch.setattr(scale_scoring,"attach_rewards", lambda *a:dict(status="PASS"))
    m = {engine.PREFIX+k:v for k,v in diagnostic().items()}
    monkeypatch.setattr(scale_reward,"update",lambda *a:NS(meta_info={"metrics":dict(m,grad_norm=.6)}))
    batch = NS(batch=dict(influence_reward=torch.ones(2048), token_level_rewards=torch.zeros(2048)))
    with pytest.raises(tr.MeasurementDone):
        t._update_actor(batch)
    assert c.read(t.folder / "h35_measurement.json")["optimizer_steps"] == 0
    assert not (t.folder / "update_11.json").exists()


def test_interrupted_matrix_cannot_retire_spot_on_restart(isolated):
    root = isolated
    c.write(root/'owner.json', dict(folder=str(root/'attempts'/'new')))
    c.write(root/'grad'/'inputs.json', dict(run="r0",attempt="old"))
    for mode in hm.ROUNDS[:-1]:
        c.write(root/'grad'/(mode+'.json'), dict(run="r0"))
    assert c.progress(root)["rounds"] == ["repeat","self"]
    c.write(root/'grad'/'inputs.json', dict(run="r1",attempt="new"))
    c.write(root/'grad'/'natural.json', dict(run="r1"))
    assert c.progress(root)["rounds"] == ["natural","repeat","self"]
