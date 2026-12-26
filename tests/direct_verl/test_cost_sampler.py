"""CPU continuity checks for both sampling clocks and all measured draws."""
import csv
from itertools import islice
import os
from pathlib import Path

import pytest
from torchdata.stateful_dataloader import StatefulDataLoader

from d4_mopd.spec import load_spec
from d4_teachers.common import file_sha
from direct_verl import cost_sampler as cs


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "benchmarks/d3_real_160_kl_replay.csv"
UPSTREAM = Path(os.environ.get("D3MOPD_UPSTREAM", ROOT.parent / "d3_ops_20261218/D3"))


@pytest.fixture(scope="module")
def rows():
    return [dict(domain=d, sample_id=f"{d}-{i}", mopd_split="train") for d in cs.DOMAINS for i in range(10000)]


def test_archive_bound():
    assert file_sha(ARCHIVE) == cs.HISTORY_SHA
    with ARCHIVE.open() as fp:
        records = list(csv.DictReader(fp))
    assert len(records) == 160
    assert [int(r["step"]) for r in records if r["refresh"] == "True"] == list(range(20, 161, 10))


@pytest.fixture(scope="module")
def replay_csv(tmp_path_factory, rows):
    if not UPSTREAM.is_dir():
        pytest.skip("Set D3MOPD_UPSTREAM to the pinned author checkout")
    # Replace only the archived prompt inventory dependent fields. The 160 KL
    # vectors and update schedule are real; ordered prompt IDs here are fixtures.
    path = tmp_path_factory.mktemp("fixture") / "history.csv"
    sampler = cs.D3Sampler(rows, load_spec(), UPSTREAM)
    with ARCHIVE.open() as source, path.open("w") as out:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()
        for step, row in enumerate(reader, 1):
            list(islice(iter(sampler), cs.BATCH))
            rec = sampler.commit(step, {d:float(row["kl_" + d]) for d in cs.DOMAINS})
            row["ordered_ids_sha256"] = rec["ordered_ids"]
            row.update({"n_" + d:rec["counts"][d] for d in cs.DOMAINS})
            writer.writerow(row)
    return path


def next_draw(plan, it, rows, step):
    batch = next(it).tolist()
    return plan.bind(step, [rows[i]["sample_id"] for i in batch], [rows[i]["domain"] for i in batch])


@pytest.mark.parametrize("case", ["single", "dual", "vanilla", "d3"])
def test_real_loader_window_and_unused_lookahead(rows, replay_csv, monkeypatch, case):
    monkeypatch.setattr(cs, "HISTORY_SHA", file_sha(replay_csv))
    plan = cs.CostSampler(rows, load_spec(), UPSTREAM, replay_csv, case)
    loader = StatefulDataLoader(range(len(rows)), sampler=plan.sampler, drop_last=True,
                                batch_size=cs.BATCH, num_workers=0)
    assert len(loader) == 200
    it = iter(loader)
    for step in range(171, plan.end + 1):
        draw = next_draw(plan, it, rows, step)
        assert draw["sampler_step"] == step - (10 if case == "d3" else 0)
        if case != "d3":
            assert draw["counts"] == dict.fromkeys(cs.DOMAINS, 512)
        kl = None if case == "vanilla" else {d:.14*j+.15 for j,d in enumerate(cs.DOMAINS)}
        event = plan.commit(step, kl)
        if case != "vanilla":
            assert bool(event["d3"]["diagnostic"]["updated"]) == (step == plan.end)
            assert ("shadow_next_draw" in event) == (case in cs.PROBES)
        with pytest.raises(RuntimeError):
            plan.commit(step, kl)
    last = next_draw(plan, it, rows, plan.end + 1)
    if case == "d3":
        assert last["ratios"] == event["d3"]["next_ratios"]
        assert last["sampler_step"] == 171
    else:
        assert last["counts"] == dict.fromkeys(cs.DOMAINS, 512)
    with pytest.raises(RuntimeError):
        plan.commit(plan.end + 1, kl)


def test_provenance_and_draw_guards(rows, tmp_path):
    with pytest.raises(RuntimeError, match="replay mismatch"):
        if not UPSTREAM.is_dir():
            pytest.skip("Requires pinned author checkout")
        cs.CostSampler(rows, load_spec(), UPSTREAM, ARCHIVE, "d3")
    bad = tmp_path / "tampered.csv"
    bad.write_bytes(ARCHIVE.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="history"):
        cs.CostSampler(rows, load_spec(), UPSTREAM, bad, "dual")
    plan = cs.CostSampler(rows, load_spec(), UPSTREAM, None, "vanilla")
    indices = list(islice(iter(plan.sampler), cs.BATCH))
    ids = [rows[i]["sample_id"] for i in indices]
    domains = [rows[i]["domain"] for i in indices]
    with pytest.raises(RuntimeError, match="order"):
        plan.bind(171, ids[::-1], domains)
    plan.bind(171, ids, domains)
    with pytest.raises(RuntimeError, match="stale"):
        plan.bind(171, ids, domains)
    with pytest.raises(RuntimeError, match="exclude"):
        plan.commit(171, dict.fromkeys(cs.DOMAINS, 1.))
