"""Short, read-only Mix170 benchmarks. The D³ clock is distinct from the model clock."""
from collections import Counter
import csv
from itertools import islice
from pathlib import Path
import time

from d3_mopd.curriculum import digest
from d3_verl.sampler import BATCH, DOMAINS, D3Sampler
from d4_mopd.spec import PlannedSampler
from d4_teachers.common import file_sha, need

START = 170
HISTORY = 160
PROBES = ("single", "dual")
HISTORY_SHA = "d78e11396d5e75cc0077c1eaa36c4c6b12dfdd367b8d386c72dea9a96b74f438"


def replay(sampler, history, until):
    """Replay the pinned R1 data order, actual quotas, targets and KL observations."""
    path = Path(history)
    need(file_sha(path) == HISTORY_SHA and until in (156, HISTORY) and sampler.cursor == 0,
         "Unrecognized D3 benchmark history")
    with path.open(encoding="utf-8-sig", newline="") as fp:
        entries = list(csv.DictReader(fp))
    need(len(entries) == HISTORY, "Incomplete D3 benchmark history")
    draws = iter(sampler)
    for step, row in enumerate(entries[:until], start=1):
        need(int(row["step"]) == step and row["order_ok"] == row["quota_ok"] == "True"
             and len(list(islice(draws, BATCH))) == BATCH, f"Incomplete D3 draw {step}")
        rec = sampler.commit(step, {d: float(row["kl_" + d]) for d in DOMAINS})
        need(rec["ordered_ids"] == row["ordered_ids_sha256"]
             and rec["counts"] == {d: int(row["n_" + d]) for d in DOMAINS}
             and str(bool(rec["diagnostic"]["updated"])) == row["refresh"]
             and all(abs(rec["ratios"][d] - float(row["target_" + d])) < 1.e-10 for d in DOMAINS),
             f"D3 replay mismatch at {step}")
    return sampler.state_dict()["sha256"]


class CostSampler:
    """Supply the native loader sampler. Bind the next draw *before* any generation.

    Probes always use the uniform Mix stream. Their independent shadow D³ sampler
    starts at 156 so an ordinary commit and a real window refresh both occur in
    the three measured batches. Its candidate indices never enter the loader.
    """
    def __init__(self, rows, spec, upstream, history, case):
        need(case in (*PROBES, "vanilla", "d3") and
             (spec["seed"], spec["train_batch_size"], spec["rollout_n"],
              spec["max_context_tokens"], spec["updates"]) == (42, BATCH, 1, 65536, 200)
             and Counter(r["domain"] for r in rows) == dict.fromkeys(DOMAINS, 10000)
             and all(r["mopd_split"] == "train" for r in rows), "Unexpected benchmark recipe or data")
        self.case = case
        self.end = START + (4 if case in PROBES else 10)
        self.ids = [r["sample_id"] for r in rows]
        self.domains = [r["domain"] for r in rows]
        self.mix = PlannedSampler(rows, spec, "domain_mix")
        self.mix.load_state_dict(dict(identity=self.mix.identity, cursor=START * BATCH))
        self.base = HISTORY if case == "d3" else 156 if case in PROBES else None
        self.d3 = None
        self.history_state = None
        if self.base is not None:
            self.d3 = D3Sampler(rows, spec, upstream)
            self.history_state = replay(self.d3, history, self.base)
        if case in PROBES:
            self._shadow_draw()
        self.sampler = self.d3 if case == "d3" else self.mix
        self.completed = START
        self.pending = None
        self.expected_ratios = self.d3.ratios if case == "d3" else dict.fromkeys(DOMAINS, .25)

    def _shadow_draw(self):
        before = time.monotonic()
        indices = list(islice(iter(self.d3), BATCH))
        seconds = time.monotonic() - before
        need(len(indices) == BATCH, "Invalid shadow sampler draw")
        return dict(seconds=seconds, ordered_ids=digest(self.d3.pending_ids),
                    ratios=self.d3.ratios, counts=self.d3.counts.copy())

    def bind(self, step, ids, domains):
        """Reject stale cursors and reordering, including the untrained endpoint."""
        need(self.pending is None and step == self.completed + 1 <= self.end + 1,
             "Duplicate, prefetched or stale benchmark draw")
        adaptive = self.case == "d3"
        sampler_step = step - START + HISTORY if adaptive else step
        need(self.sampler.cursor == sampler_step * BATCH, "Benchmark sampler cursor drift")
        if adaptive:
            expected, counts, ratios = self.d3.pending_ids, self.d3.counts, self.d3.ratios
        else:
            block = self.mix.indices[(step-1)*BATCH:step*BATCH]
            expected = [self.ids[i] for i in block]
            counts, ratios = dict.fromkeys(DOMAINS, BATCH//4), dict.fromkeys(DOMAINS, .25)
        need(len(ids) == BATCH and ids == expected and Counter(domains) == counts
             and ratios == self.expected_ratios, "Wrong benchmark prompts, order or target ratios")
        self.pending = ids
        self.draw = dict(model_step=step, sampler_step=sampler_step, ordered_ids=digest(ids),
                         counts=counts.copy(), ratios=ratios.copy())
        return self.draw

    def commit(self, step, kl):
        need(step == self.completed + 1 <= self.end and self.pending is not None,
             "Expected a single successful benchmark update")
        row = dict(draw=self.draw, applied=self.case == "d3")
        if self.d3 is not None:
            d3_step = self.base + step - START
            before = time.monotonic()
            rec = self.d3.commit(d3_step, kl)
            row.update(commit_seconds=time.monotonic()-before, d3=rec)
            need(bool(rec["diagnostic"]["updated"]) == (step == self.end),
                 "Wrong D3 refresh cadence")
            if self.case in PROBES:
                row["shadow_next_draw"] = self._shadow_draw()
            else:
                need(rec["ordered_ids"] == self.draw["ordered_ids"], "Wrong D3 observations")
                self.expected_ratios = rec["next_ratios"]
        else:
            need(kl is None, "Vanilla cost must exclude the D3 signal")
        self.pending = None
        self.completed = step
        return row

    def recover(self, receipts, step):
        """Recreate the exact pre-lookahead state, including the probes' pending shadow draw."""
        need(self.completed == START and START < step < self.end
             and len(receipts) == step - START, "Unexpected recovery range")
        for k, row in enumerate(receipts, START + 1):
            old = row["curriculum"]
            indices = list(islice(iter(self.sampler), BATCH))
            ids = [self.ids[i] for i in indices]
            domains = [self.domains[i] for i in indices]
            draw = self.bind(k, ids, domains)
            need(row["case"] == self.case and row["step"] == k and old["draw"] == draw,
                 "Changed recovery batch or order")
            new = self.commit(k, old["d3"]["kl"] if self.d3 is not None else None)
            need(new["applied"] == old["applied"], "Changed curriculum mode")
            if self.d3 is not None:
                for key in ("step", "ordered_ids", "counts", "kl", "ratios", "next_ratios"):
                    need(new["d3"][key] == old["d3"][key], "Changed D3 replay")
            if self.case in PROBES:
                for key in ("ordered_ids", "counts", "ratios"):
                    need(new["shadow_next_draw"][key] == old["shadow_next_draw"][key],
                         "Changed shadow sampler")
