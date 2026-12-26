"""One asynchronous, bounded dispatch queue for single-turn Direct generation.

A native vLLM engine can run up to 16 sequences. Keep four additional requests
ready at each engine and leave the rest unassigned until a slot frees up.
All routing timestamps originate in one process, including the last completions.
"""
import asyncio
import heapq
import time
from collections import Counter

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import _need

BATCH = 2048
VALIDATION_BATCH = 8
VALIDATION_BATCHES = 1024 // VALIDATION_BATCH
WINDOW = 16 + 4
# Even if all 2048 acquire RPCs arrive first, their release RPCs must run.
CONCURRENCY = 2 * BATCH + 16


DUAL_FIRST_STEP = {"a": 55, "b": 80}


def dual_training_start(step, arm=None):
    """Validate the arm at admission. Shared dispatchers only see the step."""
    first = min(DUAL_FIRST_STEP.values()) if arm is None else DUAL_FIRST_STEP.get(arm)
    return first is not None and type(step) is int and first <= step <= 200 and step % 5 == 0


class SlotRouter:
    """Async Ray actor. A synchronous queue mutation is atomic on its event loop."""

    def __init__(self, servers, start=0, means=None, validation_batch=VALIDATION_BATCH, fast_validation=False,
                 *, dual_recovery=False, dual_training=False, cost_limit=None):
        _need(validation_batch in (VALIDATION_BATCH, 1024), "Unsupported validation window")
        self.validation_batch = validation_batch
        self.validation_rounds = 1024 // validation_batch
        self.servers = list(servers)
        _need(type(dual_recovery) is bool and type(dual_training) is bool
              and not (dual_recovery and dual_training), "Conflicting dual rollout modes")
        self.cost_limit = cost_limit
        if cost_limit is not None:
            _need(not (dual_recovery or dual_training or fast_validation) and len(self.servers) == 4
                  and type(start) is int and type(cost_limit) is int and cost_limit in (174, 180)
                  and 170 <= start < cost_limit and validation_batch == VALIDATION_BATCH,
                  "Invalid two-node cost rollout segment")
        elif dual_recovery or dual_training:
            _need(len(self.servers) == 4 and fast_validation
                  and (start == 55 if dual_recovery else dual_training_start(start)),
                  "Unexpected two-node rollout fleet or starting step")
        else:
            _need(len(self.servers) in (6, 8), "Unexpected rollout fleet")
        self.dual_recovery = dual_recovery
        self.dual_training = dual_training
        self.start = start
        # A standalone 1024-prompt replay must still reject any training draw.
        _need(type(fast_validation) is bool and
              (not fast_validation or (validation_batch == 1024 and len(self.servers) in (4, 6))),
              "Invalid live validation window")
        self.fast_validation = fast_validation
        _need(type(start) is int and 0 <= start <= 200 and
              (not means if not start or (cost_limit is not None and start == 170) else set(means or {}) == set(DOMAINS) and
               all(type(v) is int and 0 < v < 65536 for v in means.values())),
              "Missing or stale rollout history")
        self.step = None
        self.last = start
        self.means = dict(means or {})
        self.validation_batches = 0

    def begin(self, step, version, domains, validation=False):
        _need(self.step is None and version == self.last and step == version + int(not validation),
              "Unfinished draw or stale policy")
        if self.cost_limit is not None:
            _need(not validation and step <= self.cost_limit, "Unexpected cost replay draw")
        if self.dual_recovery:
            _need(version == 55 and (validation or self.validation_batches == 1),
                  "Expected fresh validation at 55 followed by a single update at 56")
        if validation:
            _need((step == 55 if self.dual_recovery else step % 10 == 0)
                  and len(domains) == self.validation_batch and set(domains) <= set(DOMAINS)
                  and self.validation_batches < self.validation_rounds, "Unexpected validation draw")
            if self.fast_validation:
                _need(Counter(domains) == dict.fromkeys(DOMAINS, 256), "Wrong validation domain counts")
        else:
            # Only the initial version may reuse an existing validation. The
            # trainer checks that receipt before the first training draw.
            if self.dual_training and version != self.start and version % 10 == 0:
                _need(self.validation_batches == 1, "Missing scheduled two-node validation")
            _need(step <= 200 and len(domains) == BATCH and set(domains) == set(DOMAINS)
                  and (self.validation_batch == VALIDATION_BATCH or self.fast_validation)
                  and self.validation_batches in (0, self.validation_rounds), "Incomplete Direct draw or validation")
        self.validation = validation
        self.step, self.version, self.domains = step, version, domains
        self.waiting, self.running = [], {}
        self.unique, self.request_ids, self.finished = set(), set(), {}
        self.slots = [dict(active=0, work=0, peak=0, prompts=0, prompt_tokens=0, response_tokens=0,
                           first_s=None, last_s=None) for _ in self.servers]
        self.started, self.deferred, self.high_water = time.monotonic(), 0, 0

    def _dispatch(self):
        while self.waiting:
            rank = min(range(len(self.slots)), key=lambda i: (self.slots[i]["active"],
                       self.slots[i]["work"], self.slots[i]["prompts"], i))
            slot = self.slots[rank]
            if slot["active"] == WINDOW:
                break
            cost, idx, key, prompt, limit, ready = heapq.heappop(self.waiting)
            _need(not ready.done(), "Abandoned rollout request")
            if slot["first_s"] is None:
                slot["first_s"] = time.monotonic() - self.started
            slot["active"] += 1
            slot["work"] -= cost
            slot["peak"] = max(slot["peak"], slot["active"])
            self.running[key] = (idx, rank, prompt, limit, cost)
            ready.set_result((rank, self.servers[rank]))

    async def acquire(self, request_id, index, prompt, limit):
        _need(self.step is not None and request_id and request_id not in self.request_ids
              and type(index) is int and 0 <= index < len(self.domains) and index not in self.unique
              and 0 < prompt < prompt + limit <= 65536, "Missing, duplicate or invalid Direct request")
        self.request_ids.add(request_id)
        self.unique.add(index)
        # Start expensive work early. Initially use the per-record budget.
        # Later use the previous draw's observed decode lengths by domain.
        estimate = prompt + (limit if self.validation else min(limit, self.means.get(self.domains[index], limit)))
        ready = asyncio.get_running_loop().create_future()
        heapq.heappush(self.waiting, (-estimate, index, request_id, prompt, limit, ready))
        self._dispatch()
        if not ready.done():
            self.deferred += 1
            self.high_water = max(self.high_water, len(self.waiting))
        return await ready

    def complete(self, request_id, rank, response, version):
        _need(request_id in self.running, "Unassigned or duplicate completion")
        index, owner, prompt, limit, cost = self.running[request_id]
        _need(owner == rank and type(response) is int and 0 < response <= limit
              and version == self.version, "Foreign, empty, over-budget or stale response")
        del self.running[request_id]
        slot = self.slots[rank]
        slot["active"] -= 1
        slot["work"] += cost
        slot["prompts"] += 1
        slot["prompt_tokens"] += prompt
        slot["response_tokens"] += response
        slot["last_s"] = time.monotonic() - self.started
        self.finished[index] = (prompt, response, rank)
        if self.validation and self.validation_batch == 1024 and len(self.finished) % 64 == 0:
            print(f"[val1024] decoded={len(self.finished)} queued={len(self.waiting)} "
                  f"assigned={len(self.running)}", flush=True)
        self._dispatch()

    def finish(self, step):
        _need(self.step == step and not self.waiting and not self.running
              and len(self.finished) == len(self.domains)
              and all((s["prompts"] > 0 or self.validation) and s["work"] == s["active"] == 0
                      for s in self.slots), "Undrained or idle rollout server")
        rows = [self.finished[i] for i in range(len(self.domains))]
        self.step = None
        if self.validation:
            # Validation never changes the training cursor or its predictors.
            self.validation_batches += 1
            return rows, dict(step=step, weight_step=self.version, batch=self.validation_batches,
                              window=WINDOW, deferred=self.deferred, queue_peak=self.high_water,
                              by_replica=[dict(rank=i, **s) for i,s in enumerate(self.slots)],
                              prompts_by_replica=[s["prompts"] for s in self.slots],
                              response_tokens=sum(s["response_tokens"] for s in self.slots))
        counts, totals = Counter(self.domains), Counter()
        for d, (_, r, _) in zip(self.domains, rows, strict=True):
            totals[d] += r
        prediction = self.means
        self.means = {d: round(totals[d] / counts[d]) for d in DOMAINS}
        self.last, self.validation_batches = step, 0
        times = [s["last_s"] for s in self.slots]
        report = dict(step=step, weight_step=self.version, window=WINDOW, deferred=self.deferred,
                      queue_peak=self.high_water, prior_mean_response=prediction,
                      prompts_by_replica=[s["prompts"] for s in self.slots],
                      by_replica=[dict(rank=i, **s) for i, s in enumerate(self.slots)],
                      response_tokens=sum(totals.values()), finish_gap_s=max(times)-min(times))
        return rows, report
