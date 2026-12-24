"""One asynchronous, bounded dispatch queue for single-turn Direct generation.

A native vLLM engine can run up to 16 sequences. Keep four additional requests
ready at each engine and leave the rest unassigned until a slot frees up.
All routing timestamps originate in one process, including the last completions.
"""
import asyncio
import heapq
import math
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

# Three-node A55 probe only. The native 16-sequence and token limits never change.
FLEET = 6
WAVE = FLEET * WINDOW
GATE_TARGET = 4 * WAVE
GATE_SECONDS = .25
END_WINDOW = 16 + 1


def tail_cost(prompt, limit, mean):
    """Ranking heuristic in decode units; no access to future response lengths.

    Give domains with long responses and ample remaining budget a head start.
    A prompt token is cheaper to prefill than a token is to decode. Treat these
    weights as probe parameters, not fitted predictions of seconds or tokens.
    """
    decode = min(limit, mean)
    return min(limit, decode + math.isqrt(decode * limit) // 4) + prompt // 8


def verify_tail(report):
    """Validate the A55 probe's telemetry independently of the legacy trace."""
    t = report.get("tail") or {}
    _need(report["step"] == 56 and report["weight_step"] == 55 and report["window"] == WINDOW
          and len(report["by_replica"]) == FLEET and t.get("policy") == "decode_risk_v1"
          and t.get("gate_target") == GATE_TARGET and t.get("gate_timeout_s") == GATE_SECONDS
          and t.get("end_window") == END_WINDOW, "Wrong tail scheduling probe")
    _need(0 < t["gate_requests"] <= GATE_TARGET and math.isfinite(t["gate_elapsed_s"])
          and t["gate_elapsed_s"] >= 0 and t["gate_reason"] == (
              "target" if t["gate_requests"] == GATE_TARGET else "timeout"), "Invalid rollout gate")
    ends = [r["last_s"] for r in report["by_replica"]]
    last = max(ends)
    _need(0 <= t["first_dispatch_s"] <= t["p95_finish_s"] <= t["p99_finish_s"] <= last < math.inf
          and math.isclose(t["first_dispatch_s"], min(r["first_s"] for r in report["by_replica"]))
          and math.isclose(last, t["last_finish_s"])
          and math.isclose(last - t["p95_finish_s"], t["last_5pct_s"])
          and math.isclose(sum(last - end for end in ends) / FLEET, t["mean_final_idle_s"])
          and 1 <= t["end_dispatches"] <= WAVE, "Invalid rollout tail timing")
    groups = t["dispatch_groups"]
    _need([r["count"] for r in groups] == [WAVE, BATCH-2*WAVE, WAVE]
          and sum(r["response_tokens"] for r in groups) == report["response_tokens"]
          and sum(r["prompt_tokens"] for r in groups) == sum(r["prompt_tokens"] for r in report["by_replica"])
          and all(set(r["domains"]) <= set(DOMAINS) and sum(r["domains"].values()) == r["count"]
                  and r["count"] <= r["response_tokens"] <= r["count"] * r["max_response"]
                  and 0 < r["max_response"] < 65536 and r["risk_sum"] >= r["count"]
                  and 0 <= r["limit_hits"] <= r["count"] for r in groups), "Incomplete tail workload")


def dual_training_start(step, arm=None):
    """Validate the arm at admission. Shared dispatchers only see the step."""
    first = min(DUAL_FIRST_STEP.values()) if arm is None else DUAL_FIRST_STEP.get(arm)
    return first is not None and type(step) is int and first <= step <= 200 and step % 5 == 0


class SlotRouter:
    """Async Ray actor. A synchronous queue mutation is atomic on its event loop."""

    def __init__(self, servers, start=0, means=None, validation_batch=VALIDATION_BATCH, fast_validation=False,
                 *, dual_recovery=False, dual_training=False, triple_probe=False):
        _need(validation_batch in (VALIDATION_BATCH, 1024), "Unsupported validation window")
        self.validation_batch = validation_batch
        self.validation_rounds = 1024 // validation_batch
        self.servers = list(servers)
        _need(type(dual_recovery) is bool and type(dual_training) is bool
              and not (dual_recovery and dual_training), "Conflicting dual rollout modes")
        _need(type(triple_probe) is bool and (not triple_probe or
              (not dual_recovery and not dual_training and len(self.servers) == FLEET and
               fast_validation and start == 55)), "Unexpected triple probe fleet or starting step")
        self.triple_probe = triple_probe
        if dual_recovery or dual_training:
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
              (not means if not start else set(means or {}) == set(DOMAINS) and
               all(type(v) is int and 0 < v < 65536 for v in means.values())),
              "Missing or stale rollout history")
        self.step = None
        self.last = start
        self.means = dict(means or {})
        self.validation_batches = 0

    def begin(self, step, version, domains, validation=False):
        _need(self.step is None and version == self.last and step == version + int(not validation),
              "Unfinished draw or stale policy")
        if self.dual_recovery or self.triple_probe:
            _need(version == 55 and (validation or self.validation_batches == 1),
                  "Expected fresh validation at 55 followed by a single update at 56")
        if validation:
            _need((step == 55 if self.dual_recovery or self.triple_probe else step % 10 == 0)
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
        self.optimize = self.triple_probe and not validation
        if self.optimize:
            self.gate_timer, self.gate_info = None, None
            self.dispatch_order, self.finish_times = [], []
            self.end_dispatches = 0

    def _open_gate(self, reason):
        self.gate_timer.cancel()
        self.gate_info = dict(gate_reason=reason, gate_requests=len(self.waiting),
                              gate_elapsed_s=time.monotonic()-self.first_arrival)
        # A timer callback has no caller to receive an exception. If a worker
        # vanished before dispatch, fail all waiters rather than stranding the
        # rest behind its canceled future. finish() still rejects this draw.
        if any(ready.cancelled() for *_, ready in self.waiting):
            from d4_mopd.phase_runtime import PhaseContractError
            for *_, ready in self.waiting:
                if not ready.done():
                    ready.set_exception(PhaseContractError("Abandoned rollout request at gate"))
            self.waiting.clear()
            return
        self._dispatch()

    def _dispatch(self):
        while self.waiting:
            rank = min(range(len(self.slots)), key=lambda i: (self.slots[i]["active"],
                       self.slots[i]["work"], self.slots[i]["prompts"], i))
            slot = self.slots[rank]
            # Keep the final wave assignable to the next available replica,
            # leaving just one request queued locally behind its 16 decodes.
            end = self.optimize and len(self.unique) == BATCH and len(self.waiting) <= WAVE
            if slot["active"] >= (END_WINDOW if end else WINDOW):
                break
            cost, idx, key, prompt, limit, ready = heapq.heappop(self.waiting)
            _need(not ready.done(), "Abandoned rollout request")
            if slot["first_s"] is None:
                slot["first_s"] = time.monotonic() - self.started
            slot["active"] += 1
            slot["work"] -= cost
            slot["peak"] = max(slot["peak"], slot["active"])
            self.running[key] = (idx, rank, prompt, limit, cost)
            if self.optimize:
                self.dispatch_order.append((idx, -cost, limit))
                self.end_dispatches += int(end)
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
        if self.optimize:
            estimate = tail_cost(prompt, limit, self.means[self.domains[index]])
        ready = asyncio.get_running_loop().create_future()
        heapq.heappush(self.waiting, (-estimate, index, request_id, prompt, limit, ready))
        if self.optimize and self.gate_info is None:
            # Arrival order reflects RPC timing. Briefly collect work to rank
            # the first wave, but never wait for an entire batch or worker.
            if self.gate_timer is None:
                self.first_arrival = time.monotonic()
                self.gate_timer = asyncio.get_running_loop().call_later(GATE_SECONDS, self._open_gate, "timeout")
            if len(self.waiting) == GATE_TARGET:
                self._open_gate("target")
        else:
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
        if self.optimize:
            self.finish_times.append(slot["last_s"])
        self.finished[index] = (prompt, response, rank)
        if self.validation and self.validation_batch == 1024 and len(self.finished) % 64 == 0:
            print(f"[val1024] decoded={len(self.finished)} queued={len(self.waiting)} "
                  f"assigned={len(self.running)}", flush=True)
        self._dispatch()

    def _tail_report(self, times):
        def group(items):
            indices = [i for i, _, _ in items]
            responses = [self.finished[i][1] for i in indices]
            return dict(count=len(indices), domains=dict(Counter(self.domains[i] for i in indices)),
                        prompt_tokens=sum(self.finished[i][0] for i in indices),
                        response_tokens=sum(responses), max_response=max(responses),
                        risk_sum=sum(cost for _, cost, _ in items),
                        limit_hits=sum(self.finished[i][1] == limit for i, _, limit in items))

        last = max(times)
        p95 = self.finish_times[math.ceil(.95 * BATCH) - 1]
        return dict(policy="decode_risk_v1", gate_target=GATE_TARGET, gate_timeout_s=GATE_SECONDS,
                    **self.gate_info, end_window=END_WINDOW, end_dispatches=self.end_dispatches,
                    first_dispatch_s=min(s["first_s"] for s in self.slots),
                    p95_finish_s=p95, p99_finish_s=self.finish_times[math.ceil(.99 * BATCH) - 1],
                    last_finish_s=last, last_5pct_s=last - p95,
                    mean_final_idle_s=sum(last - end for end in times) / len(times),
                    dispatch_groups=[group(self.dispatch_order[:WAVE]), group(self.dispatch_order[WAVE:-WAVE]),
                                     group(self.dispatch_order[-WAVE:])])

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
        if self.optimize:
            report["tail"] = self._tail_report(times)
            verify_tail(report)
        return rows, report
