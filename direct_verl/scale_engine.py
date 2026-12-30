"""Bounded rank-paired transfer and CPU-readable Direct scale diagnostics.

Each peer constructs the expected tensor sequence locally. Only contiguous
data bytes are transferred, never remotely supplied shapes or Python objects.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import socket
import struct
import time
from contextlib import contextmanager

from d4_mopd import DOMAINS
from .scale_rollout import P01_CASES


CHUNK_BYTES = 16 << 20
TIMEOUT = 5400  # Includes the first step's sequential reference calculation.
LIMITS = {"scale_reward_relative": .10, "scale_merged_relative": .10,
          "scale_influence_relative": .20}


def p01_active(step):
    """Only isolated next-step diagnostics have this pair of environment keys."""
    import os
    case = os.environ.get("DIRECT_P01_CASE")
    return case in P01_CASES and bool(os.environ.get("DIRECT_P01_DIR")) and (
        type(step) is int and step == int(case[1:]) + 1)


def check(value, message):
    if not value:
        raise RuntimeError("Direct scale: " + message)


def h35_active(step):
    """Both packing measurements bypass Adam. Only A10 requires a frozen input archive."""
    if not p01_active(step):
        return False
    from .p01_rollout import _h35
    return _h35() or step == 1


def verify_metrics(metrics, step, *, training=False, dual_recovery=False, optimized_dual=False):
    """Require concurrent backwards, with optimizer disabled only for bound H35 measurements."""
    check(type(training) is bool and type(dual_recovery) is bool and type(step) is int
          and ((not training and step == 56) if dual_recovery else 1 <= step <= (200 if training else 2))
          and all(isinstance(x, (float, int)) and math.isfinite(x) for x in metrics.values()),
          "invalid scale step or nonfinite metrics")
    check(type(optimized_dual) is bool and metrics.get("scale_optimized_dual", 0) == int(optimized_dual)
          and (not optimized_dual or (training and not dual_recovery and (step > 55 or p01_active(step)))),
          "wrong optimized dual mode")
    reference = dual_recovery or (not training and step == 1)
    measurement = h35_active(step)
    check(metrics.get("h35_no_update", 0) == int(measurement)
          and (not measurement or (optimized_dual and step in (1, 11)
               and metrics.get("h35_natural_norm", 0) > 0 and "adam_seconds" not in metrics
               and "load_optimizer_seconds" not in metrics)), "wrong H35 measurement mode")
    updates = int(not measurement)
    required = dict(step=step, world_size=8, probe=0, verified=1, scale_transport_verified=1,
                    optimizer_steps=updates, scheduler_steps=updates, scale_reward_world=8,
                    scale_reward_optimizer_steps=0, scale_reward_scheduler_steps=0,
                    scale_weight_step=step-1, scale_baseline=int(reference))
    check(all(metrics.get(k) == v for k, v in required.items()), "incomplete scale receipt")
    check(metrics.get("scale_training", 0) == int(training), "wrong training mode")
    check(metrics.get("scale_dual_recovery", 0) == int(dual_recovery), "wrong recovery mode")
    check(all(metrics.get("scale_" + k, 0) > 0 for k in (
        "weight_bytes", "reward_bytes", "sync_seconds", "receive_seconds",
        "reward_seconds", "mopd_seconds", "overlap_seconds", "reward_peak_gib")),
        "missing worker transfer or overlap")
    check(metrics["scale_reward_bytes"] == metrics.get("bank_bytes_per_node")
          and metrics["scale_overlap_seconds"] <= min(
              metrics["scale_reward_seconds"], metrics["scale_mopd_seconds"]) + .001,
          "incorrect reward size or timing")
    counts = [metrics.get("prompts_" + d, -1) for d in DOMAINS]
    if training or dual_recovery:
        if measurement and step == 1:
            check(counts == [512]*4, "unexpected initial Direct A draw")
        # The trainer checks exact quotas against the live A/B sampler.
        check(all(n >= 4 and int(n) == n for n in counts) and sum(counts) == 2048,
              "wrong training batch")
        if dual_recovery:
            check(metrics.get("serial_reinforce_seconds", 0) > 0 and
                  all(metrics.get("serial_" + d + "_seconds", 0) > 0 for d in DOMAINS)
                  and metrics.get("scale_comparison_seconds", 0) > 0
                  and not any(k.startswith(("packing_", "pack_", "aligned_")) for k in metrics),
                  "missing same-rollout serial comparison or unexpected packing control")
        else:
            check(not any(k.startswith(("packing_", "pack_", "serial_", "aligned_")) for k in metrics)
                  and "scale_comparison_seconds" not in metrics,
                  "training executed calibration controls")
            if optimized_dual:
                check(metrics.get("preclip_norm", 0) > 0 and all(
                    metrics.get(stage + "_seconds", 0) > 0 for stage in
                    ("scale_merge", *(() if measurement else ("load_optimizer", "adam")),
                     *("scale_mopd_" + d for d in DOMAINS))),
                    "missing optimized training stages")
    else:
        check(counts == ([512]*4 if step == 1 else [939, 475, 369, 265]), "wrong scale batch")
    check(all("influence_" + d in metrics for d in DOMAINS), "missing influence")
    if reference and not dual_recovery:
        delta = metrics.get("packing_merged_relative", -1)
        tolerance = metrics.get("packing_tolerance", -1)
        check(.025 <= tolerance <= .1 and 0 <= delta <= tolerance,
              f"packed native vs merged error {delta}, tolerance {tolerance}")
    if reference:
        check(metrics.get("scale_reference_seconds", 0) > 0 and all(
            0 <= metrics.get(key, -1) <= value for key, value in LIMITS.items()),
            "serial and parallel Direct disagree")
    else:
        check(not set(LIMITS).intersection(metrics) and "scale_reference_seconds" not in metrics,
              "timed step included reference calculation")
    return True


def verify_shared_reward(folder, identity, step, metrics):
    """Require a fresh, complete offload report from the eight shared ranks."""
    from pathlib import Path
    from d4_teachers.common import read

    proof = read(Path(folder) / f"shared_reward_{step}.json")
    check(proof["identity"] == identity and proof["step"] == step == metrics["step"]
          and metrics["scale_weight_step"] == step - 1 and metrics["scale_optimized_dual"] == 1,
          "stale shared reward proof")
    rows = proof["workers"]
    check([row["rank"] for row in rows] == list(range(8))
          and sum(row["reward_bytes"] for row in rows) == metrics["scale_reward_bytes"],
          "incomplete shared rank coverage")
    for row in rows:
        offload, times = row["offload"], row["timings"]
        check(row["step"] == step and row["optimizer_steps"] == row["scheduler_steps"] == 0
              and row["weight_bytes"] == metrics["scale_weight_bytes"]
              and row["reward_bytes"] > 0 and offload["rank"] == row["rank"]
              and offload["threads"] == 1 and offload["buffers"] > 0
              and 0 <= offload["reserved_gib"] < math.inf,
              "invalid shared reward worker or retained GPU buffers")
        check([t["domain"] for t in times] == list(DOMAINS)
              and all(0 < t["backward_s"] < math.inf and 0 <= t["host_merge_s"] < math.inf
                      and t["cpu_threads"] == 1 for t in times), "missing reward domain timing")
    return True


def receive_into(sock, view):
    while view:
        size = sock.recv_into(view)
        check(size, "incomplete transfer")
        view = view[size:]


def recv(sock, n):
    buf = bytearray(n)
    receive_into(sock, memoryview(buf))
    return bytes(buf)


def listen(ip, step, rank):
    check(0 <= rank < 8 and type(step) is int and 1 <= step <= 200, "invalid rank/step")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((ip, 0))
        sock.listen(1)
        sock.settimeout(TIMEOUT)
        return sock, (step, rank, ip, sock.getsockname()[1], secrets.token_bytes(32))
    except BaseException:
        sock.close()
        raise


@contextmanager
def channel(endpoint, step, rank, server=None):
    check(endpoint[:2] == (step, rank), "misrouted worker")
    ip, port, token = endpoint[2:]
    sock = server.accept()[0] if server is not None else socket.create_connection((ip, port), 120)
    with sock:
        sock.settimeout(TIMEOUT)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if server is not None:
            check(secrets.compare_digest(recv(sock, len(token)), token), "foreign peer")
            sock.sendall(b"OK")
        else:
            sock.sendall(token)
            check(recv(sock, 2) == b"OK", "worker rejected")
        yield sock


def _bytes(tensor):
    import torch
    return memoryview(tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy())


def fingerprint(data, rank, step, dp, named, shards):
    """Match parameter ownership and the ordered, actual no-padding inputs."""
    ids = {id(param): key for key, param in named}
    layout = dict(step=step, rank=rank, dp=dp,
                  weights=[(key, list(p.shape), str(p.dtype)) for key, p in named],
                  shards=[(ids[id(s.param)], s.start, s.end, s.unique, s.expert) for s in shards])
    h = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode())
    for name in ("input_ids", "position_ids", "response_mask", "di_count", "di_domain",
                 "di_step", "influence_reward"):
        tensor = data[name]
        if tensor.is_nested:
            h.update(_bytes(tensor.offsets()))
            tensor = tensor.values()
        h.update(str((name, list(tensor.shape), str(tensor.dtype))).encode())
        h.update(_bytes(tensor))
    return h.digest()


def check_layout(sock, expected):
    sock.sendall(expected)
    check(recv(sock, len(expected)) == expected, "batch, version or shard layout mismatch")


def transfer(sock, tensors, sending, limit=CHUNK_BYTES):
    """Stream raw tensor bytes with a final digest and receiver acknowledgement."""
    import torch
    h = hashlib.sha256()
    size = 0
    buf = bytearray(limit) if not sending else None
    with torch.no_grad():
        for tensor in tensors:
            check(tensor.is_contiguous(), "non-contiguous transfer")
            data = tensor.detach().view(-1).view(torch.uint8)
            for chunk in data.split(limit):
                if not chunk.numel():
                    continue
                if sending:
                    view = _bytes(chunk)
                    sock.sendall(view)
                else:
                    view = memoryview(buf)[:chunk.numel()]
                    receive_into(sock, view)
                    # Blocking copy before reusing the receive buffer.
                    chunk.copy_(torch.frombuffer(view, dtype=torch.uint8), non_blocking=False)
                h.update(view)
                size += len(view)
    check(size > 0, "empty transfer")
    if sending:
        sock.sendall(h.digest())
        check(recv(sock, 2) == b"OK", "missing transfer acknowledgement")
    else:
        check(recv(sock, h.digest_size) == h.digest(), "tensor transport mismatch")
        sock.sendall(b"OK")
    return size


def start_reward(sock):
    """Estimate the remote-clock offset with the narrowest of three pings."""
    pings = []
    for _ in range(3):
        start = time.monotonic()
        sock.sendall(b"P")
        peer = struct.unpack("!d", recv(sock, 8))[0]
        end = time.monotonic()
        pings.append(((end-start)/2, (start+end)/2 - peer))
    error, offset = min(pings)
    sock.sendall(b"G")
    return error, offset


def wait_for_signal(sock):
    for _ in range(3):
        check(recv(sock, 1) == b"P", "missing clock probe")
        sock.sendall(struct.pack("!d", time.monotonic()))
    check(recv(sock, 1) == b"G", "missing start signal")


def send_timing(sock, start, end, peak):
    sock.sendall(struct.pack("!ddd", start, end, peak))


def get_timing(sock, calibration, start, end):
    error, offset = calibration
    first, last, peak = struct.unpack("!ddd", recv(sock, 24))
    # Contract the reward interval by the offset uncertainty at each end.
    overlap = min(last+offset-error, end) - max(first+offset+error, start)
    check(overlap > 0 and peak > 0, "reward and MOPD did not overlap")
    return dict(scale_reward_seconds=last-first, scale_mopd_seconds=end-start,
                scale_overlap_seconds=overlap, scale_clock_uncertainty=error,
                scale_reward_peak_gib=peak)
