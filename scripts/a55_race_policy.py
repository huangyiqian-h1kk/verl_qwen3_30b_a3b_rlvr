"""Decide between the two isolated A55 diagnostics, without issuing PBS commands."""

QUEUED = ("Q", "H", "W")
TERMINAL = ("F", "C")
KNOWN = QUEUED + TERMINAL + ("R", "E", "S")


def choose(reserved, spot, *, reserved_ready, spot_ready, halfway, first, repeated_admin=False):
    """Return an action for one validated observation of both tickets.

    For concurrent runs, first comes from PBS start times, with ties going to SPOT.
    The caller owns identity checks, terminal reconciliation and final rechecks.
    """
    if reserved not in KNOWN or spot not in KNOWN:
        return "review"
    if reserved in TERMINAL and spot in TERMINAL:
        return "both_terminal"
    if reserved in TERMINAL or spot in TERMINAL or reserved in ("E", "S") or spot in ("E", "S"):
        return "wait"
    if any(type(flag) is not bool for flag in (reserved_ready, spot_ready, halfway, repeated_admin)):
        return "review"
    if reserved in QUEUED and spot in QUEUED:
        return "wait"
    if reserved in QUEUED:
        return "cancel_reserved" if spot_ready and not halfway else "wait"
    if spot in QUEUED:
        return "cancel_spot" if reserved_ready and halfway else "wait"

    # Both are running. Keep the earlier run unless the Reserved run is
    # already halfway through or has a history of repeated interruptions.
    if halfway:
        return "cancel_spot" if reserved_ready else "wait"
    if first not in ("reserved", "spot"):
        return "review"
    if first == "spot" or repeated_admin:
        return "cancel_reserved" if spot_ready else "wait"
    return "cancel_spot" if reserved_ready and spot_ready else "wait"
