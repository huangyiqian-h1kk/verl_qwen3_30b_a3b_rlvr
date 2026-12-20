"""Real-reward influence for four-domain on-policy distillation."""
JOINT_ARMS = ("probe", "a", "b")
ARMS = (*JOINT_ARMS, "single_probe")
PROBES = frozenset(("probe", "single_probe"))
