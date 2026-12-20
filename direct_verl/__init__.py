"""Real-reward influence for four-domain on-policy distillation."""
JOINT_ARMS = ("probe", "a", "b")
# Throughput diagnostics never qualify a training layout or calibrate A/B.
SCALE = {"scale3_probe": 3, "scale4_probe": 4}
ARMS = (*JOINT_ARMS, "single_probe", *SCALE)
PROBES = frozenset(("probe", "single_probe", *SCALE))
