"""Identical numerical limits for GPU checks and the CPU-only PBS guardian."""
import math

from d4_teachers.common import need as require


def check_gradient_noise(diagnostic):
    # Absolute bounds on relative L2 error backstop a tolerance informed
    # by the native repeat. Regrouping changes BF16 order and MoE routing.
    repeat = diagnostic["native_repeat_relative"]
    tolerance = min(0.10, max(0.025, repeat * 5))
    for key, bound in (("native_repeat_relative", 0.035),
                       ("delayed_relative", tolerance),
                       ("merged_relative", tolerance),
                       ("direct_relative", tolerance),
                       ("direct_vs_merged_relative", tolerance),
                       ("direct_repeat_relative", tolerance)):
        value = diagnostic[key]
        require(math.isfinite(value) and 0 <= value <= bound,
                f"gradient mismatch {key}={value} exceeds {bound}")
    return tolerance
