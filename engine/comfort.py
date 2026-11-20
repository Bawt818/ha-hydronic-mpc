"""Comfort temperature and passive-cooling dew-point protection."""
from __future__ import annotations

import math


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def operative_temperature(
    t_air: float,
    t_slab: float,
    alpha: float = 0.72,
    rh_pct: float | None = None,
    rh_coeff: float = 0.01,
) -> float:
    """Compute feels-like operative temperature combining air, slab radiant, and RH."""
    t_op = alpha * t_air + (1.0 - alpha) * t_slab
    if rh_pct is not None and math.isfinite(rh_pct):
        t_op += rh_coeff * clamp(rh_pct - 45.0, -20.0, 25.0)
    return t_op


def dew_point_c(t_air: float, rh_pct: float) -> float:
    """Compute dew point (°C) via Magnus-Tetens approximation."""
    rh = clamp(rh_pct, 1.0, 100.0)
    a = 17.625
    b = 243.04
    gamma = math.log(rh / 100.0) + (a * t_air) / (b + t_air)
    return (b * gamma) / (a - gamma)


def is_dew_point_safe(
    t_air: float | None,
    rh_pct: float | None,
    flow_in_temp: float | None,
    margin_c: float = 1.5,
) -> tuple[bool, float | None]:
    """Return (is_safe, dew_point_c). Unsafe triggers immediate cooling valve shutoff."""
    if (
        t_air is None
        or rh_pct is None
        or not math.isfinite(t_air)
        or not math.isfinite(rh_pct)
    ):
        return True, None
    dp = dew_point_c(t_air, rh_pct)
    if flow_in_temp is None or not math.isfinite(flow_in_temp):
        return True, dp
    return (flow_in_temp > dp + margin_c), dp
