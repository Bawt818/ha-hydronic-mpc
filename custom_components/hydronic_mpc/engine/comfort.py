"""Comfort temperature and passive-cooling dew-point protection."""
from __future__ import annotations

import math
from typing import Any


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def zone_window_u_wk(
    windows: Any,
    zone_id: str,
    shutter_closures: dict[str, float] | None = None,
) -> float:
    """Estimate effective window heat-loss conductance (W/K) for a zone."""
    total_u = 0.0
    for w in windows:
        if w.zone_id != zone_id:
            continue
        u_w = 1.0 * w.area_m2
        if shutter_closures and w.shutter_entity:
            closure = clamp(float(shutter_closures.get(w.shutter_entity, 0.0)), 0.0, 1.0)
            u_w *= 1.0 - 0.30 * closure
        total_u += u_w
    return max(0.0, total_u)


def envelope_radiant_offset_c(
    t_air: float,
    t_out_win: float,
    t_out_wall: float,
    u_out_eff_wk: float,
    c_slab_mj_k: float,
    window_eff_u_wk: float = 0.0,
    coeff: float = 1.0,
) -> float:
    """Mean-radiant operative-temperature shift (°C) from cold/warm exterior walls & windows.

    Uses the heat-flux surface-film identity:
        Q_env = U_win * (T_air - T_out_win) + U_wall * (T_air - T_out_wall)
        dT_mrt = -Q_env / (h_i * A_tot),  h_i = 7.7 W/(m^2*K)
        dT_op  = 0.50 * coeff * dT_mrt
    """
    if coeff <= 0.0 or u_out_eff_wk <= 0.0:
        return 0.0
    if not (math.isfinite(t_air) and math.isfinite(t_out_win) and math.isfinite(t_out_wall)):
        return 0.0
    area_m2 = max(6.0, float(c_slab_mj_k) / 0.42)
    a_tot = 2.0 * area_m2 + 4.0 * math.sqrt(area_m2) * 2.7
    u_win = min(0.80 * u_out_eff_wk, max(0.0, float(window_eff_u_wk)))
    u_wall = max(0.0, float(u_out_eff_wk) - u_win)
    q_env = u_win * (t_air - t_out_win) + u_wall * (t_air - t_out_wall)
    raw_shift = -0.50 * float(coeff) * (q_env / (7.7 * a_tot))
    return clamp(raw_shift, -1.0, 0.5)


def operative_temperature(
    t_air: float,
    t_slab: float,
    alpha: float = 0.72,
    rh_pct: float | None = None,
    rh_coeff: float = 0.01,
    env_offset_c: float = 0.0,
) -> float:
    """Compute feels-like operative temperature combining air, slab radiant, envelope radiant, and RH."""
    t_op = alpha * t_air + (1.0 - alpha) * t_slab
    if math.isfinite(env_offset_c):
        t_op += env_offset_c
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
