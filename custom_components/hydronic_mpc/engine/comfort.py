"""Comfort temperature and passive-cooling dew-point protection."""
from __future__ import annotations

import math
from typing import Any


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def zone_window_u_pair(
    windows: Any,
    zone_id: str,
    shutter_closures: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Return (base_u_wk, shutter_effective_u_wk) window conductance for a zone."""
    total_base = 0.0
    total_eff = 0.0
    for w in windows:
        if w.zone_id != zone_id:
            continue
        area = w.area_m2
        if not math.isfinite(area) or area <= 0.0:
            continue
        u_w_base = 1.0 * float(area)
        u_w_eff = u_w_base
        if shutter_closures and w.shutter_entity:
            raw_c = shutter_closures.get(w.shutter_entity, 0.0)
            if raw_c is not None:
                c_val = float(raw_c)
                if math.isfinite(c_val):
                    closure = clamp(c_val, 0.0, 1.0)
                    u_w_eff *= 1.0 - 0.30 * closure
        total_base += u_w_base
        total_eff += u_w_eff
    return max(0.0, total_base), max(0.0, total_eff)


def zone_window_u_wk(
    windows: Any,
    zone_id: str,
    shutter_closures: dict[str, float] | None = None,
) -> float:
    """Estimate effective window heat-loss conductance (W/K) for a zone."""
    return zone_window_u_pair(windows, zone_id, shutter_closures)[1]


def envelope_radiant_offset_c(
    t_air: float,
    t_out_win: float,
    t_out_wall: float,
    u_out_eff_wk: float,
    c_slab_mj_k: float,
    window_eff_u_wk: float = 0.0,
    coeff: float = 1.0,
    window_base_u_wk: float | None = None,
) -> float:
    """Mean-radiant operative-temperature shift (°C) from cold/warm exterior walls & windows.

    Uses the heat-flux surface-film identity scaled by a 0.75 envelope-surface factor
    (excluding ~25% non-radiant ventilation/infiltration and floor-to-ground loss):
        U_surf = 0.75 * U_out_eff
        U_win_base = min(0.80 * U_surf, window_base_u_wk)
        U_wall = max(0, U_surf - U_win_base)
        U_win_eff = U_win_base * clamp(window_eff_u_wk / window_base_u_wk, 0, 1)
        Q_env = U_win_eff * (T_air - T_out_win) + U_wall * (T_air - T_out_wall)
        dT_op = -0.50 * coeff * Q_env / (7.7 * A_tot)
    """
    if not (
        math.isfinite(t_air)
        and math.isfinite(t_out_win)
        and math.isfinite(t_out_wall)
        and math.isfinite(u_out_eff_wk)
        and math.isfinite(c_slab_mj_k)
        and math.isfinite(window_eff_u_wk)
        and math.isfinite(coeff)
    ):
        return 0.0
    if window_base_u_wk is not None and not math.isfinite(window_base_u_wk):
        return 0.0
    if coeff <= 0.0 or u_out_eff_wk <= 0.0:
        return 0.0
    area_m2 = max(6.0, float(c_slab_mj_k) / 0.42)
    a_tot = 2.0 * area_m2 + 4.0 * math.sqrt(area_m2) * 2.7
    u_surf_total = 0.75 * float(u_out_eff_wk)
    raw_base = (
        max(0.0, float(window_eff_u_wk))
        if window_base_u_wk is None
        else max(0.0, float(window_base_u_wk))
    )
    u_win_base = min(0.80 * u_surf_total, raw_base)
    u_wall = max(0.0, u_surf_total - u_win_base)
    if raw_base > 0.0:
        shutter_ratio = clamp(max(0.0, float(window_eff_u_wk)) / raw_base, 0.0, 1.0)
        u_win_eff = u_win_base * shutter_ratio
    else:
        u_win_eff = 0.0
    q_env = u_win_eff * (t_air - t_out_win) + u_wall * (t_air - t_out_wall)
    raw_shift = -0.50 * float(coeff) * (q_env / (7.7 * a_tot))
    if not math.isfinite(raw_shift):
        return 0.0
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
