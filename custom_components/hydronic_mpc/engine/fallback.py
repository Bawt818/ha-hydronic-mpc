"""Pure-Python bang-bang hysteresis fallback controller for degraded operation.

Used in two situations:
1. Per-zone sensor loss past ``sensor_unavailable_timeout_minutes``:
   unhealthy active zones call ``hysteresis_valve_step()`` using the EKF's
   open-loop operative temperature while healthy zones continue normal MPC.
2. Full observer/optimizer runtime failure:
   ``build_fallback_decision()`` computes a safe decision for all zones using
   live sensor temps -> last-known temps -> neutral hold, while respecting
   ``min_dwell_minutes``, ``hard_overheat_c``, ``dew_point_guard_enabled``,
   and ``min_safe_flow`` — and leaving heat-source curve/offset untouched.
"""
from __future__ import annotations

import math
import time

from .comfort import is_dew_point_safe
from .models import ControlDecision, SystemConfig, TelemetrySnapshot
from .mpc.horizon import compute_safe_flow_bounds, pad_to_safe_flow


def hysteresis_valve_step(
    temp_c: float | None,
    target_c: float,
    current_open: bool,
    *,
    half_band_c: float,
    mode: str,
    now_ts: float,
    last_change_ts: float,
    dwell_s: float,
    hard_overheat_c: float | None = None,
) -> tuple[bool, str]:
    """Compute one deadband-hysteresis valve decision with dwell protection.

    Returns ``(valve_open, reason_code)``.
    In heating mode, ``hard_overheat_c`` triggers an immediate close bypassing
    ``dwell_s`` so a stuck-open valve never overheats a room.
    """
    if temp_c is None or not math.isfinite(temp_c):
        return (bool(current_open), "hold_no_temp")

    hb = max(0.05, float(half_band_c))
    cur = bool(current_open)

    if mode == "heat":
        if hard_overheat_c is not None and temp_c > target_c + hard_overheat_c:
            return (False, "overheat")
        desired = cur
        if temp_c <= target_c - hb:
            desired = True
        elif temp_c >= target_c + hb:
            desired = False
        if desired != cur and (now_ts - last_change_ts) < dwell_s:
            desired = cur
        return (desired, "hysteresis_open" if desired else "hysteresis_closed")

    if mode == "cool":
        desired = cur
        if temp_c >= target_c + hb:
            desired = True
        elif temp_c <= target_c - hb:
            desired = False
        if desired != cur and (now_ts - last_change_ts) < dwell_s:
            desired = cur
        return (desired, "hysteresis_open" if desired else "hysteresis_closed")

    return (False, "hvac_off")


def _resolve_fallback_reason(
    degraded_zones: list[str], solver_error: str | None
) -> str:
    if solver_error and degraded_zones:
        return "sensor_unavailable_and_solver_error"
    if solver_error:
        return "solver_error"
    if degraded_zones:
        return "sensor_unavailable"
    return "ok"


def _pick_temp(
    live: float | None, last_known: float | None
) -> float | None:
    if live is not None and math.isfinite(live):
        return float(live)
    if last_known is not None and math.isfinite(last_known):
        return float(last_known)
    return None


def build_fallback_decision(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    current_valves: dict[str, bool],
    last_change_ts: dict[str, float],
    now_ts: float,
    *,
    season_mode: str,
    last_known_temps: dict[str, float],
    zone_presets: dict[str, str] | None = None,
    zone_eco_heat: dict[str, float] | None = None,
    zone_eco_cool: dict[str, float] | None = None,
    degraded_zones: list[str] | None = None,
    solver_error: str | None = None,
) -> ControlDecision:
    """Build a safe hub-wide ControlDecision using bang-bang hysteresis.

    Leaves heat-source curve/offset untouched (``None`` / ``fallback_disabled``)
    so the heat pump or boiler stays on its native weather curve.
    """
    t_start = time.perf_counter()
    tuning = config.tuning
    profile = tuning.heat_source_profile
    dwell_s = tuning.min_dwell_minutes * 60.0
    half_band_c = tuning.fallback_hysteresis_c
    presets = zone_presets or {}
    eco_heat_map = zone_eco_heat or {}
    eco_cool_map = zone_eco_cool or {}
    degraded_list = list(degraded_zones or [])

    if season_mode == "off":
        eff_season = "off"
    elif season_mode == "cool":
        eff_season = "cooling"
    elif season_mode == "heat":
        eff_season = "heating"
    else:
        eff_season = "cooling" if telemetry.cooling_active else "heating"

    if eff_season == "off":
        fb_reason = "solver_error" if solver_error else "ok"
        return ControlDecision(
            season_mode="off",
            recommended_valves={z.id: False for z in config.zones},
            dew_point_locked={z.id: False for z in config.zones},
            predicted_6h_peak_c={},
            active_flow_fraction=0.0,
            recommended_hp_offset_k=None,
            recommended_target_temp_c=None,
            hp_control_reason="fallback_disabled",
            reason="solver_error_fallback" if solver_error else "season_off",
            solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
            zone_reasons={z.id: "hvac_off" for z in config.zones},
            thermal_demand=False,
            min_safe_flow_active=False,
            open_controlled_weight=0.0,
            open_uncontrolled_weight=0.0,
            fallback_active=bool(solver_error),
            fallback_reason=fb_reason,
            fallback_zones=[],
        )

    rec: dict[str, bool] = {}
    dp_locked: dict[str, bool] = {}
    zone_reasons: dict[str, str] = {}
    eligible: list[bool] = []
    prios: list[float] = []
    peak_map: dict[str, float] = {}
    eff_dp_margin = tuning.effective_dew_point_margin_c(profile)

    for z in config.zones:
        temp_c = _pick_temp(
            telemetry.zone_temps.get(z.id),
            last_known_temps.get(z.id),
        )
        if temp_c is not None:
            peak_map[z.id] = temp_c
        cur = bool(current_valves.get(z.id, False))
        last_ts = last_change_ts.get(z.id, 0.0)

        if eff_season == "heating":
            dp_locked[z.id] = False
            if z.hvac_mode != "heat":
                rec[z.id] = False
                zone_reasons[z.id] = "hvac_off"
                eligible.append(False)
                prios.append(-99.0)
                continue
            eco_heat = (
                eco_heat_map[z.id]
                if z.id in eco_heat_map
                else (
                    z.eco_heat_c
                    if z.eco_heat_c is not None
                    else max(15.0, z.target_heat_c - z.night_setback_c)
                )
            )
            target_c = eco_heat if presets.get(z.id) == "eco" else z.target_heat_c
            eligible.append(True)
            valve_on, r_code = hysteresis_valve_step(
                temp_c,
                target_c,
                cur,
                half_band_c=half_band_c,
                mode="heat",
                now_ts=now_ts,
                last_change_ts=last_ts,
                dwell_s=dwell_s,
                hard_overheat_c=tuning.hard_overheat_c,
            )
            rec[z.id] = valve_on
            zone_reasons[z.id] = f"fallback_{r_code}"
            prios.append((target_c - temp_c) if temp_c is not None else -50.0)
        else:
            rh = telemetry.zone_humidities.get(z.id)
            if tuning.dew_point_guard_enabled:
                if temp_c is None:
                    safe = False
                else:
                    safe, _ = is_dew_point_safe(
                        temp_c, rh, telemetry.flow_in_temp, margin_c=eff_dp_margin
                    )
            else:
                safe = True
            dp_locked[z.id] = not safe
            if z.hvac_mode != "cool":
                rec[z.id] = False
                zone_reasons[z.id] = "hvac_off"
                eligible.append(False)
                prios.append(-99.0)
                continue
            if not safe:
                rec[z.id] = False
                zone_reasons[z.id] = "dew_point_locked"
                eligible.append(False)
                prios.append(-99.0)
                continue
            target_c = (
                eco_cool_map.get(z.id, z.target_cool_c)
                if presets.get(z.id) == "eco"
                else z.target_cool_c
            )
            eligible.append(True)
            valve_on, r_code = hysteresis_valve_step(
                temp_c,
                target_c,
                cur,
                half_band_c=half_band_c,
                mode="cool",
                now_ts=now_ts,
                last_change_ts=last_ts,
                dwell_s=dwell_s,
            )
            rec[z.id] = valve_on
            zone_reasons[z.id] = f"fallback_{r_code}"
            prios.append((temp_c - target_c) if temp_c is not None else -50.0)

    total_unctrl_w = sum(u.hydraulic_weight for u in config.uncontrolled_zones)
    open_unctrl_w = sum(
        u.hydraulic_weight
        for u in config.uncontrolled_zones
        if telemetry.uncontrolled_valve_open.get(u.id, False)
    )
    active_now = (
        telemetry.cooling_active or (telemetry.hp_status.lower() == "cooling")
        if eff_season == "cooling"
        else (telemetry.compressor_on or telemetry.hp_status.lower() == "heating")
    )
    ao_w, _, eff_safe_w, force_safe_always = compute_safe_flow_bounds(
        config, eligible, active_now=active_now
    )

    safe_hold_ids: set[str] = set()
    if eff_safe_w > 1e-6 and (force_safe_always or any(rec.values())):
        rec_vec = [rec.get(z.id, False) for z in config.zones]
        padded = pad_to_safe_flow(rec_vec, config, eligible, eff_safe_w, prios)
        for i, z in enumerate(config.zones):
            if padded[i] and not rec_vec[i]:
                rec[z.id] = True
                zone_reasons[z.id] = "min_safe_flow_hold"
                safe_hold_ids.add(z.id)

    open_w = sum(z.hydraulic_weight for z in config.zones if rec.get(z.id, False))
    total_w = ao_w + sum(z.hydraulic_weight for z in config.zones) + total_unctrl_w
    thermal_demand = any(
        rec.get(z.id, False) and zone_reasons.get(z.id) != "min_safe_flow_hold"
        for z in config.zones
    ) or (open_unctrl_w > 1e-6)

    fb_reason = _resolve_fallback_reason(degraded_list, solver_error)
    return ControlDecision(
        season_mode=eff_season,
        recommended_valves=rec,
        dew_point_locked=dp_locked,
        predicted_6h_peak_c=peak_map,
        active_flow_fraction=(ao_w + open_w + open_unctrl_w) / max(0.1, total_w),
        recommended_hp_offset_k=None,
        recommended_target_temp_c=None,
        hp_control_reason="fallback_disabled",
        reason="solver_error_fallback" if solver_error else "fallback_hysteresis",
        solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
        coast_6h_peak_c=peak_map,
        zone_reasons=zone_reasons,
        thermal_demand=thermal_demand,
        min_safe_flow_active=bool(safe_hold_ids),
        open_controlled_weight=round(open_w, 3),
        open_uncontrolled_weight=round(open_unctrl_w, 3),
        fallback_active=bool(solver_error or degraded_list),
        fallback_reason=fb_reason,
        fallback_zones=degraded_list,
    )
