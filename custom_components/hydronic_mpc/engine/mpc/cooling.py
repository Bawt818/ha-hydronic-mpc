"""Passive brine / hydronic cooling valve decision with dew-point and safe-flow guards."""
from __future__ import annotations

import time

from ..comfort import is_dew_point_safe, zone_window_u_pair
from ..fallback import hysteresis_valve_step
from ..models import ControlDecision, SystemConfig, TelemetrySnapshot
from ..observer import CoupledThermalObserver
from .horizon import compute_safe_flow_bounds, pad_to_safe_flow, zone_operative_temp


def decide_cooling(
    config: SystemConfig,
    observer: CoupledThermalObserver,
    telemetry: TelemetrySnapshot,
    q_sol_h: list[list[float]],
    current_valves: dict[str, bool],
    last_change_ts: dict[str, float],
    now_ts: float,
    t_start: float,
    zone_eco_cool: dict[str, float] | None = None,
    zone_presets: dict[str, str] | None = None,
    pv_surplus_w: float = 0.0,
) -> ControlDecision:
    """Compute passive or active cooling valve decisions with dew-point lock and safe-flow padding."""
    tuning = config.tuning
    profile = tuning.heat_source_profile
    is_active_cooling = profile.cooling_mode == "active"
    eff_dp_margin = tuning.effective_dew_point_margin_c(profile)
    pv_precool_bias = (
        0.35
        if (
            is_active_cooling
            and pv_surplus_w >= 0.5 * max(100.0, tuning.pv_hp_elec_power_w)
        )
        else 0.0
    )
    dwell_s = tuning.min_dwell_minutes * 60.0
    timeout_s = tuning.sensor_unavailable_timeout_minutes * 60.0
    rec: dict[str, bool] = {}
    dp_locked: dict[str, bool] = {}
    peak_6h: dict[str, float] = {}
    cool_eligible: list[bool] = []
    cool_deficit_map: dict[str, float] = {}
    has_cool_demand: dict[str, bool] = {}
    unhealthy_cool_zones: set[str] = set()
    k_3h = min(len(q_sol_h), max(1, 180 // max(10, tuning.step_minutes)))
    t_out_wall_0 = (
        observer.t_out_slow
        if observer.t_out_slow is not None
        else telemetry.outdoor_temp
    )

    for i, z in enumerate(config.zones):
        t_air = observer.t_air[i]
        rh = telemetry.zone_humidities.get(z.id)
        if tuning.dew_point_guard_enabled:
            safe, _ = is_dew_point_safe(
                t_air, rh, telemetry.flow_in_temp, margin_c=eff_dp_margin
            )
        else:
            safe = True
        dp_locked[z.id] = not safe

        win_base_u, win_eff_u = zone_window_u_pair(
            config.windows, z.id, telemetry.shutter_closures
        )
        u_eff_i = z.u_out_wk * observer.u_out_scale.get(z.id, 1.0)
        t_op = zone_operative_temp(
            z,
            t_air,
            observer.t_slab[i],
            telemetry.outdoor_temp,
            t_out_wall_0,
            u_eff_i,
            rh,
            win_base_u,
            win_eff_u,
            tuning,
        )
        peak_6h[z.id] = t_op

        if z.hvac_mode != "cool" or not safe:
            rec[z.id] = False
            cool_eligible.append(False)
            cool_deficit_map[z.id] = -99.0
            continue

        cool_eligible.append(True)
        cur = bool(current_valves.get(z.id, False))
        last_seen = observer._last_seen_temp_ts.get(z.id, now_ts)
        is_unhealthy = (telemetry.zone_temps.get(z.id) is None) and (
            (now_ts - last_seen) > timeout_s
        )
        is_eco_cool = (zone_presets or {}).get(z.id) == "eco"
        cool_target = (
            (zone_eco_cool or {}).get(z.id, z.target_cool_c)
            if is_eco_cool
            else z.target_cool_c - (0.0 if is_unhealthy else pv_precool_bias)
        )
        last_ts = last_change_ts.get(z.id, 0.0)
        if is_unhealthy:
            unhealthy_cool_zones.add(z.id)
            cool_deficit_map[z.id] = t_op - cool_target
            desired, _ = hysteresis_valve_step(
                t_op,
                cool_target,
                cur,
                half_band_c=tuning.fallback_hysteresis_c,
                mode="cool",
                now_ts=now_ts,
                last_change_ts=last_ts,
                dwell_s=dwell_s,
            )
            has_cool_demand[z.id] = desired
            rec[z.id] = desired
            continue

        mean_3h_sol_kw = (
            sum(q_sol_h[k][i] for k in range(k_3h)) / max(1, k_3h)
        ) / 1000.0
        # Positive cooling_priority_offset_c triggers upstairs zones earlier
        t_eff = (
            t_op
            + tuning.cool_solar_lead_c_per_kw * mean_3h_sol_kw
            + z.cooling_priority_offset_c
        )

        cool_deficit_map[z.id] = t_eff - cool_target
        has_cool_demand[z.id] = t_eff >= cool_target
        desired = cur
        if t_eff >= cool_target:
            desired = True
        elif t_eff <= cool_target - 0.30:
            desired = False

        if desired != cur and (now_ts - last_ts) < dwell_s:
            desired = cur
        rec[z.id] = desired

    total_unctrl_w = sum(u.hydraulic_weight for u in config.uncontrolled_zones)
    open_unctrl_w = sum(
        u.hydraulic_weight
        for u in config.uncontrolled_zones
        if telemetry.uncontrolled_valve_open.get(u.id, False)
    )
    is_cooling_now = telemetry.cooling_active or (telemetry.hp_status.lower() == "cooling")
    ao_w, _, eff_cool_safe_w, force_cool_safe_always = compute_safe_flow_bounds(
        config, cool_eligible, active_now=is_cooling_now
    )

    safe_hold_ids: set[str] = set()
    if eff_cool_safe_w > 1e-6 and (force_cool_safe_always or any(rec.values())):
        rec_vec = [rec.get(z.id, False) for z in config.zones]
        prios = [cool_deficit_map.get(z.id, -99.0) for z in config.zones]
        padded = pad_to_safe_flow(rec_vec, config, cool_eligible, eff_cool_safe_w, prios)
        for i, z in enumerate(config.zones):
            if padded[i] and not rec_vec[i]:
                rec[z.id] = True
                safe_hold_ids.add(z.id)

    open_w = sum(z.hydraulic_weight for z in config.zones if rec.get(z.id, False))
    total_w = ao_w + sum(z.hydraulic_weight for z in config.zones) + total_unctrl_w
    cool_reasons: dict[str, str] = {}
    for z in config.zones:
        if z.hvac_mode != "cool":
            cool_reasons[z.id] = "hvac_off"
        elif dp_locked.get(z.id, False):
            cool_reasons[z.id] = "dew_point_locked"
        elif z.id in unhealthy_cool_zones:
            if z.id in safe_hold_ids:
                cool_reasons[z.id] = "min_safe_flow_hold"
            elif rec.get(z.id, False):
                cool_reasons[z.id] = "sensor_unhealthy_hysteresis_open"
            else:
                cool_reasons[z.id] = "sensor_unhealthy_hysteresis_closed"
        elif rec.get(z.id, False):
            rem_cool_w = open_w - z.hydraulic_weight
            needed_for_cool_safe = (
                eff_cool_safe_w > 1e-6
                and (force_cool_safe_always or rem_cool_w > 1e-6)
                and (rem_cool_w + 1e-6) < eff_cool_safe_w
            )
            if z.id in safe_hold_ids or (
                needed_for_cool_safe and not has_cool_demand.get(z.id, False)
            ):
                safe_hold_ids.add(z.id)
                cool_reasons[z.id] = "min_safe_flow_hold"
            else:
                cool_reasons[z.id] = "cooling_demand"
        else:
            cool_reasons[z.id] = "at_target"

    thermal_demand = any(
        rec.get(z.id, False) and cool_reasons.get(z.id) != "min_safe_flow_hold"
        for z in config.zones
    ) or (open_unctrl_w > 1e-6)
    if not is_active_cooling:
        cool_reason = "passive_cooling"
    elif telemetry.flow_in_temp is None:
        cool_reason = "active_cooling_no_flow_temp"
    else:
        cool_reason = "active_cooling"

    return ControlDecision(
        season_mode="cooling",
        recommended_valves=rec,
        dew_point_locked=dp_locked,
        predicted_6h_peak_c=peak_6h,
        active_flow_fraction=(ao_w + open_w + open_unctrl_w) / max(0.1, total_w),
        reason=cool_reason,
        solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
        coast_6h_peak_c=peak_6h,
        zone_reasons=cool_reasons,
        thermal_demand=thermal_demand,
        min_safe_flow_active=bool(safe_hold_ids),
        open_controlled_weight=round(open_w, 3),
        open_uncontrolled_weight=round(open_unctrl_w, 3),
        fallback_active=bool(unhealthy_cool_zones),
        fallback_reason="sensor_unavailable" if unhealthy_cool_zones else "ok",
        fallback_zones=sorted(unhealthy_cool_zones),
    )
