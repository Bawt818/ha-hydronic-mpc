"""Unhealthy-sensor fallback, per-zone heating reason classifier, and schedule phase summary."""
from __future__ import annotations

import math

from ..fallback import hysteresis_valve_step
from .bounds import (
    ComfortBounds,
    HeatingContext,
    is_cold_keep_open_eligible,
    is_post_dhw_zone_eligible,
)


def _is_zone_sensor_unhealthy(ctx: HeatingContext, idx: int) -> bool:
    if idx < len(ctx.sensor_unhealthy):
        return bool(ctx.sensor_unhealthy[idx])
    return False


def apply_unhealthy_fallback(
    ctx: HeatingContext,
    best_vec: list[bool],
) -> dict[str, bool]:
    """Apply bang-bang hysteresis fallback for sensor-unhealthy zones.

    Uses the EKF's open-loop operative temperature (falling back to ``t_air``
    if non-finite) with ``hard_overheat_c`` immediate shutoff and dwell guard.
    Non-heat zones close; actively probed zones hold ``cur_vec[i]`` until
    ``probe_actions`` overrides them in ``optimizer.py``.
    """
    tuning = ctx.config.tuning
    final_valves: dict[str, bool] = {}
    for i, z in enumerate(ctx.config.zones):
        if not ctx.eligible[i]:
            if z.hvac_mode != "heat":
                final_valves[z.id] = False
            elif _is_zone_sensor_unhealthy(ctx, i):
                t_air_i = ctx.observer.t_air[i]
                t_op_i = ctx.cur_ops[i] if math.isfinite(ctx.cur_ops[i]) else t_air_i
                if (
                    max(t_op_i, t_air_i) > z.target_heat_c + tuning.hard_overheat_c
                ):
                    final_valves[z.id] = False
                else:
                    valve_on, _ = hysteresis_valve_step(
                        t_op_i,
                        z.target_heat_c,
                        ctx.cur_vec[i],
                        half_band_c=tuning.fallback_hysteresis_c,
                        mode="heat",
                        now_ts=ctx.now_ts,
                        last_change_ts=ctx.last_change_ts.get(z.id, 0.0),
                        dwell_s=ctx.dwell_s,
                        hard_overheat_c=tuning.hard_overheat_c,
                    )
                    final_valves[z.id] = valve_on
            else:
                final_valves[z.id] = ctx.cur_vec[i]
        else:
            final_valves[z.id] = best_vec[i]
    return final_valves


def classify_zone_reasons(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    final_valves: dict[str, bool],
    coast_map: dict[str, float],
    coast_oh: list[bool],
    gain_dwell_bypass: list[bool] | None = None,
) -> dict[str, str]:
    """Classify the human-readable diagnostic reason for each controlled zone's valve state."""
    config = ctx.config
    tuning = config.tuning
    open_heat_w = sum(
        z.hydraulic_weight for z in config.zones if z.hvac_mode == "heat" and final_valves[z.id]
    )
    zone_reasons: dict[str, str] = {}
    for i, z in enumerate(config.zones):
        is_open = final_valves[z.id]
        coast_peak_i = coast_map[z.id]
        in_ramp_i = ctx.schedule_enabled and bounds.is_ramp_h[0][i]
        in_ev_co_i = (
            ctx.schedule_enabled
            and (not bounds.is_mode_eco_h[0][i])
            and (not bounds.is_down_1h_h[0][i])
            and not (ctx.is_heating_now and ctx.mid_cycle_mature)
        )
        if not ctx.eligible[i]:
            if z.hvac_mode != "heat":
                zone_reasons[z.id] = "hvac_off"
            elif _is_zone_sensor_unhealthy(ctx, i):
                t_air_i = ctx.observer.t_air[i]
                t_op_i = ctx.cur_ops[i] if math.isfinite(ctx.cur_ops[i]) else t_air_i
                if max(t_op_i, t_air_i) > z.target_heat_c + tuning.hard_overheat_c:
                    zone_reasons[z.id] = "sensor_unhealthy_overheat"
                elif is_open:
                    zone_reasons[z.id] = "sensor_unhealthy_hysteresis_open"
                else:
                    zone_reasons[z.id] = "sensor_unhealthy_hysteresis_closed"
            else:
                zone_reasons[z.id] = "at_target"
            continue

        held_by_dwell = (
            is_open == ctx.cur_vec[i]
            and (ctx.now_ts - ctx.last_change_ts.get(z.id, 0.0)) < ctx.dwell_s
        )
        gain_bypass_i = bool(
            gain_dwell_bypass is not None
            and i < len(gain_dwell_bypass)
            and gain_dwell_bypass[i]
        )
        if is_open:
            rem_heat_w = open_heat_w - z.hydraulic_weight
            needed_for_safe_flow = (
                ctx.eff_ctrl_safe_w > 1e-6
                and (ctx.force_safe_always or rem_heat_w > 1e-6)
                and (rem_heat_w + 1e-6) < ctx.eff_ctrl_safe_w
            )
            price_pre_0 = bool(bounds.price_precharge_h and bounds.price_precharge_h[0])
            mid_close_ceil_i = (
                bounds.high_h[0][i]
                if (
                    (ctx.schedule_enabled and bounds.pv_cov_h[0] > 0.25 and z.pv_precharge_max_c > 0.0)
                    or price_pre_0
                )
                else min(bounds.high_h[0][i], bounds.comfort_h[0][i])
            )
            mid_close_peak_ceil_i = bounds.high_h[0][i] + (0.08 if in_ramp_i else 0.0)
            if (
                ctx.schedule_enabled
                and (ctx.use_zone_sched or bounds.phase_h[0] == "day")
                and bounds.pv_cov_h[0] > 0.25
                and z.pv_precharge_max_c > 0.0
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
                and max(ctx.cur_ops[i], coast_peak_i) <= bounds.high_h[0][i]
            ):
                zone_reasons[z.id] = "pv_precharge"
            elif (
                price_pre_0
                and not (ctx.schedule_enabled and (bounds.is_eco_hold_h[0][i] or bounds.is_down_1h_h[0][i]))
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
                and max(ctx.cur_ops[i], coast_peak_i) <= bounds.high_h[0][i]
            ):
                zone_reasons[z.id] = "price_precharge"
            elif (
                in_ramp_i
                and bounds.has_setback_i[i]
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
            ):
                zone_reasons[z.id] = "ramp_co_open"
            elif ctx.cur_ops[i] < bounds.low_h[0][i] or (
                in_ev_co_i
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
                and (open_heat_w + ctx.open_unctrl_w) >= tuning.min_active_flow_weight
            ):
                zone_reasons[z.id] = "heating_demand"
            elif needed_for_safe_flow and (
                ctx.cur_ops[i] >= bounds.comfort_h[0][i]
                or (
                    not (
                        tuning.mid_cycle_close_penalty > 0.0
                        and ctx.is_heating_now
                        and ctx.cur_vec[i]
                        and ctx.cur_ops[i] < mid_close_ceil_i
                        and coast_peak_i <= mid_close_peak_ceil_i
                    )
                    and not (
                        not ctx.is_heating_now
                        and not ctx.is_dhw_now
                        and is_post_dhw_zone_eligible(
                            ctx, bounds, i, coast_peak_i, tuning.deadband_c
                        )
                    )
                    and not (
                        ctx.is_cold_cloudy
                        and is_cold_keep_open_eligible(ctx, bounds, i)
                        and (ctx.cur_vec[i] or ctx.cur_ops[i] < bounds.comfort_h[0][i])
                        and max(ctx.cur_ops[i], coast_peak_i) <= bounds.comfort_h[0][i] + 0.20
                    )
                )
            ):
                zone_reasons[z.id] = "min_safe_flow_hold"
            elif (
                held_by_dwell
                and not gain_bypass_i
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
                and (not ctx.schedule_enabled or ctx.cur_ops[i] >= bounds.comfort_h[0][i] - tuning.deadband_c)
            ):
                zone_reasons[z.id] = "dwell_hold_open"
            elif (
                tuning.mid_cycle_close_penalty > 0.0
                and ctx.is_heating_now
                and ctx.cur_vec[i]
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
                and ctx.cur_ops[i] < mid_close_ceil_i
                and coast_peak_i <= mid_close_peak_ceil_i
                and (not in_ramp_i or ctx.cur_ops[i] >= bounds.comfort_h[0][i] - tuning.deadband_c)
            ):
                zone_reasons[z.id] = "mid_cycle_hold"
            elif (
                not ctx.is_heating_now
                and not ctx.is_dhw_now
                and is_post_dhw_zone_eligible(
                    ctx, bounds, i, coast_peak_i, tuning.deadband_c
                )
            ):
                zone_reasons[z.id] = "post_dhw_align"
            elif (
                ctx.is_cold_cloudy
                and is_cold_keep_open_eligible(ctx, bounds, i)
                and (ctx.cur_vec[i] or ctx.cur_ops[i] < bounds.comfort_h[0][i])
                and max(ctx.cur_ops[i], coast_peak_i) <= bounds.comfort_h[0][i] + 0.20
            ):
                zone_reasons[z.id] = "cold_keep_open"
            elif needed_for_safe_flow:
                zone_reasons[z.id] = "min_safe_flow_hold"
            elif (
                any(
                    oz.id != z.id and final_valves.get(oz.id, False)
                    for oz in config.zones
                )
                or ctx.open_unctrl_w > 1e-6
            ):
                zone_reasons[z.id] = "flow_buddy"
            else:
                zone_reasons[z.id] = "deadband_hold"
        else:
            closed_mc_ts = ctx.mid_cycle_closed_ts.get(z.id)
            fast_reopen_i = (
                ctx.is_heating_now
                and (not ctx.cur_vec[i])
                and closed_mc_ts is not None
                and 0.0 <= (ctx.now_ts - closed_mc_ts) <= 600.0
                and ctx.cur_ops[i] < bounds.low_h[0][i]
                and coast_peak_i <= bounds.high_h[0][i]
            )
            open_thresh_i = (
                bounds.comfort_h[0][i] - tuning.deadband_c - 0.25
                if (ctx.schedule_enabled and bounds.is_ramp_h[0][i])
                else (
                    bounds.low_h[0][i] - 0.50
                    if ctx.schedule_enabled
                    else z.target_heat_c - 0.50
                )
            )
            if held_by_dwell and (not fast_reopen_i) and ctx.cur_ops[i] < bounds.low_h[0][i]:
                zone_reasons[z.id] = "dwell_hold_closed"
            elif (
                not ctx.cur_vec[i]
                and tuning.mid_cycle_open_penalty > 0.0
                and ctx.is_heating_now
                and ctx.mid_cycle_mature
                and (not fast_reopen_i)
                and ctx.cur_ops[i] > open_thresh_i
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
            ):
                zone_reasons[z.id] = "mid_cycle_open_blocked"
            elif (
                ctx.cur_ops[i] < bounds.low_h[0][i]
                and open_heat_w == 0.0
                and (
                    (z.hydraulic_weight + 1e-6) < ctx.eff_ctrl_safe_w
                    or (z.hydraulic_weight + ctx.open_unctrl_w) < tuning.min_active_flow_weight
                )
            ):
                zone_reasons[z.id] = "min_flow_blocked"
            elif coast_oh[i] or (ctx.cur_vec[i] and gain_bypass_i):
                zone_reasons[z.id] = "overheat_guard"
            elif ctx.cur_ops[i] < bounds.low_h[0][i]:
                zone_reasons[z.id] = (
                    "coast_to_target" if coast_peak_i >= bounds.low_h[0][i] else "deferred"
                )
            elif (
                ctx.schedule_enabled
                and (
                    (bounds.is_eco_hold_h[0][i] and bounds.has_setback_i[i])
                    if ctx.use_zone_sched
                    else (bounds.phase_h[0] == "night" and z.night_setback_c > 0.0)
                )
                and ctx.cur_ops[i] > bounds.low_h[0][i]
            ):
                zone_reasons[z.id] = "night_coast_down"
            elif (
                ctx.schedule_enabled
                and (not ctx.use_zone_sched)
                and bounds.phase_h[0] == "day"
                and bounds.hrs_to_ev_h[0] > bounds.sync_ramp_h
                and bounds.pv_cov_h[0] <= 0.25
                and ctx.cur_ops[i] < bounds.comfort_h[0][i] - tuning.deadband_c
            ):
                zone_reasons[z.id] = "day_deferral"
            elif (
                ctx.has_price_variation
                and ctx.price_tier == "expensive"
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
            ):
                zone_reasons[z.id] = "peak_price_coast"
            else:
                zone_reasons[z.id] = "at_target"

    return zone_reasons


def classify_schedule_phase(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    final_valves: dict[str, bool],
) -> str:
    """Summarize active hub-level schedule phase label for diagnostics."""
    config = ctx.config
    if not ctx.schedule_enabled:
        return "off"
    if ctx.use_zone_sched and ctx.zone_schedule_h is not None:
        if bounds.pv_cov_h[0] > 0.25 and any(
            final_valves.get(z.id, False) and z.pv_precharge_max_c > 0.0
            for z in config.zones
        ):
            return "pv_precharge"
        heat_idx = [i for i, z in enumerate(config.zones) if z.hvac_mode == "heat"]
        if heat_idx and any(bounds.is_ramp_h[0][i] for i in heat_idx):
            return "ramp"
        if heat_idx and all(ctx.zone_schedule_h[0][i].mode == "comfort" for i in heat_idx):
            return "comfort"
        if heat_idx and all(ctx.zone_schedule_h[0][i].mode == "eco" for i in heat_idx):
            return "eco"
        return "mixed"
    if (
        bounds.phase_h[0] == "day"
        and bounds.pv_cov_h[0] > 0.25
        and any(final_valves.get(z.id, False) and z.pv_precharge_max_c > 0.0 for z in config.zones)
    ):
        return "day_pv_precharge"
    return bounds.phase_h[0]
