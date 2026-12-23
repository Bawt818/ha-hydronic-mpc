"""Heat-pump required water temperature and two-layer curve-offset / cycle-shaper control."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..comfort import clamp
from ..models import SystemConfig, TelemetrySnapshot, ZoneConfig
from ..observer import CoupledThermalObserver
from ..schedule import ZoneScheduleStep


@dataclass
class HpControlResult:
    """Output of the two-layer HP curve offset & cycle-fatigue controller."""

    recommended_offset_k: float | None
    cycle_trim_active: bool
    cycle_trim_offset_k: float | None
    reason: str
    base_offset_k: float | None = None
    pulse_offset_k: float | None = None
    recommended_target_temp_c: float | None = None


def _zone_steady_heat_w(
    z: ZoneConfig,
    i: int,
    target_i: float,
    t_out_4h: float,
    q_sol_4h: float,
    q_int_4h: float,
    observer: CoupledThermalObserver,
    t_amb: float = 21.0,
) -> float:
    """Compute steady-state zone heat demand (W) with bounded negative d_bias."""
    u_eff = z.u_out_wk * observer.u_out_scale.get(z.id, 1.0)
    g_amb = max(0.0, z.ambient_coupling_wk)
    raw_loss_w = u_eff * (target_i - t_out_4h) + g_amb * (target_i - t_amb)
    base_loss_w = max(0.0, raw_loss_w)
    bias_adj = -0.5 * observer.d_bias[i]
    if bias_adj > 0.0:
        bias_adj = min(bias_adj, 0.5 * max(100.0, base_loss_w))
    return raw_loss_w - q_sol_4h - q_int_4h + bias_adj


def _zone_water_req_c(
    z: ZoneConfig,
    i: int,
    target_i: float,
    q_req_w: float,
    delta_t_ufh: float,
    margin_k: float,
    observer: CoupledThermalObserver,
    apply_slab_pacing: bool = False,
    is_ramp_now: bool = False,
    eff_def: float = 0.0,
) -> float:
    """Convert required zone heat power (W) into bounded hydronic water target (°C)."""
    if q_req_w <= 0.0:
        t_ret_i = target_i
    else:
        dt_sa = q_req_w / max(20.0, z.g_sa_wk)
        t_ret_i = target_i + 1.5 + 1.8 * dt_sa
        if apply_slab_pacing and i < len(observer.t_slab):
            t_slab_eq = target_i + dt_sa
            slab_deficit = max(0.0, t_slab_eq - observer.t_slab[i])
            pace_weight = (
                1.0
                if is_ramp_now
                else clamp(1.0 - max(0.0, eff_def - 0.3) / 0.7, 0.0, 1.0)
            )
            t_ret_i = max(target_i, t_ret_i - pace_weight * min(2.0, 0.5 * slab_deficit))
    return clamp(t_ret_i + delta_t_ufh + margin_k, 18.0, 42.0)


def compute_required_water_temp(
    config: SystemConfig,
    observer: CoupledThermalObserver,
    t_out_h: list[float],
    q_sol_h: list[list[float]],
    q_int_h: list[list[float]],
    low_h: list[list[float]],
    high_h: list[list[float]],
    cur_ops: list[float],
    final_valves: dict[str, bool] | None = None,
    schedule_enabled: bool = False,
    phase_h: list[str] | None = None,
    hrs_to_ev_h: list[float] | None = None,
    pv_cov_h: list[float] | None = None,
    sync_ramp_h: float = 3.5,
    eff_setback_h: list[list[float]] | None = None,
    is_eco_hold_h: list[list[bool]] | None = None,
    comfort_h: list[list[float]] | None = None,
    use_zone_sched: bool = False,
    open_uncontrolled_w: float = 0.0,
    telemetry: TelemetrySnapshot | None = None,
    zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
    is_ramp_h: list[list[bool]] | None = None,
) -> float | None:
    """Estimate required hydronic water temperature (°C) over the next 4h.

    Tracks open calling zones with linear morning-ramp progression, cold-slab
    pacing, AOZ minor-zone anchoring, or falls back to nominal steady-state
    demand across heat zones when protecting Always-On / uncontrolled loops.
    Supports both return-referenced and flow-referenced heat pumps.
    """
    tuning = config.tuning
    n_steps = len(t_out_h)
    if n_steps == 0:
        return None
    steps_4h = min(n_steps, max(1, 240 // max(10, tuning.step_minutes)))
    t_out_4h = sum(t_out_h[:steps_4h]) / steps_4h
    t_amb = (
        float(telemetry.ambient_temp)
        if telemetry is not None
        and telemetry.ambient_temp is not None
        and math.isfinite(telemetry.ambient_temp)
        else config.ambient_temp_c
    )

    open_indices = [
        i
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat" and final_valves and final_valves.get(z.id, False)
    ]
    use_open_only = bool(open_indices)
    if not use_open_only and max(0.0, tuning.always_on_weight) <= 1e-6 and open_uncontrolled_w <= 1e-6:
        return None
    eval_indices = (
        open_indices
        if use_open_only
        else [i for i, z in enumerate(config.zones) if z.hvac_mode == "heat"]
    )
    if not eval_indices:
        return None

    delta_t_ufh = 0.0
    if tuning.hp_target_temp_ref == "flow":
        if (
            telemetry is not None
            and telemetry.compressor_on
            and telemetry.flow_in_temp is not None
            and telemetry.flow_out_temp is not None
        ):
            live_dt = telemetry.flow_in_temp - telemetry.flow_out_temp
            delta_t_ufh = live_dt if 0.5 <= live_dt <= 12.0 else 4.0
        else:
            delta_t_ufh = 4.0

    margin_k = clamp(tuning.hp_water_temp_margin_k, -3.0, 3.0)
    all_reqs: list[tuple[ZoneConfig, float]] = []
    primary_reqs: list[tuple[ZoneConfig, float]] = []

    def _zone_gains_4h(idx: int, z: ZoneConfig) -> tuple[float, float]:
        q_s = 0.8 * (sum(q_sol_h[k][idx] for k in range(steps_4h)) / steps_4h)
        q_i = 0.9 * (sum(q_int_h[k][idx] for k in range(steps_4h)) / steps_4h) + z.base_gain_w
        return q_s, q_i

    for i in eval_indices:
        z = config.zones[i]
        q_sol_4h, q_int_4h = _zone_gains_4h(i, z)

        if use_open_only:
            step_targets: list[float] = []
            for k in range(steps_4h):
                if use_zone_sched and is_eco_hold_h is not None and comfort_h is not None:
                    if schedule_enabled and is_eco_hold_h[k][i]:
                        sb_val = eff_setback_h[k][i] if eff_setback_h is not None else 0.0
                        step_targets.append(comfort_h[k][i] - sb_val)
                    elif (
                        schedule_enabled
                        and is_ramp_h is not None
                        and is_ramp_h[k][i]
                        and zone_schedule_h is not None
                    ):
                        sk = zone_schedule_h[k][i]
                        sb_val = eff_setback_h[k][i] if eff_setback_h is not None else 0.0
                        eco_t = comfort_h[k][i] - sb_val
                        if sk.hrs_to_step_up is not None and sync_ramp_h > 1e-6:
                            frac = clamp(1.0 - (sk.hrs_to_step_up / sync_ramp_h), 0.0, 1.0)
                            step_targets.append(eco_t + frac * (comfort_h[k][i] - eco_t))
                        else:
                            step_targets.append(0.5 * (low_h[k][i] + high_h[k][i]))
                    else:
                        step_targets.append(0.5 * (low_h[k][i] + high_h[k][i]))
                elif schedule_enabled and z.night_setback_c > 0.0 and phase_h is not None:
                    if phase_h[k] == "night" or (
                        phase_h[k] == "day"
                        and hrs_to_ev_h is not None
                        and pv_cov_h is not None
                        and hrs_to_ev_h[k] > sync_ramp_h
                        and pv_cov_h[k] <= 0.25
                    ):
                        sb_val = eff_setback_h[k][i] if eff_setback_h is not None else z.night_setback_c
                        step_targets.append(z.target_heat_c - sb_val)
                    elif (
                        phase_h[k] == "day"
                        and hrs_to_ev_h is not None
                        and pv_cov_h is not None
                        and hrs_to_ev_h[k] <= sync_ramp_h
                        and pv_cov_h[k] <= 0.25
                    ):
                        sb_val = eff_setback_h[k][i] if eff_setback_h is not None else z.night_setback_c
                        eco_t = z.target_heat_c - sb_val
                        frac = clamp(1.0 - (hrs_to_ev_h[k] / max(0.5, sync_ramp_h)), 0.0, 1.0)
                        step_targets.append(eco_t + frac * (z.target_heat_c - eco_t))
                    else:
                        step_targets.append(0.5 * (low_h[k][i] + high_h[k][i]))
                else:
                    step_targets.append(0.5 * (low_h[k][i] + high_h[k][i]))

            w_steps = [float(steps_4h - k) for k in range(steps_4h)]
            target_i = sum(w * t for w, t in zip(w_steps, step_targets)) / sum(w_steps)
            q_steady_w = _zone_steady_heat_w(
                z, i, target_i, t_out_4h, q_sol_4h, q_int_4h, observer, t_amb=t_amb
            )

            c_tot_j_k = (z.c_slab_mj_k + z.c_air_mj_k) * 1e6
            raw_def = target_i - cur_ops[i]
            if abs(raw_def) <= tuning.deadband_c:
                eff_def = 0.0
            elif raw_def > 0.0:
                eff_def = raw_def - tuning.deadband_c
            else:
                eff_def = raw_def + tuning.deadband_c
            q_recharge_w = (c_tot_j_k / 14400.0) * eff_def

            is_ramp_now = bool(
                schedule_enabled
                and (
                    (is_ramp_h is not None and is_ramp_h[0][i])
                    or (
                        not use_zone_sched
                        and z.night_setback_c > 0.0
                        and phase_h is not None
                        and phase_h[0] == "day"
                        and hrs_to_ev_h is not None
                        and hrs_to_ev_h[0] <= sync_ramp_h
                        and pv_cov_h is not None
                        and pv_cov_h[0] <= 0.25
                    )
                )
            )
            if q_recharge_w > 0.0:
                q_recharge_capped = (
                    0.0
                    if is_ramp_now
                    else min(0.15 * q_recharge_w, 0.35 * max(200.0, q_steady_w))
                )
            else:
                q_recharge_capped = 0.20 * q_recharge_w
            q_req_w = max(0.0, q_steady_w + q_recharge_capped)
            t_req_i = _zone_water_req_c(
                z,
                i,
                target_i,
                q_req_w,
                delta_t_ufh,
                margin_k,
                observer,
                apply_slab_pacing=True,
                is_ramp_now=is_ramp_now,
                eff_def=eff_def,
            )
        else:
            target_i = z.target_heat_c
            q_req_w = max(
                0.0,
                _zone_steady_heat_w(
                    z, i, target_i, t_out_4h, q_sol_4h, q_int_4h, observer, t_amb=t_amb
                ),
            )
            t_req_i = _zone_water_req_c(
                z, i, target_i, q_req_w, delta_t_ufh, margin_k, observer
            )

        all_reqs.append((z, t_req_i))
        if z.hydraulic_weight >= 1.5:
            primary_reqs.append((z, t_req_i))

    if use_open_only:
        if primary_reqs:
            base_req = max(r for _, r in primary_reqs)
            zone_max = max(r for _, r in all_reqs)
            req_temp = base_req + clamp(zone_max - base_req, 0.0, 0.5)
        elif tuning.always_on_weight > 1e-6:
            heat_reqs: list[tuple[ZoneConfig, float]] = []
            for i, z in enumerate(config.zones):
                if z.hvac_mode != "heat":
                    continue
                q_sol_4h, q_int_4h = _zone_gains_4h(i, z)
                q_req_w = max(
                    0.0,
                    _zone_steady_heat_w(
                        z, i, z.target_heat_c, t_out_4h, q_sol_4h, q_int_4h, observer, t_amb=t_amb
                    ),
                )
                heat_reqs.append(
                    (
                        z,
                        _zone_water_req_c(
                            z, i, z.target_heat_c, q_req_w, delta_t_ufh, margin_k, observer
                        ),
                    )
                )
            aoz_w_sum = sum(z.hydraulic_weight for z, _ in heat_reqs)
            aoz_base_req = sum(z.hydraulic_weight * r for z, r in heat_reqs) / max(0.1, aoz_w_sum)
            zone_max = max(r for _, r in all_reqs)
            minor_w = sum(z.hydraulic_weight for z, _ in all_reqs)
            minor_avg = sum(z.hydraulic_weight * r for z, r in all_reqs) / max(0.1, minor_w)
            if zone_max >= aoz_base_req:
                req_temp = aoz_base_req + clamp(zone_max - aoz_base_req, 0.0, 0.5)
            else:
                ao_w = max(0.0, tuning.always_on_weight)
                req_temp = (ao_w * aoz_base_req + minor_w * minor_avg) / max(0.1, ao_w + minor_w)
        else:
            w_sum = sum(z.hydraulic_weight for z, _ in all_reqs)
            req_temp = sum(z.hydraulic_weight * r for z, r in all_reqs) / max(0.1, w_sum)
    else:
        w_sum = sum(z.hydraulic_weight for z, _ in all_reqs)
        req_temp = sum(z.hydraulic_weight * r for z, r in all_reqs) / max(0.1, w_sum)

    return round(clamp(req_temp, 18.0, 42.0), 2)


def _is_pv_boost_eligible(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    pv_cov_0: float,
    final_valves: dict[str, bool] | None,
    cur_ops: list[float] | None,
    open_uncontrolled_w: float,
) -> bool:
    """Return True when PV surplus and open precharge headroom justify a curve boost."""
    profile = config.tuning.heat_source_profile
    if not profile.supports_pv_boost:
        return False
    is_inverter = profile.is_modulating
    if not (
        pv_cov_0 >= 0.70
        and (is_inverter or not telemetry.compressor_on)
        and final_valves is not None
        and cur_ops is not None
    ):
        return False

    pv_open_w = sum(
        z.hydraulic_weight
        for z in config.zones
        if z.hvac_mode == "heat" and final_valves.get(z.id, False)
    )
    pv_zones = [
        (z, (z.target_heat_c + z.pv_precharge_max_c) - cur_ops[i])
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat"
        and final_valves.get(z.id, False)
        and z.pv_precharge_max_c > 0.0
    ]
    min_flow_ok = (
        (pv_open_w + open_uncontrolled_w) >= config.tuning.min_active_flow_weight
        if config.tuning.min_active_flow_weight > 1e-6
        else pv_open_w > 0.0
    )
    if min_flow_ok and pv_zones:
        mean_headroom = sum(z.hydraulic_weight * h for z, h in pv_zones) / max(
            0.1, sum(z.hydraulic_weight for z, _ in pv_zones)
        )
        return mean_headroom >= 0.25
    return False


def _is_price_boost_eligible(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    price_precharge_0: bool,
    price_factor_0: float,
    final_valves: dict[str, bool] | None,
    cur_ops: list[float] | None,
    open_uncontrolled_w: float,
) -> bool:
    """Return True when cheap electricity price and open precharge headroom justify a curve boost."""
    profile = config.tuning.heat_source_profile
    if not profile.supports_pv_boost:
        return False
    if not price_precharge_0 or price_factor_0 > 0.80:
        return False
    precharge_max = config.tuning.price_precharge_max_c
    if precharge_max <= 0.0:
        return False
    is_inverter = profile.is_modulating
    if not (
        (is_inverter or not telemetry.compressor_on)
        and final_valves is not None
        and cur_ops is not None
    ):
        return False

    open_w = sum(
        z.hydraulic_weight
        for z in config.zones
        if z.hvac_mode == "heat" and final_valves.get(z.id, False)
    )
    headroom_zones = [
        (z, (z.target_heat_c + precharge_max) - cur_ops[i])
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat" and final_valves.get(z.id, False)
    ]
    min_flow_ok = (
        (open_w + open_uncontrolled_w) >= config.tuning.min_active_flow_weight
        if config.tuning.min_active_flow_weight > 1e-6
        else open_w > 0.0
    )
    if min_flow_ok and headroom_zones:
        mean_headroom = sum(z.hydraulic_weight * h for z, h in headroom_zones) / max(
            0.1, sum(z.hydraulic_weight for z, _ in headroom_zones)
        )
        return mean_headroom >= 0.25
    return False


def _effective_boost_max(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    in_defrost_band: bool,
) -> float:
    """Return discretionary PV/price boost cap (K), limiting ASHP frosting-band high-load spikes."""
    tuning = config.tuning
    profile = tuning.heat_source_profile
    boost_max = max(0.0, tuning.hp_boost_offset_k)
    if profile.is_air_source and profile.is_modulating and in_defrost_band:
        high_load = (
            (telemetry.hp_modulation_pct is not None and telemetry.hp_modulation_pct >= 70.0)
            or (
                telemetry.hp_heat_output_w is not None
                and telemetry.hp_heat_output_w >= 0.70 * tuning.nominal_hp_power_w
            )
        )
        if high_load:
            return min(boost_max, 1.0)
    return boost_max


def _compute_base_offset(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    peaks_6h: list[float],
    low_0: list[float],
    high_0: list[float],
    cur_offset: float,
    required_water_temp_c: float | None,
    all_open_valves: dict[str, bool] | None,
    demand_open_valves: dict[str, bool] | None,
    demand_open_w: float,
    open_uncontrolled_w: float,
    is_heating_now: bool,
    pv_boost_eligible: bool,
    bypass_cooldown: bool,
    cur_ops: list[float] | None = None,
    price_boost_eligible: bool = False,
    price_tier: str = "disabled",
    price_factor_0: float = 1.0,
    pv_cov_0: float = 0.0,
    thermal_cost_factor_0: float = 1.0,
    mod_regime_frac: float = 0.0,
    in_defrost_band: bool = False,
    has_price_variation: bool = False,
) -> tuple[float, str, bool]:
    """Layer 1: Compute steady-state / horizon base curve offset (K)."""
    tuning = config.tuning
    no_aoz = max(0.0, tuning.always_on_weight) <= 1e-6
    is_inverter = tuning.heat_source_profile.is_modulating
    suppress_min = min(0.0, tuning.hp_suppress_offset_k)
    boost_max = max(0.0, tuning.hp_boost_offset_k)
    discretionary_boost_max = _effective_boost_max(config, telemetry, in_defrost_band)
    upper_bound = boost_max if (no_aoz or is_inverter) else 0.0
    eff_cost_0 = thermal_cost_factor_0 if has_price_variation else price_factor_0

    all_open_indices = [
        i
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat" and all_open_valves and all_open_valves.get(z.id, False)
    ]
    demand_indices = [
        i
        for i in all_open_indices
        if demand_open_valves and demand_open_valves.get(config.zones[i].id, False)
    ]
    max_overheat = max(
        (peaks_6h[i] - high_0[i] for i in all_open_indices),
        default=0.0,
    )
    max_underheat = max(
        (low_0[i] - peaks_6h[i] for i in demand_indices),
        default=0.0,
    )
    idle_deficit = (
        max((low_0[i] - cur_ops[i] for i in demand_indices), default=0.0)
        if (not telemetry.compressor_on and cur_ops is not None)
        else 0.0
    )
    eff_underheat = max(max_underheat, idle_deficit)

    if no_aoz and demand_open_w <= 1e-6 and open_uncontrolled_w <= 1e-6:
        if all_open_indices:
            # 0-AOZ zones pinned open by min_safe_flow_hold: regulate proportionally
            raw = -max(0.5, 0.5 + 2.5 * max(0.0, max_overheat))
            stepped = round(raw * 2.0) / 2.0
            base_offset = clamp(stepped, suppress_min, min(0.0, max(-0.5, suppress_min)))
            reason = "min_safe_flow_suppress"
        else:
            base_offset = suppress_min
            reason = "no_demand_suppress"
    elif telemetry.hp_target_temp is not None and required_water_temp_c is not None:
        if demand_open_w <= 1e-6:
            base_offset = 0.0
            reason = "aoz_idle"
        else:
            base_curve_temp = telemetry.hp_target_temp - cur_offset
            raw_offset = required_water_temp_c - base_curve_temp
            if max_overheat > 0.1 and eff_underheat <= 0.1:
                raw_offset -= clamp(2.0 * max_overheat, 0.0, 2.0)
            elif eff_underheat > 0.1:
                underheat_gain = (
                    4.0 if (not telemetry.compressor_on and cur_offset < -0.25) else 2.0
                )
                underheat_cap = 3.0 if underheat_gain > 2.0 else 2.0
                raw_offset += clamp(underheat_gain * eff_underheat, 0.0, underheat_cap)
            elif (
                is_inverter
                and mod_regime_frac >= 0.5
                and demand_indices
                and cur_ops is not None
                and max_overheat <= 0.1
                and eff_underheat <= 0.05
                and min(cur_ops[i] - low_0[i] for i in demand_indices) > 0.25
                and min(
                    peaks_6h[i] - 0.5 * (low_0[i] + high_0[i]) for i in demand_indices
                )
                > 0.15
            ):
                raw_offset -= 0.5
            raw_clamped = clamp(raw_offset, suppress_min, upper_bound)
            if (
                not pv_boost_eligible
                and not price_boost_eligible
                and not bypass_cooldown
                and abs(raw_clamped - cur_offset) < 0.45
            ):
                base_offset = cur_offset
            else:
                stepped = round(raw_clamped * 2.0) / 2.0
                base_offset = clamp(stepped, suppress_min, upper_bound)
            reason = "min_flow_tracking" if is_inverter else "curve_tracking"
    else:
        active = [
            (z, peaks_6h[i] - z.target_heat_c)
            for i, z in enumerate(config.zones)
            if z.hvac_mode == "heat"
        ]
        min_surplus = min(s for _, s in active)
        mean_surplus = sum(z.hydraulic_weight * s for z, s in active) / max(
            0.1, sum(z.hydraulic_weight for z, _ in active)
        )
        base_offset = 0.0
        reason = "idle"
        if min_surplus > 0.45:
            if is_inverter:
                step_sup = round(clamp(2.0 * min_surplus, 0.5, abs(suppress_min)) * 2.0) / 2.0
                base_offset = clamp(-step_sup, suppress_min, 0.0)
            else:
                base_offset = suppress_min
            reason = "surplus_suppress"
        elif mean_surplus < -0.40 and (is_inverter or not telemetry.compressor_on):
            if is_inverter:
                step_bst = round(clamp(2.0 * abs(mean_surplus), 0.5, boost_max) * 2.0) / 2.0
                base_offset = clamp(step_bst, 0.0, boost_max)
            else:
                base_offset = boost_max
            reason = "deficit_boost"

    if pv_boost_eligible:
        base_offset = max(base_offset, discretionary_boost_max)
        reason = "pv_surplus_boost"
    elif price_boost_eligible:
        base_offset = max(base_offset, discretionary_boost_max)
        reason = "price_cheap_boost"
    elif (
        (price_tier == "expensive" or (has_price_variation and eff_cost_0 >= 1.15))
        and eff_cost_0 >= 1.15
        and pv_cov_0 <= 0.25
        and eff_underheat <= 0.1
        and suppress_min < 0.0
        and reason not in ("no_demand_suppress", "min_safe_flow_suppress", "surplus_suppress")
    ):
        price_excess = clamp((eff_cost_0 - 1.15) / 0.5, 0.25, 1.0)
        target_suppress = clamp(round(suppress_min * price_excess * 2.0) / 2.0, suppress_min, 0.0)
        if target_suppress < base_offset:
            base_offset = target_suppress
            reason = "price_peak_suppress"

    if not is_inverter and is_heating_now and base_offset > cur_offset:
        base_offset = cur_offset

    idle_underheat_rescue = (
        (not telemetry.compressor_on)
        and (cur_offset < -0.25)
        and (base_offset > cur_offset)
        and (eff_underheat >= 0.20)
    )
    return base_offset, reason, idle_underheat_rescue


def _evaluate_cycle_trim(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    peaks_6h: list[float],
    low_0: list[float],
    now_ts: float,
    cur_offset: float,
    required_water_temp_c: float | None,
    all_open_valves: dict[str, bool] | None,
    demand_open_valves: dict[str, bool] | None,
    cur_ops: list[float] | None,
    budget_ok: bool,
    can_enter_offset: bool,
    cycle_trim_active: bool,
    cycle_trim_offset_k: float | None,
    comp_stopped_ts: float | None,
) -> tuple[HpControlResult | None, bool, bool]:
    """Layer 2: Fixed-speed rolling-fatigue & mild-day cycle-shaper pulse.

    Returns (early_result, bypass_cooldown, bypass_budget).
    """
    tuning = config.tuning
    shaper_enabled = (
        tuning.cycle_trim_enabled and tuning.heat_source_profile.supports_cycle_trim
    )
    if not shaper_enabled:
        if cycle_trim_active:
            return None, True, True
        return None, False, False

    drop_k = round(clamp(tuning.cycle_trim_drop_k, -4.0, -0.5) * 2.0) / 2.0
    pulse_floor_k = min(-5.0, min(0.0, tuning.hp_suppress_offset_k))

    demand_indices = [
        i
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat" and demand_open_valves and demand_open_valves.get(z.id, False)
    ]
    weighted_deficit = 0.0
    if demand_indices and cur_ops is not None:
        w_sum = sum(config.zones[i].hydraulic_weight for i in demand_indices)
        weighted_deficit = sum(
            config.zones[i].hydraulic_weight * max(0.0, low_0[i] - cur_ops[i])
            for i in demand_indices
        ) / max(0.1, w_sum)
    max_pred_underheat = max(
        (low_0[i] - peaks_6h[i] for i in demand_indices),
        default=0.0,
    )
    deficit_guard = (weighted_deficit >= 0.30) or (max_pred_underheat >= 0.15)
    severe_deficit = (weighted_deficit >= 0.50) or (max_pred_underheat >= 0.30)

    if telemetry.compressor_on:
        if deficit_guard:
            if not cycle_trim_active:
                return None, False, False
            held = min(
                cycle_trim_offset_k if cycle_trim_offset_k is not None else cur_offset,
                cur_offset,
            )
            return (
                HpControlResult(
                    recommended_offset_k=None,
                    cycle_trim_active=True,
                    cycle_trim_offset_k=held,
                    reason="cycle_trim_deficit_hold",
                    pulse_offset_k=held,
                ),
                False,
                False,
            )

        cycle_age_s = (
            telemetry.compressor_cycle_age_s
            if telemetry.compressor_cycle_age_s is not None
            else telemetry.heating_cycle_age_s
        )
        cycle_age_min = cycle_age_s / 60.0 if cycle_age_s is not None else 0.0
        fatigue_min = (
            telemetry.cycle_fatigue_min
            if telemetry.cycle_fatigue_min is not None
            else cycle_age_min
        )

        deficit_load = clamp(weighted_deficit / 0.25, 0.0, 1.0)
        open_indices = [
            i
            for i, z in enumerate(config.zones)
            if z.hvac_mode == "heat" and all_open_valves and all_open_valves.get(z.id, False)
        ]
        mild_overshoot = bool(open_indices) and (
            min(peaks_6h[i] - config.zones[i].target_heat_c for i in open_indices) > 0.15
        )
        if telemetry.hp_target_temp is not None and required_water_temp_c is not None:
            base_curve_temp = telemetry.hp_target_temp - cur_offset
            curve_excess_k = base_curve_temp - required_water_temp_c
            curve_load = clamp(1.0 - (curve_excess_k / 3.0), 0.0, 1.0)
            load_frac = max(curve_load, deficit_load)
        elif deficit_load > 0.0:
            load_frac = deficit_load
        elif mild_overshoot:
            load_frac = 0.0
        else:
            load_frac = 0.5

        mild_min = float(tuning.cycle_trim_mild_minutes)
        heavy_min = max(mild_min, float(tuning.cycle_trim_heavy_minutes))
        effective_trigger_min = mild_min + load_frac * (heavy_min - mild_min)
        reason = "cycle_split_mild" if load_frac < 0.5 else "cycle_fatigue_trim"

        if cycle_trim_active:
            fallback_target = round(clamp(cur_offset + drop_k, pulse_floor_k, -0.5) * 2.0) / 2.0
            held = cycle_trim_offset_k if cycle_trim_offset_k is not None else fallback_target
            held = min(held, cur_offset)
            write_k = held if (budget_ok and (cur_offset - held) >= 0.4) else None
            return (
                HpControlResult(
                    recommended_offset_k=write_k,
                    cycle_trim_active=True,
                    cycle_trim_offset_k=held,
                    reason=reason,
                    pulse_offset_k=held,
                ),
                False,
                False,
            )

        if max(cycle_age_min, fatigue_min) >= effective_trigger_min:
            trim_k = round(clamp(cur_offset + drop_k, pulse_floor_k, -0.5) * 2.0) / 2.0
            trim_k = min(trim_k, cur_offset)
            enter_ok = can_enter_offset if abs(cur_offset) < 0.25 else budget_ok
            if enter_ok:
                write_k = trim_k if (cur_offset - trim_k) >= 0.4 else None
                return (
                    HpControlResult(
                        recommended_offset_k=write_k,
                        cycle_trim_active=True,
                        cycle_trim_offset_k=trim_k,
                        reason=reason,
                        pulse_offset_k=trim_k,
                    ),
                    False,
                    False,
                )
            return (
                HpControlResult(
                    recommended_offset_k=None,
                    cycle_trim_active=False,
                    cycle_trim_offset_k=None,
                    reason="daily_budget_reached",
                ),
                False,
                False,
            )
    elif cycle_trim_active:
        rest_elapsed_s = (now_ts - comp_stopped_ts) if comp_stopped_ts is not None else 0.0
        hold_elapsed = (
            rest_elapsed_s >= (float(tuning.cycle_trim_hold_minutes) * 60.0)
            or (severe_deficit and rest_elapsed_s >= 1200.0)
        )
        if not hold_elapsed:
            return (
                HpControlResult(
                    recommended_offset_k=None,
                    cycle_trim_active=True,
                    cycle_trim_offset_k=cycle_trim_offset_k,
                    reason="cycle_trim_hold",
                    pulse_offset_k=cycle_trim_offset_k,
                ),
                False,
                False,
            )
        return None, True, True

    return None, False, False


def _compute_direct_target_temp(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    peaks_6h: list[float],
    low_0: list[float],
    high_0: list[float],
    cur_target_c: float,
    required_water_temp_c: float | None,
    all_open_valves: dict[str, bool] | None,
    demand_open_valves: dict[str, bool] | None,
    demand_open_w: float,
    open_uncontrolled_w: float,
    pv_boost_eligible: bool,
    price_boost_eligible: bool,
    cur_ops: list[float] | None,
    price_tier: str,
    price_factor_0: float,
    pv_cov_0: float,
    thermal_cost_factor_0: float,
    mod_regime_frac: float,
    in_defrost_band: bool,
    has_price_variation: bool,
    cooldown_ok: bool,
    budget_ok: bool,
    can_enter_offset: bool,
) -> HpControlResult:
    """Direct absolute flow/return water-temperature setpoint controller (°C)."""
    tuning = config.tuning
    is_inverter = tuning.heat_source_profile.is_modulating
    no_aoz = max(0.0, tuning.always_on_weight) <= 1e-6
    min_c = float(tuning.hp_min_water_temp_c)
    max_c = max(min_c + 1.0, float(tuning.hp_max_water_temp_c))
    suppress_min = min(0.0, tuning.hp_suppress_offset_k)
    discretionary_boost_max = _effective_boost_max(config, telemetry, in_defrost_band)
    eff_cost_0 = thermal_cost_factor_0 if has_price_variation else price_factor_0

    all_open_indices = [
        i
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat" and all_open_valves and all_open_valves.get(z.id, False)
    ]
    demand_indices = [
        i
        for i in all_open_indices
        if demand_open_valves and demand_open_valves.get(config.zones[i].id, False)
    ]
    max_overheat = max(
        (peaks_6h[i] - high_0[i] for i in all_open_indices),
        default=0.0,
    )
    max_underheat = max(
        (low_0[i] - peaks_6h[i] for i in demand_indices),
        default=0.0,
    )
    idle_deficit = (
        max((low_0[i] - cur_ops[i] for i in demand_indices), default=0.0)
        if (not telemetry.compressor_on and cur_ops is not None)
        else 0.0
    )
    eff_underheat = max(max_underheat, idle_deficit)

    if no_aoz and demand_open_w <= 1e-6 and open_uncontrolled_w <= 1e-6:
        target_c = min_c
        reason = "min_safe_flow_suppress" if all_open_indices else "no_demand_suppress"
    elif required_water_temp_c is not None:
        raw_c = float(required_water_temp_c)
        if max_overheat > 0.1 and eff_underheat <= 0.1:
            raw_c -= clamp(2.0 * max_overheat, 0.0, 2.0)
        elif eff_underheat > 0.1:
            underheat_gain = 4.0 if (not telemetry.compressor_on) else 2.0
            underheat_cap = 3.0 if underheat_gain > 2.0 else 2.0
            raw_c += clamp(underheat_gain * eff_underheat, 0.0, underheat_cap)
        elif (
            is_inverter
            and mod_regime_frac >= 0.5
            and demand_indices
            and cur_ops is not None
            and max_overheat <= 0.1
            and eff_underheat <= 0.05
            and min(cur_ops[i] - low_0[i] for i in demand_indices) > 0.25
            and min(peaks_6h[i] - 0.5 * (low_0[i] + high_0[i]) for i in demand_indices) > 0.15
        ):
            raw_c -= 0.5

        if pv_boost_eligible:
            raw_c += discretionary_boost_max
            reason = "pv_surplus_boost"
        elif price_boost_eligible:
            raw_c += discretionary_boost_max
            reason = "price_cheap_boost"
        elif (
            (price_tier == "expensive" or (has_price_variation and eff_cost_0 >= 1.15))
            and eff_cost_0 >= 1.15
            and pv_cov_0 <= 0.25
            and eff_underheat <= 0.1
            and suppress_min < 0.0
        ):
            price_excess = clamp((eff_cost_0 - 1.15) / 0.5, 0.25, 1.0)
            raw_c += suppress_min * price_excess
            reason = "price_peak_suppress"
        else:
            reason = "direct_target_tracking"

        target_c = clamp(round(raw_c * 2.0) / 2.0, min_c, max_c)
    else:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="on_target",
            recommended_target_temp_c=None,
        )

    if abs(target_c - cur_target_c) < 0.45:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="on_target",
            recommended_target_temp_c=None,
        )

    idle_underheat_rescue = (
        (not telemetry.compressor_on)
        and (target_c > cur_target_c)
        and (eff_underheat >= 0.20)
    )
    if not cooldown_ok and not idle_underheat_rescue:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="write_cooldown",
            recommended_target_temp_c=None,
        )

    is_lowering = target_c < cur_target_c
    allowed = budget_ok or (is_lowering and max_overheat > 0.3)
    if not allowed:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="daily_budget_reached",
            recommended_target_temp_c=None,
        )

    return HpControlResult(
        recommended_offset_k=None,
        cycle_trim_active=False,
        cycle_trim_offset_k=None,
        reason=reason,
        recommended_target_temp_c=target_c,
    )


def compute_hp_offset_control(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    peaks_6h: list[float],
    low_0: list[float],
    high_0: list[float],
    now_ts: float,
    write_history: list[float],
    pv_cov_0: float = 0.0,
    all_open_valves: dict[str, bool] | None = None,
    demand_open_valves: dict[str, bool] | None = None,
    cur_ops: list[float] | None = None,
    required_water_temp_c: float | None = None,
    demand_open_w: float = 0.0,
    is_heating_now: bool = False,
    cycle_trim_active: bool = False,
    cycle_trim_offset_k: float | None = None,
    comp_stopped_ts: float | None = None,
    open_uncontrolled_w: float = 0.0,
    price_precharge_0: bool = False,
    price_factor_0: float = 1.0,
    price_tier: str = "disabled",
    thermal_cost_factor_0: float = 1.0,
    mod_regime_frac: float = 0.0,
    in_defrost_band: bool = False,
    has_price_variation: bool = False,
) -> HpControlResult:
    """Compute two-layer bounded HP curve offset, direct target temp, and cycle-trim state."""
    tuning = config.tuning
    if not tuning.heat_source_profile.supports_curve_control:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="unsupported_heat_source",
        )
    use_direct_target = telemetry.hp_target_write_temp_c is not None
    if (not use_direct_target) and telemetry.hp_offset_k is None:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=cycle_trim_active,
            cycle_trim_offset_k=cycle_trim_offset_k,
            reason="no_offset_entity",
        )

    recent = [ts for ts in write_history if (now_ts - ts) < 86400.0]
    unlimited_writes = tuning.hp_max_writes_per_day <= 0
    budget_ok = unlimited_writes or (len(recent) < tuning.hp_max_writes_per_day)
    can_enter_offset = (
        True
        if unlimited_writes
        else (
            (len(recent) + 1) < tuning.hp_max_writes_per_day
            if tuning.hp_max_writes_per_day >= 2
            else budget_ok
        )
    )
    cooldown_ok = (
        (tuning.hp_write_cooldown_hours <= 0.0)
        or (not recent)
        or ((now_ts - max(recent)) >= tuning.hp_write_cooldown_hours * 3600.0)
    )

    if use_direct_target:
        if not any(z.hvac_mode == "heat" for z in config.zones):
            return HpControlResult(None, False, None, "no_heat_zones")
        pv_boost_eligible = _is_pv_boost_eligible(
            config,
            telemetry,
            pv_cov_0,
            demand_open_valves,
            cur_ops,
            open_uncontrolled_w,
        )
        eff_cost_0 = thermal_cost_factor_0 if has_price_variation else price_factor_0
        price_boost_eligible = _is_price_boost_eligible(
            config,
            telemetry,
            price_precharge_0,
            eff_cost_0,
            demand_open_valves,
            cur_ops,
            open_uncontrolled_w,
        )
        return _compute_direct_target_temp(
            config,
            telemetry,
            peaks_6h,
            low_0,
            high_0,
            float(telemetry.hp_target_write_temp_c),  # type: ignore[arg-type]
            required_water_temp_c,
            all_open_valves,
            demand_open_valves,
            demand_open_w,
            open_uncontrolled_w,
            pv_boost_eligible,
            price_boost_eligible,
            cur_ops,
            price_tier,
            price_factor_0,
            pv_cov_0,
            thermal_cost_factor_0,
            mod_regime_frac,
            in_defrost_band,
            has_price_variation,
            cooldown_ok,
            budget_ok,
            can_enter_offset,
        )

    cur_offset = telemetry.hp_offset_k  # type: ignore[assignment]

    # Layer 2: Fixed-speed cycle-fatigue & mild-day split pulse
    early_result, bypass_cooldown, bypass_budget = _evaluate_cycle_trim(
        config,
        telemetry,
        peaks_6h,
        low_0,
        now_ts,
        cur_offset,
        required_water_temp_c,
        all_open_valves,
        demand_open_valves,
        cur_ops,
        budget_ok,
        can_enter_offset,
        cycle_trim_active,
        cycle_trim_offset_k,
        comp_stopped_ts,
    )
    if early_result is not None:
        return early_result

    if not any(z.hvac_mode == "heat" for z in config.zones):
        return HpControlResult(None, False, None, "no_heat_zones")

    if telemetry.hp_target_temp_unavailable:
        return HpControlResult(None, False, None, "target_temp_unavailable")

    pv_boost_eligible = _is_pv_boost_eligible(
        config,
        telemetry,
        pv_cov_0,
        demand_open_valves,
        cur_ops,
        open_uncontrolled_w,
    )
    eff_cost_0 = thermal_cost_factor_0 if has_price_variation else price_factor_0
    price_boost_eligible = _is_price_boost_eligible(
        config,
        telemetry,
        price_precharge_0,
        eff_cost_0,
        demand_open_valves,
        cur_ops,
        open_uncontrolled_w,
    )

    # Layer 1: Base water-temperature target offset
    target_offset, base_reason, idle_underheat_rescue = _compute_base_offset(
        config,
        telemetry,
        peaks_6h,
        low_0,
        high_0,
        cur_offset,
        required_water_temp_c,
        all_open_valves,
        demand_open_valves,
        demand_open_w,
        open_uncontrolled_w,
        is_heating_now,
        pv_boost_eligible,
        bypass_cooldown,
        cur_ops=cur_ops,
        price_boost_eligible=price_boost_eligible,
        price_tier=price_tier,
        price_factor_0=price_factor_0,
        pv_cov_0=pv_cov_0,
        thermal_cost_factor_0=thermal_cost_factor_0,
        mod_regime_frac=mod_regime_frac,
        in_defrost_band=in_defrost_band,
        has_price_variation=has_price_variation,
    )

    if abs(target_offset - cur_offset) < 0.4:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="on_target",
            base_offset_k=target_offset,
            pulse_offset_k=0.0,
        )

    is_restoring = (abs(cur_offset) >= 0.4) and (abs(target_offset) < abs(cur_offset))
    if not cooldown_ok and not bypass_cooldown and not idle_underheat_rescue:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="write_cooldown",
            base_offset_k=target_offset,
            pulse_offset_k=0.0,
        )

    allowed = (
        bypass_budget
        or is_restoring
        or (can_enter_offset if abs(cur_offset) < 0.25 else budget_ok)
    )
    if not allowed:
        return HpControlResult(
            recommended_offset_k=None,
            cycle_trim_active=False,
            cycle_trim_offset_k=None,
            reason="daily_budget_reached",
            base_offset_k=target_offset,
            pulse_offset_k=0.0,
        )

    return HpControlResult(
        recommended_offset_k=target_offset,
        cycle_trim_active=False,
        cycle_trim_offset_k=None,
        reason=base_reason,
        base_offset_k=target_offset,
        pulse_offset_k=0.0,
    )
