"""Heating MPC per-tick context and horizon comfort-bound builder."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from ..comfort import OperativeTempCoeffs, clamp, prepare_operative_temp_coeffs, zone_window_u_pair
from ..duty_cycle import DutyCycleLearner
from ..heat_source import (
    effective_min_power_w,
    estimate_cop,
    estimate_live_heat_output_w,
    is_defrost_active,
    is_dhw_active,
    is_heating_active,
    is_in_defrost_band,
)
from ..models import SystemConfig, TelemetrySnapshot
from ..observer import CoupledThermalObserver
from ..pricing import build_price_horizon
from ..schedule import ZoneScheduleStep
from ..thermal import (
    CompiledPassThroughZone,
    ThermalStepParams,
    compile_pass_through_plan,
    prepare_thermal_step_params,
)
from .horizon import (
    DHW_STATUSES,
    compute_safe_flow_bounds,
    in_hour_range,
    schedule_phase,
)


@dataclass
class HeatingContext:
    """Precomputed per-tick state, hydraulics, and envelope trajectories for heating MPC."""

    config: SystemConfig
    observer: CoupledThermalObserver
    telemetry: TelemetrySnapshot
    t_out_h: list[float]
    q_sol_h: list[list[float]]
    q_int_h: list[list[float]]
    mean_ghi: float
    step_local_hours: list[float]
    pv_surplus_h: list[float]
    schedule_enabled: bool
    zone_schedule_h: list[list[ZoneScheduleStep]] | None
    use_zone_sched: bool
    adaptive_cold_setback: bool
    last_change_ts: dict[str, float]
    now_ts: float
    step_s: float
    n_steps: int
    steps_6h: int
    dwell_s: float
    commit_steps: int
    u_scales: list[float]
    u_ctrl_eff: list[float]
    cur_vec: list[bool]
    rhs: list[float | None]
    eligible: list[bool]
    zone_weights: list[float]
    total_zone_w: float
    win_u_pairs: list[tuple[float, float]]
    t_out_wall_0: float
    t_out_wall_h: list[float]
    cur_ops: list[float]
    is_cold_cloudy: bool
    is_heating_now: bool
    is_dhw_now: bool
    post_dhw_frac: float
    ao_w: float
    max_ctrl_w: float
    total_unctrl_w: float
    open_unctrl_w: float
    open_unctrl_ids: frozenset[str]
    total_house_w: float
    u_ctrl_sum: float
    u_always: float
    t_curve_ref: float
    cur_open_w: float
    mid_cycle_mature: bool
    eff_ctrl_safe_w: float
    force_safe_always: bool
    thermal_params: ThermalStepParams
    pass_through_plan: tuple[CompiledPassThroughZone, ...]
    op_temp_coeffs: tuple[OperativeTempCoeffs, ...]
    hyd_weights: tuple[float, ...]
    is_heat_zone: tuple[bool, ...]
    pv_precharge_pos: tuple[bool, ...]
    target_heat_c: tuple[float, ...]
    night_setback_pos: tuple[bool, ...]
    zone_w_frac: tuple[float, ...]
    disc_h: tuple[float, ...]
    hp_per_w_nom: float
    q_per_w_h: tuple[float, ...]
    ts_eq_h: tuple[tuple[float, ...], ...]
    active_actual_w: float
    mid_cycle_closed_ts: dict[str, float] = field(default_factory=dict)
    eff_duty_h: tuple[float, ...] = ()
    eff_duty_mean: float = 0.55
    is_defrost_now: bool = False
    sensor_unhealthy: list[bool] = field(default_factory=list)
    cop_h: tuple[float, ...] = ()
    cop_ref: float = 1.0
    t_amb: float = 21.0
    has_cop_variation: bool = False
    is_modulating: bool = False
    min_hp_power_w: float = 0.0
    q_int_rad_h: list[list[float]] | None = None
    price_factor_h: list[float] = field(default_factory=list)
    has_price_variation: bool = False
    price_source: str = "disabled"
    price_tier: str = "disabled"
    price_current: float | None = None
    price_horizon_mean: float | None = None
    price_forecast_slots: int = 0
    has_active_hp_control: bool = False
    eff_min_hp_power_w: float = 0.0
    house_net_demand_w: float = 0.0
    mod_regime_frac: float = 0.0
    modulation_regime: str = "fixed_speed"
    in_defrost_band: bool = False
    thermal_cost_h: list[float] = field(default_factory=list)
    has_thermal_cost_var: bool = False

    def zone_t_op(
        self, i: int, ta_i: float, ts_i: float, t_win: float, t_wall: float
    ) -> float:
        """Compute operative temperature for zone index i at a horizon step."""
        return self.op_temp_coeffs[i].compute(ta_i, ts_i, t_win, t_wall)


@dataclass
class ComfortBounds:
    """Per-step, per-zone comfort bounds, schedule flags, and PV coverage over the horizon."""

    pv_cov_h: list[float]
    phase_h: list[str]
    sync_ramp_h: float
    has_setback_i: list[bool]
    hrs_to_ev_h: list[float]
    hrs_to_night_h: list[float]
    low_h: list[list[float]]
    high_h: list[list[float]]
    eff_setback_h: list[list[float]]
    comfort_h: list[list[float]]
    is_eco_hold_h: list[list[bool]]
    is_ramp_h: list[list[bool]]
    is_down_1h_h: list[list[bool]]
    is_mode_eco_h: list[list[bool]]
    has_pv_in_horizon: bool
    eco_co_open_i: list[bool] = field(default_factory=list)
    price_precharge_h: list[bool] = field(default_factory=list)


def build_heating_context(
    config: SystemConfig,
    observer: CoupledThermalObserver,
    telemetry: TelemetrySnapshot,
    t_out_h: list[float],
    q_sol_h: list[list[float]],
    q_int_h: list[list[float]],
    mean_ghi: float,
    step_local_hours: list[float],
    pv_surplus_h: list[float],
    schedule_enabled: bool,
    current_valves: dict[str, bool],
    last_change_ts: dict[str, float],
    now_ts: float,
    zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
    adaptive_cold_setback: bool = True,
    mid_cycle_closed_ts: dict[str, float] | None = None,
    duty_learner: DutyCycleLearner | None = None,
    q_int_rad_h: list[list[float]] | None = None,
    probe_zone_ids: set[str] | None = None,
    hp_curve_control_enabled: bool = False,
) -> HeatingContext:
    """Build per-tick heating MPC context from telemetry, observer state, and horizon inputs."""
    n = len(config.zones)
    tuning = config.tuning
    step_s = max(10, tuning.step_minutes) * 60.0
    n_steps = len(t_out_h)
    steps_6h = min(n_steps, max(1, 360 // max(10, tuning.step_minutes)))
    dwell_s = tuning.min_dwell_minutes * 60.0
    commit_steps = max(1, int(round(60.0 / max(10, tuning.step_minutes))))

    u_scales = [observer.u_out_scale.get(z.id, 1.0) for z in config.zones]
    u_ctrl_eff = [z.u_out_wk * u_scales[i] for i, z in enumerate(config.zones)]
    cur_vec = [bool(current_valves.get(z.id, False)) for z in config.zones]
    rhs = [telemetry.zone_humidities.get(z.id) for z in config.zones]
    last_seen = [observer._last_seen_temp_ts.get(z.id, now_ts) for z in config.zones]

    probed = probe_zone_ids or set()
    timeout_s = tuning.sensor_unavailable_timeout_minutes * 60.0
    sensor_unhealthy = [
        (telemetry.zone_temps.get(z.id) is None) and ((now_ts - last_seen[i]) > timeout_s)
        for i, z in enumerate(config.zones)
    ]
    eligible = [
        (z.hvac_mode == "heat")
        and (z.id not in probed)
        and (not sensor_unhealthy[i])
        for i, z in enumerate(config.zones)
    ]

    # Weight every active heating room equally for comfort regardless of loop count
    n_heat = max(1, sum(1 for z in config.zones if z.hvac_mode == "heat"))
    zone_weights = [1.0 if z.hvac_mode == "heat" else 0.0 for z in config.zones]
    total_zone_w = float(n_heat)

    win_u_pairs = [
        zone_window_u_pair(config.windows, z.id, telemetry.shutter_closures)
        for z in config.zones
    ]
    t_out_wall_0 = (
        observer.t_out_slow
        if observer.t_out_slow is not None
        else telemetry.outdoor_temp
    )
    wall_step_alpha = 1.0 - math.exp(-step_s / 21600.0)
    t_out_wall_h: list[float] = []
    tw = t_out_wall_0
    for k in range(n_steps):
        tw = tw + wall_step_alpha * (t_out_h[k] - tw)
        t_out_wall_h.append(tw)

    op_temp_coeffs = tuple(
        prepare_operative_temp_coeffs(
            alpha=config.zones[i].operative_alpha,
            rh_pct=rhs[i],
            rh_coeff=tuning.rh_comfort_coeff,
            u_out_eff_wk=u_ctrl_eff[i],
            c_slab_mj_k=config.zones[i].c_slab_mj_k,
            window_eff_u_wk=win_u_pairs[i][1],
            coeff=tuning.envelope_radiant_coeff,
            window_base_u_wk=win_u_pairs[i][0],
        )
        for i in range(n)
    )
    cur_ops = [
        op_temp_coeffs[i].compute(
            observer.t_air[i],
            observer.t_slab[i],
            telemetry.outdoor_temp,
            t_out_wall_0,
        )
        for i in range(n)
    ]

    is_cold_cloudy = (
        telemetry.outdoor_temp < tuning.cold_outdoor_thresh_c
        and mean_ghi < tuning.low_solar_thresh_wm2
    )
    profile = tuning.heat_source_profile
    is_defrost_now = is_defrost_active(
        profile,
        defrost_on=telemetry.hp_defrost_on,
        hp_status=telemetry.hp_status,
    )
    is_heating_now = is_heating_active(
        profile,
        active_on=telemetry.compressor_on,
        hp_status=telemetry.hp_status,
        has_active_entity=telemetry.has_active_entity,
        has_status_entity=telemetry.has_status_entity,
        cooling_active=telemetry.cooling_active,
        defrost_active=is_defrost_now,
        flow_in_temp=telemetry.flow_in_temp,
        flow_out_temp=telemetry.flow_out_temp,
    )
    is_dhw_now = is_dhw_active(
        profile,
        active_on=telemetry.compressor_on,
        hp_status=telemetry.hp_status,
    )

    post_dhw_frac = 0.0
    if (
        profile.supports_dhw_status
        and tuning.post_dhw_bonus_enabled
        and tuning.post_dhw_bonus > 0.0
        and not is_heating_now
        and not is_dhw_now
        and telemetry.seconds_since_dhw_end is not None
    ):
        delay_s = max(0.0, float(tuning.post_dhw_delay_minutes) * 60.0)
        end_s = max(delay_s + 60.0, float(tuning.post_dhw_window_end_minutes) * 60.0)
        if delay_s <= telemetry.seconds_since_dhw_end <= end_s:
            post_dhw_frac = clamp(
                (end_s - telemetry.seconds_since_dhw_end) / (end_s - delay_s),
                0.0,
                1.0,
            )

    ao_w, _, eff_ctrl_safe_w, force_safe_always = compute_safe_flow_bounds(
        config, eligible, active_now=is_heating_now
    )
    max_ctrl_w = sum(z.hydraulic_weight for z in config.zones) or 1.0
    total_unctrl_w = sum(u.hydraulic_weight for u in config.uncontrolled_zones)
    open_unctrl_ids = frozenset(
        u.id
        for u in config.uncontrolled_zones
        if telemetry.uncontrolled_valve_open.get(u.id, False)
    )
    open_unctrl_w = sum(
        u.hydraulic_weight
        for u in config.uncontrolled_zones
        if u.id in open_unctrl_ids
    )
    total_house_w = ao_w + max_ctrl_w + total_unctrl_w
    u_ctrl_sum = sum(u_ctrl_eff)
    u_always = u_ctrl_sum * ((ao_w + total_unctrl_w) / max(1.0, max_ctrl_w))
    t_curve_ref = max(
        21.5,
        max((z.target_heat_c for z in config.zones if z.hvac_mode == "heat"), default=21.5),
    )
    cur_open_w = sum(z.hydraulic_weight for z, u in zip(config.zones, cur_vec) if u)
    mid_cycle_mature = (
        telemetry.heating_cycle_age_s is None or telemetry.heating_cycle_age_s >= 600.0
    )
    use_zone_sched = zone_schedule_h is not None and len(zone_schedule_h) == n_steps

    thermal_params = prepare_thermal_step_params(config, step_s, u_out_scales=u_scales)
    pass_through_plan = compile_pass_through_plan(
        config,
        open_uncontrolled_ids=open_unctrl_ids,
        open_uncontrolled_weight=open_unctrl_w,
    )
    hyd_weights = tuple(z.hydraulic_weight for z in config.zones)
    is_heat_zone = tuple(z.hvac_mode == "heat" for z in config.zones)
    pv_precharge_pos = tuple(z.pv_precharge_max_c > 0.0 for z in config.zones)
    target_heat_c = tuple(z.target_heat_c for z in config.zones)
    night_setback_pos = tuple(z.night_setback_c > 0.0 for z in config.zones)
    zone_w_frac = tuple(zone_weights[i] / total_zone_w for i in range(n))
    disc_h = tuple(0.94 ** k for k in range(n_steps))
    inv_total_house_w = 1.0 / max(1.0, total_house_w)
    hp_per_w_nom = tuning.nominal_hp_power_w * inv_total_house_w
    u_house_per_w = (u_always + u_ctrl_sum) * inv_total_house_w
    q_per_w_h = tuple(
        max(0.0, u_house_per_w * (t_curve_ref - t_out_h[k]))
        for k in range(n_steps)
    )
    t_amb = (
        float(telemetry.ambient_temp)
        if telemetry.ambient_temp is not None and math.isfinite(telemetry.ambient_temp)
        else config.ambient_temp_c
    )
    inv_g_sa = tuple(1.0 / max(10.0, z.g_sa_wk) for z in config.zones)
    ts_eq_h = tuple(
        tuple(
            t_curve_ref
            + max(
                0.0,
                u_ctrl_eff[i] * (t_curve_ref - t_out_h[k])
                + max(0.0, config.zones[i].ambient_coupling_wk) * (t_curve_ref - t_amb),
            )
            * inv_g_sa[i]
            for i in range(n)
        )
        for k in range(n_steps)
    )
    live_heat_w, _ = estimate_live_heat_output_w(
        profile,
        hp_heat_output_w=telemetry.hp_heat_output_w,
        flow_in_temp=telemetry.flow_in_temp,
        flow_out_temp=telemetry.flow_out_temp,
        hp_flow_rate_l_min=telemetry.hp_flow_rate_l_min,
        hp_elec_power_w=telemetry.hp_elec_power_w,
        hp_modulation_pct=telemetry.hp_modulation_pct,
        outdoor_temp=telemetry.outdoor_temp,
        brine_in_temp=telemetry.brine_in_temp,
        nominal_hp_power_w=tuning.nominal_hp_power_w,
    )
    active_actual_w = (
        float(live_heat_w)
        if (live_heat_w is not None and live_heat_w > 100.0)
        else tuning.nominal_hp_power_w
    )
    cop_h = tuple(
        estimate_cop(
            profile,
            t_out_h[k],
            clamp(24.0 + 0.55 * max(0.0, 20.0 - t_out_h[k]), 28.0, 45.0),
            telemetry.brine_in_temp,
        )
        for k in range(n_steps)
    )
    cop_ref = sum(cop_h) / max(1, len(cop_h)) if cop_h else 1.0
    has_cop_variation = (
        profile.is_air_source
        and bool(cop_h)
        and (max(cop_h) / max(0.1, min(cop_h))) >= 1.05
    )
    is_modulating = profile.is_modulating
    min_hp_power_w = tuning.effective_min_hp_power_w(profile)
    has_active_hp_control = bool(
        profile.supports_curve_control
        and hp_curve_control_enabled
        and (telemetry.hp_offset_k is not None or telemetry.hp_target_write_temp_c is not None)
    )
    in_defrost_band = is_in_defrost_band(profile, telemetry.outdoor_temp)
    if telemetry.hp_target_temp is not None and 20.0 <= telemetry.hp_target_temp <= 55.0:
        t_flow_est_0 = float(telemetry.hp_target_temp)
    elif t_out_h:
        t_flow_est_0 = clamp(24.0 + 0.55 * max(0.0, 20.0 - t_out_h[0]), 28.0, 45.0)
    else:
        t_flow_est_0 = 35.0
    eff_min_hp_power_w = effective_min_power_w(
        profile, min_hp_power_w, telemetry.outdoor_temp, t_flow_est_0
    )

    # House-level net thermal demand (independent of candidate vector & live compressor state)
    steps_2h = min(n_steps, max(1, 120 // max(10, tuning.step_minutes)))
    t_out_2h = sum(t_out_h[:steps_2h]) / max(1, steps_2h)
    ctrl_net_w = 0.0
    for i, z in enumerate(config.zones):
        if not eligible[i]:
            continue
        loss_i = (
            u_ctrl_eff[i] * max(0.0, z.target_heat_c - t_out_2h)
            + max(0.0, z.ambient_coupling_wk) * max(0.0, z.target_heat_c - t_amb)
        )
        q_s_2h = 0.8 * (sum(q_sol_h[k][i] for k in range(steps_2h)) / max(1, steps_2h))
        q_i_2h = 0.9 * (sum(q_int_h[k][i] for k in range(steps_2h)) / max(1, steps_2h)) + z.base_gain_w
        ctrl_net_w += max(0.0, loss_i - q_s_2h - q_i_2h)
    ao_open_w = ao_w + open_unctrl_w
    ao_demand_w = (u_ctrl_sum * (ao_open_w / max(1.0, max_ctrl_w))) * max(0.0, t_curve_ref - t_out_2h)
    house_net_demand_w = ctrl_net_w + ao_demand_w

    if not is_modulating:
        mod_regime_frac = 0.0
        modulation_regime = "fixed_speed"
    elif eff_min_hp_power_w <= 1e-6:
        mod_regime_frac = 1.0
        modulation_regime = "modulating"
    else:
        ratio = house_net_demand_w / eff_min_hp_power_w
        mod_regime_frac = clamp((ratio - 0.85) / 0.30, 0.0, 1.0)
        if mod_regime_frac >= 0.99:
            modulation_regime = "modulating"
        elif mod_regime_frac <= 0.01:
            modulation_regime = "low_load_batching"
        else:
            modulation_regime = "transition"

    learner = duty_learner if duty_learner is not None else DutyCycleLearner(profile.source_type)
    cycle_trim_or_offset = (not profile.is_modulating) and (
        tuning.cycle_trim_enabled or telemetry.hp_offset_k is not None
    )
    t_out_mean = sum(t_out_h) / max(1, len(t_out_h))
    eff_duty_h = tuple(
        learner.effective_duty(
            t_out_h[k],
            profile,
            cycle_trim_active_or_offset=cycle_trim_or_offset,
        )
        for k in range(n_steps)
    )
    eff_duty_mean = learner.effective_duty(
        t_out_mean,
        profile,
        cycle_trim_active_or_offset=cycle_trim_or_offset,
    )
    price_horizon = build_price_horizon(
        telemetry=telemetry,
        now_utc=telemetry.timestamp_utc,
        n_steps=n_steps,
        step_minutes=tuning.step_minutes,
        commit_steps=commit_steps,
        price_weight=tuning.price_weight,
    )

    has_price_var = price_horizon.has_variation and tuning.price_weight > 0.0
    cop_factors = (
        [cop_ref / max(1.0, cop_h[k]) for k in range(n_steps)]
        if has_cop_variation
        else [1.0] * n_steps
    )
    has_thermal_cost_var = has_price_var or has_cop_variation
    if has_cop_variation and has_price_var:
        if price_horizon.source == "binary":
            cop_mean = sum(cop_factors) / max(1, len(cop_factors))
            norm_cop = [c / max(1e-6, cop_mean) for c in cop_factors]
            thermal_cost_h = [price_horizon.factors[k] * norm_cop[k] for k in range(n_steps)]
        else:
            raw_th = [price_horizon.factors[k] * cop_factors[k] for k in range(n_steps)]
            th_mean = sum(raw_th) / max(1, len(raw_th))
            thermal_cost_h = [v / max(1e-6, th_mean) for v in raw_th]
    elif has_price_var:
        thermal_cost_h = list(price_horizon.factors)
    elif has_cop_variation:
        cop_mean = sum(cop_factors) / max(1, len(cop_factors))
        thermal_cost_h = [c / max(1e-6, cop_mean) for c in cop_factors]
    else:
        thermal_cost_h = [1.0] * n_steps

    return HeatingContext(
        config=config,
        observer=observer,
        telemetry=telemetry,
        t_out_h=t_out_h,
        q_sol_h=q_sol_h,
        q_int_h=q_int_h,
        mean_ghi=mean_ghi,
        step_local_hours=step_local_hours,
        pv_surplus_h=pv_surplus_h,
        schedule_enabled=schedule_enabled,
        zone_schedule_h=zone_schedule_h,
        use_zone_sched=use_zone_sched,
        adaptive_cold_setback=adaptive_cold_setback,
        last_change_ts=last_change_ts,
        now_ts=now_ts,
        step_s=step_s,
        n_steps=n_steps,
        steps_6h=steps_6h,
        dwell_s=dwell_s,
        commit_steps=commit_steps,
        u_scales=u_scales,
        u_ctrl_eff=u_ctrl_eff,
        cur_vec=cur_vec,
        rhs=rhs,
        eligible=eligible,
        sensor_unhealthy=sensor_unhealthy,
        zone_weights=zone_weights,
        total_zone_w=total_zone_w,
        win_u_pairs=win_u_pairs,
        t_out_wall_0=t_out_wall_0,
        t_out_wall_h=t_out_wall_h,
        cur_ops=cur_ops,
        is_cold_cloudy=is_cold_cloudy,
        is_heating_now=is_heating_now,
        is_dhw_now=is_dhw_now,
        post_dhw_frac=post_dhw_frac,
        ao_w=ao_w,
        max_ctrl_w=max_ctrl_w,
        total_unctrl_w=total_unctrl_w,
        open_unctrl_w=open_unctrl_w,
        open_unctrl_ids=open_unctrl_ids,
        total_house_w=total_house_w,
        u_ctrl_sum=u_ctrl_sum,
        u_always=u_always,
        t_curve_ref=t_curve_ref,
        cur_open_w=cur_open_w,
        mid_cycle_mature=mid_cycle_mature,
        eff_ctrl_safe_w=eff_ctrl_safe_w,
        force_safe_always=force_safe_always,
        thermal_params=thermal_params,
        pass_through_plan=pass_through_plan,
        op_temp_coeffs=op_temp_coeffs,
        hyd_weights=hyd_weights,
        is_heat_zone=is_heat_zone,
        pv_precharge_pos=pv_precharge_pos,
        target_heat_c=target_heat_c,
        night_setback_pos=night_setback_pos,
        zone_w_frac=zone_w_frac,
        disc_h=disc_h,
        hp_per_w_nom=hp_per_w_nom,
        q_per_w_h=q_per_w_h,
        ts_eq_h=ts_eq_h,
        active_actual_w=active_actual_w,
        mid_cycle_closed_ts=dict(mid_cycle_closed_ts) if mid_cycle_closed_ts else {},
        eff_duty_h=eff_duty_h,
        eff_duty_mean=eff_duty_mean,
        is_defrost_now=is_defrost_now,
        cop_h=cop_h,
        cop_ref=cop_ref,
        t_amb=t_amb,
        has_cop_variation=has_cop_variation,
        is_modulating=is_modulating,
        min_hp_power_w=min_hp_power_w,
        q_int_rad_h=q_int_rad_h,
        price_factor_h=price_horizon.factors,
        has_price_variation=price_horizon.has_variation,
        price_source=price_horizon.source,
        price_tier=price_horizon.current_tier,
        price_current=price_horizon.ref_price if price_horizon.source == "current_only" else telemetry.price_current,
        price_horizon_mean=price_horizon.ref_price,
        price_forecast_slots=price_horizon.slot_count,
        has_active_hp_control=has_active_hp_control,
        eff_min_hp_power_w=eff_min_hp_power_w,
        house_net_demand_w=house_net_demand_w,
        mod_regime_frac=mod_regime_frac,
        modulation_regime=modulation_regime,
        in_defrost_band=in_defrost_band,
        thermal_cost_h=thermal_cost_h,
        has_thermal_cost_var=has_thermal_cost_var,
    )


def build_comfort_bounds(ctx: HeatingContext) -> ComfortBounds:
    """Build per-step, per-zone comfort bounds, ramp windows, and PV coverage over the horizon."""
    config = ctx.config
    tuning = config.tuning
    n = len(config.zones)
    n_steps = ctx.n_steps
    use_zone_sched = ctx.use_zone_sched
    zone_schedule_h = ctx.zone_schedule_h

    pv_cov_h = [
        clamp(ctx.pv_surplus_h[k] / max(200.0, tuning.pv_hp_elec_power_w), 0.0, 1.0)
        for k in range(n_steps)
    ]
    if use_zone_sched:
        phase_h = ["schedule"] * n_steps
    elif ctx.schedule_enabled:
        phase_h = [
            schedule_phase(
                ctx.step_local_hours[k],
                tuning.evening_start_hour,
                tuning.night_start_hour,
                tuning.morning_end_hour,
            )
            for k in range(n_steps)
        ]
    else:
        phase_h = ["off"] * n_steps

    t_out_mean = sum(ctx.t_out_h) / max(1, len(ctx.t_out_h))
    # Smooth 6h historical outdoor EMA with a 25% forecast horizon nudge
    t_out_setback_ref = 0.75 * ctx.t_out_wall_0 + 0.25 * t_out_mean
    cold_setback_scale = (
        clamp(0.35 + 0.65 * ((t_out_setback_ref + 7.0) / 10.0), 0.35, 1.0)
        if ctx.adaptive_cold_setback
        else 1.0
    )
    duty = ctx.eff_duty_mean
    setback_ramps: list[tuple[float, float]] = []
    for i, z in enumerate(config.zones):
        if z.hvac_mode != "heat":
            continue
        if use_zone_sched:
            assert zone_schedule_h is not None
            s0 = zone_schedule_h[0][i]
            if s0.hrs_to_step_up is None:
                continue
            ramp_target = s0.next_up_target_c if s0.next_up_target_c is not None else z.target_heat_c
        else:
            if z.night_setback_c <= 0.0:
                continue
            ramp_target = z.target_heat_c
        q_loss_i = max(
            0.0,
            ctx.u_ctrl_eff[i] * max(0.0, ramp_target - t_out_mean)
            + max(0.0, z.ambient_coupling_wk) * (ramp_target - ctx.t_amb)
            - z.base_gain_w,
        )
        t_slab_target_i = ramp_target + 0.5 * (q_loss_i / max(20.0, z.g_sa_wk))
        e_slab_air_j = (
            z.c_slab_mj_k * max(0.0, t_slab_target_i - ctx.observer.t_slab[i])
            + z.c_air_mj_k * max(0.0, ramp_target - ctx.observer.t_air[i])
        ) * 1e6
        e_op_j = (z.c_slab_mj_k + z.c_air_mj_k) * 1e6 * max(0.0, ramp_target - ctx.cur_ops[i])
        e_need_j = max(e_slab_air_j, e_op_j)
        q_gross_i = tuning.nominal_hp_power_w * (z.hydraulic_weight / max(1.0, ctx.total_house_w))
        q_net_i = max(200.0, duty * q_gross_i - q_loss_i)
        r_h = clamp(e_need_j / (q_net_i * 3600.0) + 1.0, 2.5, 6.0)
        setback_ramps.append((z.hydraulic_weight, r_h))
    primary_ramps = [r_h for w, r_h in setback_ramps if w >= 1.5]
    sync_ramp_h = (
        max(primary_ramps)
        if primary_ramps
        else (max(r_h for _, r_h in setback_ramps) if setback_ramps else 3.5)
    )

    low_h: list[list[float]] = []
    high_h: list[list[float]] = []
    eff_setback_h: list[list[float]] = []
    comfort_h: list[list[float]] = []
    is_eco_hold_h: list[list[bool]] = []
    is_ramp_h: list[list[bool]] = []
    is_down_1h_h: list[list[bool]] = []
    is_mode_eco_h: list[list[bool]] = []
    has_setback_i: list[bool] = [
        any(
            zone_schedule_h[k][i].mode == "eco"
            and zone_schedule_h[k][i].target_c
            < max(z.target_heat_c, zone_schedule_h[k][i].next_up_target_c or z.target_heat_c) - 0.01
            for k in range(n_steps)
        )
        if use_zone_sched and zone_schedule_h is not None
        else (z.night_setback_c > 0.0)
        for i, z in enumerate(config.zones)
    ]
    hrs_to_ev_h = [
        (tuning.evening_start_hour % 24.0 - ctx.step_local_hours[k]) % 24.0
        for k in range(n_steps)
    ]
    hrs_to_night_h = [
        (tuning.night_start_hour % 24.0 - ctx.step_local_hours[k]) % 24.0
        for k in range(n_steps)
    ]
    excess_slab_i: list[float] = []
    for i, z in enumerate(config.zones):
        eq_slab_delta = max(
            0.30,
            (
                ctx.u_ctrl_eff[i] * max(0.0, ctx.cur_ops[i] - t_out_mean)
                + max(0.0, z.ambient_coupling_wk) * (ctx.cur_ops[i] - ctx.t_amb)
            )
            / max(30.0, z.g_sa_wk),
        )
        excess_slab_i.append(
            max(0.0, (ctx.observer.t_slab[i] - ctx.observer.t_air[i]) - eq_slab_delta)
        )

    saw_comfort = [False] * n
    pv_peak_high = [0.0] * n
    for k in range(n_steps):
        row_low: list[float] = []
        row_high: list[float] = []
        row_sb: list[float] = []
        row_comfort: list[float] = []
        row_eco_hold: list[bool] = []
        row_ramp: list[bool] = []
        row_down_1h: list[bool] = []
        row_mode_eco: list[bool] = []
        look_end = min(n_steps, k + 1 + ctx.steps_6h)
        for i, z in enumerate(config.zones):
            if use_zone_sched:
                assert zone_schedule_h is not None
                sk = zone_schedule_h[k][i]
                comfort_ref = (
                    sk.target_c
                    if sk.mode == "comfort"
                    else max(z.target_heat_c, sk.next_up_target_c or sk.target_c)
                )
                row_comfort.append(comfort_ref)
            else:
                row_comfort.append(z.target_heat_c)

            slab_frac = clamp((excess_slab_i[i] - 0.30) / 0.40, 0.0, 1.0)
            maint_upper_db = tuning.deadband_c * (1.0 - slab_frac)

            if not ctx.schedule_enabled:
                base_t = (
                    row_comfort[-1]
                    if not use_zone_sched or zone_schedule_h is None
                    else zone_schedule_h[0][i].target_c
                )
                row_low.append(base_t - tuning.deadband_c)
                row_high.append(base_t + maint_upper_db)
                row_sb.append(0.0)
                row_eco_hold.append(False)
                row_ramp.append(False)
                row_down_1h.append(False)
                row_mode_eco.append(False)
                continue

            max_sol_ahead = max(
                (ctx.q_sol_h[m][i] for m in range(k + 1, look_end)),
                default=0.0,
            )
            sol_ref_w = max(500.0, z.u_out_wk * 45.0)
            sol_forgive = max_sol_ahead / sol_ref_w
            forgive_frac = clamp(sol_forgive, 0.0, 1.0)
            forgive = tuning.solar_morning_forgiveness_c * forgive_frac

            if use_zone_sched:
                assert zone_schedule_h is not None
                sk = zone_schedule_h[k][i]
                comfort_ref = row_comfort[-1]
                up_ahead_k = (
                    sk.mode == "eco"
                    and sk.hrs_to_step_up is not None
                    and sk.hrs_to_step_up <= sync_ramp_h
                )
                down_1h_k = (
                    sk.mode == "comfort"
                    and sk.hrs_to_step_down is not None
                    and sk.hrs_to_step_down <= 1.0
                )
                if sk.mode == "comfort":
                    saw_comfort[i] = True
                    eff_sb = 0.0
                    low_val = sk.target_c - tuning.deadband_c
                    if down_1h_k:
                        high_val = sk.target_c + min(maint_upper_db, 0.08)
                    elif pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                        high_val = sk.target_c + max(
                            tuning.deadband_c, z.pv_precharge_max_c * pv_cov_h[k]
                        )
                        if high_val > pv_peak_high[i]:
                            pv_peak_high[i] = high_val
                    else:
                        high_val = sk.target_c + maint_upper_db
                        if pv_peak_high[i] > high_val:
                            high_val = pv_peak_high[i]
                    row_eco_hold.append(False)
                    row_ramp.append(False)
                    row_down_1h.append(down_1h_k)
                    row_mode_eco.append(False)
                else:
                    raw_sb = max(0.0, comfort_ref - sk.target_c)
                    use_adaptive_i = ctx.adaptive_cold_setback and z.adaptive_cold_setback
                    setback_scale = (
                        cold_setback_scale + (1.0 - cold_setback_scale) * forgive_frac
                        if use_adaptive_i
                        else 1.0
                    )
                    eff_sb = (
                        min(raw_sb, max(raw_sb * setback_scale, 0.1))
                        if (use_adaptive_i and raw_sb > 0.0)
                        else raw_sb
                    )
                    eco_target = comfort_ref - eff_sb
                    low_val = eco_target - forgive
                    if pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                        high_val = comfort_ref + max(
                            tuning.deadband_c, z.pv_precharge_max_c * pv_cov_h[k]
                        )
                        if high_val > pv_peak_high[i]:
                            pv_peak_high[i] = high_val
                    elif up_ahead_k and pv_cov_h[0] <= 0.25:
                        high_val = comfort_ref
                    elif saw_comfort[i]:
                        # Natural coast-down after a Comfort -> Eco step-down in the horizon:
                        # never penalize Comfort temperatures hours before bedtime for being above Eco.
                        high_val = comfort_ref
                    else:
                        high_val = eco_target + tuning.deadband_c
                    if pv_peak_high[i] > high_val:
                        high_val = pv_peak_high[i]
                    row_eco_hold.append((not up_ahead_k) and pv_cov_h[k] <= 0.25)
                    row_ramp.append(up_ahead_k and pv_cov_h[0] <= 0.25)
                    row_down_1h.append(False)
                    row_mode_eco.append(True)
            elif z.night_setback_c <= 0.0:
                eff_sb = 0.0
                low_val = z.target_heat_c - tuning.deadband_c
                if phase_h[k] == "day" and pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                    high_val = z.target_heat_c + max(
                        tuning.deadband_c, z.pv_precharge_max_c * pv_cov_h[k]
                    )
                    if high_val > pv_peak_high[i]:
                        pv_peak_high[i] = high_val
                else:
                    high_val = z.target_heat_c + maint_upper_db
                    if pv_peak_high[i] > high_val:
                        high_val = pv_peak_high[i]
                row_eco_hold.append(False)
                row_ramp.append(False)
                row_down_1h.append(False)
                row_mode_eco.append(False)
            else:
                use_adaptive_i = ctx.adaptive_cold_setback and z.adaptive_cold_setback
                setback_scale = (
                    cold_setback_scale + (1.0 - cold_setback_scale) * forgive_frac
                    if use_adaptive_i
                    else 1.0
                )
                eff_sb = (
                    min(z.night_setback_c, max(z.night_setback_c * setback_scale, 0.1))
                    if (use_adaptive_i and z.night_setback_c > 0.0)
                    else z.night_setback_c
                )
                night_target = z.target_heat_c - eff_sb
                if phase_h[k] == "evening":
                    saw_comfort[i] = True
                    low_val = z.target_heat_c - tuning.deadband_c
                    high_val = z.target_heat_c + (
                        min(maint_upper_db, 0.08)
                        if hrs_to_night_h[k] <= 1.0
                        else maint_upper_db
                    )
                    if hrs_to_night_h[k] > 1.0 and pv_peak_high[i] > high_val:
                        high_val = pv_peak_high[i]
                    row_eco_hold.append(False)
                    row_ramp.append(False)
                    row_down_1h.append(hrs_to_night_h[k] <= 1.0)
                    row_mode_eco.append(False)
                elif phase_h[k] == "night":
                    low_val = night_target - forgive
                    high_val = (
                        z.target_heat_c
                        if saw_comfort[i]
                        else (night_target + tuning.deadband_c)
                    )
                    row_eco_hold.append(True)
                    row_ramp.append(False)
                    row_down_1h.append(False)
                    row_mode_eco.append(True)
                else:  # "day"
                    low_val = night_target - 0.5 * forgive
                    if pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                        high_val = z.target_heat_c + max(
                            tuning.deadband_c, z.pv_precharge_max_c * pv_cov_h[k]
                        )
                        if high_val > pv_peak_high[i]:
                            pv_peak_high[i] = high_val
                    elif hrs_to_ev_h[k] > sync_ramp_h and pv_cov_h[0] <= 0.25:
                        high_val = night_target + tuning.deadband_c
                    else:
                        high_val = z.target_heat_c
                    if pv_peak_high[i] > high_val:
                        high_val = pv_peak_high[i]
                    up_day = hrs_to_ev_h[k] <= sync_ramp_h
                    row_eco_hold.append((not up_day) and pv_cov_h[k] <= 0.25)
                    row_ramp.append(up_day and pv_cov_h[0] <= 0.25)
                    row_down_1h.append(False)
                    row_mode_eco.append(not up_day)

            row_low.append(low_val)
            row_high.append(high_val)
            row_sb.append(eff_sb)
        low_h.append(row_low)
        high_h.append(row_high)
        eff_setback_h.append(row_sb)
        comfort_h.append(row_comfort)
        is_eco_hold_h.append(row_eco_hold)
        is_ramp_h.append(row_ramp)
        is_down_1h_h.append(row_down_1h)
        is_mode_eco_h.append(row_mode_eco)

    eco_co_open_i = [False] * n
    hour0 = ctx.step_local_hours[0]
    wake_start = min(7.0, tuning.morning_end_hour)
    if ctx.schedule_enabled and in_hour_range(hour0, wake_start, tuning.night_start_hour):
        is_daytime_preheat = in_hour_range(
            hour0, tuning.morning_end_hour, tuning.night_start_hour
        )
        calling = [
            ctx.eligible[j] and (ctx.cur_ops[j] < low_h[0][j] or ctx.cur_vec[j])
            for j in range(n)
        ]
        for i in range(n):
            if not (ctx.eligible[i] and is_eco_hold_h[0][i] and has_setback_i[i]):
                continue
            other_calling = any(calling[j] for j in range(n) if j != i)
            if is_daytime_preheat:
                if use_zone_sched and zone_schedule_h is not None:
                    s0 = zone_schedule_h[0][i]
                    has_upcoming_comfort = (
                        s0.hrs_to_step_up is not None
                        and s0.hrs_to_step_up <= float(tuning.horizon_hours)
                    )
                else:
                    has_upcoming_comfort = hrs_to_ev_h[0] <= float(tuning.horizon_hours)
                if not has_upcoming_comfort:
                    continue
                can_co_open = (
                    (not (ctx.is_heating_now and ctx.mid_cycle_mature))
                    and other_calling
                    and (ctx.cur_ops[i] < comfort_h[0][i] - tuning.deadband_c)
                )
                already_open_day = (
                    ctx.cur_vec[i]
                    and other_calling
                    and (ctx.cur_ops[i] < comfort_h[0][i])
                )
                if can_co_open or already_open_day:
                    for k in range(ctx.steps_6h):
                        if is_eco_hold_h[k][i] and comfort_h[k][i] > high_h[k][i]:
                            high_h[k][i] = comfort_h[k][i]
                    eco_co_open_i[i] = True
            else:
                can_co_open = (
                    (not (ctx.is_heating_now and ctx.mid_cycle_mature))
                    and other_calling
                    and (ctx.cur_ops[i] <= low_h[0][i] + 0.15)
                )
                already_open_morning = ctx.cur_vec[i] and other_calling
                if can_co_open or already_open_morning:
                    for k in range(ctx.steps_6h):
                        if is_eco_hold_h[k][i]:
                            eco_target_k = comfort_h[k][i] - eff_setback_h[k][i]
                            relaxed_hi = min(comfort_h[k][i], eco_target_k + 0.30)
                            if relaxed_hi > high_h[k][i]:
                                high_h[k][i] = relaxed_hi
                    eco_co_open_i[i] = True

    price_precharge_h = [False] * n_steps
    th_cost_h = ctx.thermal_cost_h if len(ctx.thermal_cost_h) == n_steps else ctx.price_factor_h
    price_active = ctx.has_price_variation and tuning.price_weight > 0.0
    max_pre_c = max(
        tuning.price_precharge_max_c if price_active else 0.0,
        0.45 if ctx.has_cop_variation else 0.0,
    )
    if (
        ctx.has_thermal_cost_var
        and max_pre_c > 0.0
        and len(th_cost_h) == n_steps
    ):
        for k in range(n_steps):
            th_k = th_cost_h[k]
            if ctx.price_source == "binary" and not ctx.has_cop_variation:
                price_precharge_h[k] = th_k <= 0.85
            elif (not price_active) and ctx.has_cop_variation:
                cop_ratio = ctx.cop_h[k] / max(0.1, ctx.cop_ref)
                price_precharge_h[k] = cop_ratio > 1.08 or th_k <= 0.92
            elif th_k <= 0.85:
                has_future_spike = any(
                    th_cost_h[j] >= th_k + 0.15 for j in range(k + 1, n_steps)
                )
                price_precharge_h[k] = th_k <= 0.05 or has_future_spike

        price_peak_high = [0.0] * n
        for k in range(n_steps):
            if price_precharge_h[k]:
                if price_active:
                    cheapness_k = clamp((1.0 - th_cost_h[k]) / 0.5, 0.0, 1.0)
                    bump_raw = max_pre_c * cheapness_k
                else:
                    cop_ratio = ctx.cop_h[k] / max(0.1, ctx.cop_ref)
                    bump_raw = max(
                        1.5 * max(0.0, cop_ratio - 1.08),
                        max_pre_c * clamp((0.95 - th_cost_h[k]) / 0.40, 0.0, 1.0),
                    )
            else:
                bump_raw = 0.0
            for i in range(n):
                if not ctx.eligible[i]:
                    continue
                if ctx.schedule_enabled and (is_eco_hold_h[k][i] or is_down_1h_h[k][i]):
                    continue
                if price_precharge_h[k]:
                    bump = min(max_pre_c, bump_raw, tuning.hard_overheat_c)
                    cand_hi = comfort_h[k][i] + bump
                    if cand_hi > high_h[k][i]:
                        high_h[k][i] = cand_hi
                    if cand_hi > price_peak_high[i]:
                        price_peak_high[i] = cand_hi
                elif price_peak_high[i] > high_h[k][i]:
                    high_h[k][i] = price_peak_high[i]

    return ComfortBounds(
        pv_cov_h=pv_cov_h,
        phase_h=phase_h,
        sync_ramp_h=sync_ramp_h,
        has_setback_i=has_setback_i,
        hrs_to_ev_h=hrs_to_ev_h,
        hrs_to_night_h=hrs_to_night_h,
        low_h=low_h,
        high_h=high_h,
        eff_setback_h=eff_setback_h,
        comfort_h=comfort_h,
        is_eco_hold_h=is_eco_hold_h,
        is_ramp_h=is_ramp_h,
        is_down_1h_h=is_down_1h_h,
        is_mode_eco_h=is_mode_eco_h,
        has_pv_in_horizon=any(cov > 0.25 for cov in pv_cov_h),
        eco_co_open_i=eco_co_open_i,
        price_precharge_h=price_precharge_h,
    )


def is_cold_keep_open_eligible(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    i: int,
) -> bool:
    """Return True if zone i's schedule/step-down state allows cold_keep_open."""
    if not ctx.schedule_enabled:
        return True
    if (not bounds.is_mode_eco_h[0][i]) and (
        not bounds.has_setback_i[i]
        or (
            (
                ctx.zone_schedule_h[0][i].hrs_to_step_down is None
                or ctx.zone_schedule_h[0][i].hrs_to_step_down > 1.5
            )
            if ctx.use_zone_sched and ctx.zone_schedule_h is not None
            else bounds.hrs_to_night_h[0] > 1.5
        )
    ):
        return True
    return ctx.is_heating_now and not bounds.has_setback_i[i]


def is_post_dhw_zone_eligible(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    i: int,
    peak_i: float,
    deadband_c: float,
) -> bool:
    """Return True if zone i is eligible for post-DHW heating alignment."""
    if ctx.post_dhw_frac <= 0.0:
        return False
    if max(ctx.cur_ops[i], peak_i) > bounds.high_h[0][i]:
        return False
    call_floor_i = (
        bounds.comfort_h[0][i] - deadband_c
        if (ctx.schedule_enabled and bounds.is_ramp_h[0][i])
        else bounds.low_h[0][i]
    )
    if ctx.schedule_enabled and bounds.has_setback_i[i]:
        if bounds.is_down_1h_h[0][i]:
            return False
        if bounds.is_eco_hold_h[0][i]:
            if ctx.cur_ops[i] > bounds.low_h[0][i] + 0.10:
                return False
        elif ctx.cur_ops[i] > call_floor_i + 0.15:
            return False
    elif ctx.cur_ops[i] > call_floor_i + 0.15:
        return False
    return True
