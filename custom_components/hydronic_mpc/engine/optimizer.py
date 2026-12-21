"""Centralized horizon MPC optimizer facade for heating & passive brine cooling."""
from __future__ import annotations

import math
import time

from .comfort import clamp
from .duty_cycle import DutyCycleLearner
from .gain_persistence import GainPersistenceProfile
from .models import (
    ControlDecision,
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
)
from .mpc.bounds import build_comfort_bounds, build_heating_context
from .mpc.cooling import decide_cooling
from .mpc.horizon import (
    DHW_STATUSES as _DHW_STATUSES,
    build_horizon_inputs,
    compute_pv_surplus_now as _compute_pv_surplus_now,
    generate_candidate_vectors,
    in_hour_range as _in_hour_range,
    pad_to_safe_flow as _pad_to_safe_flow,
    resolve_local_tz as _resolve_local_tz,
    schedule_phase as _schedule_phase,
)
from .mpc.hp_control import (
    HpControlResult,
    compute_hp_offset_control,
    compute_required_water_temp,
)
from .mpc.reasons import (
    apply_unhealthy_fallback,
    classify_schedule_phase,
    classify_zone_reasons,
)
from .mpc.rollout import evaluate_candidates, run_coast_rollout
from .observer import CoupledThermalObserver
from .probe import ZoneProbeAction
from .schedule import ZoneScheduleStep


class HydronicMPCOptimizer:
    """Evaluates valve schedules over an 8h coupled horizon + passive cooling safety."""

    def resolve_season_mode(
        self,
        season_mode: str,
        telemetry: TelemetrySnapshot,
        *,
        supports_cooling: bool = True,
    ) -> str:
        mode = (season_mode or "auto").lower()
        if mode in ("heating", "cooling", "off"):
            return mode
        status = telemetry.hp_status.lower()
        if telemetry.cooling_active or status == "cooling":
            return "cooling"
        if status == "heating" or telemetry.outdoor_temp < 16.0:
            return "heating"
        if not supports_cooling:
            return "heating" if telemetry.outdoor_temp < 18.0 else "off"
        return "heating" if telemetry.outdoor_temp < 18.0 else "cooling"

    def _build_horizon_inputs(
        self,
        config: SystemConfig,
        observer: CoupledThermalObserver,
        telemetry: TelemetrySnapshot,
        forecast_steps: list[ForecastStep],
        q_int_now: dict[str, float],
        q_int_burst_now: dict[str, float] | None = None,
        local_tz_name: str | None = None,
        gain_watts_now: dict[str, float] | None = None,
        gain_profiles: dict[str, GainPersistenceProfile] | None = None,
        q_int_rad_now: dict[str, float] | None = None,
        out_q_int_rad_h: list[list[float]] | None = None,
    ) -> tuple[
        list[float],
        list[list[float]],
        list[list[float]],
        float,
        list[float],
        list[float],
    ]:
        """Precompute T_out[k], q_sol[k][i], q_int[k][i], mean_ghi, local_hours, and pv_surplus_w."""
        return build_horizon_inputs(
            config,
            observer,
            telemetry,
            forecast_steps,
            q_int_now,
            q_int_burst_now=q_int_burst_now,
            local_tz_name=local_tz_name,
            gain_watts_now=gain_watts_now,
            gain_profiles=gain_profiles,
            q_int_rad_now=q_int_rad_now,
            out_q_int_rad_h=out_q_int_rad_h,
        )

    def _candidate_vectors(
        self,
        config: SystemConfig,
        eligible: list[bool],
        fallback_vec: list[bool],
        eff_ctrl_safe_w: float = 0.0,
        require_safe_always: bool = False,
        pad_priorities: list[float] | None = None,
    ) -> list[list[bool]]:
        return generate_candidate_vectors(
            config,
            eligible,
            fallback_vec,
            eff_ctrl_safe_w=eff_ctrl_safe_w,
            require_safe_always=require_safe_always,
            pad_priorities=pad_priorities,
        )

    def decide(
        self,
        config: SystemConfig,
        observer: CoupledThermalObserver,
        telemetry: TelemetrySnapshot,
        forecast_steps: list[ForecastStep],
        current_valves: dict[str, bool],
        last_change_ts: dict[str, float],
        now_ts: float,
        season_mode: str = "auto",
        hp_write_history: list[float] | None = None,
        q_int_now: dict[str, float] | None = None,
        q_int_burst_now: dict[str, float] | None = None,
        schedule_enabled: bool = False,
        local_tz_name: str | None = None,
        cycle_trim_active: bool = False,
        cycle_trim_offset_k: float | None = None,
        comp_stopped_ts: float | None = None,
        zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
        adaptive_cold_setback: bool = True,
        zone_eco_cool: dict[str, float] | None = None,
        zone_presets: dict[str, str] | None = None,
        mid_cycle_closed_ts: dict[str, float] | None = None,
        prev_required_water_temp_c: float | None = None,
        tick_dt_s: float = 300.0,
        gain_watts_now: dict[str, float] | None = None,
        gain_profiles: dict[str, GainPersistenceProfile] | None = None,
        duty_learner: DutyCycleLearner | None = None,
        q_int_rad_now: dict[str, float] | None = None,
        probe_actions: dict[str, ZoneProbeAction] | None = None,
        hp_curve_control_enabled: bool = False,
    ) -> ControlDecision:
        t_start = time.perf_counter()
        n = len(config.zones)
        resolved = self.resolve_season_mode(
            season_mode,
            telemetry,
            supports_cooling=config.tuning.heat_source_profile.supports_cooling,
        )
        if resolved == "off" and probe_actions and any(
            a.force_valve and not a.piggyback_only for a in probe_actions.values()
        ):
            resolved = "heating"
        q_int_map = q_int_now or {}

        if n == 0 or resolved == "off":
            open_unctrl_w = sum(
                u.hydraulic_weight
                for u in config.uncontrolled_zones
                if telemetry.uncontrolled_valve_open.get(u.id, False)
            )
            return ControlDecision(
                season_mode=resolved,
                recommended_valves={z.id: False for z in config.zones},
                dew_point_locked={z.id: False for z in config.zones},
                predicted_6h_peak_c={z.id: observer.t_air[i] for i, z in enumerate(config.zones)},
                active_flow_fraction=0.0,
                reason="season_off",
                solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
                coast_6h_peak_c={z.id: observer.t_air[i] for i, z in enumerate(config.zones)},
                zone_reasons={
                    z.id: ("hvac_off" if z.hvac_mode != "heat" else "season_off")
                    for z in config.zones
                },
                thermal_demand=False,
                min_safe_flow_active=False,
                open_controlled_weight=0.0,
                open_uncontrolled_weight=round(open_unctrl_w, 3),
            )

        q_int_rad_h: list[list[float]] = []
        t_out_h, q_sol_h, q_int_h, mean_ghi, step_local_hours, pv_surplus_h = (
            self._build_horizon_inputs(
                config,
                observer,
                telemetry,
                forecast_steps,
                q_int_map,
                q_int_burst_now=q_int_burst_now,
                local_tz_name=local_tz_name,
                gain_watts_now=gain_watts_now,
                gain_profiles=gain_profiles,
                q_int_rad_now=q_int_rad_now,
                out_q_int_rad_h=q_int_rad_h,
            )
        )

        if resolved == "cooling":
            pv_surplus_0 = (
                pv_surplus_h[0]
                if pv_surplus_h
                else _compute_pv_surplus_now(telemetry, config.tuning)
            )
            return self._decide_cooling(
                config,
                observer,
                telemetry,
                q_sol_h,
                current_valves,
                last_change_ts,
                now_ts,
                t_start,
                zone_eco_cool=zone_eco_cool,
                zone_presets=zone_presets,
                pv_surplus_w=pv_surplus_0,
            )

        return self._decide_heating(
            config,
            observer,
            telemetry,
            t_out_h,
            q_sol_h,
            q_int_h,
            mean_ghi,
            step_local_hours,
            pv_surplus_h,
            schedule_enabled,
            current_valves,
            last_change_ts,
            now_ts,
            hp_write_history or [],
            t_start,
            cycle_trim_active=cycle_trim_active,
            cycle_trim_offset_k=cycle_trim_offset_k,
            comp_stopped_ts=comp_stopped_ts,
            zone_schedule_h=zone_schedule_h,
            adaptive_cold_setback=adaptive_cold_setback,
            mid_cycle_closed_ts=mid_cycle_closed_ts,
            prev_required_water_temp_c=prev_required_water_temp_c,
            tick_dt_s=tick_dt_s,
            duty_learner=duty_learner,
            q_int_rad_h=q_int_rad_h,
            probe_actions=probe_actions,
            hp_curve_control_enabled=hp_curve_control_enabled,
        )

    def _decide_cooling(
        self,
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
        mid_cycle_closed_ts: dict[str, float] | None = None,
        pv_surplus_w: float = 0.0,
    ) -> ControlDecision:
        return decide_cooling(
            config,
            observer,
            telemetry,
            q_sol_h,
            current_valves,
            last_change_ts,
            now_ts,
            t_start,
            zone_eco_cool=zone_eco_cool,
            zone_presets=zone_presets,
            pv_surplus_w=pv_surplus_w,
        )

    def _decide_heating(
        self,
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
        hp_write_history: list[float],
        t_start: float,
        cycle_trim_active: bool = False,
        cycle_trim_offset_k: float | None = None,
        comp_stopped_ts: float | None = None,
        zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
        adaptive_cold_setback: bool = True,
        mid_cycle_closed_ts: dict[str, float] | None = None,
        prev_required_water_temp_c: float | None = None,
        tick_dt_s: float = 300.0,
        gain_watts_now: dict[str, float] | None = None,
        gain_profiles: dict[str, GainPersistenceProfile] | None = None,
        duty_learner: DutyCycleLearner | None = None,
        q_int_rad_h: list[list[float]] | None = None,
        probe_actions: dict[str, ZoneProbeAction] | None = None,
        hp_curve_control_enabled: bool = False,
    ) -> ControlDecision:
        ctx = build_heating_context(
            config,
            observer,
            telemetry,
            t_out_h,
            q_sol_h,
            q_int_h,
            mean_ghi,
            step_local_hours,
            pv_surplus_h,
            schedule_enabled,
            current_valves,
            last_change_ts,
            now_ts,
            zone_schedule_h=zone_schedule_h,
            adaptive_cold_setback=adaptive_cold_setback,
            mid_cycle_closed_ts=mid_cycle_closed_ts,
            duty_learner=duty_learner,
            q_int_rad_h=q_int_rad_h,
            probe_zone_ids=set(probe_actions.keys()) if probe_actions else None,
            hp_curve_control_enabled=hp_curve_control_enabled,
        )
        bounds = build_comfort_bounds(ctx)

        if ctx.is_defrost_now:
            tuning = config.tuning
            pad_prios_0 = [bounds.high_h[0][i] - ctx.cur_ops[i] for i in range(len(config.zones))]
            defrost_vec = [
                bool(
                    ctx.cur_vec[i]
                    and (
                        ctx.eligible[i]
                        or (
                            probe_actions is not None
                            and z.id in probe_actions
                            and probe_actions[z.id].force_valve
                        )
                    )
                )
                for i, z in enumerate(config.zones)
            ]
            defrost_min_w = max(
                ctx.eff_ctrl_safe_w,
                (
                    max(0.0, tuning.min_active_flow_weight - ctx.ao_w - ctx.open_unctrl_w)
                    if tuning.heat_source_profile.is_air_source
                    else 0.0
                ),
            )
            if defrost_min_w > 1e-6:
                defrost_vec = _pad_to_safe_flow(
                    defrost_vec, config, ctx.eligible, defrost_min_w, pad_prios_0
                )
            final_valves = apply_unhealthy_fallback(ctx, defrost_vec)
            coast_peaks, _ = run_coast_rollout(ctx, bounds)
            coast_map = {z.id: coast_peaks[i] for i, z in enumerate(config.zones)}
            zone_reasons: dict[str, str] = {}
            for i, z in enumerate(config.zones):
                if final_valves[z.id]:
                    zone_reasons[z.id] = "defrost_flow_hold"
                elif probe_actions and z.id in probe_actions:
                    act = probe_actions[z.id]
                    zone_reasons[z.id] = (
                        "probe_cool"
                        if (act.phase == "cool" or not act.force_valve)
                        else "probe_heat_waiting_hp"
                    )
                else:
                    zone_reasons[z.id] = "hvac_off" if not ctx.eligible[i] else "at_target"
            open_w = sum(z.hydraulic_weight for z in config.zones if final_valves[z.id])
            total_w = ctx.ao_w + sum(z.hydraulic_weight for z in config.zones) + ctx.total_unctrl_w
            pv_surplus_now_w = pv_surplus_h[0] if pv_surplus_h else 0.0
            pv_peak_w = max(pv_surplus_h) if pv_surplus_h else 0.0
            unhealthy_defrost_zones = [
                z.id
                for i, z in enumerate(config.zones)
                if z.hvac_mode == "heat"
                and i < len(ctx.sensor_unhealthy)
                and ctx.sensor_unhealthy[i]
            ]
            return ControlDecision(
                season_mode="heating",
                recommended_valves=final_valves,
                dew_point_locked={z.id: False for z in config.zones},
                predicted_6h_peak_c=coast_map,
                active_flow_fraction=(ctx.ao_w + open_w + ctx.open_unctrl_w) / max(0.1, total_w),
                recommended_hp_offset_k=None,
                reason="defrost_hold",
                solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
                schedule_phase=classify_schedule_phase(ctx, bounds, final_valves),
                pv_surplus_w=round(pv_surplus_now_w, 1),
                pv_forecast_peak_w=round(pv_peak_w, 1),
                effective_lower_target_c={z.id: round(bounds.low_h[0][i], 2) for i, z in enumerate(config.zones)},
                effective_upper_target_c={z.id: round(bounds.high_h[0][i], 2) for i, z in enumerate(config.zones)},
                required_water_temp_c=prev_required_water_temp_c,
                raw_required_water_temp_c=None,
                hp_control_reason="defrost_active",
                coast_6h_peak_c=coast_map,
                zone_reasons=zone_reasons,
                thermal_demand=any(final_valves.values()) or (ctx.open_unctrl_w > 1e-6),
                min_safe_flow_active=bool(defrost_min_w > 1e-6 and any(final_valves.values())),
                open_controlled_weight=round(open_w, 3),
                open_uncontrolled_weight=round(ctx.open_unctrl_w, 3),
                modulation_regime=ctx.modulation_regime,
                mod_regime_frac=round(ctx.mod_regime_frac, 3),
                effective_min_hp_power_w=round(ctx.eff_min_hp_power_w, 1),
                thermal_cost_factor_now=round(ctx.thermal_cost_h[0], 3) if ctx.thermal_cost_h else 1.0,
                fallback_active=bool(unhealthy_defrost_zones),
                fallback_reason="sensor_unavailable" if unhealthy_defrost_zones else "ok",
                fallback_zones=unhealthy_defrost_zones,
            )

        pad_prios_0 = [bounds.high_h[0][i] - ctx.cur_ops[i] for i in range(len(config.zones))]
        cands = self._candidate_vectors(
            config,
            ctx.eligible,
            ctx.cur_vec,
            eff_ctrl_safe_w=ctx.eff_ctrl_safe_w,
            require_safe_always=ctx.force_safe_always,
            pad_priorities=pad_prios_0,
        )
        rollout = evaluate_candidates(ctx, bounds, cands)

        coast_peaks = rollout.coast_peaks
        coast_overheats = rollout.coast_overheats
        if coast_peaks is None:
            coast_peaks, coast_overheats = run_coast_rollout(ctx, bounds)

        final_valves = apply_unhealthy_fallback(ctx, rollout.best_vec)
        coast_map = {
            z.id: coast_peaks[i] for i, z in enumerate(config.zones)
        }
        coast_oh = coast_overheats if coast_overheats is not None else rollout.best_overheats
        zone_reasons = classify_zone_reasons(
            ctx,
            bounds,
            final_valves,
            coast_map,
            coast_oh,
            gain_dwell_bypass=rollout.gain_dwell_bypass,
        )

        unhealthy_heat_zones = [
            z.id
            for i, z in enumerate(config.zones)
            if z.hvac_mode == "heat"
            and i < len(ctx.sensor_unhealthy)
            and ctx.sensor_unhealthy[i]
        ]
        if (
            unhealthy_heat_zones
            and ctx.eff_ctrl_safe_w > 1e-6
            and (ctx.force_safe_always or any(final_valves.values()))
        ):
            cur_open_vec = [final_valves[z.id] for z in config.zones]
            # Prefer healthy eligible zones first for safe-flow padding
            padded = _pad_to_safe_flow(
                cur_open_vec, config, ctx.eligible, ctx.eff_ctrl_safe_w, pad_prios_0
            )
            padded_w = sum(
                z.hydraulic_weight for i, z in enumerate(config.zones) if padded[i]
            )
            if padded_w + 1e-6 < ctx.eff_ctrl_safe_w:
                all_heat_elig = [
                    z.hvac_mode == "heat" and (not probe_actions or z.id not in probe_actions)
                    for z in config.zones
                ]
                padded = _pad_to_safe_flow(
                    padded, config, all_heat_elig, ctx.eff_ctrl_safe_w, pad_prios_0
                )
            for i, z in enumerate(config.zones):
                if padded[i] and not final_valves[z.id]:
                    final_valves[z.id] = True
                    zone_reasons[z.id] = "min_safe_flow_hold"

        if probe_actions:
            other_demand_w = (
                sum(
                    z.hydraulic_weight
                    for z in config.zones
                    if z.id not in probe_actions
                    and z.hvac_mode == "heat"
                    and final_valves.get(z.id, False)
                    and zone_reasons.get(z.id) != "min_safe_flow_hold"
                )
                + ctx.open_unctrl_w
            )
            for zid, action in probe_actions.items():
                if zid not in final_valves:
                    continue
                if action.phase == "cool" or not action.force_valve:
                    final_valves[zid] = False
                    zone_reasons[zid] = "probe_cool"
                elif action.piggyback_only:
                    if other_demand_w > 1e-6:
                        final_valves[zid] = True
                        zone_reasons[zid] = "probe_heat_piggyback"
                    else:
                        final_valves[zid] = False
                        zone_reasons[zid] = "probe_heat_waiting_hp"
                else:
                    final_valves[zid] = True
                    zone_reasons[zid] = "probe_heat"

            if (
                any(zone_reasons.get(z.id) == "probe_heat" for z in config.zones)
                and ctx.eff_ctrl_safe_w > 1e-6
            ):
                pad_prios = [
                    bounds.high_h[0][i] - ctx.cur_ops[i]
                    for i in range(len(config.zones))
                ]
                padded = _pad_to_safe_flow(
                    [final_valves[z.id] for z in config.zones],
                    config,
                    ctx.eligible,
                    ctx.eff_ctrl_safe_w,
                    pad_prios,
                )
                for i, z in enumerate(config.zones):
                    if padded[i] and not final_valves[z.id]:
                        final_valves[z.id] = True
                        zone_reasons[z.id] = "min_safe_flow_hold"

        open_w = sum(z.hydraulic_weight for z in config.zones if final_valves[z.id])
        total_w = ctx.ao_w + sum(z.hydraulic_weight for z in config.zones) + ctx.total_unctrl_w
        demand_open_valves = {
            z.id: bool(
                final_valves[z.id]
                and zone_reasons.get(z.id) not in ("min_safe_flow_hold", "probe_heat_piggyback")
            )
            for z in config.zones
        }
        demand_open_w = sum(
            z.hydraulic_weight
            for z in config.zones
            if z.hvac_mode == "heat" and demand_open_valves[z.id]
        )
        min_safe_flow_active = any(r == "min_safe_flow_hold" for r in zone_reasons.values())
        thermal_demand = (demand_open_w > 1e-6) or (ctx.open_unctrl_w > 1e-6)

        raw_req_water_temp = compute_required_water_temp(
            config,
            observer,
            t_out_h,
            q_sol_h,
            q_int_h,
            bounds.low_h,
            bounds.high_h,
            ctx.cur_ops,
            final_valves=demand_open_valves,
            schedule_enabled=schedule_enabled,
            phase_h=bounds.phase_h,
            hrs_to_ev_h=bounds.hrs_to_ev_h,
            pv_cov_h=bounds.pv_cov_h,
            sync_ramp_h=bounds.sync_ramp_h,
            eff_setback_h=bounds.eff_setback_h,
            is_eco_hold_h=bounds.is_eco_hold_h,
            comfort_h=bounds.comfort_h,
            use_zone_sched=ctx.use_zone_sched,
            open_uncontrolled_w=ctx.open_unctrl_w,
            telemetry=telemetry,
            zone_schedule_h=ctx.zone_schedule_h,
            is_ramp_h=bounds.is_ramp_h,
        )
        if raw_req_water_temp is not None and prev_required_water_temp_c is not None:
            alpha = 1.0 - math.exp(-clamp(tick_dt_s, 10.0, 3600.0) / 1500.0)
            req_water_temp = round(
                prev_required_water_temp_c
                + alpha * (raw_req_water_temp - prev_required_water_temp_c),
                2,
            )
        else:
            req_water_temp = raw_req_water_temp

        # Two-layer bounded Heat Pump Curve control + fixed-speed cycle-fatigue shaper
        hp_ctrl: HpControlResult = compute_hp_offset_control(
            config,
            telemetry,
            rollout.best_peaks,
            bounds.low_h[0],
            bounds.high_h[0],
            now_ts,
            hp_write_history,
            pv_cov_0=bounds.pv_cov_h[0],
            all_open_valves=final_valves,
            demand_open_valves=demand_open_valves,
            cur_ops=ctx.cur_ops,
            required_water_temp_c=req_water_temp,
            demand_open_w=demand_open_w,
            is_heating_now=ctx.is_heating_now,
            cycle_trim_active=cycle_trim_active,
            cycle_trim_offset_k=cycle_trim_offset_k,
            comp_stopped_ts=comp_stopped_ts,
            open_uncontrolled_w=ctx.open_unctrl_w,
            price_precharge_0=bool(bounds.price_precharge_h and bounds.price_precharge_h[0]),
            price_factor_0=ctx.price_factor_h[0] if ctx.price_factor_h else 1.0,
            price_tier=ctx.price_tier,
            thermal_cost_factor_0=ctx.thermal_cost_h[0] if ctx.thermal_cost_h else 1.0,
            mod_regime_frac=ctx.mod_regime_frac,
            in_defrost_band=ctx.in_defrost_band,
            has_price_variation=ctx.has_price_variation,
        )

        schedule_phase = classify_schedule_phase(ctx, bounds, final_valves)
        eff_low = {z.id: round(bounds.low_h[0][i], 2) for i, z in enumerate(config.zones)}
        eff_high = {z.id: round(bounds.high_h[0][i], 2) for i, z in enumerate(config.zones)}
        pv_surplus_now_w = pv_surplus_h[0] if pv_surplus_h else 0.0
        pv_peak_w = max(pv_surplus_h) if pv_surplus_h else 0.0

        predicted_trajectory_c = (
            {
                z.id: [round(step[i], 2) for step in rollout.best_trajectory]
                for i, z in enumerate(config.zones)
            }
            if rollout.best_trajectory is not None
            else {}
        )
        reason = "cold_cloudy_battery" if ctx.is_cold_cloudy else "mpc_horizon"
        return ControlDecision(
            season_mode="heating",
            recommended_valves=final_valves,
            dew_point_locked={z.id: False for z in config.zones},
            predicted_6h_peak_c={z.id: rollout.best_peaks[i] for i, z in enumerate(config.zones)},
            active_flow_fraction=(ctx.ao_w + open_w + ctx.open_unctrl_w) / max(0.1, total_w),
            recommended_hp_offset_k=hp_ctrl.recommended_offset_k,
            recommended_target_temp_c=hp_ctrl.recommended_target_temp_c,
            reason=reason,
            solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
            schedule_phase=schedule_phase,
            pv_surplus_w=round(pv_surplus_now_w, 1),
            pv_forecast_peak_w=round(pv_peak_w, 1),
            effective_lower_target_c=eff_low,
            effective_upper_target_c=eff_high,
            required_water_temp_c=req_water_temp,
            raw_required_water_temp_c=raw_req_water_temp,
            cycle_trim_active=hp_ctrl.cycle_trim_active,
            cycle_trim_offset_k=hp_ctrl.cycle_trim_offset_k,
            hp_control_reason=hp_ctrl.reason,
            hp_base_offset_k=hp_ctrl.base_offset_k,
            hp_pulse_offset_k=hp_ctrl.pulse_offset_k,
            post_dhw_bonus_active=(ctx.post_dhw_frac > 0.0),
            coast_6h_peak_c=coast_map,
            zone_reasons=zone_reasons,
            thermal_demand=thermal_demand,
            min_safe_flow_active=min_safe_flow_active,
            open_controlled_weight=round(open_w, 3),
            open_uncontrolled_weight=round(ctx.open_unctrl_w, 3),
            price_tier=ctx.price_tier,
            price_factor_now=round(ctx.price_factor_h[0], 3) if ctx.price_factor_h else 1.0,
            price_current=ctx.price_current,
            price_horizon_mean=ctx.price_horizon_mean,
            price_source=ctx.price_source,
            price_forecast_slots=ctx.price_forecast_slots,
            modulation_regime=ctx.modulation_regime,
            mod_regime_frac=round(ctx.mod_regime_frac, 3),
            effective_min_hp_power_w=round(ctx.eff_min_hp_power_w, 1),
            thermal_cost_factor_now=round(ctx.thermal_cost_h[0], 3) if ctx.thermal_cost_h else 1.0,
            fallback_active=bool(unhealthy_heat_zones),
            fallback_reason="sensor_unavailable" if unhealthy_heat_zones else "ok",
            fallback_zones=unhealthy_heat_zones,
            predicted_trajectory_c=predicted_trajectory_c,
            trajectory_step_minutes=config.tuning.step_minutes,
        )


