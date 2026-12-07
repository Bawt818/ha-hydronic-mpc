"""Centralized horizon MPC optimizer facade for heating & passive brine cooling."""
from __future__ import annotations

import time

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
from .mpc.hp_control import compute_curve_offset_nudge, compute_required_return_temp
from .mpc.reasons import (
    apply_unhealthy_fallback,
    classify_schedule_phase,
    classify_zone_reasons,
)
from .mpc.rollout import evaluate_candidates, run_coast_rollout
from .observer import CoupledThermalObserver
from .schedule import ZoneScheduleStep


class HydronicMPCOptimizer:
    """Evaluates valve schedules over an 8h coupled horizon + passive cooling safety."""

    def resolve_season_mode(self, season_mode: str, telemetry: TelemetrySnapshot) -> str:
        mode = (season_mode or "auto").lower()
        if mode in ("heating", "cooling", "off"):
            return mode
        status = telemetry.hp_status.lower()
        if telemetry.cooling_active or status == "cooling":
            return "cooling"
        if status == "heating" or telemetry.outdoor_temp < 16.0:
            return "heating"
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
        luxtronik_write_history: list[float] | None = None,
        q_int_now: dict[str, float] | None = None,
        q_int_burst_now: dict[str, float] | None = None,
        schedule_enabled: bool = False,
        local_tz_name: str | None = None,
        brine_trim_active: bool = False,
        brine_trim_offset_k: float | None = None,
        brine_trim_open_w: float | None = None,
        comp_stopped_ts: float | None = None,
        zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
        adaptive_cold_setback: bool = True,
        zone_eco_cool: dict[str, float] | None = None,
        zone_presets: dict[str, str] | None = None,
    ) -> ControlDecision:
        t_start = time.perf_counter()
        n = len(config.zones)
        resolved = self.resolve_season_mode(season_mode, telemetry)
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

        t_out_h, q_sol_h, q_int_h, mean_ghi, step_local_hours, pv_surplus_h = (
            self._build_horizon_inputs(
                config,
                observer,
                telemetry,
                forecast_steps,
                q_int_map,
                q_int_burst_now=q_int_burst_now,
                local_tz_name=local_tz_name,
            )
        )

        if resolved == "cooling":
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
            luxtronik_write_history or [],
            t_start,
            brine_trim_active=brine_trim_active,
            brine_trim_offset_k=brine_trim_offset_k,
            brine_trim_open_w=brine_trim_open_w,
            comp_stopped_ts=comp_stopped_ts,
            zone_schedule_h=zone_schedule_h,
            adaptive_cold_setback=adaptive_cold_setback,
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
        luxtronik_write_history: list[float],
        t_start: float,
        brine_trim_active: bool = False,
        brine_trim_offset_k: float | None = None,
        brine_trim_open_w: float | None = None,
        comp_stopped_ts: float | None = None,
        zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
        adaptive_cold_setback: bool = True,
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
        )
        bounds = build_comfort_bounds(ctx)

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
        zone_reasons = classify_zone_reasons(ctx, bounds, final_valves, coast_map, coast_oh)

        open_w = sum(z.hydraulic_weight for z in config.zones if final_valves[z.id])
        total_w = ctx.ao_w + sum(z.hydraulic_weight for z in config.zones) + ctx.total_unctrl_w
        demand_open_valves = {
            z.id: bool(final_valves[z.id] and zone_reasons.get(z.id) != "min_safe_flow_hold")
            for z in config.zones
        }
        demand_open_w = sum(
            z.hydraulic_weight
            for z in config.zones
            if z.hvac_mode == "heat" and demand_open_valves[z.id]
        )
        min_safe_flow_active = any(r == "min_safe_flow_hold" for r in zone_reasons.values())
        thermal_demand = (demand_open_w > 1e-6) or (ctx.open_unctrl_w > 1e-6)

        req_return_temp = self._compute_required_return_temp(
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
        )

        # Optional bounded Heat Pump Curve nudge + brine-drop long-cycle trim
        rec_offset, next_trim_active, next_trim_offset = self._compute_luxtronik_nudge(
            config,
            telemetry,
            rollout.best_peaks,
            now_ts,
            luxtronik_write_history,
            schedule_enabled=schedule_enabled,
            phase_0=("day" if (ctx.use_zone_sched or bounds.phase_h[0] == "day") else bounds.phase_h[0]),
            pv_cov_0=bounds.pv_cov_h[0],
            final_valves=demand_open_valves,
            cur_ops=ctx.cur_ops,
            required_return_temp_c=req_return_temp,
            open_w=demand_open_w,
            is_heating_now=ctx.is_heating_now,
            brine_trim_active=brine_trim_active,
            brine_trim_offset_k=brine_trim_offset_k,
            brine_trim_open_w=brine_trim_open_w,
            comp_stopped_ts=comp_stopped_ts,
            open_uncontrolled_w=ctx.open_unctrl_w,
        )

        schedule_phase = classify_schedule_phase(ctx, bounds, final_valves)
        eff_low = {z.id: round(bounds.low_h[0][i], 2) for i, z in enumerate(config.zones)}
        eff_high = {z.id: round(bounds.high_h[0][i], 2) for i, z in enumerate(config.zones)}
        pv_surplus_now_w = pv_surplus_h[0] if pv_surplus_h else 0.0
        pv_peak_w = max(pv_surplus_h) if pv_surplus_h else 0.0

        reason = "cold_cloudy_battery" if ctx.is_cold_cloudy else "mpc_horizon"
        return ControlDecision(
            season_mode="heating",
            recommended_valves=final_valves,
            dew_point_locked={z.id: False for z in config.zones},
            predicted_6h_peak_c={z.id: rollout.best_peaks[i] for i, z in enumerate(config.zones)},
            active_flow_fraction=(ctx.ao_w + open_w + ctx.open_unctrl_w) / max(0.1, total_w),
            recommended_luxtronik_offset_k=rec_offset,
            reason=reason,
            solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
            schedule_phase=schedule_phase,
            pv_surplus_w=round(pv_surplus_now_w, 1),
            pv_forecast_peak_w=round(pv_peak_w, 1),
            effective_lower_target_c=eff_low,
            effective_upper_target_c=eff_high,
            required_return_temp_c=req_return_temp,
            brine_trim_active=next_trim_active,
            brine_trim_offset_k=next_trim_offset,
            post_dhw_bonus_active=(ctx.post_dhw_frac > 0.0),
            coast_6h_peak_c=coast_map,
            zone_reasons=zone_reasons,
            thermal_demand=thermal_demand,
            min_safe_flow_active=min_safe_flow_active,
            open_controlled_weight=round(open_w, 3),
            open_uncontrolled_weight=round(ctx.open_unctrl_w, 3),
        )

    def _compute_required_return_temp(
        self,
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
    ) -> float | None:
        return compute_required_return_temp(
            config,
            observer,
            t_out_h,
            q_sol_h,
            q_int_h,
            low_h,
            high_h,
            cur_ops,
            final_valves=final_valves,
            schedule_enabled=schedule_enabled,
            phase_h=phase_h,
            hrs_to_ev_h=hrs_to_ev_h,
            pv_cov_h=pv_cov_h,
            sync_ramp_h=sync_ramp_h,
            eff_setback_h=eff_setback_h,
            is_eco_hold_h=is_eco_hold_h,
            comfort_h=comfort_h,
            use_zone_sched=use_zone_sched,
            open_uncontrolled_w=open_uncontrolled_w,
        )

    def _compute_luxtronik_nudge(
        self,
        config: SystemConfig,
        telemetry: TelemetrySnapshot,
        peaks_6h: list[float],
        now_ts: float,
        write_history: list[float],
        schedule_enabled: bool = False,
        phase_0: str = "off",
        pv_cov_0: float = 0.0,
        final_valves: dict[str, bool] | None = None,
        cur_ops: list[float] | None = None,
        required_return_temp_c: float | None = None,
        open_w: float = 0.0,
        is_heating_now: bool = False,
        brine_trim_active: bool = False,
        brine_trim_offset_k: float | None = None,
        brine_trim_open_w: float | None = None,
        comp_stopped_ts: float | None = None,
        open_uncontrolled_w: float = 0.0,
    ) -> tuple[float | None, bool, float | None]:
        return compute_curve_offset_nudge(
            config,
            telemetry,
            peaks_6h,
            now_ts,
            write_history,
            schedule_enabled=schedule_enabled,
            phase_0=phase_0,
            pv_cov_0=pv_cov_0,
            final_valves=final_valves,
            cur_ops=cur_ops,
            required_return_temp_c=required_return_temp_c,
            open_w=open_w,
            is_heating_now=is_heating_now,
            brine_trim_active=brine_trim_active,
            brine_trim_offset_k=brine_trim_offset_k,
            brine_trim_open_w=brine_trim_open_w,
            comp_stopped_ts=comp_stopped_ts,
            open_uncontrolled_w=open_uncontrolled_w,
        )
