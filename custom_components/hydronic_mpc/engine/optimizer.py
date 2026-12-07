"""Centralized horizon MPC optimizer for heating & passive brine cooling."""
from __future__ import annotations

import math
import time

from .comfort import (
    clamp,
    envelope_radiant_offset_c,
    operative_temperature,
    zone_window_u_pair,
)
from .models import (
    ControlDecision,
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
)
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
from .observer import CoupledThermalObserver
from .schedule import ZoneScheduleStep
from .thermal import compute_ufh_power_w, step_thermal_model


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
        zone_eco_cool: dict[str, float] | None = None,
        zone_presets: dict[str, str] | None = None,
    ) -> ControlDecision:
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

        eligible = [
            (z.hvac_mode == "heat")
            and ((telemetry.zone_temps.get(z.id) is not None) or (now_ts - last_seen[i] <= 3600.0))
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

        def _zone_t_op(i: int, ta_i: float, ts_i: float, t_win: float, t_wall: float) -> float:
            z_i = config.zones[i]
            win_base_u, win_eff_u = win_u_pairs[i]
            env_off = envelope_radiant_offset_c(
                ta_i,
                t_win,
                t_wall,
                u_ctrl_eff[i],
                z_i.c_slab_mj_k,
                window_eff_u_wk=win_eff_u,
                coeff=tuning.envelope_radiant_coeff,
                window_base_u_wk=win_base_u,
            )
            return operative_temperature(
                ta_i,
                ts_i,
                z_i.operative_alpha,
                rhs[i],
                tuning.rh_comfort_coeff,
                env_offset_c=env_off,
            )

        cur_ops = [
            _zone_t_op(
                i,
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
        is_heating_now = telemetry.compressor_on and telemetry.hp_status.lower() == "heating"
        ao_w = max(0.0, tuning.always_on_weight)
        max_ctrl_w = sum(z.hydraulic_weight for z in config.zones) or 1.0
        total_unctrl_w = sum(u.hydraulic_weight for u in config.uncontrolled_zones)
        open_unctrl_w = sum(
            u.hydraulic_weight
            for u in config.uncontrolled_zones
            if telemetry.uncontrolled_valve_open.get(u.id, False)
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
            telemetry.heating_cycle_age_s is None or telemetry.heating_cycle_age_s >= 300.0
        )

        # Precompute time-of-day comfort bounds & PV coverage per step
        use_zone_sched = zone_schedule_h is not None and len(zone_schedule_h) == n_steps
        pv_cov_h = [
            clamp(pv_surplus_h[k] / max(200.0, tuning.pv_hp_elec_power_w), 0.0, 1.0)
            for k in range(n_steps)
        ]
        if use_zone_sched:
            phase_h = ["schedule"] * n_steps
        elif schedule_enabled:
            phase_h = [
                _schedule_phase(
                    step_local_hours[k],
                    tuning.evening_start_hour,
                    tuning.night_start_hour,
                    tuning.morning_end_hour,
                )
                for k in range(n_steps)
            ]
        else:
            phase_h = ["off"] * n_steps

        t_out_mean = sum(t_out_h) / max(1, len(t_out_h))
        cold_setback_scale = (
            clamp(0.30 + 0.70 * ((t_out_mean + 8.0) / 10.0), 0.30, 1.0)
            if adaptive_cold_setback
            else 1.0
        )
        duty = 0.45 if tuning.brine_cycle_trim_enabled else 0.55
        setback_ramps: list[tuple[float, float]] = []
        for i, z in enumerate(config.zones):
            if z.hvac_mode != "heat":
                continue
            if use_zone_sched:
                s0 = zone_schedule_h[0][i]
                if s0.hrs_to_step_up is None:
                    continue
                ramp_target = s0.next_up_target_c if s0.next_up_target_c is not None else z.target_heat_c
            else:
                if z.night_setback_c <= 0.0:
                    continue
                ramp_target = z.target_heat_c
            e_need_j = (z.c_slab_mj_k + z.c_air_mj_k) * 1e6 * max(0.0, ramp_target - cur_ops[i])
            q_gross_i = tuning.nominal_hp_power_w * (z.hydraulic_weight / max(1.0, total_house_w))
            q_loss_i = u_ctrl_eff[i] * max(0.0, ramp_target - t_out_mean)
            q_net_i = max(200.0, duty * q_gross_i - q_loss_i)
            r_h = clamp(e_need_j / (q_net_i * 3600.0) + 1.0, 3.5, 6.0)
            setback_ramps.append((z.hydraulic_weight, r_h))
        sync_ramp_h = (
            max(setback_ramps, key=lambda item: (item[0], item[1]))[1]
            if setback_ramps
            else 3.5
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
                and zone_schedule_h[k][i].target_c < max(z.target_heat_c, zone_schedule_h[k][i].next_up_target_c or z.target_heat_c) - 0.01
                for k in range(n_steps)
            )
            if use_zone_sched
            else (z.night_setback_c > 0.0)
            for i, z in enumerate(config.zones)
        ]
        hrs_to_ev_h = [
            (tuning.evening_start_hour % 24.0 - step_local_hours[k]) % 24.0
            for k in range(n_steps)
        ]
        hrs_to_night_h = [
            (tuning.night_start_hour % 24.0 - step_local_hours[k]) % 24.0
            for k in range(n_steps)
        ]
        excess_slab_i: list[float] = []
        for i, z in enumerate(config.zones):
            eq_slab_delta = max(
                0.30,
                u_ctrl_eff[i] * max(0.0, cur_ops[i] - t_out_mean) / max(30.0, z.g_sa_wk),
            )
            excess_slab_i.append(
                max(0.0, (observer.t_slab[i] - observer.t_air[i]) - eq_slab_delta)
            )

        saw_comfort = [False] * n
        for k in range(n_steps):
            row_low: list[float] = []
            row_high: list[float] = []
            row_sb: list[float] = []
            row_comfort: list[float] = []
            row_eco_hold: list[bool] = []
            row_ramp: list[bool] = []
            row_down_1h: list[bool] = []
            row_mode_eco: list[bool] = []
            look_end = min(n_steps, k + 1 + steps_6h)
            max_pv_cov_ahead = max((pv_cov_h[m] for m in range(k + 1, look_end)), default=0.0)
            for i, z in enumerate(config.zones):
                if use_zone_sched:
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

                if not schedule_enabled:
                    base_t = row_comfort[-1] if not use_zone_sched else zone_schedule_h[0][i].target_c
                    row_low.append(base_t - tuning.deadband_c)
                    row_high.append(base_t + maint_upper_db)
                    row_sb.append(0.0)
                    row_eco_hold.append(False)
                    row_ramp.append(False)
                    row_down_1h.append(False)
                    row_mode_eco.append(False)
                    continue

                max_sol_ahead = max(
                    (q_sol_h[m][i] for m in range(k + 1, look_end)),
                    default=0.0,
                )
                sol_ref_w = max(500.0, z.u_out_wk * 45.0)
                sol_forgive = max_sol_ahead / sol_ref_w
                pv_forgive = clamp((max_pv_cov_ahead - 0.50) / 0.50, 0.0, 1.0)
                forgive_frac = clamp(max(sol_forgive, pv_forgive), 0.0, 1.0)
                forgive = tuning.solar_morning_forgiveness_c * forgive_frac

                if use_zone_sched:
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
                        else:
                            high_val = sk.target_c + maint_upper_db
                        row_eco_hold.append(False)
                        row_ramp.append(False)
                        row_down_1h.append(down_1h_k)
                        row_mode_eco.append(False)
                    else:
                        raw_sb = max(0.0, comfort_ref - sk.target_c)
                        use_adaptive_i = adaptive_cold_setback and z.adaptive_cold_setback
                        setback_scale = (
                            cold_setback_scale + (1.0 - cold_setback_scale) * forgive_frac
                            if use_adaptive_i
                            else 1.0
                        )
                        eff_sb = raw_sb * setback_scale
                        eco_target = comfort_ref - eff_sb
                        low_val = eco_target - forgive
                        if pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                            high_val = comfort_ref + max(
                                tuning.deadband_c, z.pv_precharge_max_c * pv_cov_h[k]
                            )
                        elif up_ahead_k and pv_cov_h[0] <= 0.25:
                            high_val = comfort_ref
                        elif saw_comfort[i]:
                            # Natural coast-down after a Comfort -> Eco step-down in the horizon:
                            # never penalize Comfort temperatures hours before bedtime for being above Eco.
                            high_val = comfort_ref
                        else:
                            high_val = eco_target + tuning.deadband_c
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
                    else:
                        high_val = z.target_heat_c + maint_upper_db
                    row_eco_hold.append(False)
                    row_ramp.append(False)
                    row_down_1h.append(False)
                    row_mode_eco.append(False)
                else:
                    use_adaptive_i = adaptive_cold_setback and z.adaptive_cold_setback
                    setback_scale = (
                        cold_setback_scale + (1.0 - cold_setback_scale) * forgive_frac
                        if use_adaptive_i
                        else 1.0
                    )
                    eff_sb = z.night_setback_c * setback_scale
                    night_target = z.target_heat_c - eff_sb
                    if phase_h[k] == "evening":
                        saw_comfort[i] = True
                        low_val = z.target_heat_c - tuning.deadband_c
                        high_val = z.target_heat_c + (
                            min(maint_upper_db, 0.08)
                            if hrs_to_night_h[k] <= 1.0
                            else maint_upper_db
                        )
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
                        elif hrs_to_ev_h[k] > sync_ramp_h and pv_cov_h[0] <= 0.25:
                            high_val = night_target + tuning.deadband_c
                        else:
                            high_val = z.target_heat_c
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

        need_ctrl_safe_w = max(0.0, tuning.min_safe_flow_weight - ao_w)
        max_elig_w = sum(
            z.hydraulic_weight for i, z in enumerate(config.zones) if eligible[i]
        )
        eff_ctrl_safe_w = min(need_ctrl_safe_w, max_elig_w)
        force_safe_always = (eff_ctrl_safe_w > 1e-6) and (
            tuning.min_safe_flow_mode == "always" or is_heating_now
        )
        pad_prios_0 = [high_h[0][i] - cur_ops[i] for i in range(n)]
        cands = self._candidate_vectors(
            config,
            eligible,
            cur_vec,
            eff_ctrl_safe_w=eff_ctrl_safe_w,
            require_safe_always=force_safe_always,
            pad_priorities=pad_prios_0,
        )
        has_pv_in_horizon = any(cov > 0.25 for cov in pv_cov_h)

        best_cost = float("inf")
        best_vec = cands[0][:] if cands else [v and e for v, e in zip(cur_vec, eligible)]
        best_peaks = [observer.t_air[i] for i in range(n)]
        best_end_op = [observer.t_air[i] for i in range(n)]
        coast_peaks: list[float] | None = None
        best_overheats = [cur_ops[i] > high_h[0][i] for i in range(n)]
        coast_overheats: list[bool] | None = None

        is_dhw_now = telemetry.compressor_on and telemetry.hp_status.lower() in _DHW_STATUSES
        post_dhw_frac = 0.0
        if (
            tuning.post_dhw_bonus_enabled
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

        for cand in cands:
            ta = observer.t_air[:]
            ts = observer.t_slab[:]
            db = observer.d_bias[:]
            any_open = any(cand)

            cost = 0.0
            peaks = cur_ops[:]
            end_op = cur_ops[:]
            overheats_6h = [cur_ops[i] > high_h[0][i] for i in range(n)]

            for k in range(n_steps):
                t_win_pre = telemetry.outdoor_temp if k == 0 else t_out_h[k - 1]
                t_wall_pre = t_out_wall_0 if k == 0 else t_out_wall_h[k - 1]
                if k < commit_steps:
                    u_k = cand
                elif not schedule_enabled:
                    u_k = [
                        cand[i]
                        and (
                            _zone_t_op(i, ta[i], ts[i], t_win_pre, t_wall_pre)
                            < high_h[k][i]
                        )
                        for i in range(n)
                    ]
                else:
                    u_k = []
                    hrs_to_ev_k = hrs_to_ev_h[k]
                    phase_k = phase_h[k]
                    for i, z in enumerate(config.zones):
                        if not eligible[i]:
                            u_k.append(False)
                            continue
                        t_op_cur = _zone_t_op(i, ta[i], ts[i], t_win_pre, t_wall_pre)
                        if use_zone_sched:
                            sk = zone_schedule_h[k][i]
                            if sk.mode == "eco" and not is_ramp_h[k][i] and pv_cov_h[k] <= 0.25:
                                u_k.append(t_op_cur < low_h[k][i] + 0.08)
                            elif sk.mode == "eco" and is_ramp_h[k][i]:
                                u_k.append(
                                    (t_op_cur < low_h[k][i])
                                    or (t_op_cur < comfort_h[k][i])
                                )
                            elif pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                                u_k.append(
                                    (t_op_cur < low_h[k][i])
                                    or (cand[i] and t_op_cur < high_h[k][i])
                                )
                            else:
                                u_k.append(t_op_cur < comfort_h[k][i])
                        elif phase_k == "night":
                            u_k.append(t_op_cur < low_h[k][i] + 0.08)
                        elif phase_k == "day":
                            u_k.append(
                                (t_op_cur < low_h[k][i])
                                or (hrs_to_ev_k <= sync_ramp_h and t_op_cur < z.target_heat_c)
                                or (
                                    cand[i]
                                    and pv_cov_h[k] > 0.25
                                    and z.pv_precharge_max_c > 0.0
                                    and t_op_cur < high_h[k][i]
                                )
                            )
                        else:  # "evening"
                            u_k.append(t_op_cur < comfort_h[k][i])

                if k >= commit_steps and eff_ctrl_safe_w > 1e-6 and (
                    tuning.min_safe_flow_mode == "always" or any(u_k)
                ):
                    prios_k = [
                        high_h[k][i] - _zone_t_op(i, ta[i], ts[i], t_win_pre, t_wall_pre)
                        for i in range(n)
                    ]
                    u_k = _pad_to_safe_flow(u_k, config, eligible, eff_ctrl_safe_w, prios_k)

                open_w_k = sum(z.hydraulic_weight for z, u in zip(config.zones, u_k) if u)
                cand_total_w = ao_w + open_w_k + open_unctrl_w
                q_per_w = max(
                    0.0,
                    ((u_always + u_ctrl_sum) / max(1.0, total_house_w))
                    * (t_curve_ref - t_out_h[k]),
                )
                active_per_w = 0.0
                if k == 0 and is_heating_now:
                    actual_w = (
                        float(telemetry.hp_heat_output_w)
                        if (telemetry.hp_heat_output_w and telemetry.hp_heat_output_w > 500.0)
                        else tuning.nominal_hp_power_w
                    )
                    cur_total_w = ao_w + cur_open_w + open_unctrl_w
                    eff_denom = max(cur_total_w, cand_total_w)
                    active_per_w = (0.40 * actual_w / eff_denom) if eff_denom > 1e-6 else 0.0

                if any(u_k):
                    base_per_w = max(q_per_w, active_per_w)
                    hp_per_w_nom = tuning.nominal_hp_power_w / max(1.0, total_house_w)
                    zone_per_w: list[float] = []
                    ctrl_heat_sum = 0.0
                    for i, z in enumerate(config.zones):
                        if u_k[i]:
                            q_loss_i = max(0.0, u_ctrl_eff[i] * (t_curve_ref - t_out_h[k]))
                            ts_eq_i = t_curve_ref + q_loss_i / max(10.0, z.g_sa_wk)
                            def_i = clamp(ts_eq_i - ts[i], -0.8, 2.0)
                            z_pw = max(0.55 * q_per_w, q_per_w + 0.15 * hp_per_w_nom * def_i)
                            z_pw = max(z_pw, active_per_w)
                            zone_per_w.append(z_pw)
                            ctrl_heat_sum += z.hydraulic_weight * z_pw
                        else:
                            zone_per_w.append(base_per_w)

                    ao_heat = (ao_w + open_unctrl_w) * base_per_w
                    total_raw_heat = ao_heat + ctrl_heat_sum
                    cap_scale = (
                        tuning.nominal_hp_power_w / total_raw_heat
                        if total_raw_heat > tuning.nominal_hp_power_w
                        else 1.0
                    )
                    q_ufh = []
                    for i, z in enumerate(config.zones):
                        own_w_k = z.hydraulic_weight if u_k[i] else 0.0
                        other_flow_k = cand_total_w - own_w_k
                        pass_w_k = z.pass_through_weight if other_flow_k > 1e-6 else 0.0
                        q_ufh.append(
                            (
                                (z.hydraulic_weight * zone_per_w[i] if u_k[i] else 0.0)
                                + pass_w_k * base_per_w
                            )
                            * cap_scale
                        )
                elif cand_total_w <= 1e-6:
                    q_ufh = [0.0] * n
                else:
                    q_curve = q_per_w * cand_total_w
                    hp_w_fb = clamp(q_curve, 0.0, 0.35 * tuning.nominal_hp_power_w)
                    hp_w = max(hp_w_fb, active_per_w * cand_total_w)
                    q_ufh = compute_ufh_power_w(
                        config, u_k, hp_w, open_uncontrolled_weight=open_unctrl_w
                    )
                ta, ts, db = step_thermal_model(
                    config,
                    ta,
                    ts,
                    db,
                    step_s,
                    q_ufh,
                    q_sol_h[k],
                    q_int_h[k],
                    t_out_h[k],
                    u_out_scales=u_scales,
                )

                # Later steps slightly discounted
                disc = 0.94 ** k
                for i, z in enumerate(config.zones):
                    if z.hvac_mode != "heat":
                        continue
                    t_op = _zone_t_op(i, ta[i], ts[i], t_out_h[k], t_out_wall_h[k])
                    if k < steps_6h and t_op > peaks[i]:
                        peaks[i] = t_op
                    if k < steps_6h and t_op > high_h[k][i]:
                        overheats_6h[i] = True
                    if k == n_steps - 1:
                        end_op[i] = t_op

                    if t_op > high_h[k][i]:
                        cost += (
                            disc
                            * (zone_weights[i] / total_zone_w)
                            * tuning.overheat_weight
                            * ((t_op - high_h[k][i]) ** 2)
                        )
                    elif t_op < low_h[k][i]:
                        if use_zone_sched:
                            floor_guard = is_eco_hold_h[k][i] and has_setback_i[i]
                        else:
                            floor_guard = phase_h[k] == "night" and z.night_setback_c > 0.0
                        under_w = (
                            tuning.underheat_weight * 2.5
                            if (schedule_enabled and floor_guard and k < commit_steps + 2)
                            else tuning.underheat_weight
                        )
                        cost += (
                            disc
                            * (zone_weights[i] / total_zone_w)
                            * under_w
                            * ((low_h[k][i] - t_op) ** 2)
                        )

                if schedule_enabled:
                    if has_pv_in_horizon:
                        q_ctrl_k = sum(
                            q_ufh[i]
                            for i, z in enumerate(config.zones)
                            if z.hvac_mode == "heat"
                        )
                        p_frac_k = q_ctrl_k / max(1000.0, tuning.nominal_hp_power_w)
                        elec_price_k = 1.0 - 0.20 * pv_cov_h[k]
                        cost += 0.04 * elec_price_k * p_frac_k
                    if use_zone_sched:
                        open_setback_w_k = sum(
                            z.hydraulic_weight
                            for i, (z, u) in enumerate(zip(config.zones, u_k))
                            if u and is_eco_hold_h[k][i] and has_setback_i[i]
                        )
                        if open_setback_w_k > 0.0:
                            cost += 0.012 * (open_setback_w_k / max_ctrl_w)
                    elif phase_h[k] == "day" and pv_cov_h[k] < 0.25 and hrs_to_ev_h[k] > sync_ramp_h:
                        open_setback_w_k = sum(
                            z.hydraulic_weight
                            for i, (z, u) in enumerate(zip(config.zones, u_k))
                            if u and z.night_setback_c > 0.0
                        )
                        cost += 0.012 * (open_setback_w_k / max_ctrl_w)

            # Cold & cloudy keep-open bonus for non-overheating zones
            if is_cold_cloudy:
                non_overheat_open_w = sum(
                    z.hydraulic_weight
                    for i, (z, u) in enumerate(zip(config.zones, cand))
                    if u
                    and max(cur_ops[i], peaks[i]) <= comfort_h[0][i] + 0.20
                    and (cur_vec[i] or cur_ops[i] < comfort_h[0][i])
                    and (
                        not schedule_enabled
                        or (
                            (not is_mode_eco_h[0][i])
                            and (
                                not has_setback_i[i]
                                or (
                                    (zone_schedule_h[0][i].hrs_to_step_down is None or zone_schedule_h[0][i].hrs_to_step_down > 1.5)
                                    if use_zone_sched
                                    else hrs_to_night_h[0] > 1.5
                                )
                            )
                        )
                        or (is_heating_now and not has_setback_i[i])
                    )
                )
                cost -= tuning.cold_keep_open_bonus * (non_overheat_open_w / max_ctrl_w)

            # Daytime PV self-consumption pre-charge bonus within pre-charge cap
            if schedule_enabled and (use_zone_sched or phase_h[0] == "day") and pv_cov_h[0] > 0.25:
                pv_eligible_open_w = sum(
                    z.hydraulic_weight
                    for i, (z, u) in enumerate(zip(config.zones, cand))
                    if u
                    and z.pv_precharge_max_c > 0.0
                    and max(cur_ops[i], peaks[i]) <= comfort_h[0][i] + z.pv_precharge_max_c
                )
                cost -= (
                    tuning.pv_self_consumption_bonus
                    * pv_cov_h[0]
                    * (pv_eligible_open_w / max_ctrl_w)
                )

            # Post-DHW heating alignment bonus (gentle decay over post-DHW window)
            if post_dhw_frac > 0.0:
                post_dhw_open_w = 0.0
                for i, (z, u) in enumerate(zip(config.zones, cand)):
                    if not u or z.hvac_mode != "heat":
                        continue
                    if max(cur_ops[i], peaks[i]) > high_h[0][i]:
                        continue
                    call_floor_i = (
                        comfort_h[0][i] - tuning.deadband_c
                        if (schedule_enabled and is_ramp_h[0][i])
                        else low_h[0][i]
                    )
                    if schedule_enabled and has_setback_i[i]:
                        if is_down_1h_h[0][i]:
                            continue
                        if is_eco_hold_h[0][i]:
                            if cur_ops[i] > low_h[0][i] + 0.10:
                                continue
                        elif cur_ops[i] > call_floor_i + 0.15:
                            continue
                    elif cur_ops[i] > call_floor_i + 0.15:
                        continue
                    post_dhw_open_w += z.hydraulic_weight
                cost -= tuning.post_dhw_bonus * post_dhw_frac * (post_dhw_open_w / max_ctrl_w)

            # Synchronized pre-heat ramp co-opening bonus: bring ready setback zones in at cycle start
            if (
                schedule_enabled
                and pv_cov_h[0] <= 0.25
                and any(is_ramp_h[0])
                and not (is_heating_now and mid_cycle_mature)
            ):
                ramp_ready_count = sum(
                    1
                    for i, (z, u) in enumerate(zip(config.zones, cand))
                    if u
                    and z.hvac_mode == "heat"
                    and is_ramp_h[0][i]
                    and cur_ops[i] < comfort_h[0][i]
                    and max(cur_ops[i], peaks[i]) <= high_h[0][i]
                )
                cost -= (tuning.switch_penalty + 0.025) * ramp_ready_count

            # Comfort cycle-start co-opening: small/ready comfort zones join an active/calling cycle
            if (
                schedule_enabled
                and not (is_heating_now and mid_cycle_mature)
            ):
                cand_open_w = sum(
                    z.hydraulic_weight for z, u in zip(config.zones, cand) if u
                )
                if (cand_open_w + open_unctrl_w) >= tuning.min_active_flow_weight and any(
                    u and (cur_ops[j] < low_h[0][j] or cur_vec[j])
                    for j, u in enumerate(cand)
                ):
                    ev_ready_count = sum(
                        1
                        for i, (z, u) in enumerate(zip(config.zones, cand))
                        if u
                        and z.hvac_mode == "heat"
                        and (not is_mode_eco_h[0][i])
                        and (not is_down_1h_h[0][i])
                        and cur_ops[i] < comfort_h[0][i]
                        and max(cur_ops[i], peaks[i]) <= high_h[0][i]
                    )
                    cost -= (tuning.switch_penalty + 0.025) * ev_ready_count

            # Night / Eco coast-down: proactively close setback zones comfortably above floor
            if schedule_enabled:
                coast_close_cost = max(0.035, tuning.switch_penalty + 0.015)
                for i, z in enumerate(config.zones):
                    eco_coast_eligible = (
                        (is_eco_hold_h[0][i] and has_setback_i[i])
                        if use_zone_sched
                        else (phase_h[0] == "night" and z.night_setback_c > 0.0)
                    )
                    if (
                        cand[i]
                        and eco_coast_eligible
                        and max(cur_ops[i], peaks[i]) > low_h[0][i] + 0.15
                    ):
                        cost += coast_close_cost

            # Minimum active flow penalty (prevent 1-2 loop solo short-cycling without drafting overheated zones)
            open_ctrl_w = sum(
                z.hydraulic_weight
                for i, (z, u) in enumerate(zip(config.zones, cand))
                if u and cur_ops[i] <= high_h[0][i]
            )
            open_soft_w = open_ctrl_w + open_unctrl_w
            any_open_wants_heat = any(
                cand[i]
                and (
                    cur_ops[i] < low_h[0][i]
                    or (
                        schedule_enabled
                        and is_ramp_h[0][i]
                        and cur_ops[i] < comfort_h[0][i]
                    )
                    or (
                        schedule_enabled
                        and pv_cov_h[0] > 0.25
                        and config.zones[i].pv_precharge_max_c > 0.0
                        and cur_ops[i] < high_h[0][i]
                    )
                    or (is_cold_cloudy and cur_ops[i] < comfort_h[0][i])
                    or (post_dhw_frac > 0.0 and cur_ops[i] < low_h[0][i] + 0.15)
                )
                for i in range(n)
            )
            skip_soft_for_safe_idle = force_safe_always and not any_open_wants_heat
            if (
                any_open
                and not skip_soft_for_safe_idle
                and tuning.min_active_flow_weight > 0.0
                and open_soft_w < tuning.min_active_flow_weight
            ):
                deficit_ratio = (
                    tuning.min_active_flow_weight - open_soft_w
                ) / max(0.1, tuning.min_active_flow_weight)
                cost += tuning.min_flow_penalty * deficit_ratio

            # Dwell time & mid-cycle stability penalties
            for i, z in enumerate(config.zones):
                if cand[i] != cur_vec[i]:
                    cost += tuning.switch_penalty
                    if (now_ts - last_change_ts.get(z.id, 0.0)) < dwell_s:
                        cost += 0.35
                    if is_heating_now and cur_vec[i] and not cand[i]:
                        in_setback_hold = schedule_enabled and has_setback_i[i] and is_eco_hold_h[0][i]
                        night_upper = comfort_h[0][i] - eff_setback_h[0][i] + tuning.deadband_c
                        allow_night_close = in_setback_hold and (
                            cur_ops[i] >= night_upper - 0.10 or peaks[i] >= night_upper
                        )
                        mid_close_ceil = (
                            high_h[0][i]
                            if (schedule_enabled and pv_cov_h[0] > 0.25 and z.pv_precharge_max_c > 0.0)
                            else min(high_h[0][i], comfort_h[0][i])
                        )
                        if (
                            not allow_night_close
                            and cur_ops[i] < mid_close_ceil
                            and peaks[i] <= high_h[0][i]
                        ):
                            cost += tuning.mid_cycle_close_penalty
                    if is_heating_now and mid_cycle_mature and (not cur_vec[i]) and cand[i]:
                        open_thresh = (
                            comfort_h[0][i] - tuning.deadband_c - 0.25
                            if (schedule_enabled and is_ramp_h[0][i])
                            else (
                                low_h[0][i] - 0.20
                                if schedule_enabled
                                else z.target_heat_c - 0.50
                            )
                        )
                        if (
                            cur_ops[i] > open_thresh
                            and (
                                cur_open_w == 0.0
                                or (cur_open_w + open_unctrl_w) >= tuning.min_active_flow_weight
                            )
                        ):
                            cost += tuning.mid_cycle_open_penalty

            if not any_open:
                coast_peaks = peaks[:]
                coast_overheats = overheats_6h[:]
            if cost < best_cost:
                best_cost = cost
                best_vec = cand
                best_peaks = peaks
                best_end_op = end_op
                best_overheats = overheats_6h

        if coast_peaks is None:
            # All-closed was excluded by hard min_safe_flow; run a pure coasting rollout for diagnostics
            ta_c = observer.t_air[:]
            ts_c = observer.t_slab[:]
            db_c = observer.d_bias[:]
            coast_peaks = cur_ops[:]
            coast_overheats = [cur_ops[i] > high_h[0][i] for i in range(n)]
            coast_u = [False] * n
            coast_total_w = ao_w + open_unctrl_w
            for k in range(steps_6h):
                if coast_total_w <= 1e-6:
                    q_ufh_c = [0.0] * n
                else:
                    q_per_w_c = max(
                        0.0,
                        ((u_always + u_ctrl_sum) / max(1.0, total_house_w))
                        * (t_curve_ref - t_out_h[k]),
                    )
                    hp_w_c = clamp(q_per_w_c * coast_total_w, 0.0, 0.35 * tuning.nominal_hp_power_w)
                    q_ufh_c = compute_ufh_power_w(
                        config, coast_u, hp_w_c, open_uncontrolled_weight=open_unctrl_w
                    )
                ta_c, ts_c, db_c = step_thermal_model(
                    config,
                    ta_c,
                    ts_c,
                    db_c,
                    step_s,
                    q_ufh_c,
                    q_sol_h[k],
                    q_int_h[k],
                    t_out_h[k],
                    u_out_scales=u_scales,
                )
                for i, z in enumerate(config.zones):
                    if z.hvac_mode != "heat":
                        continue
                    t_op_c = _zone_t_op(i, ta_c[i], ts_c[i], t_out_h[k], t_out_wall_h[k])
                    if t_op_c > coast_peaks[i]:
                        coast_peaks[i] = t_op_c
                    if t_op_c > high_h[k][i]:
                        coast_overheats[i] = True

        # Hard fallback for unhealthy sensors: close if overheated else hold last
        final_valves: dict[str, bool] = {}
        for i, z in enumerate(config.zones):
            if not eligible[i]:
                if z.hvac_mode != "heat":
                    final_valves[z.id] = False
                elif observer.t_air[i] > z.target_heat_c + tuning.hard_overheat_c:
                    final_valves[z.id] = False
                else:
                    final_valves[z.id] = cur_vec[i]
            else:
                final_valves[z.id] = best_vec[i]

        coast_map = {
            z.id: (coast_peaks if coast_peaks is not None else best_peaks)[i]
            for i, z in enumerate(config.zones)
        }
        coast_oh = coast_overheats if coast_overheats is not None else best_overheats
        open_heat_w = sum(
            z.hydraulic_weight for z in config.zones if z.hvac_mode == "heat" and final_valves[z.id]
        )
        zone_reasons: dict[str, str] = {}
        for i, z in enumerate(config.zones):
            is_open = final_valves[z.id]
            coast_peak_i = coast_map[z.id]
            in_ramp_i = schedule_enabled and is_ramp_h[0][i]
            in_ev_co_i = (
                schedule_enabled
                and (not is_mode_eco_h[0][i])
                and (not is_down_1h_h[0][i])
                and not (is_heating_now and mid_cycle_mature)
            )
            if not eligible[i]:
                if z.hvac_mode != "heat":
                    zone_reasons[z.id] = "hvac_off"
                elif observer.t_air[i] > z.target_heat_c + tuning.hard_overheat_c:
                    zone_reasons[z.id] = "sensor_unhealthy_overheat"
                else:
                    zone_reasons[z.id] = "sensor_unhealthy_hold"
                continue
            held_by_dwell = (
                is_open == cur_vec[i]
                and (now_ts - last_change_ts.get(z.id, 0.0)) < dwell_s
            )
            if is_open:
                rem_heat_w = open_heat_w - z.hydraulic_weight
                needed_for_safe_flow = (
                    eff_ctrl_safe_w > 1e-6
                    and (force_safe_always or rem_heat_w > 1e-6)
                    and (rem_heat_w + 1e-6) < eff_ctrl_safe_w
                )
                mid_close_ceil_i = (
                    high_h[0][i]
                    if (schedule_enabled and pv_cov_h[0] > 0.25 and z.pv_precharge_max_c > 0.0)
                    else min(high_h[0][i], comfort_h[0][i])
                )
                if (
                    schedule_enabled
                    and (use_zone_sched or phase_h[0] == "day")
                    and pv_cov_h[0] > 0.25
                    and z.pv_precharge_max_c > 0.0
                    and cur_ops[i] >= low_h[0][i]
                    and max(cur_ops[i], coast_peak_i) <= high_h[0][i]
                ):
                    zone_reasons[z.id] = "pv_precharge"
                elif (
                    in_ramp_i
                    and has_setback_i[i]
                    and cur_ops[i] >= low_h[0][i]
                    and cur_ops[i] < comfort_h[0][i]
                ):
                    zone_reasons[z.id] = "ramp_co_open"
                elif cur_ops[i] < low_h[0][i] or (
                    in_ev_co_i
                    and cur_ops[i] < comfort_h[0][i]
                    and (open_heat_w + open_unctrl_w) >= tuning.min_active_flow_weight
                ):
                    zone_reasons[z.id] = "heating_demand"
                elif needed_for_safe_flow and (
                    cur_ops[i] >= comfort_h[0][i]
                    or (
                        not (
                            tuning.mid_cycle_close_penalty > 0.0
                            and is_heating_now
                            and cur_vec[i]
                            and cur_ops[i] < mid_close_ceil_i
                            and coast_peak_i <= high_h[0][i]
                        )
                        and not (post_dhw_frac > 0.0 and not is_heating_now and not is_dhw_now)
                        and not (
                            is_cold_cloudy
                            and (cur_vec[i] or cur_ops[i] < comfort_h[0][i])
                            and max(cur_ops[i], coast_peak_i) <= comfort_h[0][i] + 0.20
                        )
                    )
                ):
                    zone_reasons[z.id] = "min_safe_flow_hold"
                elif held_by_dwell and cur_ops[i] >= low_h[0][i] and (
                    not schedule_enabled or cur_ops[i] >= comfort_h[0][i] - tuning.deadband_c
                ):
                    zone_reasons[z.id] = "dwell_hold_open"
                elif (
                    tuning.mid_cycle_close_penalty > 0.0
                    and is_heating_now
                    and cur_vec[i]
                    and cur_ops[i] >= low_h[0][i]
                    and cur_ops[i] < mid_close_ceil_i
                    and coast_peak_i <= high_h[0][i]
                    and (not in_ramp_i or cur_ops[i] >= comfort_h[0][i] - tuning.deadband_c)
                ):
                    zone_reasons[z.id] = "mid_cycle_hold"
                elif post_dhw_frac > 0.0 and not is_heating_now and not is_dhw_now:
                    zone_reasons[z.id] = "post_dhw_align"
                elif (
                    is_cold_cloudy
                    and (cur_vec[i] or cur_ops[i] < comfort_h[0][i])
                    and max(cur_ops[i], coast_peak_i) <= comfort_h[0][i] + 0.20
                ):
                    zone_reasons[z.id] = "cold_keep_open"
                elif needed_for_safe_flow:
                    zone_reasons[z.id] = "min_safe_flow_hold"
                else:
                    zone_reasons[z.id] = "flow_buddy"
            else:
                if held_by_dwell and cur_ops[i] < low_h[0][i]:
                    zone_reasons[z.id] = "dwell_hold_closed"
                elif (
                    not cur_vec[i]
                    and tuning.mid_cycle_open_penalty > 0.0
                    and is_heating_now
                    and mid_cycle_mature
                    and (
                        cur_open_w == 0.0
                        or (cur_open_w + open_unctrl_w) >= tuning.min_active_flow_weight
                    )
                    and cur_ops[i] < comfort_h[0][i]
                ):
                    zone_reasons[z.id] = "mid_cycle_open_blocked"
                elif (
                    cur_ops[i] < low_h[0][i]
                    and open_heat_w == 0.0
                    and (
                        (z.hydraulic_weight + 1e-6) < eff_ctrl_safe_w
                        or (z.hydraulic_weight + open_unctrl_w) < tuning.min_active_flow_weight
                    )
                ):
                    zone_reasons[z.id] = "min_flow_blocked"
                elif coast_oh[i]:
                    zone_reasons[z.id] = "overheat_guard"
                elif (
                    schedule_enabled
                    and (
                        (is_eco_hold_h[0][i] and has_setback_i[i])
                        if use_zone_sched
                        else (phase_h[0] == "night" and z.night_setback_c > 0.0)
                    )
                    and (
                        cur_ops[i] > low_h[0][i]
                        or coast_peak_i > low_h[0][i] + 0.15
                    )
                ):
                    zone_reasons[z.id] = "night_coast_down"
                elif (
                    schedule_enabled
                    and (
                        (is_eco_hold_h[0][i] and has_setback_i[i])
                        if use_zone_sched
                        else (phase_h[0] == "day" and hrs_to_ev_h[0] > sync_ramp_h and pv_cov_h[0] <= 0.25)
                    )
                    and cur_ops[i] < comfort_h[0][i] - tuning.deadband_c
                ):
                    zone_reasons[z.id] = "day_deferral"
                elif cur_ops[i] < low_h[0][i]:
                    zone_reasons[z.id] = (
                        "coast_to_target" if coast_peak_i >= low_h[0][i] else "deferred"
                    )
                else:
                    zone_reasons[z.id] = "at_target"

        open_w = sum(z.hydraulic_weight for z in config.zones if final_valves[z.id])
        total_w = ao_w + sum(z.hydraulic_weight for z in config.zones) + total_unctrl_w
        demand_open_valves = {
            z.id: bool(final_valves[z.id] and zone_reasons.get(z.id) != "min_safe_flow_hold")
            for z in config.zones
        }
        demand_open_w = sum(
            z.hydraulic_weight
            for z in config.zones
            if z.hvac_mode == "heat" and demand_open_valves[z.id]
        )
        min_safe_flow_active = any(
            r == "min_safe_flow_hold" for r in zone_reasons.values()
        )
        thermal_demand = (demand_open_w > 1e-6) or (open_unctrl_w > 1e-6)

        req_return_temp = self._compute_required_return_temp(
            config,
            observer,
            t_out_h,
            q_sol_h,
            q_int_h,
            low_h,
            high_h,
            cur_ops,
            final_valves=demand_open_valves,
            schedule_enabled=schedule_enabled,
            phase_h=phase_h,
            hrs_to_ev_h=hrs_to_ev_h,
            pv_cov_h=pv_cov_h,
            sync_ramp_h=sync_ramp_h,
            eff_setback_h=eff_setback_h,
            is_eco_hold_h=is_eco_hold_h,
            comfort_h=comfort_h,
            use_zone_sched=use_zone_sched,
            open_uncontrolled_w=open_unctrl_w,
        )

        # Optional bounded Heat Pump Curve nudge + brine-drop long-cycle trim
        rec_offset, next_trim_active, next_trim_offset = self._compute_luxtronik_nudge(
            config,
            telemetry,
            best_peaks,
            now_ts,
            luxtronik_write_history,
            schedule_enabled=schedule_enabled,
            phase_0=("day" if (use_zone_sched or phase_h[0] == "day") else phase_h[0]),
            pv_cov_0=pv_cov_h[0],
            final_valves=demand_open_valves,
            cur_ops=cur_ops,
            required_return_temp_c=req_return_temp,
            open_w=demand_open_w,
            is_heating_now=is_heating_now,
            brine_trim_active=brine_trim_active,
            brine_trim_offset_k=brine_trim_offset_k,
            brine_trim_open_w=brine_trim_open_w,
            comp_stopped_ts=comp_stopped_ts,
            open_uncontrolled_w=open_unctrl_w,
        )

        if not schedule_enabled:
            schedule_phase = "off"
        elif use_zone_sched:
            if pv_cov_h[0] > 0.25 and any(
                final_valves.get(z.id, False) and z.pv_precharge_max_c > 0.0
                for z in config.zones
            ):
                schedule_phase = "pv_precharge"
            else:
                heat_idx = [i for i, z in enumerate(config.zones) if z.hvac_mode == "heat"]
                if heat_idx and any(is_ramp_h[0][i] for i in heat_idx):
                    schedule_phase = "ramp"
                elif heat_idx and all(zone_schedule_h[0][i].mode == "comfort" for i in heat_idx):
                    schedule_phase = "comfort"
                elif heat_idx and all(zone_schedule_h[0][i].mode == "eco" for i in heat_idx):
                    schedule_phase = "eco"
                else:
                    schedule_phase = "mixed"
        elif (
            phase_h[0] == "day"
            and pv_cov_h[0] > 0.25
            and any(final_valves.get(z.id, False) and z.pv_precharge_max_c > 0.0 for z in config.zones)
        ):
            schedule_phase = "day_pv_precharge"
        else:
            schedule_phase = phase_h[0]

        eff_low = {z.id: round(low_h[0][i], 2) for i, z in enumerate(config.zones)}
        eff_high = {z.id: round(high_h[0][i], 2) for i, z in enumerate(config.zones)}
        pv_surplus_now_w = pv_surplus_h[0] if pv_surplus_h else 0.0
        pv_peak_w = max(pv_surplus_h) if pv_surplus_h else 0.0

        reason = "cold_cloudy_battery" if is_cold_cloudy else "mpc_horizon"
        return ControlDecision(
            season_mode="heating",
            recommended_valves=final_valves,
            dew_point_locked={z.id: False for z in config.zones},
            predicted_6h_peak_c={z.id: best_peaks[i] for i, z in enumerate(config.zones)},
            active_flow_fraction=(ao_w + open_w + open_unctrl_w) / max(0.1, total_w),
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
            post_dhw_bonus_active=(post_dhw_frac > 0.0),
            coast_6h_peak_c=coast_map,
            zone_reasons=zone_reasons,
            thermal_demand=thermal_demand,
            min_safe_flow_active=min_safe_flow_active,
            open_controlled_weight=round(open_w, 3),
            open_uncontrolled_weight=round(open_unctrl_w, 3),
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
