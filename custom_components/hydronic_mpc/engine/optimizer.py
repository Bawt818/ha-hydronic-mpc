"""Centralized horizon MPC optimizer for heating & passive brine cooling."""
from __future__ import annotations

import math
import time

from .comfort import clamp, is_dew_point_safe, operative_temperature
from .models import (
    ControlDecision,
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
)
from .observer import CoupledThermalObserver
from .solar import compute_zone_solar_watts, solar_position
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
    ) -> tuple[list[float], list[list[float]], list[list[float]], float]:
        """Precompute T_out[k], q_sol[k][i], q_int[k][i], and mean_ghi."""
        n = len(config.zones)
        step_min = max(10, config.tuning.step_minutes)
        n_steps = max(2, int((config.tuning.horizon_hours * 60) // step_min))
        dt_s = step_min * 60.0

        cur_el, _ = solar_position(telemetry.timestamp_utc, config.latitude, config.longitude)
        t_out_h: list[float] = []
        q_sol_h: list[list[float]] = []
        q_int_h: list[list[float]] = []
        ghi_vals: list[float] = []

        q_int_vec = [float(q_int_now.get(z.id, 0.0)) for z in config.zones]

        for k in range(n_steps):
            step_ts_epoch = telemetry.timestamp_utc.timestamp() + (k + 0.5) * dt_s
            step_dt = telemetry.timestamp_utc.fromtimestamp(
                step_ts_epoch, tz=telemetry.timestamp_utc.tzinfo
            )
            # Match closest forecast step
            t_out = telemetry.outdoor_temp
            cloud = telemetry.cloud_coverage_pct
            cond = telemetry.weather_condition
            if forecast_steps:
                best = min(
                    forecast_steps,
                    key=lambda fs: abs(fs.timestamp_utc.timestamp() - step_ts_epoch),
                )
                t_out = best.outdoor_temp
                cloud = best.cloud_coverage_pct
                cond = best.weather_condition

            q_sol_dict, ghi = compute_zone_solar_watts(
                config,
                step_dt,
                cloud,
                cond,
                telemetry.shutter_closures,
                is_future_forecast=(k > 0),
                current_sun_elevation_deg=cur_el,
                solar_multipliers=observer.solar_mult,
            )
            t_out_h.append(t_out)
            q_sol_h.append([q_sol_dict.get(z.id, 0.0) for z in config.zones])
            ghi_vals.append(ghi)
            # Decay instantaneous internal gains slowly (tau ~ 2h) over horizon
            int_decay = math.exp(-((k + 0.5) * dt_s) / 7200.0)
            q_int_h.append([v * int_decay for v in q_int_vec])

        mean_ghi = sum(ghi_vals) / len(ghi_vals) if ghi_vals else 0.0
        return t_out_h, q_sol_h, q_int_h, mean_ghi

    def _candidate_vectors(
        self, n: int, eligible: list[bool], fallback_vec: list[bool]
    ) -> list[list[bool]]:
        if n == 0:
            return []
        if n <= 7:
            cands: list[list[bool]] = []
            for mask in range(1 << n):
                vec = [bool((mask >> i) & 1) for i in range(n)]
                if all(not vec[i] or eligible[i] for i in range(n)):
                    cands.append(vec)
            # Ensure fallback/filtered vector is included if eligible masking differed
            return cands if cands else [[v and e for v, e in zip(fallback_vec, eligible)]]
        # Fallback for >7 zones: baseline + all eligible + single-bit toggles
        base = [v and e for v, e in zip(fallback_vec, eligible)]
        seen = {tuple(base)}
        cands = [base, [e for e in eligible]]
        seen.add(tuple(cands[1]))
        for i in range(n):
            if not eligible[i]:
                continue
            v = base[:]
            v[i] = not v[i]
            if tuple(v) not in seen:
                seen.add(tuple(v))
                cands.append(v)
        return cands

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
    ) -> ControlDecision:
        t_start = time.perf_counter()
        n = len(config.zones)
        resolved = self.resolve_season_mode(season_mode, telemetry)
        q_int_map = q_int_now or {}

        if n == 0 or resolved == "off":
            return ControlDecision(
                season_mode=resolved,
                recommended_valves={z.id: False for z in config.zones},
                dew_point_locked={z.id: False for z in config.zones},
                predicted_6h_peak_c={z.id: observer.t_air[i] for i, z in enumerate(config.zones)},
                active_flow_fraction=0.0,
                reason="season_off",
                solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        t_out_h, q_sol_h, q_int_h, mean_ghi = self._build_horizon_inputs(
            config, observer, telemetry, forecast_steps, q_int_map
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
            )

        return self._decide_heating(
            config,
            observer,
            telemetry,
            t_out_h,
            q_sol_h,
            q_int_h,
            mean_ghi,
            current_valves,
            last_change_ts,
            now_ts,
            luxtronik_write_history or [],
            t_start,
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
    ) -> ControlDecision:
        tuning = config.tuning
        dwell_s = tuning.min_dwell_minutes * 60.0
        rec: dict[str, bool] = {}
        dp_locked: dict[str, bool] = {}
        peak_6h: dict[str, float] = {}
        k_3h = min(len(q_sol_h), max(1, 180 // max(10, tuning.step_minutes)))

        for i, z in enumerate(config.zones):
            t_air = observer.t_air[i]
            rh = telemetry.zone_humidities.get(z.id)
            if tuning.dew_point_guard_enabled:
                safe, _ = is_dew_point_safe(
                    t_air, rh, telemetry.flow_in_temp, margin_c=tuning.dew_point_margin_c
                )
            else:
                safe = True
            dp_locked[z.id] = not safe
            peak_6h[z.id] = t_air

            if z.hvac_mode != "cool" or not safe:
                rec[z.id] = False
                continue

            cur = bool(current_valves.get(z.id, False))
            mean_3h_sol_kw = (
                sum(q_sol_h[k][i] for k in range(k_3h)) / max(1, k_3h)
            ) / 1000.0
            # Positive cooling_priority_offset_c triggers upstairs zones earlier
            t_eff = (
                t_air
                + tuning.cool_solar_lead_c_per_kw * mean_3h_sol_kw
                + z.cooling_priority_offset_c
            )

            desired = cur
            if t_eff >= z.target_cool_c:
                desired = True
            elif t_eff <= z.target_cool_c - 0.30:
                desired = False

            last_ts = last_change_ts.get(z.id, 0.0)
            if desired != cur and (now_ts - last_ts) < dwell_s:
                desired = cur
            rec[z.id] = desired

        open_w = sum(z.hydraulic_weight for z in config.zones if rec.get(z.id, False))
        total_w = tuning.always_on_weight + sum(z.hydraulic_weight for z in config.zones)
        return ControlDecision(
            season_mode="cooling",
            recommended_valves=rec,
            dew_point_locked=dp_locked,
            predicted_6h_peak_c=peak_6h,
            active_flow_fraction=(tuning.always_on_weight + open_w) / max(0.1, total_w),
            reason="passive_cooling",
            solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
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
        current_valves: dict[str, bool],
        last_change_ts: dict[str, float],
        now_ts: float,
        luxtronik_write_history: list[float],
        t_start: float,
    ) -> ControlDecision:
        n = len(config.zones)
        tuning = config.tuning
        step_s = max(10, tuning.step_minutes) * 60.0
        n_steps = len(t_out_h)
        steps_6h = min(n_steps, max(1, 360 // max(10, tuning.step_minutes)))
        dwell_s = tuning.min_dwell_minutes * 60.0
        commit_steps = max(1, int(round(60.0 / max(10, tuning.step_minutes))))

        u_scales = [observer.u_out_scale.get(z.id, 1.0) for z in config.zones]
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
        cur_ops = [
            operative_temperature(
                observer.t_air[i],
                observer.t_slab[i],
                z.operative_alpha,
                rhs[i],
                tuning.rh_comfort_coeff,
            )
            for i, z in enumerate(config.zones)
        ]

        is_cold_cloudy = (
            telemetry.outdoor_temp < tuning.cold_outdoor_thresh_c
            and mean_ghi < tuning.low_solar_thresh_wm2
        )
        is_heating_now = telemetry.compressor_on and telemetry.hp_status.lower() == "heating"
        max_ctrl_w = sum(z.hydraulic_weight for z in config.zones) or 1.0
        total_house_w = tuning.always_on_weight + max_ctrl_w
        u_ctrl_eff = [z.u_out_wk * u_scales[i] for i, z in enumerate(config.zones)]
        u_ctrl_sum = sum(u_ctrl_eff)
        u_always = u_ctrl_sum * (tuning.always_on_weight / max(1.0, max_ctrl_w))
        t_curve_ref = max(
            21.5,
            max((z.target_heat_c for z in config.zones if z.hvac_mode == "heat"), default=21.5),
        )
        cur_open_w = sum(z.hydraulic_weight for z, u in zip(config.zones, cur_vec) if u)
        mid_cycle_mature = (
            telemetry.heating_cycle_age_s is None or telemetry.heating_cycle_age_s >= 180.0
        )

        cands = self._candidate_vectors(n, eligible, cur_vec)

        best_cost = float("inf")
        best_vec = [v and e for v, e in zip(cur_vec, eligible)]
        best_peaks = [observer.t_air[i] for i in range(n)]
        best_end_op = [observer.t_air[i] for i in range(n)]

        for cand in cands:
            ta = observer.t_air[:]
            ts = observer.t_slab[:]
            db = observer.d_bias[:]
            any_open = any(cand)

            cost = 0.0
            peaks = [
                operative_temperature(ta[i], ts[i], config.zones[i].operative_alpha, rhs[i], tuning.rh_comfort_coeff)
                for i in range(n)
            ]
            end_op = peaks[:]

            for k in range(n_steps):
                if k < commit_steps:
                    u_k = cand
                else:
                    u_k = [
                        cand[i]
                        and (
                            operative_temperature(
                                ta[i],
                                ts[i],
                                config.zones[i].operative_alpha,
                                rhs[i],
                                tuning.rh_comfort_coeff,
                            )
                            < config.zones[i].target_heat_c + tuning.deadband_c
                        )
                        for i in range(n)
                    ]

                open_w_k = sum(z.hydraulic_weight for z, u in zip(config.zones, u_k) if u)
                q_per_w = max(
                    0.0,
                    ((u_always + u_ctrl_sum) / max(1.0, total_house_w))
                    * (t_curve_ref - t_out_h[k]),
                )
                q_curve = q_per_w * (tuning.always_on_weight + open_w_k)

                deficit_num = 0.0
                for i, z in enumerate(config.zones):
                    if u_k[i]:
                        q_loss_i = max(0.0, u_ctrl_eff[i] * (t_curve_ref - t_out_h[k]))
                        ts_eq_i = t_curve_ref + q_loss_i / max(10.0, z.g_sa_wk)
                        deficit_num += z.hydraulic_weight * (ts_eq_i - ts[i])

                if any(u_k):
                    mean_slab_def = clamp(
                        deficit_num / max(0.1, tuning.always_on_weight + open_w_k),
                        -0.8,
                        2.0,
                    )
                    hp_w_fb = clamp(
                        q_curve + 0.15 * tuning.nominal_hp_power_w * mean_slab_def,
                        0.55 * q_curve,
                        tuning.nominal_hp_power_w,
                    )
                else:
                    hp_w_fb = clamp(q_curve, 0.0, 0.35 * tuning.nominal_hp_power_w)

                if k == 0 and is_heating_now:
                    actual_w = (
                        float(telemetry.hp_heat_output_w)
                        if (telemetry.hp_heat_output_w and telemetry.hp_heat_output_w > 500.0)
                        else tuning.nominal_hp_power_w
                    )
                    hp_w = max(hp_w_fb, 0.40 * actual_w)
                else:
                    hp_w = hp_w_fb

                q_ufh = compute_ufh_power_w(config, u_k, hp_w)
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
                    t_op = operative_temperature(
                        ta[i], ts[i], z.operative_alpha, rhs[i], tuning.rh_comfort_coeff
                    )
                    if k < steps_6h and t_op > peaks[i]:
                        peaks[i] = t_op
                    if k == n_steps - 1:
                        end_op[i] = t_op

                    err = t_op - z.target_heat_c
                    if err > tuning.deadband_c:
                        cost += disc * (zone_weights[i] / total_zone_w) * tuning.overheat_weight * (
                            (err - tuning.deadband_c) ** 2
                        )
                    elif err < -tuning.deadband_c:
                        cost += disc * (zone_weights[i] / total_zone_w) * tuning.underheat_weight * (
                            (-err - tuning.deadband_c) ** 2
                        )

            # Cold & cloudy keep-open bonus for non-overheating zones
            if is_cold_cloudy:
                non_overheat_open_w = sum(
                    z.hydraulic_weight
                    for i, (z, u) in enumerate(zip(config.zones, cand))
                    if u and max(cur_ops[i], peaks[i]) <= z.target_heat_c + 0.20
                )
                cost -= tuning.cold_keep_open_bonus * (non_overheat_open_w / max_ctrl_w)

            # Minimum active flow penalty (prevent 1-2 loop solo short-cycling)
            open_ctrl_w = sum(z.hydraulic_weight for z, u in zip(config.zones, cand) if u)
            if any_open and open_ctrl_w < tuning.min_active_flow_weight:
                deficit_ratio = (
                    tuning.min_active_flow_weight - open_ctrl_w
                ) / max(0.1, tuning.min_active_flow_weight)
                cost += tuning.min_flow_penalty * deficit_ratio

            # Dwell time & mid-cycle stability penalties
            for i, z in enumerate(config.zones):
                if cand[i] != cur_vec[i]:
                    cost += tuning.switch_penalty
                    if (now_ts - last_change_ts.get(z.id, 0.0)) < dwell_s:
                        cost += 0.35
                    if is_heating_now and cur_vec[i] and not cand[i]:
                        if max(cur_ops[i], peaks[i]) < z.target_heat_c + tuning.hard_overheat_c:
                            cost += tuning.mid_cycle_close_penalty
                    if is_heating_now and mid_cycle_mature and (not cur_vec[i]) and cand[i]:
                        if (
                            cur_ops[i] > z.target_heat_c - 0.50
                            and cur_open_w >= tuning.min_active_flow_weight
                        ):
                            cost += tuning.mid_cycle_open_penalty

            if cost < best_cost:
                best_cost = cost
                best_vec = cand
                best_peaks = peaks
                best_end_op = end_op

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

        open_w = sum(z.hydraulic_weight for z in config.zones if final_valves[z.id])
        total_w = tuning.always_on_weight + sum(z.hydraulic_weight for z in config.zones)

        # Optional bounded Luxtronik heating-curve nudge (max N writes / 24h)
        rec_offset = self._compute_luxtronik_nudge(
            config,
            telemetry,
            best_peaks,
            now_ts,
            luxtronik_write_history,
        )

        reason = "cold_cloudy_battery" if is_cold_cloudy else "mpc_horizon"
        return ControlDecision(
            season_mode="heating",
            recommended_valves=final_valves,
            dew_point_locked={z.id: False for z in config.zones},
            predicted_6h_peak_c={z.id: best_peaks[i] for i, z in enumerate(config.zones)},
            active_flow_fraction=(tuning.always_on_weight + open_w) / max(0.1, total_w),
            recommended_luxtronik_offset_k=rec_offset,
            reason=reason,
            solve_time_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    def _compute_luxtronik_nudge(
        self,
        config: SystemConfig,
        telemetry: TelemetrySnapshot,
        peaks_6h: list[float],
        now_ts: float,
        write_history: list[float],
    ) -> float | None:
        tuning = config.tuning
        recent = [ts for ts in write_history if (now_ts - ts) < 86400.0]
        if len(recent) >= tuning.max_luxtronik_writes_per_day:
            return None
        if recent and (now_ts - max(recent)) < tuning.luxtronik_cooldown_hours * 3600.0:
            return None

        active = [
            (z, peaks_6h[i] - z.target_heat_c)
            for i, z in enumerate(config.zones)
            if z.hvac_mode == "heat"
        ]
        if not active:
            return None

        min_surplus = min(s for _, s in active)
        mean_surplus = sum(z.hydraulic_weight * s for z, s in active) / max(
            0.1, sum(z.hydraulic_weight for z, _ in active)
        )

        target_offset = 0.0
        if min_surplus > 0.45:
            target_offset = -1.5
        elif mean_surplus < -0.40 and not telemetry.compressor_on:
            target_offset = 1.0

        cur_offset = telemetry.luxtronik_offset_k if telemetry.luxtronik_offset_k is not None else 0.0
        if abs(target_offset - cur_offset) >= 1.0:
            return target_offset
        return None
