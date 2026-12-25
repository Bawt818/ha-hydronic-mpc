"""Extended Kalman Filter (3N-state) thermal observer with bounded parameter adaptation."""
from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

from .comfort import (
    envelope_radiant_offset_c,
    is_dew_point_safe,
    operative_temperature,
    radiant_gain_offset_c,
    zone_window_u_pair,
)
from .heat_source import (
    estimate_live_heat_output_w,
    is_defrost_active,
    is_heating_active,
)
from .linalg import eye, mat_add, mat_inv, mat_mul, mat_sub, transpose, zeros
from .models import SystemConfig, TelemetrySnapshot, ZoneEstimate
from .solar import clear_sky_irradiance, cloud_transmittance, solar_position
from .thermal import compute_ufh_power_w, step_thermal_model

_LOGGER = logging.getLogger(__name__)

U_OUT_SCALE_MIN = 0.65
U_OUT_SCALE_MAX = 1.45
SOLAR_MULT_MIN = 0.55
SOLAR_MULT_MAX = 1.45

ADAPT_COMP_COOLDOWN_S = 2700.0
ADAPT_Q_INT_COOLDOWN_S = 2700.0
ADAPT_DBIAS_SPIKE_W = 250.0
ADAPT_HIGH_Q_INT_W = 1000.0
ADAPT_HEAT_SPIKE_COOLDOWN_S = 64800.0
ADAPT_U_OUT_TAU_NIGHT_S = 144000.0
ADAPT_U_OUT_TAU_DAY_S = 288000.0
ADAPT_U_OUT_DEADBAND_W = 20.0
ADAPT_U_OUT_CONSISTENCY_TAU_S = 108000.0  # 30 h (>1 diurnal cycle)
ADAPT_U_OUT_DAMP_MIN = 0.15
ADAPT_SOLAR_TAU_S = 72000.0
ADAPT_SOLAR_REF_W = 600.0
ADAPT_SOLAR_MIN_RAW_W = 200.0
ADAPT_SOLAR_MIN_ELEVATION_DEG = 7.0
ADAPT_SOLAR_MIN_TRANS = 0.55
ADAPT_SOLAR_MAX_CLOUD_PCT = 60.0
ADAPT_SOLAR_DEADBAND_W = 25.0
ADAPT_SOLAR_MAX_SHUTTER_ATTEN = 0.35
ADAPT_DBIAS_BASE_TAU_S = 21600.0
ADAPT_ZONE_UFH_ACTIVE_W = 50.0

HORIZON_TARGETS: dict[str, float] = {
    "30m": 1800.0,
    "1h": 3600.0,
    "2h": 7200.0,
    "4h": 14400.0,
}


class CoupledThermalObserver:
    """Tracks [T_air, T_slab, d_bias] across N coupled zones in pure Python."""

    def __init__(
        self,
        config: SystemConfig,
        initial_temps: dict[str, float | None] | None = None,
    ) -> None:
        self.config = config
        self.n = len(config.zones)
        self.t_air: list[float] = []
        self.t_slab: list[float] = []
        self.d_bias: list[float] = []

        for z in config.zones:
            t0 = 21.0
            if initial_temps and initial_temps.get(z.id) is not None:
                val = initial_temps[z.id]
                if val is not None and math.isfinite(val):
                    t0 = float(val)
            self.t_air.append(t0)
            self.t_slab.append(t0 + 0.3)
            self.d_bias.append(0.0)

        self.P = self._initial_cov()
        self.u_out_scale: dict[str, float] = {z.id: 1.0 for z in config.zones}
        self.solar_mult: dict[str, float] = {z.id: 1.0 for z in config.zones}
        self.rolling_mae_c: float = 0.0
        self.horizon_mae_c: dict[str, float] = {k: 0.0 for k in HORIZON_TARGETS}
        self.zone_horizon_mae_c: dict[str, dict[str, float]] = {
            k: {} for k in HORIZON_TARGETS
        }
        self._ol_history: deque[dict[str, Any]] = deque(maxlen=1000)
        self._last_comp_on: bool = False
        self._last_comp_on_ts: float = -1e9
        self._last_zone_ufh_on: dict[str, bool] = {z.id: False for z in config.zones}
        self._last_zone_ufh_ts: dict[str, float] = {z.id: -1e9 for z in config.zones}
        self._last_seen_temp_ts: dict[str, float] = {}
        self._last_q_int: dict[str, float] = {}
        self._last_q_int_burst_ts: dict[str, float] = {}
        self._last_heat_spike_ts: dict[str, float] = {z.id: -1e9 for z in config.zones}
        self.d_bias_base: dict[str, float] = {z.id: 0.0 for z in config.zones}
        self._u_out_err_ema: dict[str, float] = {z.id: 0.0 for z in config.zones}
        self._u_out_abs_ema: dict[str, float] = {z.id: 0.0 for z in config.zones}
        self.u_out_adapt_status: dict[str, str] = {z.id: "idle" for z in config.zones}
        self.solar_adapt_status: dict[str, str] = {z.id: "idle" for z in config.zones}
        self._initialized_from_sensors: bool = bool(initial_temps)
        self._uninitialized_zone_ids: set[str] = set()
        self.t_out_slow: float | None = None

    def _initial_cov(self) -> list[list[float]]:
        dim = 3 * self.n
        P = zeros(dim, dim)
        for i in range(self.n):
            P[i][i] = 0.25          # T_air var
            P[self.n + i][self.n + i] = 0.15  # T_slab var
            P[2 * self.n + i][2 * self.n + i] = 25000.0  # d_bias var (W^2)
        return P

    def sync_config(self, config: SystemConfig) -> None:
        """Update zone/coupling parameters while preserving matching zone states."""
        old_idx = self.config.zone_index()
        old_ta = self.t_air[:]
        old_ts = self.t_slab[:]
        old_db = self.d_bias[:]
        old_u_scale = dict(self.u_out_scale)
        old_sol_mult = dict(self.solar_mult)
        old_db_base = dict(self.d_bias_base)
        old_u_err_ema = dict(self._u_out_err_ema)
        old_u_abs_ema = dict(self._u_out_abs_ema)
        old_u_status = dict(self.u_out_adapt_status)
        old_sol_status = dict(self.solar_adapt_status)
        old_heat_spike_ts = dict(self._last_heat_spike_ts)

        self.config = config
        self.n = len(config.zones)
        self.t_air = []
        self.t_slab = []
        self.d_bias = []
        self.u_out_scale = {}
        self.solar_mult = {}
        self.d_bias_base = {}
        self._u_out_err_ema = {}
        self._u_out_abs_ema = {}
        self.u_out_adapt_status = {}
        self.solar_adapt_status = {}
        current_ids = {z.id for z in config.zones}
        self._uninitialized_zone_ids.intersection_update(current_ids)
        for z in config.zones:
            if z.id in old_idx:
                oi = old_idx[z.id]
                self.t_air.append(old_ta[oi])
                self.t_slab.append(old_ts[oi])
                self.d_bias.append(old_db[oi])
            else:
                self.t_air.append(21.0)
                self.t_slab.append(21.3)
                self.d_bias.append(0.0)
                self._uninitialized_zone_ids.add(z.id)
            self.u_out_scale[z.id] = old_u_scale.get(z.id, 1.0)
            self.solar_mult[z.id] = old_sol_mult.get(z.id, 1.0)
            self.d_bias_base[z.id] = old_db_base.get(z.id, 0.0)
            self._u_out_err_ema[z.id] = old_u_err_ema.get(z.id, 0.0)
            self._u_out_abs_ema[z.id] = old_u_abs_ema.get(z.id, 0.0)
            self.u_out_adapt_status[z.id] = old_u_status.get(z.id, "idle")
            self.solar_adapt_status[z.id] = old_sol_status.get(z.id, "idle")
            self._last_heat_spike_ts[z.id] = old_heat_spike_ts.get(z.id, -1e9)

        if len(self.P) != 3 * self.n:
            self.P = self._initial_cov()
        new_ids = [z.id for z in config.zones]
        if new_ids != list(old_idx.keys()):
            self._ol_history.clear()
            valid_ids = set(new_ids)
            for h_key in HORIZON_TARGETS:
                existing = self.zone_horizon_mae_c.get(h_key, {})
                self.zone_horizon_mae_c[h_key] = {
                    zid: val for zid, val in existing.items() if zid in valid_ids
                }

    def _build_jacobian(self, dt_s: float) -> list[list[float]]:
        """Build discrete-time Jacobian F (3N x 3N) for covariance propagation."""
        n = self.n
        dim = 3 * n
        F = eye(dim, 1.0)
        if n == 0 or dt_s <= 0.0:
            return F

        # Cap effective Jacobian step to avoid oversized linear approximations
        step_s = min(dt_s, 600.0)
        z_idx = self.config.zone_index()
        u_scales = [self.u_out_scale.get(z.id, 1.0) for z in self.config.zones]

        sum_g = [0.0] * n
        for c in self.config.couplings:
            ia = z_idx.get(c.zone_a)
            ib = z_idx.get(c.zone_b)
            if ia is not None and ib is not None and ia != ib:
                ca = self.config.zones[ia].c_air_mj_k * 1e6
                cb = self.config.zones[ib].c_air_mj_k * 1e6
                F[ia][ib] += step_s * c.conductance_wk / ca
                F[ib][ia] += step_s * c.conductance_wk / cb
                sum_g[ia] += c.conductance_wk
                sum_g[ib] += c.conductance_wk

        decay_pos = math.exp(-step_s / 10800.0)
        decay_neg = math.exp(-step_s / 43200.0)
        for i, z in enumerate(self.config.zones):
            ca = z.c_air_mj_k * 1e6
            cs = z.c_slab_mj_k * 1e6
            u_eff = z.u_out_wk * u_scales[i]

            # dT_air_i / d(...)
            F[i][i] -= step_s * (z.g_sa_wk + u_eff + max(0.0, z.ambient_coupling_wk) + sum_g[i]) / ca
            F[i][n + i] += step_s * z.g_sa_wk / ca
            F[i][2 * n + i] += step_s / ca

            # dT_slab_i / d(...)
            F[n + i][i] += step_s * z.g_sa_wk / cs
            F[n + i][n + i] -= step_s * z.g_sa_wk / cs

            # dd_bias_i / d(d_bias_i)
            F[2 * n + i][2 * n + i] = decay_neg if self.d_bias[i] < 0.0 else decay_pos

        return F

    def _build_process_noise(self, dt_s: float) -> list[list[float]]:
        n = self.n
        dim = 3 * n
        Q = zeros(dim, dim)
        scale = max(0.1, dt_s / 300.0)
        for i in range(n):
            Q[i][i] = 0.002 * scale
            Q[n + i][n + i] = 0.0002 * scale
            Q[2 * n + i][2 * n + i] = 2500.0 * scale
        return Q

    def predict_and_update(
        self,
        dt_s: float,
        telemetry: TelemetrySnapshot,
        q_sol: dict[str, float],
        q_int: dict[str, float],
        q_int_rad: dict[str, float] | None = None,
        *,
        pause_adaptation_zones: set[str] | None = None,
    ) -> list[ZoneEstimate]:
        """Run one EKF predict + measurement update step and return zone estimates."""
        n = self.n
        if n == 0:
            return []

        if not self._initialized_from_sensors:
            any_init = False
            for i, z in enumerate(self.config.zones):
                val = telemetry.zone_temps.get(z.id)
                if val is not None and math.isfinite(val):
                    self.t_air[i] = float(val)
                    self.t_slab[i] = float(val) + 0.25
                    self._uninitialized_zone_ids.discard(z.id)
                    any_init = True
            if any_init:
                self._initialized_from_sensors = True

        if self._uninitialized_zone_ids:
            dim = 3 * n
            for i, z in enumerate(self.config.zones):
                if z.id not in self._uninitialized_zone_ids:
                    continue
                val = telemetry.zone_temps.get(z.id)
                if val is not None and math.isfinite(val):
                    self.t_air[i] = float(val)
                    self.t_slab[i] = float(val) + 0.25
                    self.d_bias[i] = 0.0
                    for idx, var in ((i, 0.25), (n + i, 0.15), (2 * n + i, 25000.0)):
                        for col in range(dim):
                            self.P[idx][col] = 0.0
                            self.P[col][idx] = 0.0
                        self.P[idx][idx] = var
                    self._uninitialized_zone_ids.discard(z.id)

        now_ts = telemetry.timestamp_utc.timestamp()
        valves = [bool(telemetry.valve_open.get(z.id, False)) for z in self.config.zones]

        # Strictly zero UFH heat during DHW, defrost, or idle!
        profile = self.config.tuning.heat_source_profile
        defrost_now = is_defrost_active(
            profile,
            defrost_on=telemetry.hp_defrost_on,
            hp_status=telemetry.hp_status,
        )
        is_heating = is_heating_active(
            profile,
            active_on=telemetry.compressor_on,
            hp_status=telemetry.hp_status,
            has_active_entity=telemetry.has_active_entity,
            has_status_entity=telemetry.has_status_entity,
            cooling_active=telemetry.cooling_active,
            defrost_active=defrost_now,
            flow_in_temp=telemetry.flow_in_temp,
            flow_out_temp=telemetry.flow_out_temp,
        )
        if is_heating:
            live_w, _ = estimate_live_heat_output_w(
                profile,
                hp_heat_output_w=telemetry.hp_heat_output_w,
                flow_in_temp=telemetry.flow_in_temp,
                flow_out_temp=telemetry.flow_out_temp,
                hp_flow_rate_l_min=telemetry.hp_flow_rate_l_min,
                hp_elec_power_w=telemetry.hp_elec_power_w,
                hp_modulation_pct=telemetry.hp_modulation_pct,
                outdoor_temp=telemetry.outdoor_temp,
                brine_in_temp=telemetry.brine_in_temp,
                nominal_hp_power_w=self.config.tuning.nominal_hp_power_w,
            )
            if live_w is not None and math.isfinite(live_w) and live_w > 100.0:
                hp_heat_w = float(live_w)
            else:
                mult = profile.binary_modulation_prior if profile.is_modulating else 1.0
                hp_heat_w = self.config.tuning.nominal_hp_power_w * mult
        else:
            hp_heat_w = 0.0

        open_unctrl_ids = {
            u.id
            for u in self.config.uncontrolled_zones
            if telemetry.uncontrolled_valve_open.get(u.id, False)
        }
        open_unctrl_w = sum(
            u.hydraulic_weight
            for u in self.config.uncontrolled_zones
            if u.id in open_unctrl_ids
        )
        q_ufh = compute_ufh_power_w(
            self.config,
            valves,
            hp_heat_w,
            open_uncontrolled_weight=open_unctrl_w,
            open_uncontrolled_ids=open_unctrl_ids,
        )
        q_sol_list = [float(q_sol.get(z.id, 0.0)) for z in self.config.zones]
        q_int_list = [float(q_int.get(z.id, 0.0)) for z in self.config.zones]
        q_int_rad_list = (
            [float(q_int_rad.get(z.id, 0.0)) for z in self.config.zones]
            if q_int_rad is not None
            else None
        )
        u_scales = [self.u_out_scale.get(z.id, 1.0) for z in self.config.zones]
        t_amb = (
            float(telemetry.ambient_temp)
            if telemetry.ambient_temp is not None and math.isfinite(telemetry.ambient_temp)
            else self.config.ambient_temp_c
        )

        # 1. State prediction
        ta_pred, ts_pred, db_pred = step_thermal_model(
            self.config,
            self.t_air,
            self.t_slab,
            self.d_bias,
            dt_s,
            q_ufh,
            q_sol_list,
            q_int_list,
            telemetry.outdoor_temp,
            u_out_scales=u_scales,
            q_int_rad=q_int_rad_list,
            t_amb=t_amb,
        )

        # Covariance prediction: P = F P F^T + Q
        F = self._build_jacobian(dt_s)
        Q = self._build_process_noise(dt_s)
        P_pred = mat_add(mat_mul(mat_mul(F, self.P), transpose(F)), Q)

        # 2. Identify valid measurements
        meas_indices: list[int] = []
        y_vec: list[float] = []
        for i, z in enumerate(self.config.zones):
            val = telemetry.zone_temps.get(z.id)
            if val is not None and math.isfinite(val):
                meas_indices.append(i)
                y_vec.append(float(val) - ta_pred[i])
                self._last_seen_temp_ts[z.id] = now_ts

        # Update rolling prediction MAE (before measurement correction)
        if y_vec:
            step_mae = sum(abs(e) for e in y_vec) / len(y_vec)
            if self.rolling_mae_c <= 0.0:
                self.rolling_mae_c = step_mae
            else:
                self.rolling_mae_c = 0.95 * self.rolling_mae_c + 0.05 * step_mae

        # 3. EKF Measurement Update (only for available sensors)
        x_vec = ta_pred + ts_pred + db_pred
        dim = 3 * n
        m = len(meas_indices)
        if m > 0:
            H = zeros(m, dim)
            R = eye(m, 0.015)  # measurement noise variance (~0.12 °C std)
            for row, zi in enumerate(meas_indices):
                H[row][zi] = 1.0

            Ht = transpose(H)
            S = mat_add(mat_mul(mat_mul(H, P_pred), Ht), R)
            S_inv = mat_inv(S)
            K = mat_mul(mat_mul(P_pred, Ht), S_inv)  # dim x m

            # x = x_pred + K @ y
            for r in range(dim):
                dx = sum(K[r][c] * y_vec[c] for c in range(m))
                x_vec[r] += dx

            I_KH = mat_sub(eye(dim, 1.0), mat_mul(K, H))
            self.P = mat_mul(I_KH, P_pred)
        else:
            self.P = P_pred

        self.t_air = [max(5.0, min(40.0, v)) for v in x_vec[:n]]
        self.d_bias = [max(-1500.0, min(1500.0, v)) for v in x_vec[2 * n : 3 * n]]
        is_cooling = telemetry.cooling_active or (telemetry.hp_status.lower() == "cooling")
        if is_cooling:
            min_cool_slab = max(
                12.0,
                (telemetry.flow_in_temp if telemetry.flow_in_temp is not None else 16.0) - 0.5,
            )
            self.t_slab = [
                max(min_cool_slab, min(45.0, self.t_air[i] + 5.0, x_vec[n + i]))
                for i in range(n)
            ]
        else:
            self.t_slab = [
                max(12.0, self.t_air[i] - 3.0, min(45.0, self.t_air[i] + 12.0, x_vec[n + i]))
                for i in range(n)
            ]

        # 4. Slow bounded parameter adaptation (only when steady, post-cycle settled, & valid)
        for i, z in enumerate(self.config.zones):
            prev_qi = self._last_q_int.get(z.id)
            if prev_qi is not None and abs(q_int_list[i] - prev_qi) > 100.0:
                self._last_q_int_burst_ts[z.id] = now_ts
            self._last_q_int[z.id] = q_int_list[i]
            if q_int_list[i] >= ADAPT_HIGH_Q_INT_W:
                self._last_heat_spike_ts[z.id] = now_ts

        source_active = telemetry.compressor_on or is_heating or defrost_now
        self._last_comp_on = source_active
        if source_active:
            self._last_comp_on_ts = now_ts

        zone_ufh_active_map: dict[str, bool] = {}
        zone_ufh_stable_map: dict[str, bool] = {}
        for i, z in enumerate(self.config.zones):
            z_active = bool(
                defrost_now
                or (source_active and (valves[i] or q_ufh[i] > ADAPT_ZONE_UFH_ACTIVE_W))
            )
            z_stable = z_active == self._last_zone_ufh_on.get(z.id, False)
            self._last_zone_ufh_on[z.id] = z_active
            if z_active:
                self._last_zone_ufh_ts[z.id] = now_ts
            zone_ufh_active_map[z.id] = z_active
            zone_ufh_stable_map[z.id] = z_stable

        if defrost_now:
            global_reason: str | None = "compressor_active"
        elif dt_s < 60.0:
            global_reason = "short_step"
        else:
            global_reason = None

        if global_reason is not None or m == 0:
            skip_status = global_reason or "sensor_unhealthy"
            for z in self.config.zones:
                self.u_out_adapt_status[z.id] = skip_status
                self.solar_adapt_status[z.id] = skip_status
        else:
            innov_map = {meas_indices[row]: y_vec[row] for row in range(m)}
            sky_ok, sky_reason = self._check_solar_sky_gate(telemetry)
            step_s = min(dt_s, 900.0)
            alpha_base = 1.0 - math.exp(-step_s / ADAPT_DBIAS_BASE_TAU_S)

            for i, z in enumerate(self.config.zones):
                if zone_ufh_active_map[z.id] or not zone_ufh_stable_map[z.id]:
                    self.u_out_adapt_status[z.id] = "compressor_active"
                    self.solar_adapt_status[z.id] = "compressor_active"
                    continue
                if (now_ts - self._last_zone_ufh_ts.get(z.id, -1e9)) < ADAPT_COMP_COOLDOWN_S:
                    self.u_out_adapt_status[z.id] = "compressor_cooldown"
                    self.solar_adapt_status[z.id] = "compressor_cooldown"
                    continue
                if pause_adaptation_zones and z.id in pause_adaptation_zones:
                    self.u_out_adapt_status[z.id] = "probe_paused"
                    self.solar_adapt_status[z.id] = "probe_paused"
                    continue
                if i not in innov_map:
                    self.u_out_adapt_status[z.id] = "sensor_unhealthy"
                    self.solar_adapt_status[z.id] = "sensor_unhealthy"
                    continue
                err = innov_map[i]
                if abs(err) > 1.0:
                    self.u_out_adapt_status[z.id] = "innovation_too_large"
                    self.solar_adapt_status[z.id] = "innovation_too_large"
                    continue

                q_int_quiet = (
                    now_ts - self._last_q_int_burst_ts.get(z.id, -1e9)
                ) >= ADAPT_Q_INT_COOLDOWN_S
                base_ref = self.d_bias_base.get(z.id, 0.0)
                if (
                    q_sol_list[i] < 40.0
                    and (self.d_bias[i] - max(0.0, base_ref)) >= ADAPT_DBIAS_SPIKE_W
                ):
                    self._last_heat_spike_ts[z.id] = now_ts
                neg_spike = (
                    q_sol_list[i] < 40.0
                    and (self.d_bias[i] - min(0.0, base_ref)) <= -ADAPT_DBIAS_SPIKE_W
                )
                heat_spike_quiet = (
                    now_ts - self._last_heat_spike_ts.get(z.id, -1e9)
                ) >= ADAPT_HEAT_SPIKE_COOLDOWN_S
                delta_t = self.t_air[i] - telemetry.outdoor_temp

                # 4a. Low-solar d_bias baseline & u_out_scale adaptation
                if (
                    q_int_quiet
                    and heat_spike_quiet
                    and not neg_spike
                    and q_sol_list[i] < 40.0
                ):
                    self.d_bias_base[z.id] = base_ref + alpha_base * (
                        self.d_bias[i] - base_ref
                    )

                if not q_int_quiet:
                    self.u_out_adapt_status[z.id] = "q_int_burst"
                elif not heat_spike_quiet:
                    self.u_out_adapt_status[z.id] = "heat_spike_cooldown"
                elif neg_spike:
                    self.u_out_adapt_status[z.id] = "negative_disturbance"
                elif q_sol_list[i] >= 40.0:
                    self.u_out_adapt_status[z.id] = "solar_too_high"
                elif delta_t <= 6.0:
                    self.u_out_adapt_status[z.id] = "low_delta_t"
                elif abs(self.d_bias[i]) <= ADAPT_U_OUT_DEADBAND_W:
                    self.u_out_adapt_status[z.id] = "deadband"
                else:
                    eff_db_u = self.d_bias[i] - math.copysign(
                        ADAPT_U_OUT_DEADBAND_W, self.d_bias[i]
                    )
                    cur = self.u_out_scale.get(z.id, 1.0)
                    u_eff = max(1.0, z.u_out_wk)
                    scale_err = -eff_db_u / (u_eff * delta_t)
                    alpha_c = 1.0 - math.exp(-step_s / ADAPT_U_OUT_CONSISTENCY_TAU_S)
                    prev_err = self._u_out_err_ema.get(z.id, 0.0)
                    prev_abs = self._u_out_abs_ema.get(z.id, 0.0)
                    ema_err = prev_err + alpha_c * (scale_err - prev_err)
                    ema_abs = prev_abs + alpha_c * (abs(scale_err) - prev_abs)
                    self._u_out_err_ema[z.id] = ema_err
                    self._u_out_abs_ema[z.id] = ema_abs
                    consistency = (abs(ema_err) / ema_abs) if ema_abs > 1e-9 else 1.0
                    consistency = max(0.0, min(1.0, consistency))
                    damp = ADAPT_U_OUT_DAMP_MIN + (1.0 - ADAPT_U_OUT_DAMP_MIN) * (
                        consistency * consistency
                    )
                    tau_u = (
                        ADAPT_U_OUT_TAU_NIGHT_S
                        if q_sol_list[i] < 1.0
                        else ADAPT_U_OUT_TAU_DAY_S
                    )
                    step_frac = (step_s / tau_u) * damp
                    new_scale = max(
                        U_OUT_SCALE_MIN, min(U_OUT_SCALE_MAX, cur + step_frac * scale_err)
                    )
                    delta_scale = new_scale - cur
                    if delta_scale != 0.0:
                        self.u_out_scale[z.id] = new_scale
                        shift_w = delta_scale * u_eff * delta_t
                        self.d_bias[i] = max(-1500.0, min(1500.0, self.d_bias[i] + shift_w))
                        self.d_bias_base[z.id] = max(
                            -1500.0, min(1500.0, self.d_bias_base.get(z.id, 0.0) + shift_w)
                        )
                        self.u_out_adapt_status[z.id] = "adapting"
                        if abs(delta_scale) >= 1e-4:
                            _LOGGER.debug(
                                "Zone %s u_out_scale %.4f -> %.4f (d_bias=%.1f W, dT=%.1f C)",
                                z.id,
                                cur,
                                new_scale,
                                self.d_bias[i],
                                delta_t,
                            )
                    else:
                        self.u_out_adapt_status[z.id] = "clamped"

                # 4b. Clear-sky solar_mult adaptation (driven by excess d_bias over baseline)
                cur_s = max(SOLAR_MULT_MIN, self.solar_mult.get(z.id, 1.0))
                q_sol_raw = q_sol_list[i] / cur_s
                if not sky_ok:
                    self.solar_adapt_status[z.id] = sky_reason
                elif q_sol_raw < ADAPT_SOLAR_MIN_RAW_W:
                    self.solar_adapt_status[z.id] = "low_solar"
                elif not q_int_quiet:
                    self.solar_adapt_status[z.id] = "q_int_burst"
                elif not heat_spike_quiet:
                    self.solar_adapt_status[z.id] = "heat_spike_cooldown"
                elif q_int_list[i] > 0.25 * q_sol_raw:
                    self.solar_adapt_status[z.id] = "q_int_too_high"
                elif (
                    self._zone_shutter_blocked_fraction(z.id, telemetry.shutter_closures)
                    > ADAPT_SOLAR_MAX_SHUTTER_ATTEN
                ):
                    self.solar_adapt_status[z.id] = "shutters_closed"
                else:
                    d_bias_solar = self.d_bias[i] - self.d_bias_base.get(z.id, 0.0)
                    if abs(d_bias_solar) <= ADAPT_SOLAR_DEADBAND_W:
                        self.solar_adapt_status[z.id] = "deadband"
                    else:
                        eff_db_s = d_bias_solar - math.copysign(
                            ADAPT_SOLAR_DEADBAND_W, d_bias_solar
                        )
                        scale_err_s = eff_db_s / q_sol_raw
                        solar_conf = min(1.0, q_sol_raw / ADAPT_SOLAR_REF_W)
                        step_frac_s = (step_s / ADAPT_SOLAR_TAU_S) * solar_conf
                        new_s = max(
                            SOLAR_MULT_MIN,
                            min(SOLAR_MULT_MAX, cur_s + step_frac_s * scale_err_s),
                        )
                        delta_s = new_s - cur_s
                        if delta_s != 0.0:
                            self.solar_mult[z.id] = new_s
                            self.d_bias[i] = max(
                                -1500.0,
                                min(1500.0, self.d_bias[i] - delta_s * q_sol_raw),
                            )
                            self.solar_adapt_status[z.id] = "adapting"
                            if abs(delta_s) >= 1e-4:
                                _LOGGER.debug(
                                    "Zone %s solar_mult %.4f -> %.4f (d_bias_sol=%.1f W, q_sol_raw=%.1f W)",
                                    z.id,
                                    cur_s,
                                    new_s,
                                    d_bias_solar,
                                    q_sol_raw,
                                )
                        else:
                            self.solar_adapt_status[z.id] = "clamped"

        # 4b. Open-loop multi-horizon prediction validation (30m, 1h, 2h, 4h)
        self._update_open_loop_metrics(
            now_ts,
            telemetry.zone_temps,
            q_ufh,
            q_sol_list,
            q_int_list,
            telemetry.outdoor_temp,
            q_int_rad=q_int_rad_list,
            t_amb=t_amb,
        )

        # 5. Update 6h outdoor wall lag and build diagnostic zone estimates
        if math.isfinite(telemetry.outdoor_temp):
            if self.t_out_slow is None or not math.isfinite(self.t_out_slow):
                self.t_out_slow = float(telemetry.outdoor_temp)
            elif dt_s > 0.0:
                alpha_out = 1.0 - math.exp(-dt_s / 21600.0)
                self.t_out_slow = self.t_out_slow + alpha_out * (
                    float(telemetry.outdoor_temp) - self.t_out_slow
                )

        t_out_wall = (
            self.t_out_slow
            if self.t_out_slow is not None
            else telemetry.outdoor_temp
        )
        estimates: list[ZoneEstimate] = []
        for i, z in enumerate(self.config.zones):
            rh = telemetry.zone_humidities.get(z.id)
            win_base_u, win_eff_u = zone_window_u_pair(
                self.config.windows, z.id, telemetry.shutter_closures
            )
            env_off = envelope_radiant_offset_c(
                self.t_air[i],
                telemetry.outdoor_temp,
                t_out_wall,
                z.u_out_wk * self.u_out_scale.get(z.id, 1.0),
                z.c_slab_mj_k,
                window_eff_u_wk=win_eff_u,
                coeff=self.config.tuning.envelope_radiant_coeff,
                window_base_u_wk=win_base_u,
            )
            rad_off = (
                radiant_gain_offset_c(
                    q_int_rad_list[i],
                    z.c_slab_mj_k,
                    coeff=self.config.tuning.envelope_radiant_coeff,
                )
                if q_int_rad_list is not None
                else 0.0
            )
            t_op = operative_temperature(
                self.t_air[i],
                self.t_slab[i],
                alpha=z.operative_alpha,
                rh_pct=rh,
                rh_coeff=self.config.tuning.rh_comfort_coeff,
                env_offset_c=env_off,
                rad_offset_c=rad_off,
            )
            _, dp = is_dew_point_safe(
                self.t_air[i],
                rh,
                telemetry.flow_in_temp,
                margin_c=self.config.tuning.dew_point_margin_c,
            )
            last_seen = self._last_seen_temp_ts.get(z.id, now_ts)
            timeout_s = self.config.tuning.sensor_unavailable_timeout_minutes * 60.0
            healthy = (telemetry.zone_temps.get(z.id) is not None) or (
                (now_ts - last_seen) <= timeout_s
            )
            estimates.append(
                ZoneEstimate(
                    zone_id=z.id,
                    t_air=self.t_air[i],
                    t_slab=self.t_slab[i],
                    d_bias_w=self.d_bias[i],
                    t_operative=t_op,
                    solar_gain_w=q_sol_list[i],
                    ufh_power_w=q_ufh[i],
                    internal_gain_w=q_int_list[i],
                    u_out_scale=self.u_out_scale.get(z.id, 1.0),
                    solar_mult=self.solar_mult.get(z.id, 1.0),
                    dew_point_c=dp,
                    sensor_healthy=healthy,
                    env_radiant_offset_c=env_off,
                )
            )
        return estimates

    def _zone_shutter_blocked_fraction(
        self, zone_id: str, shutter_closures: dict[str, float]
    ) -> float:
        """Compute area*SHGC-weighted shutter attenuation across windows in a zone."""
        total_cap = 0.0
        blocked_cap = 0.0
        for win in self.config.windows:
            if win.zone_id != zone_id:
                continue
            cap = max(0.0, win.area_m2 * win.shgc * win.shading_factor)
            if cap <= 0.0:
                continue
            total_cap += cap
            if win.shutter_entity:
                closure = max(0.0, min(1.0, shutter_closures.get(win.shutter_entity, 0.0)))
                blocked_cap += cap * max(0.0, min(1.0, win.shutter_attenuation * closure))
        if total_cap <= 0.0:
            return 0.0
        return blocked_cap / total_cap

    def _check_solar_sky_gate(self, telemetry: TelemetrySnapshot) -> tuple[bool, str]:
        """Check whether sky clarity and solar elevation permit safe solar_mult adaptation."""
        el_deg, _ = solar_position(
            telemetry.timestamp_utc, self.config.latitude, self.config.longitude
        )
        if el_deg < ADAPT_SOLAR_MIN_ELEVATION_DEG:
            return False, "low_elevation"

        if (
            telemetry.solar_override_wm2 is not None
            and math.isfinite(telemetry.solar_override_wm2)
        ):
            _, _, ghi_clr = clear_sky_irradiance(el_deg)
            if ghi_clr <= 50.0 or (telemetry.solar_override_wm2 / ghi_clr) < ADAPT_SOLAR_MIN_TRANS:
                return False, "cloudy_sky"
            return True, "ok"

        if telemetry.cloud_coverage_pct is None and not telemetry.weather_condition:
            return False, "unknown_sky"
        if (
            telemetry.cloud_coverage_pct is not None
            and telemetry.cloud_coverage_pct > ADAPT_SOLAR_MAX_CLOUD_PCT
        ):
            return False, "cloudy_sky"
        if (
            cloud_transmittance(telemetry.cloud_coverage_pct, telemetry.weather_condition)
            < ADAPT_SOLAR_MIN_TRANS
        ):
            return False, "cloudy_sky"
        return True, "ok"

    def reset_online_adaptation(
        self,
        *,
        reset_u_out: bool = True,
        reset_solar: bool = True,
        zone_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Reset online-learned u_out_scale and/or solar_mult back to 1.0."""
        valid_ids = [z.id for z in self.config.zones]
        valid_set = set(valid_ids)
        if zone_ids is None:
            target_ids = valid_ids
        else:
            target_ids = []
            for zid in zone_ids:
                if zid not in valid_set:
                    raise ValueError(f"Unknown zone_id '{zid}'.")
                if zid not in target_ids:
                    target_ids.append(zid)

        before = {
            zid: {
                "u_out_scale": round(self.u_out_scale.get(zid, 1.0), 4),
                "solar_mult": round(self.solar_mult.get(zid, 1.0), 4),
            }
            for zid in target_ids
        }
        for zid in target_ids:
            if reset_u_out:
                self.u_out_scale[zid] = 1.0
                self.u_out_adapt_status[zid] = "reset"
                self._u_out_err_ema[zid] = 0.0
                self._u_out_abs_ema[zid] = 0.0
            if reset_solar:
                self.solar_mult[zid] = 1.0
                self.solar_adapt_status[zid] = "reset"
            if reset_u_out or reset_solar:
                self.d_bias_base[zid] = 0.0

        after = {
            zid: {
                "u_out_scale": round(self.u_out_scale.get(zid, 1.0), 4),
                "solar_mult": round(self.solar_mult.get(zid, 1.0), 4),
            }
            for zid in target_ids
        }
        _LOGGER.info(
            "Reset online adaptation (u_out_scale=%s, solar_mult=%s) for zones=%s: %s -> %s",
            reset_u_out,
            reset_solar,
            target_ids,
            before,
            after,
        )
        return {"zones": target_ids, "before": before, "after": after}

    def _update_open_loop_metrics(
        self,
        now_ts: float,
        measured_temps: dict[str, float | None],
        q_ufh: list[float],
        q_sol: list[float],
        q_int: list[float],
        t_out: float,
        q_int_rad: list[float] | None = None,
        t_amb: float | None = None,
    ) -> None:
        """Roll forward stored past states open-loop (no EKF updates) to measure multi-horizon MAE."""
        if self.n == 0:
            return
        eff_t_amb = self.config.ambient_temp_c if t_amb is None else float(t_amb)
        if not self._ol_history or now_ts > float(self._ol_history[-1]["ts"]):
            self._ol_history.append(
                {
                    "ts": float(now_ts),
                    "t_air": self.t_air[:],
                    "t_slab": self.t_slab[:],
                    "d_bias": self.d_bias[:],
                    "u_scales": [self.u_out_scale.get(z.id, 1.0) for z in self.config.zones],
                    "q_ufh": list(q_ufh),
                    "q_sol": list(q_sol),
                    "q_int": list(q_int),
                    "q_int_rad": list(q_int_rad) if q_int_rad is not None else None,
                    "t_out": float(t_out),
                    "t_amb": eff_t_amb,
                }
            )
        while self._ol_history and (now_ts - float(self._ol_history[0]["ts"])) > 17100.0:
            self._ol_history.popleft()

        if len(self._ol_history) < 2:
            return

        valid_meas: list[tuple[int, str, float]] = []
        for i, z in enumerate(self.config.zones):
            val = measured_temps.get(z.id)
            if val is not None and math.isfinite(val):
                valid_meas.append((i, z.id, float(val)))
        if not valid_meas:
            return

        hist = list(self._ol_history)
        last_idx = len(hist) - 1
        for h_key, horizon_s in HORIZON_TARGETS.items():
            target_ts = now_ts - horizon_s
            tol_s = max(300.0, 0.15 * horizon_s)
            best_idx: int | None = None
            best_diff = tol_s + 1.0
            for idx in range(last_idx):
                diff = abs(float(hist[idx]["ts"]) - target_ts)
                if diff <= tol_s and diff < best_diff:
                    best_diff = diff
                    best_idx = idx
            if best_idx is None:
                continue

            start = hist[best_idx]
            ta = list(start["t_air"])
            ts = list(start["t_slab"])
            db = list(start["d_bias"])
            u_scales = list(start["u_scales"])
            for j in range(best_idx + 1, last_idx + 1):
                step_dt = float(hist[j]["ts"]) - float(hist[j - 1]["ts"])
                if step_dt <= 0.0:
                    continue
                ta, ts, db = step_thermal_model(
                    self.config,
                    ta,
                    ts,
                    db,
                    step_dt,
                    hist[j]["q_ufh"],
                    hist[j]["q_sol"],
                    hist[j]["q_int"],
                    hist[j]["t_out"],
                    u_out_scales=u_scales,
                    q_int_rad=hist[j].get("q_int_rad"),
                    t_amb=float(hist[j].get("t_amb", self.config.ambient_temp_c)),
                )

            errs: list[float] = []
            z_map = self.zone_horizon_mae_c.setdefault(h_key, {})
            for zi, zid, meas_val in valid_meas:
                err = abs(meas_val - ta[zi])
                errs.append(err)
                prev_z = z_map.get(zid, 0.0)
                z_map[zid] = err if prev_z <= 0.0 else (0.95 * prev_z + 0.05 * err)
            if errs:
                mean_err = sum(errs) / len(errs)
                prev_h = self.horizon_mae_c.get(h_key, 0.0)
                self.horizon_mae_c[h_key] = (
                    mean_err if prev_h <= 0.0 else (0.95 * prev_h + 0.05 * mean_err)
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_ids": [z.id for z in self.config.zones],
            "t_air": self.t_air[:],
            "t_slab": self.t_slab[:],
            "d_bias": self.d_bias[:],
            "P": [row[:] for row in self.P],
            "u_out_scale": dict(self.u_out_scale),
            "solar_mult": dict(self.solar_mult),
            "d_bias_base": dict(self.d_bias_base),
            "u_out_err_ema": dict(self._u_out_err_ema),
            "u_out_abs_ema": dict(self._u_out_abs_ema),
            "last_comp_on_ts": (
                self._last_comp_on_ts if self._last_comp_on_ts > -1e8 else None
            ),
            "last_zone_ufh_ts": {
                zid: ts for zid, ts in self._last_zone_ufh_ts.items() if ts > -1e8
            },
            "last_heat_spike_ts": {
                zid: ts for zid, ts in self._last_heat_spike_ts.items() if ts > -1e8
            },
            "rolling_mae_c": self.rolling_mae_c,
            "horizon_mae_c": dict(self.horizon_mae_c),
            "zone_horizon_mae_c": {k: dict(v) for k, v in self.zone_horizon_mae_c.items()},
            "last_seen_temp_ts": dict(self._last_seen_temp_ts),
            "t_out_slow": self.t_out_slow,
        }

    @classmethod
    def from_dict(cls, config: SystemConfig, data: dict[str, Any]) -> CoupledThermalObserver:
        obs = cls(config)
        obs._initialized_from_sensors = True
        saved_ids = data.get("zone_ids", [])
        if saved_ids == [z.id for z in config.zones] and len(saved_ids) == obs.n:
            obs.t_air = [float(v) for v in data.get("t_air", obs.t_air)]
            obs.t_slab = [float(v) for v in data.get("t_slab", obs.t_slab)]
            obs.d_bias = [float(v) for v in data.get("d_bias", obs.d_bias)]
            saved_p = data.get("P")
            if isinstance(saved_p, list) and len(saved_p) == 3 * obs.n:
                obs.P = [[float(x) for x in row] for row in saved_p]
        else:
            # Map by zone_id if topology changed
            ta_map = dict(zip(saved_ids, data.get("t_air", [])))
            ts_map = dict(zip(saved_ids, data.get("t_slab", [])))
            db_map = dict(zip(saved_ids, data.get("d_bias", [])))
            for i, z in enumerate(config.zones):
                if z.id in ta_map:
                    obs.t_air[i] = float(ta_map[z.id])
                else:
                    obs._uninitialized_zone_ids.add(z.id)
                if z.id in ts_map:
                    obs.t_slab[i] = float(ts_map[z.id])
                if z.id in db_map:
                    obs.d_bias[i] = float(db_map[z.id])

        for zid, val in data.get("u_out_scale", {}).items():
            obs.u_out_scale[str(zid)] = max(
                U_OUT_SCALE_MIN, min(U_OUT_SCALE_MAX, float(val))
            )
        for zid, val in data.get("solar_mult", {}).items():
            obs.solar_mult[str(zid)] = max(
                SOLAR_MULT_MIN, min(SOLAR_MULT_MAX, float(val))
            )
        for zid, val in data.get("d_bias_base", {}).items():
            obs.d_bias_base[str(zid)] = max(-1500.0, min(1500.0, float(val)))
        for zid, val in data.get("u_out_err_ema", {}).items():
            v_err = float(val)
            if math.isfinite(v_err):
                obs._u_out_err_ema[str(zid)] = v_err
        for zid, val in data.get("u_out_abs_ema", {}).items():
            v_abs = float(val)
            if math.isfinite(v_abs):
                obs._u_out_abs_ema[str(zid)] = max(0.0, v_abs)
        raw_comp_ts = data.get("last_comp_on_ts")
        if raw_comp_ts is not None:
            comp_ts = float(raw_comp_ts)
            if math.isfinite(comp_ts):
                obs._last_comp_on_ts = comp_ts
        raw_zone_ufh_ts = data.get("last_zone_ufh_ts")
        if isinstance(raw_zone_ufh_ts, dict):
            for zid, val in raw_zone_ufh_ts.items():
                z_ts = float(val)
                if math.isfinite(z_ts):
                    obs._last_zone_ufh_ts[str(zid)] = z_ts
        elif obs._last_comp_on_ts > -1e8:
            for z in config.zones:
                obs._last_zone_ufh_ts[z.id] = obs._last_comp_on_ts
        raw_heat_spike_ts = data.get("last_heat_spike_ts")
        if isinstance(raw_heat_spike_ts, dict):
            for zid, val in raw_heat_spike_ts.items():
                hs_ts = float(val)
                if math.isfinite(hs_ts):
                    obs._last_heat_spike_ts[str(zid)] = hs_ts
        obs.rolling_mae_c = float(data.get("rolling_mae_c", 0.0))
        saved_hmae = data.get("horizon_mae_c", {})
        if isinstance(saved_hmae, dict):
            for h_key in HORIZON_TARGETS:
                if h_key in saved_hmae:
                    obs.horizon_mae_c[h_key] = max(0.0, float(saved_hmae[h_key]))
        saved_zhmae = data.get("zone_horizon_mae_c", {})
        if isinstance(saved_zhmae, dict):
            valid_ids = {z.id for z in config.zones}
            for h_key in HORIZON_TARGETS:
                raw_map = saved_zhmae.get(h_key, {})
                if isinstance(raw_map, dict):
                    obs.zone_horizon_mae_c[h_key] = {
                        str(k): max(0.0, float(v))
                        for k, v in raw_map.items()
                        if str(k) in valid_ids
                    }
        obs._last_seen_temp_ts = {
            str(k): float(v) for k, v in data.get("last_seen_temp_ts", {}).items()
        }
        raw_t_out_slow = data.get("t_out_slow")
        if raw_t_out_slow is not None:
            val_tos = float(raw_t_out_slow)
            if math.isfinite(val_tos):
                obs.t_out_slow = val_tos
        return obs
