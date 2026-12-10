"""Extended Kalman Filter (3N-state) thermal observer with bounded parameter adaptation."""
from __future__ import annotations

import math
from collections import deque
from typing import Any

from .comfort import (
    envelope_radiant_offset_c,
    is_dew_point_safe,
    operative_temperature,
    zone_window_u_pair,
)
from .linalg import eye, mat_add, mat_inv, mat_mul, mat_sub, transpose, zeros
from .models import SystemConfig, TelemetrySnapshot, ZoneEstimate
from .thermal import compute_ufh_power_w, step_thermal_model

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
        self._last_seen_temp_ts: dict[str, float] = {}
        self._last_q_int: dict[str, float] = {}
        self._last_q_int_burst_ts: dict[str, float] = {}
        self._initialized_from_sensors: bool = bool(initial_temps)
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

        self.config = config
        self.n = len(config.zones)
        self.t_air = []
        self.t_slab = []
        self.d_bias = []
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
            self.u_out_scale[z.id] = old_u_scale.get(z.id, 1.0)
            self.solar_mult[z.id] = old_sol_mult.get(z.id, 1.0)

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
            F[i][i] -= step_s * (z.g_sa_wk + u_eff + sum_g[i]) / ca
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
                    any_init = True
            if any_init:
                self._initialized_from_sensors = True

        now_ts = telemetry.timestamp_utc.timestamp()
        valves = [bool(telemetry.valve_open.get(z.id, False)) for z in self.config.zones]

        # Strictly zero UFH heat during DHW or idle!
        is_heating = telemetry.compressor_on and telemetry.hp_status.lower() == "heating"
        if is_heating:
            if (
                telemetry.hp_heat_output_w is not None
                and math.isfinite(telemetry.hp_heat_output_w)
                and telemetry.hp_heat_output_w > 500.0
            ):
                hp_heat_w = float(telemetry.hp_heat_output_w)
            else:
                hp_heat_w = self.config.tuning.nominal_hp_power_w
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
        u_scales = [self.u_out_scale.get(z.id, 1.0) for z in self.config.zones]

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

        # 4. Slow bounded parameter adaptation (only when steady & sensor valid)
        for i, z in enumerate(self.config.zones):
            prev_qi = self._last_q_int.get(z.id)
            if prev_qi is not None and abs(q_int_list[i] - prev_qi) > 100.0:
                self._last_q_int_burst_ts[z.id] = now_ts
            self._last_q_int[z.id] = q_int_list[i]

        comp_stable = telemetry.compressor_on == self._last_comp_on
        self._last_comp_on = telemetry.compressor_on
        if comp_stable and m > 0 and dt_s >= 60.0:
            innov_map = {meas_indices[row]: y_vec[row] for row in range(m)}
            for i, z in enumerate(self.config.zones):
                if i not in innov_map:
                    continue
                err = innov_map[i]
                if abs(err) > 1.0:
                    continue
                q_int_quiet = (now_ts - self._last_q_int_burst_ts.get(z.id, -1e9)) >= 2700.0
                delta_t = self.t_air[i] - telemetry.outdoor_temp
                if (
                    delta_t > 6.0
                    and q_sol_list[i] < 40.0
                    and not telemetry.compressor_on
                    and q_int_quiet
                ):
                    # d_bias absorbs steady envelope errors; slowly shift them into u_out_scale
                    # (faster at night, half rate on cloudy days) while preserving net heat balance.
                    cur = self.u_out_scale.get(z.id, 1.0)
                    u_eff = max(1.0, z.u_out_wk)
                    scale_err = -self.d_bias[i] / (u_eff * delta_t)
                    tau_u = 360000.0 if q_sol_list[i] < 1.0 else 720000.0
                    step_frac = min(dt_s, 900.0) / tau_u
                    new_scale = max(0.55, min(1.75, cur + step_frac * scale_err))
                    delta_scale = new_scale - cur
                    if delta_scale != 0.0:
                        self.u_out_scale[z.id] = new_scale
                        self.d_bias[i] = max(
                            -1500.0,
                            min(1500.0, self.d_bias[i] + delta_scale * u_eff * delta_t),
                        )
                if (
                    q_sol_list[i] >= 150.0
                    and not telemetry.compressor_on
                    and q_int_quiet
                    and q_int_list[i] <= 0.25 * q_sol_list[i]
                ):
                    cur_s = max(0.45, self.solar_mult.get(z.id, 1.0))
                    q_sol_raw = q_sol_list[i] / cur_s
                    scale_err_s = self.d_bias[i] / q_sol_raw
                    step_frac_s = min(dt_s, 900.0) / 72000.0
                    new_s = max(0.45, min(1.60, cur_s + step_frac_s * scale_err_s))
                    delta_s = new_s - cur_s
                    if delta_s != 0.0:
                        self.solar_mult[z.id] = new_s
                        self.d_bias[i] = max(
                            -1500.0,
                            min(1500.0, self.d_bias[i] - delta_s * q_sol_raw),
                        )

        # 4b. Open-loop multi-horizon prediction validation (30m, 1h, 2h, 4h)
        self._update_open_loop_metrics(
            now_ts,
            telemetry.zone_temps,
            q_ufh,
            q_sol_list,
            q_int_list,
            telemetry.outdoor_temp,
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
            t_op = operative_temperature(
                self.t_air[i],
                self.t_slab[i],
                alpha=z.operative_alpha,
                rh_pct=rh,
                rh_coeff=self.config.tuning.rh_comfort_coeff,
                env_offset_c=env_off,
            )
            _, dp = is_dew_point_safe(
                self.t_air[i],
                rh,
                telemetry.flow_in_temp,
                margin_c=self.config.tuning.dew_point_margin_c,
            )
            last_seen = self._last_seen_temp_ts.get(z.id, now_ts)
            healthy = (telemetry.zone_temps.get(z.id) is not None) or (
                (now_ts - last_seen) <= 3600.0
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

    def _update_open_loop_metrics(
        self,
        now_ts: float,
        measured_temps: dict[str, float | None],
        q_ufh: list[float],
        q_sol: list[float],
        q_int: list[float],
        t_out: float,
    ) -> None:
        """Roll forward stored past states open-loop (no EKF updates) to measure multi-horizon MAE."""
        if self.n == 0:
            return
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
                    "t_out": float(t_out),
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
                if z.id in ts_map:
                    obs.t_slab[i] = float(ts_map[z.id])
                if z.id in db_map:
                    obs.d_bias[i] = float(db_map[z.id])

        for zid, val in data.get("u_out_scale", {}).items():
            obs.u_out_scale[str(zid)] = max(0.55, min(1.75, float(val)))
        for zid, val in data.get("solar_mult", {}).items():
            obs.solar_mult[str(zid)] = max(0.45, min(1.60, float(val)))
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
