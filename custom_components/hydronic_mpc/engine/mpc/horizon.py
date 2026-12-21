"""Shared horizon input builder, candidate generator, safe-flow, and operative-temp helpers."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from zoneinfo import ZoneInfo

from ..comfort import (
    clamp,
    envelope_radiant_offset_c,
    operative_temperature,
)
from ..gain_persistence import GainPersistenceProfile, forecast_gain_watts
from ..heat_source import is_defrost_active, is_heating_active
from ..models import (
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from ..observer import CoupledThermalObserver
from ..solar import compute_zone_solar_watts, estimate_pv_watts, solar_position

DHW_STATUSES = {"hot_water", "domestic_water", "dhw", "domestic_hot_water"}


def in_hour_range(h: float, start: float, end: float) -> bool:
    """Return True if local hour h in [0, 24) falls in modular interval [start, end)."""
    h_mod = h % 24.0
    s_mod = start % 24.0
    e_mod = end % 24.0
    if abs(s_mod - e_mod) < 1e-6:
        return False
    if s_mod < e_mod:
        return s_mod <= h_mod < e_mod
    return h_mod >= s_mod or h_mod < e_mod


def schedule_phase(
    h_local: float, evening_start: float, night_start: float, morning_end: float
) -> str:
    """Classify local hour into 'evening', 'night', or 'day'."""
    if in_hour_range(h_local, evening_start, night_start):
        return "evening"
    if in_hour_range(h_local, night_start, morning_end):
        return "night"
    return "day"


def compute_pv_surplus_now(
    telemetry: TelemetrySnapshot, tuning: TuningConfig
) -> float:
    """Estimate current available PV surplus for the heat pump (W).

    Only adds back estimated HP electrical draw when space heating is actively
    running (never during DHW, defrost, or cooling). When both grid export and
    PV generation are measured, caps any add-back at ``max(measured_export,
    pv_power_w - pv_baseload_w)`` so zero-export battery setups do not
    fabricate PV surplus when the compressor turns on.
    """
    if telemetry.grid_export_w is not None:
        profile = tuning.heat_source_profile
        defrost_now = is_defrost_active(
            profile, defrost_on=telemetry.hp_defrost_on, hp_status=telemetry.hp_status
        )
        heating_now = is_heating_active(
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
        hp_draw_w = 0.0
        if heating_now:
            if (
                telemetry.hp_elec_power_w is not None
                and math.isfinite(telemetry.hp_elec_power_w)
                and telemetry.hp_elec_power_w > 0.0
            ):
                hp_draw_w = float(telemetry.hp_elec_power_w)
            else:
                hp_draw_w = float(tuning.pv_hp_elec_power_w)
        raw = telemetry.grid_export_w + hp_draw_w
        if telemetry.pv_power_w is not None:
            pv_pos = max(0.0, telemetry.pv_power_w)
            pv_net = max(0.0, pv_pos - tuning.pv_baseload_w)
            measured_export = min(max(0.0, telemetry.grid_export_w), pv_pos)
            raw = min(raw, max(measured_export, pv_net))
        return max(0.0, raw)
    if telemetry.pv_power_w is not None:
        return max(0.0, telemetry.pv_power_w - tuning.pv_baseload_w)
    if telemetry.pv_forecast_next_hour_w is not None:
        return max(0.0, telemetry.pv_forecast_next_hour_w - tuning.pv_baseload_w)
    return 0.0


def resolve_local_tz(local_tz_name: str | None) -> timezone | ZoneInfo:
    if local_tz_name:
        try:
            return ZoneInfo(local_tz_name)
        except Exception:
            pass
    return timezone.utc


def zone_operative_temp(
    zone: ZoneConfig,
    t_air: float,
    t_slab: float,
    t_win_out: float,
    t_wall_out: float,
    u_eff: float,
    rh: float | None,
    win_base_u: float,
    win_eff_u: float,
    tuning: TuningConfig,
) -> float:
    """Compute zone operative temperature including cold-envelope radiant chill and humidity."""
    env_off = envelope_radiant_offset_c(
        t_air,
        t_win_out,
        t_wall_out,
        u_eff,
        zone.c_slab_mj_k,
        window_eff_u_wk=win_eff_u,
        coeff=tuning.envelope_radiant_coeff,
        window_base_u_wk=win_base_u,
    )
    return operative_temperature(
        t_air,
        t_slab,
        zone.operative_alpha,
        rh,
        tuning.rh_comfort_coeff,
        env_offset_c=env_off,
    )


def compute_safe_flow_bounds(
    config: SystemConfig,
    eligible: list[bool],
    active_now: bool,
) -> tuple[float, float, float, bool]:
    """Compute (ao_w, need_ctrl_safe_w, eff_ctrl_safe_w, force_safe_always)."""
    tuning = config.tuning
    ao_w = max(0.0, tuning.always_on_weight)
    need_ctrl_safe_w = max(0.0, tuning.min_safe_flow_weight - ao_w)
    max_elig_w = sum(
        z.hydraulic_weight for i, z in enumerate(config.zones) if eligible[i]
    )
    eff_ctrl_safe_w = min(need_ctrl_safe_w, max_elig_w)
    force_safe_always = (eff_ctrl_safe_w > 1e-6) and (
        tuning.min_safe_flow_mode == "always" or active_now
    )
    return ao_w, need_ctrl_safe_w, eff_ctrl_safe_w, force_safe_always


def pad_to_safe_flow(
    vec: list[bool],
    config: SystemConfig,
    eligible: list[bool],
    min_ctrl_w: float,
    priorities: list[float],
) -> list[bool]:
    """Greedily open eligible closed zones in descending priority order until ctrl_w >= min_ctrl_w."""
    out = vec[:]
    if min_ctrl_w <= 1e-6:
        return out
    cur_w = sum(z.hydraulic_weight for z, u in zip(config.zones, out) if u)
    if cur_w + 1e-6 >= min_ctrl_w:
        return out
    closed_elig = [i for i in range(len(out)) if eligible[i] and not out[i]]
    closed_elig.sort(
        key=lambda idx: (priorities[idx], config.zones[idx].hydraulic_weight),
        reverse=True,
    )
    for idx in closed_elig:
        out[idx] = True
        cur_w += config.zones[idx].hydraulic_weight
        if cur_w + 1e-6 >= min_ctrl_w:
            break
    return out


def build_horizon_inputs(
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
    tuning = config.tuning
    step_min = max(10, tuning.step_minutes)
    n_steps = max(2, int((tuning.horizon_hours * 60) // step_min))
    dt_s = step_min * 60.0
    local_tz = resolve_local_tz(local_tz_name)

    cur_el, _ = solar_position(telemetry.timestamp_utc, config.latitude, config.longitude)
    t_out_h: list[float] = []
    q_sol_h: list[list[float]] = []
    q_int_h: list[list[float]] = []
    ghi_vals: list[float] = []
    step_local_hours: list[float] = []
    pv_phys_h: list[float] = []

    q_int_vec = [float(q_int_now.get(z.id, 0.0)) for z in config.zones]
    q_burst_map = q_int_burst_now or {}
    q_burst_vec = [
        min(max(0.0, q_int_vec[i]), max(0.0, float(q_burst_map.get(z.id, 0.0))))
        for i, z in enumerate(config.zones)
    ]
    q_sust_vec = [q_int_vec[i] - q_burst_vec[i] for i in range(len(config.zones))]
    q_rad_map = q_int_rad_now or {}
    q_rad_vec = [max(0.0, float(q_rad_map.get(z.id, 0.0))) for z in config.zones]
    zone_idx_map = config.zone_index()
    profiles_map = gain_profiles or {}
    base_tz = telemetry.timestamp_utc.tzinfo or timezone.utc

    for k in range(n_steps):
        step_ts_epoch = telemetry.timestamp_utc.timestamp() + (k + 0.5) * dt_s
        step_dt = datetime.fromtimestamp(step_ts_epoch, tz=base_tz)
        phase_dt_local = (telemetry.timestamp_utc if k == 0 else step_dt).astimezone(
            local_tz
        )
        h_local = (
            phase_dt_local.hour
            + phase_dt_local.minute / 60.0
            + phase_dt_local.second / 3600.0
        )
        step_local_hours.append(h_local)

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
        pv_phys_h.append(
            estimate_pv_watts(
                step_dt,
                config.latitude,
                config.longitude,
                cloud,
                cond,
                tuning.pv_installed_kwp,
            )
        )
        t_mid_s = (k + 0.5) * dt_s
        if gain_watts_now is not None:
            lag_h = t_mid_s / 3600.0
            step_q_int = [0.0] * len(config.zones)
            step_q_int_rad = [0.0] * len(config.zones) if out_q_int_rad_h is not None else None
            for gain in config.gains:
                w_pred = forecast_gain_watts(
                    gain,
                    float(gain_watts_now.get(gain.id, 0.0)),
                    profiles_map.get(gain.id),
                    lag_h,
                    phase_dt_local,
                )
                if w_pred <= 1e-6:
                    continue
                sec_idx = (
                    zone_idx_map.get(gain.secondary_zone_id)
                    if gain.secondary_zone_id
                    else None
                )
                pri_idx = zone_idx_map.get(gain.zone_id)
                if sec_idx is not None:
                    frac = max(0.0, min(1.0, gain.secondary_fraction))
                    step_q_int[sec_idx] += w_pred * frac
                    if pri_idx is not None:
                        step_q_int[pri_idx] += w_pred * (1.0 - frac)
                    if step_q_int_rad is not None and gain.is_radiant:
                        step_q_int_rad[sec_idx] += w_pred * frac
                        if pri_idx is not None:
                            step_q_int_rad[pri_idx] += w_pred * (1.0 - frac)
                elif pri_idx is not None:
                    step_q_int[pri_idx] += w_pred
                    if step_q_int_rad is not None and gain.is_radiant:
                        step_q_int_rad[pri_idx] += w_pred
            q_int_h.append(step_q_int)
            if out_q_int_rad_h is not None and step_q_int_rad is not None:
                out_q_int_rad_h.append(step_q_int_rad)
        else:
            # Legacy fallback when per-source gains are not supplied
            sust_decay = math.exp(-t_mid_s / 7200.0)
            burst_decay = math.exp(-t_mid_s / 600.0)
            q_int_h.append(
                [
                    q_sust_vec[i] * sust_decay + q_burst_vec[i] * burst_decay
                    for i in range(len(config.zones))
                ]
            )
            if out_q_int_rad_h is not None:
                out_q_int_rad_h.append(
                    [q_rad_vec[i] * sust_decay for i in range(len(config.zones))]
                )

    pv_surplus_h: list[float] = []
    has_live_pv = (telemetry.grid_export_w is not None) or (telemetry.pv_power_w is not None)
    fc_next = telemetry.pv_forecast_next_hour_w
    if tuning.pv_installed_kwp > 0.0 and pv_phys_h[1] > 150.0 and fc_next is not None:
        pv_scale = clamp(fc_next / pv_phys_h[1], 0.35, 1.8)
    else:
        pv_scale = 1.0

    for k in range(n_steps):
        if k == 0:
            if has_live_pv:
                surplus_k = compute_pv_surplus_now(telemetry, tuning)
            elif fc_next is not None:
                surplus_k = max(0.0, fc_next - tuning.pv_baseload_w)
            else:
                surplus_k = max(0.0, pv_phys_h[0] - tuning.pv_baseload_w)
        elif k <= 2:
            if fc_next is not None:
                surplus_k = max(0.0, fc_next - tuning.pv_baseload_w)
            else:
                surplus_k = max(0.0, pv_phys_h[k] - tuning.pv_baseload_w)
        else:
            if tuning.pv_installed_kwp > 0.0:
                surplus_k = max(0.0, pv_phys_h[k] * pv_scale - tuning.pv_baseload_w)
            else:
                surplus_k = 0.0
        pv_surplus_h.append(surplus_k)

    mean_ghi = sum(ghi_vals) / len(ghi_vals) if ghi_vals else 0.0
    return t_out_h, q_sol_h, q_int_h, mean_ghi, step_local_hours, pv_surplus_h


def generate_candidate_vectors(
    config: SystemConfig,
    eligible: list[bool],
    fallback_vec: list[bool],
    eff_ctrl_safe_w: float = 0.0,
    require_safe_always: bool = False,
    pad_priorities: list[float] | None = None,
) -> list[list[bool]]:
    """Enumerate feasible valve vectors (exact up to 7 zones, greedy neighborhood above)."""
    n = len(config.zones)
    if n == 0:
        return []

    def _is_feasible(vec: list[bool]) -> bool:
        if not all((not vec[i]) or eligible[i] for i in range(n)):
            return False
        if eff_ctrl_safe_w <= 1e-6:
            return True
        w = sum(z.hydraulic_weight for z, u in zip(config.zones, vec) if u)
        if require_safe_always:
            return (w + 1e-6) >= eff_ctrl_safe_w
        return (not any(vec)) or ((w + 1e-6) >= eff_ctrl_safe_w)

    prios = pad_priorities if pad_priorities is not None else [0.0] * n
    if n <= 7:
        cands: list[list[bool]] = []
        for mask in range(1 << n):
            vec = [bool((mask >> i) & 1) for i in range(n)]
            if _is_feasible(vec):
                cands.append(vec)
        if cands:
            return cands
        fb = [v and e for v, e in zip(fallback_vec, eligible)]
        if eff_ctrl_safe_w > 1e-6 and (require_safe_always or any(fb)):
            fb = pad_to_safe_flow(fb, config, eligible, eff_ctrl_safe_w, prios)
        return [fb]

    # Fallback for >7 zones: baseline + all eligible + all closed + single-bit toggles (+ safe-flow padded)
    base = [v and e for v, e in zip(fallback_vec, eligible)]
    raw: list[list[bool]] = [
        base,
        [False] * n,
        [e for e in eligible],
    ]
    for i in range(n):
        if not eligible[i]:
            continue
        v = base[:]
        v[i] = not v[i]
        raw.append(v)
    if eff_ctrl_safe_w > 1e-6:
        padded_extra = [
            pad_to_safe_flow(v, config, eligible, eff_ctrl_safe_w, prios)
            for v in raw
        ]
        raw.extend(padded_extra)

    seen: set[tuple[bool, ...]] = set()
    cands = []
    for v in raw:
        tv = tuple(v)
        if tv not in seen and _is_feasible(v):
            seen.add(tv)
            cands.append(v)
    if not cands:
        fb = pad_to_safe_flow(base, config, eligible, eff_ctrl_safe_w, prios)
        cands.append(fb)
    return cands
