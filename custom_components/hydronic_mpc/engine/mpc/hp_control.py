"""Heat-pump required return temperature and bounded curve-offset / brine-trim control."""
from __future__ import annotations

from ..comfort import clamp
from ..models import SystemConfig, TelemetrySnapshot, ZoneConfig
from ..observer import CoupledThermalObserver


def compute_required_return_temp(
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
    """Estimate required hydronic return temperature (°C) over the next 4h.

    Uses calling/open zones when any are open so closed coasting zones do not drag
    the curve down. When no controlled zones demand heat, evaluates steady-state
    envelope demand at nominal daytime setpoints to protect Always-On or open
    uncontrolled loops (or returns None when always_on_weight == 0 and nothing calls).
    """
    tuning = config.tuning
    n_steps = len(t_out_h)
    if n_steps == 0:
        return None
    steps_4h = min(n_steps, max(1, 240 // max(10, tuning.step_minutes)))
    t_out_4h = sum(t_out_h[:steps_4h]) / steps_4h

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

    all_reqs: list[tuple[ZoneConfig, float]] = []
    primary_reqs: list[tuple[ZoneConfig, float]] = []
    for i in eval_indices:
        z = config.zones[i]
        q_sol_4h = 0.8 * (sum(q_sol_h[k][i] for k in range(steps_4h)) / steps_4h)
        q_int_4h = 0.9 * (sum(q_int_h[k][i] for k in range(steps_4h)) / steps_4h) + z.base_gain_w
        u_eff = z.u_out_wk * observer.u_out_scale.get(z.id, 1.0)

        if use_open_only:
            step_targets: list[float] = []
            for k in range(steps_4h):
                if use_zone_sched and is_eco_hold_h is not None and comfort_h is not None:
                    if schedule_enabled and is_eco_hold_h[k][i]:
                        sb_val = eff_setback_h[k][i] if eff_setback_h is not None else 0.0
                        step_targets.append(comfort_h[k][i] - sb_val)
                    else:
                        step_targets.append(0.5 * (low_h[k][i] + high_h[k][i]))
                elif (
                    schedule_enabled
                    and z.night_setback_c > 0.0
                    and phase_h is not None
                    and (
                        phase_h[k] == "night"
                        or (
                            phase_h[k] == "day"
                            and hrs_to_ev_h is not None
                            and pv_cov_h is not None
                            and hrs_to_ev_h[k] > sync_ramp_h
                            and pv_cov_h[k] <= 0.25
                        )
                    )
                ):
                    sb_val = eff_setback_h[k][i] if eff_setback_h is not None else z.night_setback_c
                    step_targets.append(z.target_heat_c - sb_val)
                else:
                    step_targets.append(0.5 * (low_h[k][i] + high_h[k][i]))
            target_i = sum(step_targets) / steps_4h
            q_steady_w = (
                u_eff * (target_i - t_out_4h)
                - q_sol_4h
                - q_int_4h
                - 0.5 * observer.d_bias[i]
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
            q_req_w = max(0.0, q_steady_w + 0.35 * q_recharge_w)
        else:
            # All controlled valves closed: protect Always-On loops via nominal steady demand
            target_i = z.target_heat_c
            q_steady_w = (
                u_eff * (target_i - t_out_4h)
                - q_sol_4h
                - q_int_4h
                - 0.5 * observer.d_bias[i]
            )
            q_req_w = max(0.0, q_steady_w)

        if q_req_w <= 0.0:
            t_req_i = target_i
        else:
            dt_sa = q_req_w / max(20.0, z.g_sa_wk)
            t_req_i = target_i + 1.5 + 3.5 * dt_sa
        t_req_i = clamp(t_req_i, 18.0, 38.0)
        all_reqs.append((z, t_req_i))
        if z.hydraulic_weight >= 1.5:
            primary_reqs.append((z, t_req_i))

    if primary_reqs:
        w_sum = sum(z.hydraulic_weight for z, _ in primary_reqs)
        base_req = sum(z.hydraulic_weight * r for z, r in primary_reqs) / max(0.1, w_sum)
        small_max = max(
            (r for z, r in all_reqs if z.hydraulic_weight < 1.5),
            default=base_req,
        )
        extra_pull = clamp(small_max - base_req, 0.0, 0.5)
        req_temp = base_req + extra_pull
    else:
        w_sum = sum(z.hydraulic_weight for z, _ in all_reqs)
        req_temp = sum(z.hydraulic_weight * r for z, r in all_reqs) / max(0.1, w_sum)

    return round(clamp(req_temp, 18.0, 38.0), 2)


def _evaluate_brine_trim(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    now_ts: float,
    cur_offset: float,
    budget_ok: bool,
    can_enter_offset: bool,
    brine_trim_active: bool,
    brine_trim_offset_k: float | None,
    comp_stopped_ts: float | None,
) -> tuple[tuple[float | None, bool, float | None] | None, bool, bool]:
    """Evaluate Priority 1 brine-drop long-cycle trim.

    Returns (early_return, bypass_cooldown, bypass_budget).
    """
    tuning = config.tuning
    if tuning.brine_cycle_trim_enabled:
        if telemetry.compressor_on:
            if brine_trim_active:
                held = (
                    brine_trim_offset_k
                    if brine_trim_offset_k is not None
                    else max(-3.0, min(-0.5, tuning.brine_trim_max_offset_k))
                )
                if budget_ok and abs(held - cur_offset) >= 0.4:
                    return (held, True, held), False, False
                return (None, True, held), False, False

            cycle_age_s = (
                telemetry.compressor_cycle_age_s
                if telemetry.compressor_cycle_age_s is not None
                else telemetry.heating_cycle_age_s
            )
            age_min = cycle_age_s / 60.0 if cycle_age_s is not None else 0.0
            drop_k = telemetry.brine_drop_k
            if (
                drop_k is not None
                and age_min >= float(tuning.brine_trim_min_minutes)
                and drop_k >= float(tuning.brine_trim_drop_k)
            ):
                trim_k = round(
                    max(-3.0, min(-0.5, tuning.brine_trim_max_offset_k)) * 2.0
                ) / 2.0
                enter_ok = can_enter_offset if abs(cur_offset) < 0.25 else budget_ok
                if enter_ok:
                    write_k = trim_k if abs(trim_k - cur_offset) >= 0.4 else None
                    return (write_k, True, trim_k), False, False
                return (None, False, None), False, False
        elif brine_trim_active:
            rest_elapsed_s = (
                (now_ts - comp_stopped_ts) if comp_stopped_ts is not None else 0.0
            )
            hold_elapsed = rest_elapsed_s >= (float(tuning.brine_trim_hold_minutes) * 60.0)
            if not hold_elapsed:
                return (None, True, brine_trim_offset_k), False, False
            return None, True, True
    elif brine_trim_active:
        return None, True, True
    return None, False, False


def _is_pv_boost_eligible(
    config: SystemConfig,
    telemetry: TelemetrySnapshot,
    schedule_enabled: bool,
    phase_0: str,
    pv_cov_0: float,
    final_valves: dict[str, bool] | None,
    cur_ops: list[float] | None,
    open_uncontrolled_w: float,
) -> bool:
    """Return True when daytime PV surplus and open precharge headroom justify a curve boost."""
    if not (
        schedule_enabled
        and phase_0 == "day"
        and pv_cov_0 >= 0.70
        and not telemetry.compressor_on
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
    if (pv_open_w + open_uncontrolled_w) >= config.tuning.min_active_flow_weight and pv_zones:
        mean_headroom = sum(z.hydraulic_weight * h for z, h in pv_zones) / max(
            0.1, sum(z.hydraulic_weight for z, _ in pv_zones)
        )
        return mean_headroom >= 0.25
    return False


def compute_curve_offset_nudge(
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
    """Compute bounded HP curve offset recommendation and brine-trim hold state."""
    del brine_trim_open_w  # Preserved for signature compatibility
    tuning = config.tuning
    if telemetry.luxtronik_offset_k is None:
        return None, brine_trim_active, brine_trim_offset_k
    recent = [ts for ts in write_history if (now_ts - ts) < 86400.0]
    budget_ok = len(recent) < tuning.max_luxtronik_writes_per_day
    can_enter_offset = (
        (len(recent) + 1) < tuning.max_luxtronik_writes_per_day
        if tuning.max_luxtronik_writes_per_day >= 2
        else budget_ok
    )
    cooldown_ok = (not recent) or (
        (now_ts - max(recent)) >= tuning.luxtronik_cooldown_hours * 3600.0
    )
    cur_offset = (
        telemetry.luxtronik_offset_k if telemetry.luxtronik_offset_k is not None else 0.0
    )

    # Priority 1: Optional Brine-Drop Long-Cycle Trim
    early_return, bypass_cooldown, bypass_budget = _evaluate_brine_trim(
        config,
        telemetry,
        now_ts,
        cur_offset,
        budget_ok,
        can_enter_offset,
        brine_trim_active,
        brine_trim_offset_k,
        comp_stopped_ts,
    )
    if early_return is not None:
        return early_return

    active = [
        (z, peaks_6h[i] - z.target_heat_c)
        for i, z in enumerate(config.zones)
        if z.hvac_mode == "heat"
    ]
    if not active:
        return None, False, None

    pv_boost_eligible = _is_pv_boost_eligible(
        config,
        telemetry,
        schedule_enabled,
        phase_0,
        pv_cov_0,
        final_valves,
        cur_ops,
        open_uncontrolled_w,
    )

    # Priority 2: Curve tracking when hp_target_temp is configured + optional PV boost
    if telemetry.hp_target_temp_unavailable:
        return None, False, None
    no_aoz = max(0.0, tuning.always_on_weight) <= 1e-6
    if no_aoz and open_w <= 1e-6 and open_uncontrolled_w <= 1e-6:
        target_offset = tuning.luxtronik_suppress_offset_k
        if is_heating_now and target_offset > cur_offset:
            target_offset = cur_offset
    elif telemetry.hp_target_temp is not None and required_return_temp_c is not None:
        if open_w <= 1e-6:
            target_offset = 0.0
        else:
            upper_bound = tuning.luxtronik_boost_offset_k if no_aoz else 0.0
            base_curve_temp = telemetry.hp_target_temp - cur_offset
            raw_offset = required_return_temp_c - base_curve_temp
            raw_clamped = clamp(raw_offset, tuning.luxtronik_suppress_offset_k, upper_bound)
            if (
                not pv_boost_eligible
                and not bypass_cooldown
                and abs(raw_clamped - cur_offset) < 0.45
            ):
                target_offset = cur_offset
            else:
                stepped = round(raw_clamped * 2.0) / 2.0
                target_offset = clamp(
                    stepped,
                    tuning.luxtronik_suppress_offset_k,
                    upper_bound,
                )
            if pv_boost_eligible:
                target_offset = max(target_offset, tuning.luxtronik_boost_offset_k)
            if is_heating_now and target_offset > cur_offset:
                target_offset = cur_offset
    else:
        # Legacy surplus/deficit fallback when no HP curve target entity is linked
        min_surplus = min(s for _, s in active)
        mean_surplus = sum(z.hydraulic_weight * s for z, s in active) / max(
            0.1, sum(z.hydraulic_weight for z, _ in active)
        )
        target_offset = 0.0
        if min_surplus > 0.45:
            target_offset = tuning.luxtronik_suppress_offset_k
        elif mean_surplus < -0.40 and not telemetry.compressor_on:
            target_offset = tuning.luxtronik_boost_offset_k
        elif pv_boost_eligible:
            target_offset = tuning.luxtronik_boost_offset_k

    if abs(target_offset - cur_offset) < 0.4:
        return None, False, None

    is_restoring = (abs(cur_offset) >= 0.4) and (abs(target_offset) < abs(cur_offset))
    if not cooldown_ok and not bypass_cooldown:
        return None, False, None

    if bypass_budget or is_restoring:
        return target_offset, False, None
    if abs(cur_offset) < 0.25:
        return (target_offset if can_enter_offset else None), False, None
    return (target_offset if budget_ok else None), False, None
