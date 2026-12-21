"""Heating MPC step power model, horizon candidate rollout, and diagnostic coast rollout."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..comfort import clamp
from ..heat_source import estimate_cop
from ..thermal import (
    compute_ufh_power_w,
    eval_pass_through_weight,
    step_thermal_model_prepared,
)
from .bounds import ComfortBounds, HeatingContext, is_cold_keep_open_eligible
from .horizon import pad_to_safe_flow


GAIN_DWELL_BYPASS_MIN_W = 150.0
GAIN_DWELL_BYPASS_AIR_RATE_K_H = 0.5  # 0.5 K/h air-node heating rate


@dataclass
class RolloutResult:
    """Best candidate decision and 6h diagnostic peaks from horizon rollout."""

    best_cost: float
    best_vec: list[bool]
    best_peaks: list[float]
    best_overheats: list[bool]
    coast_peaks: list[float] | None
    coast_overheats: list[bool] | None
    best_trajectory: list[list[float]] | None = None
    gain_dwell_bypass: list[bool] = field(default_factory=list)


def compute_future_valves(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    cand: list[bool],
    ta: list[float],
    ts: list[float],
    k: int,
    t_win_pre: float,
    t_wall_pre: float,
    pre_ops: list[float] | None = None,
) -> list[bool]:
    """Determine valve vector u_k for rollout step k (committed for k < commit_steps, closed-loop after).

    If ``pre_ops`` is supplied, it must contain valid operative temperatures for every
    heat-eligible zone (non-heat entries may be placeholder 0.0 because ``cand[i]`` and
    ``ctx.eligible[i]`` are only True for heat zones).
    """
    if k < ctx.commit_steps:
        return cand

    config = ctx.config
    n = len(config.zones)
    high_k = bounds.high_h[k]
    ops = (
        pre_ops
        if pre_ops is not None
        else [ctx.op_temp_coeffs[i].compute(ta[i], ts[i], t_win_pre, t_wall_pre) for i in range(n)]
    )

    if not ctx.schedule_enabled:
        if ctx.has_thermal_cost_var:
            price_pre = k < len(bounds.price_precharge_h) and bounds.price_precharge_h[k]
            low_k = bounds.low_h[k]
            comfort_k = bounds.comfort_h[k]
            u_k = [
                ctx.eligible[i]
                and (
                    (ops[i] < low_k[i])
                    or (price_pre and ops[i] < high_k[i])
                    or (cand[i] and ops[i] < comfort_k[i])
                )
                for i in range(n)
            ]
        else:
            u_k = [cand[i] and (ops[i] < high_k[i]) for i in range(n)]
    else:
        u_k = [False] * n
        low_k = bounds.low_h[k]
        comfort_k = bounds.comfort_h[k]
        eligible = ctx.eligible
        pv_high = bounds.pv_cov_h[k] > 0.25
        pv_pos = ctx.pv_precharge_pos
        price_pre = (
            k < len(bounds.price_precharge_h) and bounds.price_precharge_h[k]
        )
        if ctx.use_zone_sched:
            assert ctx.zone_schedule_h is not None
            sched_k = ctx.zone_schedule_h[k]
            is_ramp_k = bounds.is_ramp_h[k]
            for i in range(n):
                if not eligible[i]:
                    continue
                t_op_cur = ops[i]
                sk = sched_k[i]
                if sk.mode == "eco":
                    if not is_ramp_k[i] and not pv_high:
                        u_k[i] = t_op_cur < low_k[i] + 0.08
                    elif is_ramp_k[i]:
                        u_k[i] = (t_op_cur < low_k[i]) or (t_op_cur < comfort_k[i])
                    elif pv_high and pv_pos[i]:
                        u_k[i] = (t_op_cur < low_k[i]) or (cand[i] and t_op_cur < high_k[i])
                    else:
                        u_k[i] = t_op_cur < comfort_k[i]
                elif (pv_high and pv_pos[i]) or price_pre:
                    u_k[i] = (t_op_cur < low_k[i]) or (cand[i] and t_op_cur < high_k[i])
                else:
                    u_k[i] = t_op_cur < comfort_k[i]
        else:
            phase_k = bounds.phase_h[k]
            if phase_k == "night":
                for i in range(n):
                    if eligible[i]:
                        u_k[i] = ops[i] < low_k[i] + 0.08
            elif phase_k == "day":
                in_sync_ramp = bounds.hrs_to_ev_h[k] <= bounds.sync_ramp_h
                targets = ctx.target_heat_c
                for i in range(n):
                    if not eligible[i]:
                        continue
                    t_op_cur = ops[i]
                    u_k[i] = (
                        (t_op_cur < low_k[i])
                        or (in_sync_ramp and t_op_cur < targets[i])
                        or (cand[i] and ((pv_high and pv_pos[i]) or price_pre) and t_op_cur < high_k[i])
                    )
            else:  # "evening"
                for i in range(n):
                    if eligible[i]:
                        u_k[i] = (
                            (ops[i] < comfort_k[i])
                            or (cand[i] and price_pre and ops[i] < high_k[i])
                        )

    eff_safe = ctx.eff_ctrl_safe_w
    if eff_safe > 1e-6:
        hyd_w = ctx.hyd_weights
        open_w = 0.0
        any_u = False
        for i in range(n):
            if u_k[i]:
                open_w += hyd_w[i]
                any_u = True
        if (config.tuning.min_safe_flow_mode == "always" or any_u) and (open_w + 1e-6 < eff_safe):
            prios_k = [high_k[i] - ops[i] for i in range(n)]
            u_k = pad_to_safe_flow(u_k, config, ctx.eligible, eff_safe, prios_k)
    return u_k


def compute_step_ufh_power(
    ctx: HeatingContext,
    u_k: list[bool],
    ts: list[float],
    k: int,
    *,
    include_active_floor: bool = True,
) -> list[float]:
    """Compute per-zone UFH thermal power (W) for rollout step k.

    This helper isolates the heat-source delivery model (weather-curve heat allocation,
    active compressor floor, slab-deficit pull, capacity clamping, and pass-through flow)
    from the horizon loop, providing the primary extension seam for inverter HP, ASHP,
    and parallel-buffer dynamics.
    """
    config = ctx.config
    tuning = config.tuning
    hyd_w = ctx.hyd_weights
    n = len(hyd_w)

    open_w_k = 0.0
    any_u = False
    for i in range(n):
        if u_k[i]:
            open_w_k += hyd_w[i]
            any_u = True

    ao_unctrl_w = ctx.ao_w + ctx.open_unctrl_w
    cand_total_w = ao_unctrl_w + open_w_k
    q_per_w = ctx.q_per_w_h[k]

    active_per_w = 0.0
    if include_active_floor and k == 0 and ctx.is_heating_now:
        cur_total_w = ao_unctrl_w + ctx.cur_open_w
        eff_denom = cur_total_w if cur_total_w >= cand_total_w else cand_total_w
        if eff_denom > 1e-6:
            if ctx.is_modulating:
                eff_min_w = (
                    ctx.eff_min_hp_power_w
                    if ctx.eff_min_hp_power_w > 0.0
                    else ctx.min_hp_power_w
                )
                floor_w = min(ctx.active_actual_w, eff_min_w)
                mod_floor_coeff = 0.40 - 0.15 * ctx.mod_regime_frac
                active_per_w = mod_floor_coeff * floor_w / eff_denom
            else:
                active_per_w = 0.40 * ctx.active_actual_w / eff_denom

    pt_plan = ctx.pass_through_plan
    nom_hp_w = tuning.nominal_hp_power_w
    duty_k = ctx.eff_duty_h[k] if k < len(ctx.eff_duty_h) else ctx.eff_duty_mean
    sustained_cap_w = duty_k * nom_hp_w
    step_cap_w = (
        min(nom_hp_w, max(sustained_cap_w, ctx.active_actual_w))
        if (k == 0 and ctx.is_heating_now)
        else sustained_cap_w
    )

    if any_u:
        base_per_w = q_per_w if q_per_w >= active_per_w else active_per_w
        min_z_pw = 0.55 * q_per_w
        slope = 0.15 * ctx.hp_per_w_nom
        ts_eq_k = ctx.ts_eq_h[k]
        zone_per_w = [base_per_w] * n
        ctrl_heat_sum = 0.0
        for i in range(n):
            if u_k[i]:
                def_i = ts_eq_k[i] - ts[i]
                if def_i < -0.8:
                    def_i = -0.8
                elif def_i > 2.0:
                    def_i = 2.0
                z_pw = q_per_w + slope * def_i
                if z_pw < min_z_pw:
                    z_pw = min_z_pw
                if z_pw < active_per_w:
                    z_pw = active_per_w
                zone_per_w[i] = z_pw
                ctrl_heat_sum += hyd_w[i] * z_pw

        total_raw_heat = ao_unctrl_w * base_per_w + ctrl_heat_sum
        cap_scale = step_cap_w / total_raw_heat if total_raw_heat > step_cap_w else 1.0
        q_ufh = [0.0] * n
        for i in range(n):
            hw = hyd_w[i]
            pass_w_k = eval_pass_through_weight(pt_plan[i], i, u_k, open_w_k, hw)
            own_heat = hw * zone_per_w[i] if u_k[i] else 0.0
            q_ufh[i] = (own_heat + pass_w_k * base_per_w) * cap_scale
        return q_ufh

    if cand_total_w <= 1e-6:
        return [0.0] * n

    q_curve = q_per_w * cand_total_w
    max_fb = 0.35 * nom_hp_w
    if q_curve < 0.0:
        hp_w_fb = 0.0
    elif q_curve > max_fb:
        hp_w_fb = max_fb
    else:
        hp_w_fb = q_curve
    act_total = active_per_w * cand_total_w
    hp_w = hp_w_fb if hp_w_fb >= act_total else act_total
    return compute_ufh_power_w(
        config,
        u_k,
        hp_w,
        open_uncontrolled_weight=ctx.open_unctrl_w,
        open_uncontrolled_ids=ctx.open_unctrl_ids,
        pass_through_plan=pt_plan,
    )


def _compute_gain_dwell_bypass(
    ctx: HeatingContext,
    bounds: ComfortBounds,
) -> list[bool]:
    """Identify open heating zones in dwell where a sustained high internal gain risks overheating."""
    config = ctx.config
    n = len(config.zones)
    if n == 0 or ctx.dwell_s <= 0.0 or not ctx.q_int_h:
        return [False] * n

    steps_1h = max(
        1, min(ctx.n_steps, len(ctx.q_int_h), int(round(3600.0 / max(1.0, ctx.step_s))))
    )
    candidates = [False] * n
    for i, z in enumerate(config.zones):
        if (
            not ctx.is_heat_zone[i]
            or not ctx.cur_vec[i]
            or (ctx.now_ts - ctx.last_change_ts.get(z.id, 0.0)) >= ctx.dwell_s
        ):
            continue
        gain_thresh_w = max(
            GAIN_DWELL_BYPASS_MIN_W,
            (GAIN_DWELL_BYPASS_AIR_RATE_K_H * max(0.2, z.c_air_mj_k) * 1e6) / 3600.0,
        )
        q_int_0 = ctx.q_int_h[0][i]
        q_int_1h_mean = sum(ctx.q_int_h[k][i] for k in range(steps_1h)) / steps_1h
        q_int_tail = ctx.q_int_h[steps_1h - 1][i]
        if (
            q_int_0 >= gain_thresh_w
            and q_int_1h_mean >= gain_thresh_w
            and (steps_1h < 2 or q_int_tail >= 0.5 * gain_thresh_w)
        ):
            candidates[i] = True

    if not any(candidates):
        return candidates

    # Run a single 6h keep-open rollout (holding current valves for commit_steps)
    # so preventable overheats (where closing stays within band) are still caught.
    cand = ctx.cur_vec[:]
    ta = ctx.observer.t_air[:]
    ts = ctx.observer.t_slab[:]
    db = ctx.observer.d_bias[:]
    prev_ops = ctx.cur_ops
    overheats = [ctx.cur_ops[i] > bounds.high_h[0][i] for i in range(n)]
    thermal_params = ctx.thermal_params
    op_coeffs = ctx.op_temp_coeffs
    is_heat = ctx.is_heat_zone
    t_out_0 = ctx.telemetry.outdoor_temp
    t_wall_0 = ctx.t_out_wall_0

    for k in range(ctx.steps_6h):
        t_win_pre = t_out_0 if k == 0 else ctx.t_out_h[k - 1]
        t_wall_pre = t_wall_0 if k == 0 else ctx.t_out_wall_h[k - 1]
        u_k = compute_future_valves(
            ctx, bounds, cand, ta, ts, k, t_win_pre, t_wall_pre, pre_ops=prev_ops
        )
        q_ufh = compute_step_ufh_power(ctx, u_k, ts, k, include_active_floor=(k == 0))
        t_out_k = ctx.t_out_h[k]
        t_wall_k = ctx.t_out_wall_h[k]
        q_rad_k = ctx.q_int_rad_h[k] if ctx.q_int_rad_h is not None else None
        ta, ts, db = step_thermal_model_prepared(
            thermal_params,
            ta,
            ts,
            db,
            q_ufh,
            ctx.q_sol_h[k],
            ctx.q_int_h[k],
            t_out_k,
            q_int_rad=q_rad_k,
            t_amb=ctx.t_amb,
        )
        high_k = bounds.high_h[k]
        step_ops = [0.0] * n
        for i in range(n):
            if not is_heat[i]:
                continue
            t_op = op_coeffs[i].compute(
                ta[i],
                ts[i],
                t_out_k,
                t_wall_k,
                q_rad_w=(q_rad_k[i] if q_rad_k is not None else 0.0),
            )
            step_ops[i] = t_op
            if t_op > high_k[i]:
                overheats[i] = True
        prev_ops = step_ops

    return [candidates[i] and overheats[i] for i in range(n)]


def _score_candidate_terminal(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    cand: list[bool],
    peaks: list[float],
    any_open: bool,
    overheats_6h: list[bool] | None = None,
    gain_dwell_bypass: list[bool] | None = None,
) -> float:
    """Compute candidate-level bonuses and hydraulic/dwell/mid-cycle penalties."""
    config = ctx.config
    tuning = config.tuning
    n = len(config.zones)
    cost = 0.0
    if overheats_6h is None:
        overheats_6h = [peaks[i] > bounds.high_h[0][i] for i in range(n)]

    # Cold & cloudy keep-open bonus for non-overheating zones (suppressed during peak price)
    price_peak_now = (
        ctx.has_price_variation
        and bool(ctx.price_factor_h)
        and ctx.price_factor_h[0] >= 1.15
    )
    if ctx.is_cold_cloudy and not price_peak_now:
        non_overheat_open_w = sum(
            z.hydraulic_weight
            for i, (z, u) in enumerate(zip(config.zones, cand))
            if u
            and max(ctx.cur_ops[i], peaks[i]) <= bounds.comfort_h[0][i] + 0.20
            and (ctx.cur_vec[i] or ctx.cur_ops[i] < bounds.comfort_h[0][i])
            and is_cold_keep_open_eligible(ctx, bounds, i)
        )
        cost -= tuning.cold_keep_open_bonus * (non_overheat_open_w / ctx.max_ctrl_w)

    # Daytime PV self-consumption pre-charge bonus within pre-charge cap
    if ctx.schedule_enabled and (ctx.use_zone_sched or bounds.phase_h[0] == "day") and bounds.pv_cov_h[0] > 0.25:
        pv_eligible_open_w = sum(
            z.hydraulic_weight
            for i, (z, u) in enumerate(zip(config.zones, cand))
            if u
            and z.pv_precharge_max_c > 0.0
            and max(ctx.cur_ops[i], peaks[i]) <= bounds.comfort_h[0][i] + z.pv_precharge_max_c
        )
        cost -= (
            tuning.pv_self_consumption_bonus
            * bounds.pv_cov_h[0]
            * (pv_eligible_open_w / ctx.max_ctrl_w)
        )

    # Post-DHW heating alignment bonus (gentle decay over post-DHW window)
    if ctx.post_dhw_frac > 0.0:
        post_dhw_open_w = 0.0
        for i, (z, u) in enumerate(zip(config.zones, cand)):
            if not u or z.hvac_mode != "heat":
                continue
            if max(ctx.cur_ops[i], peaks[i]) > bounds.high_h[0][i]:
                continue
            call_floor_i = (
                bounds.comfort_h[0][i] - tuning.deadband_c
                if (ctx.schedule_enabled and bounds.is_ramp_h[0][i])
                else bounds.low_h[0][i]
            )
            if ctx.schedule_enabled and bounds.has_setback_i[i]:
                if bounds.is_down_1h_h[0][i]:
                    continue
                if bounds.is_eco_hold_h[0][i]:
                    if ctx.cur_ops[i] > bounds.low_h[0][i] + 0.10:
                        continue
                elif ctx.cur_ops[i] > call_floor_i + 0.15:
                    continue
            elif ctx.cur_ops[i] > call_floor_i + 0.15:
                continue
            post_dhw_open_w += z.hydraulic_weight
        cost -= tuning.post_dhw_bonus * ctx.post_dhw_frac * (post_dhw_open_w / ctx.max_ctrl_w)

    # Synchronized pre-heat ramp co-opening bonus: bring ready setback zones in at cycle start
    if (
        ctx.schedule_enabled
        and bounds.pv_cov_h[0] <= 0.25
        and any(bounds.is_ramp_h[0])
        and not (ctx.is_heating_now and ctx.mid_cycle_mature)
    ):
        ramp_ready_count = sum(
            1
            for i, (z, u) in enumerate(zip(config.zones, cand))
            if u
            and z.hvac_mode == "heat"
            and bounds.is_ramp_h[0][i]
            and ctx.cur_ops[i] < bounds.comfort_h[0][i]
            and max(ctx.cur_ops[i], peaks[i]) <= bounds.high_h[0][i]
        )
        cost -= (tuning.switch_penalty + 0.025) * ramp_ready_count

    # Eligible active flow weight (closed zones >= comfort without PV precharge, or > high_h,
    # do not earn credit toward min_active_flow_weight or cycle-start co-opening).
    pv_active_0 = ctx.schedule_enabled and bounds.pv_cov_h[0] > 0.25
    open_ctrl_w = sum(
        z.hydraulic_weight
        for i, (z, u) in enumerate(zip(config.zones, cand))
        if u
        and (
            (ctx.cur_ops[i] <= bounds.high_h[0][i])
            if ctx.cur_vec[i]
            else (
                ctx.cur_ops[i] <= bounds.high_h[0][i]
                and not overheats_6h[i]
                and (
                    ctx.cur_ops[i] < bounds.comfort_h[0][i]
                    or (pv_active_0 and z.pv_precharge_max_c > 0.0)
                )
            )
        )
    )
    open_soft_w = open_ctrl_w + ctx.open_unctrl_w

    # Comfort cycle-start co-opening: small/ready comfort zones join an active/calling cycle
    batch_scale = 1.0 - ctx.mod_regime_frac if ctx.is_modulating else 1.0
    if ctx.schedule_enabled and not (ctx.is_heating_now and ctx.mid_cycle_mature):
        if open_soft_w >= tuning.min_active_flow_weight and any(
            u and (ctx.cur_ops[j] < bounds.low_h[0][j] or ctx.cur_vec[j])
            for j, u in enumerate(cand)
        ):
            co_peak_headroom = 0.10 * batch_scale
            co_bonus_extra = 0.025 + 0.035 * batch_scale
            ev_ready_count = sum(
                1
                for i, (z, u) in enumerate(zip(config.zones, cand))
                if u
                and z.hvac_mode == "heat"
                and (not bounds.is_mode_eco_h[0][i])
                and (not bounds.is_down_1h_h[0][i])
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
                and max(ctx.cur_ops[i], peaks[i])
                <= bounds.high_h[0][i]
                + (
                    co_peak_headroom
                    if ctx.cur_ops[i] < bounds.comfort_h[0][i] - 0.05
                    else 0.0
                )
            )
            eco_co_ready_count = sum(
                1
                for i, (z, u) in enumerate(zip(config.zones, cand))
                if u
                and z.hvac_mode == "heat"
                and bounds.eco_co_open_i[i]
                and (ctx.cur_vec[i] or not (ctx.is_heating_now and ctx.mid_cycle_mature))
                and max(ctx.cur_ops[i], peaks[i]) <= bounds.high_h[0][i]
                and any(
                    cand[j] and j != i and (ctx.cur_ops[j] < bounds.low_h[0][j] or ctx.cur_vec[j])
                    for j in range(n)
                )
            )
            cost -= (tuning.switch_penalty + co_bonus_extra) * (ev_ready_count + eco_co_ready_count)

    # Night / Eco coast-down & pre-bedtime down_1h hold:
    # proactively close setback zones comfortably above floor, and avoid freshly opening
    # a closed setback zone in the final 1h before Comfort -> Eco when already >= low_h.
    if ctx.schedule_enabled:
        coast_close_cost = max(0.035, tuning.switch_penalty + 0.015)
        open_count = sum(1 for u in cand if u)
        for i, z in enumerate(config.zones):
            eco_coast_eligible = (
                (bounds.is_eco_hold_h[0][i] and bounds.has_setback_i[i])
                if ctx.use_zone_sched
                else (bounds.phase_h[0] == "night" and z.night_setback_c > 0.0)
            )
            if (
                cand[i]
                and eco_coast_eligible
                and not (bounds.eco_co_open_i[i] and (open_count - 1) > 0)
                and ctx.cur_ops[i] > bounds.low_h[0][i] + 0.15
            ):
                cost += coast_close_cost
            elif (
                cand[i]
                and (not ctx.cur_vec[i])
                and bounds.is_down_1h_h[0][i]
                and bounds.has_setback_i[i]
                and ctx.cur_ops[i] >= bounds.low_h[0][i]
            ):
                cost += coast_close_cost

    # Minimum active flow penalty (prevent 1-2 loop solo short-cycling without drafting overheated zones)
    any_open_wants_heat = any(
        cand[i]
        and (
            ctx.cur_ops[i] < bounds.low_h[0][i]
            or (
                ctx.schedule_enabled
                and bounds.is_ramp_h[0][i]
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
            )
            or (
                ctx.schedule_enabled
                and bounds.pv_cov_h[0] > 0.25
                and config.zones[i].pv_precharge_max_c > 0.0
                and ctx.cur_ops[i] < bounds.high_h[0][i]
            )
            or (ctx.is_cold_cloudy and ctx.cur_ops[i] < bounds.comfort_h[0][i])
            or (ctx.post_dhw_frac > 0.0 and ctx.cur_ops[i] < bounds.low_h[0][i] + 0.15)
        )
        for i in range(n)
    )
    open_w_0 = sum(ctx.hyd_weights[i] for i in range(n) if cand[i])
    total_active_w_0 = ctx.ao_w + ctx.open_unctrl_w + open_w_0
    eff_min_w = (
        ctx.eff_min_hp_power_w if ctx.eff_min_hp_power_w > 0.0 else ctx.min_hp_power_w
    )
    cand_low_load_scale = 1.0
    if ctx.is_modulating:
        q_open_0 = total_active_w_0 * ctx.q_per_w_h[0]
        if eff_min_w <= 1e-6 or q_open_0 >= eff_min_w:
            cand_low_load_scale = 0.0
        else:
            cand_low_load_scale = max(0.0, min(1.0, (eff_min_w - q_open_0) / eff_min_w))

    defrost_flow_scale = (
        1.0
        if (ctx.in_defrost_band and total_active_w_0 < tuning.min_active_flow_weight)
        else 0.0
    )
    min_flow_scale = max(cand_low_load_scale, defrost_flow_scale)
    mid_cycle_scale = max(batch_scale, cand_low_load_scale)

    skip_soft_for_safe_idle = ctx.force_safe_always and not any_open_wants_heat
    if (
        any_open
        and not skip_soft_for_safe_idle
        and tuning.min_active_flow_weight > 0.0
        and open_soft_w < tuning.min_active_flow_weight
        and min_flow_scale > 0.0
    ):
        deficit_ratio = (
            tuning.min_active_flow_weight - open_soft_w
        ) / max(0.1, tuning.min_active_flow_weight)
        cost += min_flow_scale * tuning.min_flow_penalty * deficit_ratio

    # Regime A hydraulic slew-rate penalty (active only while heating to protect internal PID)
    if ctx.is_modulating and ctx.is_heating_now and ctx.mod_regime_frac > 0.0:
        dw_frac = abs(open_w_0 - ctx.cur_open_w) / max(0.1, ctx.max_ctrl_w)
        slew_w = 0.25 if ctx.has_active_hp_control else 0.35
        cost += slew_w * ctx.mod_regime_frac * (dw_frac * dw_frac)

    # Dwell time & mid-cycle stability penalties
    for i, z in enumerate(config.zones):
        if cand[i] != ctx.cur_vec[i]:
            cost += tuning.switch_penalty
            closed_mc_ts = ctx.mid_cycle_closed_ts.get(z.id)
            fast_reopen = (
                ctx.is_heating_now
                and (not ctx.cur_vec[i])
                and closed_mc_ts is not None
                and 0.0 <= (ctx.now_ts - closed_mc_ts) <= 600.0
                and ctx.cur_ops[i] < bounds.low_h[0][i]
                and peaks[i] <= bounds.high_h[0][i]
            )
            gain_bypass_close = (
                (not cand[i])
                and gain_dwell_bypass is not None
                and i < len(gain_dwell_bypass)
                and gain_dwell_bypass[i]
            )
            if not (cand[i] and fast_reopen) and not gain_bypass_close:
                if (ctx.now_ts - ctx.last_change_ts.get(z.id, 0.0)) < ctx.dwell_s:
                    cost += 0.35
            if ctx.is_heating_now and ctx.cur_vec[i] and not cand[i]:
                in_setback_hold = (
                    ctx.schedule_enabled
                    and bounds.has_setback_i[i]
                    and bounds.is_eco_hold_h[0][i]
                )
                night_upper = (
                    bounds.high_h[0][i]
                    if bounds.eco_co_open_i[i]
                    else (bounds.comfort_h[0][i] - bounds.eff_setback_h[0][i] + tuning.deadband_c)
                )
                allow_night_close = in_setback_hold and (
                    ctx.cur_ops[i] >= night_upper - 0.10 or peaks[i] >= night_upper
                )
                price_pre_0 = bool(bounds.price_precharge_h and bounds.price_precharge_h[0])
                mid_close_ceil = (
                    bounds.high_h[0][i]
                    if (
                        (ctx.schedule_enabled and bounds.pv_cov_h[0] > 0.25 and z.pv_precharge_max_c > 0.0)
                        or price_pre_0
                    )
                    else min(bounds.high_h[0][i], bounds.comfort_h[0][i])
                )
                mid_close_peak_ceil = bounds.high_h[0][i] + (
                    0.08 if (ctx.schedule_enabled and bounds.is_ramp_h[0][i]) else 0.0
                )
                if (
                    not allow_night_close
                    and not gain_bypass_close
                    and ctx.cur_ops[i] < mid_close_ceil
                    and peaks[i] <= mid_close_peak_ceil
                ):
                    cost += mid_cycle_scale * tuning.mid_cycle_close_penalty
            if ctx.is_heating_now and ctx.mid_cycle_mature and (not ctx.cur_vec[i]) and cand[i]:
                open_thresh = (
                    bounds.comfort_h[0][i] - tuning.deadband_c - 0.25
                    if (ctx.schedule_enabled and bounds.is_ramp_h[0][i])
                    else (
                        bounds.low_h[0][i] - 0.50
                        if ctx.schedule_enabled
                        else z.target_heat_c - 0.50
                    )
                )
                if ctx.cur_ops[i] > open_thresh and not fast_reopen:
                    cost += mid_cycle_scale * tuning.mid_cycle_open_penalty

    return cost


def evaluate_candidates(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    cands: list[list[bool]],
) -> RolloutResult:
    """Roll out every feasible valve candidate over the heating horizon and pick lowest cost."""
    config = ctx.config
    tuning = config.tuning
    n = len(config.zones)

    best_cost = float("inf")
    best_vec = cands[0][:] if cands else [v and e for v, e in zip(ctx.cur_vec, ctx.eligible)]
    best_peaks = [ctx.observer.t_air[i] for i in range(n)]
    coast_peaks: list[float] | None = None
    best_overheats = [ctx.cur_ops[i] > bounds.high_h[0][i] for i in range(n)]
    coast_overheats: list[bool] | None = None
    best_trajectory: list[list[float]] | None = None

    thermal_params = ctx.thermal_params
    op_coeffs = ctx.op_temp_coeffs
    disc_h = ctx.disc_h
    zone_w_frac = ctx.zone_w_frac
    is_heat = ctx.is_heat_zone
    hyd_w = ctx.hyd_weights
    night_sb_pos = ctx.night_setback_pos
    t_out_h = ctx.t_out_h
    t_out_wall_h = ctx.t_out_wall_h
    q_sol_h = ctx.q_sol_h
    q_int_h = ctx.q_int_h
    high_h = bounds.high_h
    low_h = bounds.low_h
    has_setback_i = bounds.has_setback_i
    is_eco_hold_h = bounds.is_eco_hold_h
    phase_h = bounds.phase_h
    pv_cov_h = bounds.pv_cov_h
    hrs_to_ev_h = bounds.hrs_to_ev_h
    sync_ramp_h = bounds.sync_ramp_h
    has_pv_in_horizon = bounds.has_pv_in_horizon
    eco_co_open_i = bounds.eco_co_open_i
    schedule_enabled = ctx.schedule_enabled
    use_zone_sched = ctx.use_zone_sched
    n_steps = ctx.n_steps
    steps_6h = ctx.steps_6h
    commit_steps = ctx.commit_steps
    guard_cutoff = commit_steps + 2
    overheat_w = tuning.overheat_weight
    underheat_w = tuning.underheat_weight
    underheat_w_guard = underheat_w * 2.5
    inv_nom_hp = 1.0 / max(1000.0, tuning.nominal_hp_power_w)
    inv_max_ctrl_w = 1.0 / ctx.max_ctrl_w
    t_out_0 = ctx.telemetry.outdoor_temp
    t_wall_0 = ctx.t_out_wall_0
    has_cop_var = ctx.has_cop_variation
    has_price_var = ctx.has_price_variation and tuning.price_weight > 0.0
    has_thermal_cost_var = ctx.has_thermal_cost_var
    th_cost_h = (
        ctx.thermal_cost_h
        if len(ctx.thermal_cost_h) == n_steps
        else (ctx.price_factor_h if len(ctx.price_factor_h) == n_steps else [1.0] * n_steps)
    )
    profile = tuning.heat_source_profile
    apply_mod_cop_penalty = bool(
        ctx.is_modulating and profile.is_heat_pump and ctx.mod_regime_frac > 0.0
    )
    ao_unctrl_w = ctx.ao_w + ctx.open_unctrl_w
    t_flow_base_h = (
        [clamp(24.0 + 0.55 * max(0.0, 20.0 - t_out_h[k]), 28.0, 45.0) for k in range(n_steps)]
        if apply_mod_cop_penalty
        else None
    )
    init_ta = ctx.observer.t_air
    init_ts = ctx.observer.t_slab
    init_db = ctx.observer.d_bias
    cur_ops = ctx.cur_ops
    init_overheats = [cur_ops[i] > high_h[0][i] for i in range(n)]
    gain_dwell_bypass = _compute_gain_dwell_bypass(ctx, bounds)

    for cand in cands:
        ta = init_ta[:]
        ts = init_ts[:]
        db = init_db[:]
        any_open = any(cand)

        cost = 0.0
        peaks = cur_ops[:]
        overheats_6h = init_overheats[:]
        prev_ops = cur_ops
        cand_traj: list[list[float]] = [cur_ops[:]]

        for k in range(n_steps):
            t_win_pre = t_out_0 if k == 0 else t_out_h[k - 1]
            t_wall_pre = t_wall_0 if k == 0 else t_out_wall_h[k - 1]
            u_k = compute_future_valves(
                ctx, bounds, cand, ta, ts, k, t_win_pre, t_wall_pre, pre_ops=prev_ops
            )
            q_ufh = compute_step_ufh_power(ctx, u_k, ts, k, include_active_floor=True)
            t_out_k = t_out_h[k]
            t_wall_k = t_out_wall_h[k]
            q_rad_k = ctx.q_int_rad_h[k] if ctx.q_int_rad_h is not None else None
            ta, ts, db = step_thermal_model_prepared(
                thermal_params,
                ta,
                ts,
                db,
                q_ufh,
                q_sol_h[k],
                q_int_h[k],
                t_out_k,
                q_int_rad=q_rad_k,
                t_amb=ctx.t_amb,
            )

            disc = disc_h[k]
            high_k = high_h[k]
            low_k = low_h[k]
            in_6h = k < steps_6h
            in_guard = schedule_enabled and k < guard_cutoff
            eco_hold_k = is_eco_hold_h[k] if use_zone_sched else None
            is_night_k = (not use_zone_sched) and (phase_h[k] == "night")
            # Non-heat entries stay 0.0; safe because cand[i] and ctx.eligible[i]
            # are only True for heat zones (is_heat[i]), so compute_future_valves
            # never reads pre_ops[i] for non-heat zones.
            step_ops = [0.0] * n

            for i in range(n):
                if not is_heat[i]:
                    continue
                t_op = op_coeffs[i].compute(
                    ta[i],
                    ts[i],
                    t_out_k,
                    t_wall_k,
                    q_rad_w=(q_rad_k[i] if q_rad_k is not None else 0.0),
                )
                step_ops[i] = t_op
                hi_i = high_k[i]
                if in_6h:
                    if t_op > peaks[i]:
                        peaks[i] = t_op
                    if t_op > hi_i:
                        overheats_6h[i] = True

                if t_op > hi_i:
                    diff = t_op - hi_i
                    cost += disc * zone_w_frac[i] * overheat_w * (diff * diff)
                elif t_op < low_k[i]:
                    if in_guard:
                        if use_zone_sched:
                            floor_guard = eco_hold_k[i] and has_setback_i[i]  # type: ignore[index]
                        else:
                            floor_guard = is_night_k and night_sb_pos[i]
                        under_w = underheat_w_guard if floor_guard else underheat_w
                    else:
                        under_w = underheat_w
                    diff = low_k[i] - t_op
                    cost += disc * zone_w_frac[i] * under_w * (diff * diff)

            if (
                (schedule_enabled and has_pv_in_horizon)
                or has_thermal_cost_var
                or apply_mod_cop_penalty
            ):
                q_ctrl_k = 0.0
                for i in range(n):
                    if is_heat[i] and prev_ops[i] >= low_k[i]:
                        q_ctrl_k += q_ufh[i]
                p_frac_k = q_ctrl_k * inv_nom_hp
                pv_c = pv_cov_h[k] if (schedule_enabled and has_pv_in_horizon) else 0.0
                th_k = th_cost_h[k] if has_thermal_cost_var else 1.0
                pv_eff_k = 0.80 * min(1.0, th_k)
                eff_th_k = (1.0 - pv_c) * th_k + pv_c * pv_eff_k
                mod_cop_mult_k = 1.0
                if apply_mod_cop_penalty and t_flow_base_h is not None:
                    open_w_k = ao_unctrl_w
                    avail_w_k = ao_unctrl_w
                    total_step_q_w = ao_unctrl_w * ctx.q_per_w_h[k]
                    for i in range(n):
                        if u_k[i]:
                            open_w_k += hyd_w[i]
                        total_step_q_w += q_ufh[i]
                        if (
                            ctx.eligible[i]
                            and prev_ops[i] <= high_k[i]
                            and not (use_zone_sched and eco_hold_k[i])  # type: ignore[index]
                        ):
                            avail_w_k += hyd_w[i]
                    step_load_frac_k = clamp(total_step_q_w * inv_nom_hp, 0.0, 1.0)
                    area_ratio = max(0.0, avail_w_k / max(0.1, open_w_k) - 1.0)
                    pinch_gain = 4.8 if ctx.has_active_hp_control else 4.0
                    dt_pinch_k = (
                        clamp(pinch_gain * step_load_frac_k * area_ratio, 0.0, 8.0)
                        * ctx.mod_regime_frac
                    )
                    cop_base_k = ctx.cop_h[k] if k < len(ctx.cop_h) else 3.5
                    cop_step_k = estimate_cop(
                        profile,
                        t_out_k,
                        t_flow_base_h[k] + dt_pinch_k,
                        ctx.telemetry.brine_in_temp,
                        load_frac=step_load_frac_k,
                    )
                    mod_cop_mult_k = max(1.0, cop_base_k / max(1.0, cop_step_k))
                energy_w = tuning.price_weight if has_price_var else 0.04
                cost += energy_w * (eff_th_k * mod_cop_mult_k) * p_frac_k
            if schedule_enabled and (
                use_zone_sched
                or (
                    phase_h[k] == "day"
                    and pv_cov_h[k] < 0.25
                    and hrs_to_ev_h[k] > sync_ramp_h
                )
            ):
                open_setback_w_k = 0.0
                any_other_open = sum(1 for u_val in u_k if u_val) > 1
                for i in range(n):
                    is_setback_i = (
                        bool(eco_hold_k[i] and has_setback_i[i])  # type: ignore[index]
                        if use_zone_sched
                        else night_sb_pos[i]
                    )
                    if (
                        u_k[i]
                        and is_setback_i
                        and prev_ops[i] >= low_k[i]
                        and not (k < commit_steps and eco_co_open_i[i] and any_other_open)
                    ):
                        open_setback_w_k += hyd_w[i]
                if open_setback_w_k > 0.0:
                    cost += 0.012 * (open_setback_w_k * inv_max_ctrl_w)

            prev_ops = step_ops
            cand_traj.append(step_ops)

        cost += _score_candidate_terminal(
            ctx,
            bounds,
            cand,
            peaks,
            any_open,
            overheats_6h,
            gain_dwell_bypass=gain_dwell_bypass,
        )

        if not any_open:
            coast_peaks = peaks[:]
            coast_overheats = overheats_6h[:]
        if cost < best_cost:
            best_cost = cost
            best_vec = cand
            best_peaks = peaks
            best_overheats = overheats_6h
            best_trajectory = cand_traj

    return RolloutResult(
        best_cost=best_cost,
        best_vec=best_vec,
        best_peaks=best_peaks,
        best_overheats=best_overheats,
        coast_peaks=coast_peaks,
        coast_overheats=coast_overheats,
        best_trajectory=best_trajectory,
        gain_dwell_bypass=gain_dwell_bypass,
    )


def run_coast_rollout(
    ctx: HeatingContext,
    bounds: ComfortBounds,
) -> tuple[list[float], list[bool]]:
    """Run a pure 6h coasting rollout (all controlled valves closed) for overheat diagnostics."""
    n = len(ctx.config.zones)
    ta_c = ctx.observer.t_air[:]
    ts_c = ctx.observer.t_slab[:]
    db_c = ctx.observer.d_bias[:]
    coast_peaks = ctx.cur_ops[:]
    coast_overheats = [ctx.cur_ops[i] > bounds.high_h[0][i] for i in range(n)]
    coast_u = [False] * n
    thermal_params = ctx.thermal_params
    op_coeffs = ctx.op_temp_coeffs
    is_heat = ctx.is_heat_zone
    for k in range(ctx.steps_6h):
        q_ufh_c = compute_step_ufh_power(ctx, coast_u, ts_c, k, include_active_floor=False)
        t_out_k = ctx.t_out_h[k]
        t_wall_k = ctx.t_out_wall_h[k]
        q_rad_k = ctx.q_int_rad_h[k] if ctx.q_int_rad_h is not None else None
        ta_c, ts_c, db_c = step_thermal_model_prepared(
            thermal_params,
            ta_c,
            ts_c,
            db_c,
            q_ufh_c,
            ctx.q_sol_h[k],
            ctx.q_int_h[k],
            t_out_k,
            q_int_rad=q_rad_k,
            t_amb=ctx.t_amb,
        )
        high_k = bounds.high_h[k]
        for i in range(n):
            if not is_heat[i]:
                continue
            t_op_c = op_coeffs[i].compute(
                ta_c[i],
                ts_c[i],
                t_out_k,
                t_wall_k,
                q_rad_w=(q_rad_k[i] if q_rad_k is not None else 0.0),
            )
            if t_op_c > coast_peaks[i]:
                coast_peaks[i] = t_op_c
            if t_op_c > high_k[i]:
                coast_overheats[i] = True
    return coast_peaks, coast_overheats
