"""Heating MPC step power model, horizon candidate rollout, and diagnostic coast rollout."""
from __future__ import annotations

from dataclasses import dataclass

from ..comfort import clamp
from ..thermal import compute_ufh_power_w, step_thermal_model
from .bounds import ComfortBounds, HeatingContext
from .horizon import pad_to_safe_flow


@dataclass
class RolloutResult:
    """Best candidate decision and 6h diagnostic peaks from horizon rollout."""

    best_cost: float
    best_vec: list[bool]
    best_peaks: list[float]
    best_end_op: list[float]
    best_overheats: list[bool]
    coast_peaks: list[float] | None
    coast_overheats: list[bool] | None


def compute_future_valves(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    cand: list[bool],
    ta: list[float],
    ts: list[float],
    k: int,
    t_win_pre: float,
    t_wall_pre: float,
) -> list[bool]:
    """Determine valve vector u_k for rollout step k (committed for k < commit_steps, closed-loop after)."""
    config = ctx.config
    n = len(config.zones)
    if k < ctx.commit_steps:
        return cand

    if not ctx.schedule_enabled:
        u_k = [
            cand[i]
            and (
                ctx.zone_t_op(i, ta[i], ts[i], t_win_pre, t_wall_pre)
                < bounds.high_h[k][i]
            )
            for i in range(n)
        ]
    else:
        u_k = []
        hrs_to_ev_k = bounds.hrs_to_ev_h[k]
        phase_k = bounds.phase_h[k]
        for i, z in enumerate(config.zones):
            if not ctx.eligible[i]:
                u_k.append(False)
                continue
            t_op_cur = ctx.zone_t_op(i, ta[i], ts[i], t_win_pre, t_wall_pre)
            if ctx.use_zone_sched:
                assert ctx.zone_schedule_h is not None
                sk = ctx.zone_schedule_h[k][i]
                if sk.mode == "eco" and not bounds.is_ramp_h[k][i] and bounds.pv_cov_h[k] <= 0.25:
                    u_k.append(t_op_cur < bounds.low_h[k][i] + 0.08)
                elif sk.mode == "eco" and bounds.is_ramp_h[k][i]:
                    u_k.append(
                        (t_op_cur < bounds.low_h[k][i])
                        or (t_op_cur < bounds.comfort_h[k][i])
                    )
                elif bounds.pv_cov_h[k] > 0.25 and z.pv_precharge_max_c > 0.0:
                    u_k.append(
                        (t_op_cur < bounds.low_h[k][i])
                        or (cand[i] and t_op_cur < bounds.high_h[k][i])
                    )
                else:
                    u_k.append(t_op_cur < bounds.comfort_h[k][i])
            elif phase_k == "night":
                u_k.append(t_op_cur < bounds.low_h[k][i] + 0.08)
            elif phase_k == "day":
                u_k.append(
                    (t_op_cur < bounds.low_h[k][i])
                    or (hrs_to_ev_k <= bounds.sync_ramp_h and t_op_cur < z.target_heat_c)
                    or (
                        cand[i]
                        and bounds.pv_cov_h[k] > 0.25
                        and z.pv_precharge_max_c > 0.0
                        and t_op_cur < bounds.high_h[k][i]
                    )
                )
            else:  # "evening"
                u_k.append(t_op_cur < bounds.comfort_h[k][i])

    if ctx.eff_ctrl_safe_w > 1e-6 and (
        config.tuning.min_safe_flow_mode == "always" or any(u_k)
    ):
        prios_k = [
            bounds.high_h[k][i] - ctx.zone_t_op(i, ta[i], ts[i], t_win_pre, t_wall_pre)
            for i in range(n)
        ]
        u_k = pad_to_safe_flow(u_k, config, ctx.eligible, ctx.eff_ctrl_safe_w, prios_k)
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
    n = len(config.zones)

    open_w_k = sum(z.hydraulic_weight for z, u in zip(config.zones, u_k) if u)
    cand_total_w = ctx.ao_w + open_w_k + ctx.open_unctrl_w
    q_per_w = max(
        0.0,
        ((ctx.u_always + ctx.u_ctrl_sum) / max(1.0, ctx.total_house_w))
        * (ctx.t_curve_ref - ctx.t_out_h[k]),
    )
    active_per_w = 0.0
    if include_active_floor and k == 0 and ctx.is_heating_now:
        actual_w = (
            float(ctx.telemetry.hp_heat_output_w)
            if (ctx.telemetry.hp_heat_output_w and ctx.telemetry.hp_heat_output_w > 500.0)
            else tuning.nominal_hp_power_w
        )
        cur_total_w = ctx.ao_w + ctx.cur_open_w + ctx.open_unctrl_w
        eff_denom = max(cur_total_w, cand_total_w)
        active_per_w = (0.40 * actual_w / eff_denom) if eff_denom > 1e-6 else 0.0

    if any(u_k):
        base_per_w = max(q_per_w, active_per_w)
        hp_per_w_nom = tuning.nominal_hp_power_w / max(1.0, ctx.total_house_w)
        zone_per_w: list[float] = []
        ctrl_heat_sum = 0.0
        for i, z in enumerate(config.zones):
            if u_k[i]:
                q_loss_i = max(0.0, ctx.u_ctrl_eff[i] * (ctx.t_curve_ref - ctx.t_out_h[k]))
                ts_eq_i = ctx.t_curve_ref + q_loss_i / max(10.0, z.g_sa_wk)
                def_i = clamp(ts_eq_i - ts[i], -0.8, 2.0)
                z_pw = max(0.55 * q_per_w, q_per_w + 0.15 * hp_per_w_nom * def_i)
                z_pw = max(z_pw, active_per_w)
                zone_per_w.append(z_pw)
                ctrl_heat_sum += z.hydraulic_weight * z_pw
            else:
                zone_per_w.append(base_per_w)

        ao_heat = (ctx.ao_w + ctx.open_unctrl_w) * base_per_w
        total_raw_heat = ao_heat + ctrl_heat_sum
        cap_scale = (
            tuning.nominal_hp_power_w / total_raw_heat
            if total_raw_heat > tuning.nominal_hp_power_w
            else 1.0
        )
        q_ufh: list[float] = []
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
        return q_ufh

    if cand_total_w <= 1e-6:
        return [0.0] * n

    q_curve = q_per_w * cand_total_w
    hp_w_fb = clamp(q_curve, 0.0, 0.35 * tuning.nominal_hp_power_w)
    hp_w = max(hp_w_fb, active_per_w * cand_total_w)
    return compute_ufh_power_w(
        config, u_k, hp_w, open_uncontrolled_weight=ctx.open_unctrl_w
    )


def _score_candidate_terminal(
    ctx: HeatingContext,
    bounds: ComfortBounds,
    cand: list[bool],
    peaks: list[float],
    any_open: bool,
) -> float:
    """Compute candidate-level bonuses and hydraulic/dwell/mid-cycle penalties."""
    config = ctx.config
    tuning = config.tuning
    n = len(config.zones)
    cost = 0.0

    # Cold & cloudy keep-open bonus for non-overheating zones
    if ctx.is_cold_cloudy:
        non_overheat_open_w = sum(
            z.hydraulic_weight
            for i, (z, u) in enumerate(zip(config.zones, cand))
            if u
            and max(ctx.cur_ops[i], peaks[i]) <= bounds.comfort_h[0][i] + 0.20
            and (ctx.cur_vec[i] or ctx.cur_ops[i] < bounds.comfort_h[0][i])
            and (
                not ctx.schedule_enabled
                or (
                    (not bounds.is_mode_eco_h[0][i])
                    and (
                        not bounds.has_setback_i[i]
                        or (
                            (
                                ctx.zone_schedule_h[0][i].hrs_to_step_down is None
                                or ctx.zone_schedule_h[0][i].hrs_to_step_down > 1.5
                            )
                            if ctx.use_zone_sched and ctx.zone_schedule_h is not None
                            else bounds.hrs_to_night_h[0] > 1.5
                        )
                    )
                )
                or (ctx.is_heating_now and not bounds.has_setback_i[i])
            )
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

    # Comfort cycle-start co-opening: small/ready comfort zones join an active/calling cycle
    if ctx.schedule_enabled and not (ctx.is_heating_now and ctx.mid_cycle_mature):
        cand_open_w = sum(
            z.hydraulic_weight for z, u in zip(config.zones, cand) if u
        )
        if (cand_open_w + ctx.open_unctrl_w) >= tuning.min_active_flow_weight and any(
            u and (ctx.cur_ops[j] < bounds.low_h[0][j] or ctx.cur_vec[j])
            for j, u in enumerate(cand)
        ):
            ev_ready_count = sum(
                1
                for i, (z, u) in enumerate(zip(config.zones, cand))
                if u
                and z.hvac_mode == "heat"
                and (not bounds.is_mode_eco_h[0][i])
                and (not bounds.is_down_1h_h[0][i])
                and ctx.cur_ops[i] < bounds.comfort_h[0][i]
                and max(ctx.cur_ops[i], peaks[i]) <= bounds.high_h[0][i]
            )
            cost -= (tuning.switch_penalty + 0.025) * ev_ready_count

    # Night / Eco coast-down: proactively close setback zones comfortably above floor
    if ctx.schedule_enabled:
        coast_close_cost = max(0.035, tuning.switch_penalty + 0.015)
        for i, z in enumerate(config.zones):
            eco_coast_eligible = (
                (bounds.is_eco_hold_h[0][i] and bounds.has_setback_i[i])
                if ctx.use_zone_sched
                else (bounds.phase_h[0] == "night" and z.night_setback_c > 0.0)
            )
            if (
                cand[i]
                and eco_coast_eligible
                and max(ctx.cur_ops[i], peaks[i]) > bounds.low_h[0][i] + 0.15
            ):
                cost += coast_close_cost

    # Minimum active flow penalty (prevent 1-2 loop solo short-cycling without drafting overheated zones)
    open_ctrl_w = sum(
        z.hydraulic_weight
        for i, (z, u) in enumerate(zip(config.zones, cand))
        if u and ctx.cur_ops[i] <= bounds.high_h[0][i]
    )
    open_soft_w = open_ctrl_w + ctx.open_unctrl_w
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
    skip_soft_for_safe_idle = ctx.force_safe_always and not any_open_wants_heat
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
        if cand[i] != ctx.cur_vec[i]:
            cost += tuning.switch_penalty
            if (ctx.now_ts - ctx.last_change_ts.get(z.id, 0.0)) < ctx.dwell_s:
                cost += 0.35
            if ctx.is_heating_now and ctx.cur_vec[i] and not cand[i]:
                in_setback_hold = (
                    ctx.schedule_enabled
                    and bounds.has_setback_i[i]
                    and bounds.is_eco_hold_h[0][i]
                )
                night_upper = (
                    bounds.comfort_h[0][i] - bounds.eff_setback_h[0][i] + tuning.deadband_c
                )
                allow_night_close = in_setback_hold and (
                    ctx.cur_ops[i] >= night_upper - 0.10 or peaks[i] >= night_upper
                )
                mid_close_ceil = (
                    bounds.high_h[0][i]
                    if (ctx.schedule_enabled and bounds.pv_cov_h[0] > 0.25 and z.pv_precharge_max_c > 0.0)
                    else min(bounds.high_h[0][i], bounds.comfort_h[0][i])
                )
                if (
                    not allow_night_close
                    and ctx.cur_ops[i] < mid_close_ceil
                    and peaks[i] <= bounds.high_h[0][i]
                ):
                    cost += tuning.mid_cycle_close_penalty
            if ctx.is_heating_now and ctx.mid_cycle_mature and (not ctx.cur_vec[i]) and cand[i]:
                open_thresh = (
                    bounds.comfort_h[0][i] - tuning.deadband_c - 0.25
                    if (ctx.schedule_enabled and bounds.is_ramp_h[0][i])
                    else (
                        bounds.low_h[0][i] - 0.20
                        if ctx.schedule_enabled
                        else z.target_heat_c - 0.50
                    )
                )
                if ctx.cur_ops[i] > open_thresh and (
                    ctx.cur_open_w == 0.0
                    or (ctx.cur_open_w + ctx.open_unctrl_w) >= tuning.min_active_flow_weight
                ):
                    cost += tuning.mid_cycle_open_penalty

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
    best_end_op = [ctx.observer.t_air[i] for i in range(n)]
    coast_peaks: list[float] | None = None
    best_overheats = [ctx.cur_ops[i] > bounds.high_h[0][i] for i in range(n)]
    coast_overheats: list[bool] | None = None

    for cand in cands:
        ta = ctx.observer.t_air[:]
        ts = ctx.observer.t_slab[:]
        db = ctx.observer.d_bias[:]
        any_open = any(cand)

        cost = 0.0
        peaks = ctx.cur_ops[:]
        end_op = ctx.cur_ops[:]
        overheats_6h = [ctx.cur_ops[i] > bounds.high_h[0][i] for i in range(n)]

        for k in range(ctx.n_steps):
            t_win_pre = ctx.telemetry.outdoor_temp if k == 0 else ctx.t_out_h[k - 1]
            t_wall_pre = ctx.t_out_wall_0 if k == 0 else ctx.t_out_wall_h[k - 1]
            u_k = compute_future_valves(ctx, bounds, cand, ta, ts, k, t_win_pre, t_wall_pre)
            q_ufh = compute_step_ufh_power(ctx, u_k, ts, k, include_active_floor=True)
            ta, ts, db = step_thermal_model(
                config,
                ta,
                ts,
                db,
                ctx.step_s,
                q_ufh,
                ctx.q_sol_h[k],
                ctx.q_int_h[k],
                ctx.t_out_h[k],
                u_out_scales=ctx.u_scales,
            )

            # Later steps slightly discounted
            disc = 0.94 ** k
            for i, z in enumerate(config.zones):
                if z.hvac_mode != "heat":
                    continue
                t_op = ctx.zone_t_op(i, ta[i], ts[i], ctx.t_out_h[k], ctx.t_out_wall_h[k])
                if k < ctx.steps_6h and t_op > peaks[i]:
                    peaks[i] = t_op
                if k < ctx.steps_6h and t_op > bounds.high_h[k][i]:
                    overheats_6h[i] = True
                if k == ctx.n_steps - 1:
                    end_op[i] = t_op

                if t_op > bounds.high_h[k][i]:
                    cost += (
                        disc
                        * (ctx.zone_weights[i] / ctx.total_zone_w)
                        * tuning.overheat_weight
                        * ((t_op - bounds.high_h[k][i]) ** 2)
                    )
                elif t_op < bounds.low_h[k][i]:
                    if ctx.use_zone_sched:
                        floor_guard = bounds.is_eco_hold_h[k][i] and bounds.has_setback_i[i]
                    else:
                        floor_guard = bounds.phase_h[k] == "night" and z.night_setback_c > 0.0
                    under_w = (
                        tuning.underheat_weight * 2.5
                        if (ctx.schedule_enabled and floor_guard and k < ctx.commit_steps + 2)
                        else tuning.underheat_weight
                    )
                    cost += (
                        disc
                        * (ctx.zone_weights[i] / ctx.total_zone_w)
                        * under_w
                        * ((bounds.low_h[k][i] - t_op) ** 2)
                    )

            if ctx.schedule_enabled:
                if bounds.has_pv_in_horizon:
                    q_ctrl_k = sum(
                        q_ufh[i]
                        for i, z in enumerate(config.zones)
                        if z.hvac_mode == "heat"
                    )
                    p_frac_k = q_ctrl_k / max(1000.0, tuning.nominal_hp_power_w)
                    elec_price_k = 1.0 - 0.20 * bounds.pv_cov_h[k]
                    cost += 0.04 * elec_price_k * p_frac_k
                if ctx.use_zone_sched:
                    open_setback_w_k = sum(
                        z.hydraulic_weight
                        for i, (z, u) in enumerate(zip(config.zones, u_k))
                        if u and bounds.is_eco_hold_h[k][i] and bounds.has_setback_i[i]
                    )
                    if open_setback_w_k > 0.0:
                        cost += 0.012 * (open_setback_w_k / ctx.max_ctrl_w)
                elif (
                    bounds.phase_h[k] == "day"
                    and bounds.pv_cov_h[k] < 0.25
                    and bounds.hrs_to_ev_h[k] > bounds.sync_ramp_h
                ):
                    open_setback_w_k = sum(
                        z.hydraulic_weight
                        for i, (z, u) in enumerate(zip(config.zones, u_k))
                        if u and z.night_setback_c > 0.0
                    )
                    cost += 0.012 * (open_setback_w_k / ctx.max_ctrl_w)

        cost += _score_candidate_terminal(ctx, bounds, cand, peaks, any_open)

        if not any_open:
            coast_peaks = peaks[:]
            coast_overheats = overheats_6h[:]
        if cost < best_cost:
            best_cost = cost
            best_vec = cand
            best_peaks = peaks
            best_end_op = end_op
            best_overheats = overheats_6h

    return RolloutResult(
        best_cost=best_cost,
        best_vec=best_vec,
        best_peaks=best_peaks,
        best_end_op=best_end_op,
        best_overheats=best_overheats,
        coast_peaks=coast_peaks,
        coast_overheats=coast_overheats,
    )


def run_coast_rollout(
    ctx: HeatingContext,
    bounds: ComfortBounds,
) -> tuple[list[float], list[bool]]:
    """Run a pure 6h coasting rollout (all controlled valves closed) for overheat diagnostics."""
    config = ctx.config
    n = len(config.zones)
    ta_c = ctx.observer.t_air[:]
    ts_c = ctx.observer.t_slab[:]
    db_c = ctx.observer.d_bias[:]
    coast_peaks = ctx.cur_ops[:]
    coast_overheats = [ctx.cur_ops[i] > bounds.high_h[0][i] for i in range(n)]
    coast_u = [False] * n
    for k in range(ctx.steps_6h):
        q_ufh_c = compute_step_ufh_power(ctx, coast_u, ts_c, k, include_active_floor=False)
        ta_c, ts_c, db_c = step_thermal_model(
            config,
            ta_c,
            ts_c,
            db_c,
            ctx.step_s,
            q_ufh_c,
            ctx.q_sol_h[k],
            ctx.q_int_h[k],
            ctx.t_out_h[k],
            u_out_scales=ctx.u_scales,
        )
        for i, z in enumerate(config.zones):
            if z.hvac_mode != "heat":
                continue
            t_op_c = ctx.zone_t_op(i, ta_c[i], ts_c[i], ctx.t_out_h[k], ctx.t_out_wall_h[k])
            if t_op_c > coast_peaks[i]:
                coast_peaks[i] = t_op_c
            if t_op_c > bounds.high_h[k][i]:
                coast_overheats[i] = True
    return coast_peaks, coast_overheats
