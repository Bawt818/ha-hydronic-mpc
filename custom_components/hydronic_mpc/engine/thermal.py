"""Coupled multi-zone 2-node (Air + Slab) + disturbance bias thermal model."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .models import SystemConfig

SOLAR_SLAB_FRACTION = 0.35
_SOLAR_AIR_FRACTION = 1.0 - SOLAR_SLAB_FRACTION
RADIANT_GAIN_SLAB_FRACTION = 0.25


@dataclass(frozen=True, slots=True)
class ThermalStepParams:
    """Precomputed step-invariant thermal network coefficients for repeated rollouts."""

    n: int
    n_sub: int
    decay: float
    decay_neg: float
    dt_over_c_slab: tuple[float, ...]
    dt_over_c_air: tuple[float, ...]
    g_sa: tuple[float, ...]
    u_out: tuple[float, ...]
    ambient_coupling: tuple[float, ...]
    base_gain: tuple[float, ...]
    edge_pairs: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True, slots=True)
class CompiledPassThroughZone:
    """Precomputed pass-through weight rules for one controlled zone for a tick."""

    static_weight: float
    any_other_weight: float
    ctrl_triggers: tuple[tuple[int, float], ...]


def prepare_thermal_step_params(
    config: SystemConfig,
    dt_s: float,
    u_out_scales: list[float] | None = None,
    tau_d_s: float = 10800.0,
    tau_d_neg_s: float = 43200.0,
) -> ThermalStepParams:
    """Precompute step-invariant thermal arrays and coupling edges for a given dt_s."""
    n = len(config.zones)
    if n == 0 or dt_s <= 0.0:
        return ThermalStepParams(
            n=n,
            n_sub=0,
            decay=1.0,
            decay_neg=1.0,
            dt_over_c_slab=(),
            dt_over_c_air=(),
            g_sa=(),
            u_out=(),
            ambient_coupling=(),
            base_gain=(),
            edge_pairs=(),
        )

    n_sub = max(1, int(math.ceil(dt_s / 300.0)))
    sub_dt = dt_s / n_sub
    decay = math.exp(-sub_dt / tau_d_s)
    decay_neg = math.exp(-sub_dt / tau_d_neg_s)

    z_idx = config.zone_index()
    edge_pairs: list[tuple[int, int, float]] = []
    for c in config.couplings:
        ia = z_idx.get(c.zone_a)
        ib = z_idx.get(c.zone_b)
        if ia is not None and ib is not None and ia != ib:
            edge_pairs.append((ia, ib, c.conductance_wk))

    return ThermalStepParams(
        n=n,
        n_sub=n_sub,
        decay=decay,
        decay_neg=decay_neg,
        dt_over_c_slab=tuple(sub_dt / (z.c_slab_mj_k * 1e6) for z in config.zones),
        dt_over_c_air=tuple(sub_dt / (z.c_air_mj_k * 1e6) for z in config.zones),
        g_sa=tuple(z.g_sa_wk for z in config.zones),
        u_out=tuple(
            z.u_out_wk * (u_out_scales[i] if u_out_scales else 1.0)
            for i, z in enumerate(config.zones)
        ),
        ambient_coupling=tuple(max(0.0, z.ambient_coupling_wk) for z in config.zones),
        base_gain=tuple(z.base_gain_w for z in config.zones),
        edge_pairs=tuple(edge_pairs),
    )


def compile_pass_through_plan(
    config: SystemConfig,
    open_uncontrolled_ids: set[str] | frozenset[str] | None = None,
    open_uncontrolled_weight: float = 0.0,
) -> tuple[CompiledPassThroughZone, ...]:
    """Compile per-zone pass-through links to integer-indexed rules for fast rollout."""
    ao_w = max(0.0, config.tuning.always_on_weight)
    base_other_flow = ao_w + max(0.0, float(open_uncontrolled_weight))
    # Preserve first-match semantics if zone IDs were ever duplicated
    first_idx: dict[str, int] = {}
    for j, oz in enumerate(config.zones):
        first_idx.setdefault(oz.id, j)

    plan: list[CompiledPassThroughZone] = []
    for i, z in enumerate(config.zones):
        if z.pass_through_links:
            static_w = 0.0
            any_other_w = 0.0
            triggers: list[tuple[int, float]] = []
            for link in z.pass_through_links:
                if link.weight <= 0.0:
                    continue
                src = link.source
                if src == "__aoz__":
                    if ao_w > 1e-6:
                        static_w += link.weight
                elif src == "__any__":
                    if base_other_flow > 1e-6:
                        static_w += link.weight
                    else:
                        any_other_w += link.weight
                elif open_uncontrolled_ids is not None and src in open_uncontrolled_ids:
                    static_w += link.weight
                else:
                    j = first_idx.get(src)
                    if j is not None and j != i:
                        triggers.append((j, link.weight))
            plan.append(CompiledPassThroughZone(static_w, any_other_w, tuple(triggers)))
        elif z.pass_through_weight > 0.0:
            if base_other_flow > 1e-6:
                plan.append(CompiledPassThroughZone(z.pass_through_weight, 0.0, ()))
            else:
                plan.append(CompiledPassThroughZone(0.0, z.pass_through_weight, ()))
        else:
            plan.append(CompiledPassThroughZone(0.0, 0.0, ()))
    return tuple(plan)


def eval_pass_through_weight(
    pt: CompiledPassThroughZone,
    zone_idx: int,
    valve_open: list[bool],
    open_ctrl_weight: float,
    zone_hyd_weight: float,
) -> float:
    """Evaluate active pass-through weight for one zone using its compiled rule."""
    total = pt.static_weight
    if pt.any_other_weight > 0.0:
        other_ctrl = open_ctrl_weight - (zone_hyd_weight if valve_open[zone_idx] else 0.0)
        if other_ctrl > 1e-6:
            total += pt.any_other_weight
    if pt.ctrl_triggers:
        for src_idx, w in pt.ctrl_triggers:
            if valve_open[src_idx]:
                total += w
    return total


def resolve_zone_pass_through_weight(
    config: SystemConfig,
    zone_idx: int,
    valve_open: list[bool],
    open_uncontrolled_ids: set[str] | frozenset[str] | None = None,
    open_uncontrolled_weight: float = 0.0,
) -> float:
    """Return active pass-through pipe weight for zone_idx given current open sources."""
    z = config.zones[zone_idx]
    ao_w = max(0.0, config.tuning.always_on_weight)
    if z.pass_through_links:
        total = 0.0
        for link in z.pass_through_links:
            if link.weight <= 0.0:
                continue
            src = link.source
            if src == "__aoz__":
                if ao_w > 1e-6:
                    total += link.weight
            elif src == "__any__":
                other_ctrl = sum(
                    oz.hydraulic_weight
                    for j, (oz, is_open) in enumerate(zip(config.zones, valve_open))
                    if j != zone_idx and is_open
                )
                if ao_w + max(0.0, float(open_uncontrolled_weight)) + other_ctrl > 1e-6:
                    total += link.weight
            elif open_uncontrolled_ids is not None and src in open_uncontrolled_ids:
                total += link.weight
            else:
                for j, (oz, is_open) in enumerate(zip(config.zones, valve_open)):
                    if j != zone_idx and oz.id == src and is_open:
                        total += link.weight
                        break
        return total

    if z.pass_through_weight <= 0.0:
        return 0.0
    other_ctrl = sum(
        oz.hydraulic_weight
        for j, (oz, is_open) in enumerate(zip(config.zones, valve_open))
        if j != zone_idx and is_open
    )
    other_flow = ao_w + max(0.0, float(open_uncontrolled_weight)) + other_ctrl
    return z.pass_through_weight if other_flow > 1e-6 else 0.0


def compute_ufh_power_w(
    config: SystemConfig,
    valve_open: list[bool],
    hp_heat_w: float,
    open_uncontrolled_weight: float = 0.0,
    open_uncontrolled_ids: set[str] | frozenset[str] | None = None,
    *,
    pass_through_plan: tuple[CompiledPassThroughZone, ...] | None = None,
) -> list[float]:
    """Distribute heat pump thermal power across always-on + uncontrolled + open controlled zones."""
    n = len(config.zones)
    if n == 0 or hp_heat_w <= 0.0:
        return [0.0] * n

    ao_w = max(0.0, config.tuning.always_on_weight)
    unctrl_w = max(0.0, float(open_uncontrolled_weight))
    open_weight = sum(
        z.hydraulic_weight for z, is_open in zip(config.zones, valve_open) if is_open
    )
    total_open = ao_w + unctrl_w + open_weight
    if total_open <= 1e-6:
        return [0.0] * n

    inv_total = 1.0 / total_open
    out = [0.0] * n
    if pass_through_plan is not None:
        for i, z in enumerate(config.zones):
            hw = z.hydraulic_weight
            own_w = hw if valve_open[i] else 0.0
            pass_w = eval_pass_through_weight(
                pass_through_plan[i], i, valve_open, open_weight, hw
            )
            frac = (own_w + pass_w) * inv_total
            out[i] = hp_heat_w * (1.0 if frac > 1.0 else frac)
        return out

    for i, (z, is_open) in enumerate(zip(config.zones, valve_open)):
        own_w = z.hydraulic_weight if is_open else 0.0
        pass_w = resolve_zone_pass_through_weight(
            config,
            i,
            valve_open,
            open_uncontrolled_ids=open_uncontrolled_ids,
            open_uncontrolled_weight=unctrl_w,
        )
        frac = (own_w + pass_w) * inv_total
        out[i] = hp_heat_w * (1.0 if frac > 1.0 else frac)
    return out


def step_thermal_model_prepared(
    params: ThermalStepParams,
    t_air: list[float],
    t_slab: list[float],
    d_bias: list[float],
    q_ufh: list[float],
    q_sol: list[float],
    q_int: list[float],
    t_out: float,
    q_int_rad: list[float] | None = None,
    t_amb: float = 21.0,
) -> tuple[list[float], list[float], list[float]]:
    """Advance coupled 2-node thermal network using precomputed ThermalStepParams."""
    n = params.n
    if n == 0 or params.n_sub == 0:
        return t_air[:], t_slab[:], d_bias[:]

    ta = t_air[:]
    ts = t_slab[:]
    db = d_bias[:]
    ta_next = [0.0] * n
    ts_next = [0.0] * n
    db_next = [0.0] * n

    dt_c_slab = params.dt_over_c_slab
    dt_c_air = params.dt_over_c_air
    g_sa = params.g_sa
    u_out = params.u_out
    g_amb = params.ambient_coupling
    base_gain = params.base_gain
    edge_pairs = params.edge_pairs
    decay = params.decay
    decay_neg = params.decay_neg
    has_edges = bool(edge_pairs)

    if q_int_rad is not None:
        q_rad_slab = [
            RADIANT_GAIN_SLAB_FRACTION * min(max(0.0, q_int_rad[i]), max(0.0, q_int[i]))
            for i in range(n)
        ]
    else:
        q_rad_slab = [0.0] * n
    q_slab_in = [q_ufh[i] + SOLAR_SLAB_FRACTION * q_sol[i] + q_rad_slab[i] for i in range(n)]
    q_air_const = [
        _SOLAR_AIR_FRACTION * q_sol[i] + (q_int[i] - q_rad_slab[i]) + base_gain[i]
        for i in range(n)
    ]

    if has_edges:
        q_cpl = [0.0] * n
        for _ in range(params.n_sub):
            for i in range(n):
                q_cpl[i] = 0.0
            for ia, ib, g_ij in edge_pairs:
                flow = g_ij * (ta[ib] - ta[ia])
                q_cpl[ia] += flow
                q_cpl[ib] -= flow

            for i in range(n):
                ta_cur = ta[i]
                ts_cur = ts[i]
                q_sa_i = g_sa[i] * (ts_cur - ta_cur)
                ts_i = ts_cur + dt_c_slab[i] * (q_slab_in[i] - q_sa_i)
                ta_i = ta_cur + dt_c_air[i] * (
                    q_sa_i
                    - u_out[i] * (ta_cur - t_out)
                    - g_amb[i] * (ta_cur - t_amb)
                    + q_cpl[i]
                    + q_air_const[i]
                    + db[i]
                )
                db_i = db[i] * (decay_neg if db[i] < 0.0 else decay)

                if ts_i < 5.0:
                    ts_i = 5.0
                elif ts_i > 50.0:
                    ts_i = 50.0
                if ta_i < 5.0:
                    ta_i = 5.0
                elif ta_i > 40.0:
                    ta_i = 40.0
                if db_i < -1500.0:
                    db_i = -1500.0
                elif db_i > 1500.0:
                    db_i = 1500.0

                ts_next[i] = ts_i
                ta_next[i] = ta_i
                db_next[i] = db_i

            ta, ta_next = ta_next, ta
            ts, ts_next = ts_next, ts
            db, db_next = db_next, db
    else:
        for _ in range(params.n_sub):
            for i in range(n):
                ta_cur = ta[i]
                ts_cur = ts[i]
                q_sa_i = g_sa[i] * (ts_cur - ta_cur)
                ts_i = ts_cur + dt_c_slab[i] * (q_slab_in[i] - q_sa_i)
                ta_i = ta_cur + dt_c_air[i] * (
                    q_sa_i
                    - u_out[i] * (ta_cur - t_out)
                    - g_amb[i] * (ta_cur - t_amb)
                    + q_air_const[i]
                    + db[i]
                )
                db_i = db[i] * (decay_neg if db[i] < 0.0 else decay)

                if ts_i < 5.0:
                    ts_i = 5.0
                elif ts_i > 50.0:
                    ts_i = 50.0
                if ta_i < 5.0:
                    ta_i = 5.0
                elif ta_i > 40.0:
                    ta_i = 40.0
                if db_i < -1500.0:
                    db_i = -1500.0
                elif db_i > 1500.0:
                    db_i = 1500.0

                ts_next[i] = ts_i
                ta_next[i] = ta_i
                db_next[i] = db_i

            ta, ta_next = ta_next, ta
            ts, ts_next = ts_next, ts
            db, db_next = db_next, db

    return ta, ts, db


def step_thermal_model(
    config: SystemConfig,
    t_air: list[float],
    t_slab: list[float],
    d_bias: list[float],
    dt_s: float,
    q_ufh: list[float],
    q_sol: list[float],
    q_int: list[float],
    t_out: float,
    u_out_scales: list[float] | None = None,
    tau_d_s: float = 10800.0,
    tau_d_neg_s: float = 43200.0,
    *,
    params: ThermalStepParams | None = None,
    q_int_rad: list[float] | None = None,
    t_amb: float | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Advance coupled 2-node thermal network by dt_s seconds using sub-stepped Euler."""
    if params is None:
        params = prepare_thermal_step_params(
            config, dt_s, u_out_scales=u_out_scales, tau_d_s=tau_d_s, tau_d_neg_s=tau_d_neg_s
        )
    eff_t_amb = config.ambient_temp_c if t_amb is None else float(t_amb)
    return step_thermal_model_prepared(
        params,
        t_air,
        t_slab,
        d_bias,
        q_ufh,
        q_sol,
        q_int,
        t_out,
        q_int_rad=q_int_rad,
        t_amb=eff_t_amb,
    )
