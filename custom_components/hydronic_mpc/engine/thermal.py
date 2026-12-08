"""Coupled multi-zone 2-node (Air + Slab) + disturbance bias thermal model."""
from __future__ import annotations

import math

from .models import SystemConfig

SOLAR_SLAB_FRACTION = 0.35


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

    out = [0.0] * n
    for i, (z, is_open) in enumerate(zip(config.zones, valve_open)):
        own_w = z.hydraulic_weight if is_open else 0.0
        pass_w = resolve_zone_pass_through_weight(
            config,
            i,
            valve_open,
            open_uncontrolled_ids=open_uncontrolled_ids,
            open_uncontrolled_weight=unctrl_w,
        )
        eff_w = own_w + pass_w
        out[i] = hp_heat_w * min(1.0, eff_w / total_open)
    return out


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
) -> tuple[list[float], list[float], list[float]]:
    """Advance coupled 2-node thermal network by dt_s seconds using sub-stepped Euler."""
    n = len(config.zones)
    if n == 0 or dt_s <= 0.0:
        return t_air[:], t_slab[:], d_bias[:]

    n_sub = max(1, int(math.ceil(dt_s / 300.0)))
    sub_dt = dt_s / n_sub
    decay = math.exp(-sub_dt / tau_d_s)

    ta = t_air[:]
    ts = t_slab[:]
    db = d_bias[:]

    z_idx = config.zone_index()
    edge_pairs: list[tuple[int, int, float]] = []
    for c in config.couplings:
        ia = z_idx.get(c.zone_a)
        ib = z_idx.get(c.zone_b)
        if ia is not None and ib is not None and ia != ib:
            edge_pairs.append((ia, ib, c.conductance_wk))

    c_slab = [z.c_slab_mj_k * 1e6 for z in config.zones]
    c_air = [z.c_air_mj_k * 1e6 for z in config.zones]
    g_sa = [z.g_sa_wk for z in config.zones]
    u_out = [
        z.u_out_wk * (u_out_scales[i] if u_out_scales else 1.0)
        for i, z in enumerate(config.zones)
    ]
    base_gain = [z.base_gain_w for z in config.zones]

    for _ in range(n_sub):
        q_cpl = [0.0] * n
        for ia, ib, g_ij in edge_pairs:
            flow = g_ij * (ta[ib] - ta[ia])
            q_cpl[ia] += flow
            q_cpl[ib] -= flow

        ta_next = [0.0] * n
        ts_next = [0.0] * n
        db_next = [0.0] * n

        for i in range(n):
            q_sa_i = g_sa[i] * (ts[i] - ta[i])
            q_out_i = u_out[i] * (ta[i] - t_out)
            q_sol_slab = SOLAR_SLAB_FRACTION * q_sol[i]
            q_sol_air = (1.0 - SOLAR_SLAB_FRACTION) * q_sol[i]
            ts_i = ts[i] + (sub_dt / c_slab[i]) * (q_ufh[i] + q_sol_slab - q_sa_i)
            ta_i = ta[i] + (sub_dt / c_air[i]) * (
                q_sa_i - q_out_i + q_cpl[i] + q_sol_air + q_int[i] + base_gain[i] + db[i]
            )
            ts_next[i] = max(5.0, min(50.0, ts_i))
            ta_next[i] = max(5.0, min(40.0, ta_i))
            db_next[i] = max(-1500.0, min(1500.0, db[i] * decay))

        ta, ts, db = ta_next, ts_next, db_next

    return ta, ts, db
