"""Pure-Python reverse-mode adjoint system identification for Hydronic Coupled MPC."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any

from .models import (
    CouplingConfig,
    PassThroughLink,
    SystemConfig,
    UncontrolledZoneConfig,
    ZoneConfig,
)
from .observer import SOLAR_MULT_MAX, SOLAR_MULT_MIN
from .thermal import RADIANT_GAIN_SLAB_FRACTION, SOLAR_SLAB_FRACTION

_AIR_SOLAR_FRACTION = 1.0 - SOLAR_SLAB_FRACTION
_TEMP_MIN_C = 5.0
_TEMP_MAX_C = 40.0
_SLAB_MIN_C = 5.0
_SLAB_MAX_C = 50.0
_EVAL_OBS_K_AIR = 0.45
_EVAL_OBS_K_SLAB = 1.50
_FIRE_AIR_TRACK_K = 0.25


@dataclass
class CalibrationDataset:
    """5-minute aligned historical dataset ready for thermal model fitting."""

    dt_s: float
    timestamps: list[float]
    t_meas: list[list[float | None]]  # [T][N]
    valve_open: list[list[bool]]  # [T][N]
    uncontrolled_open: list[list[bool]]  # [T][U]
    hp_heat_w: list[float]  # [T]
    t_out: list[float]  # [T]
    q_sol_base: list[list[float]]  # [T][N] (with solar_mult = 1.0 for windowed zones)
    ghi_eff: list[float]  # [T] effective horizontal GHI (W/m^2)
    q_int: list[list[float]]  # [T][N] mapped explicit internal gains (W)
    valid_step: list[bool]  # [T] False across gaps, cooling, missing outdoor temp
    has_heat_output_sensor: bool = False
    cooling_excluded_steps: int = 0
    gain_excluded_steps: int = 0
    gain_excluded_names: list[str] = field(default_factory=list)
    loss_mask: list[bool] | None = None  # [T] False to exclude from loss while keeping rollout continuous
    zone_loss_mask: list[list[bool]] | None = None  # [T][N] per-zone loss mask
    air_track_zones: list[list[bool]] | None = None  # [T][N] gentle T_air tracking during active high-watt burns
    q_int_rad: list[list[float]] | None = None  # [T][N] radiant subset of explicit internal gains (W)
    t_amb: list[float] | None = None  # [T] optional house-core / ambient reference temp (°C)


@dataclass
class CalibrationOptions:
    """User-configurable calibration settings and optimizer hyperparameters."""

    fit_hydraulic_weights: bool = True
    fit_thermal_mass: bool = False
    fit_couplings: bool = True
    fit_pass_through: bool = True
    fit_solar: bool = True
    fit_base_gain: bool = True
    exclude_high_watt_gains: bool = True
    high_watt_gain_threshold_w: float = 1500.0
    high_watt_gain_cooldown_hours: float = 18.0
    n_iters: int = 160
    learning_rate: float = 0.05
    huber_delta_c: float = 0.5
    robust_loss: str = "annealed_cauchy"  # "huber" | "cauchy" | "annealed_cauchy"
    cauchy_scale_c: float = 0.35
    auto_detect_disturbances: bool = True
    staged_fitting: bool = True
    whole_house_u_anchor_weight: float = 0.02
    hydraulic_sum_anchor_weight: float = 0.04
    window_hours: int = 48
    window_stride_hours: int = 24
    warmup_hours: int = 4
    train_fraction: float = 0.70
    max_elapsed_s: float = 60.0
    target_zones: tuple[str, ...] | None = None


@dataclass
class ZoneDataStats:
    """Per-zone historical data coverage statistics."""

    zone_id: str
    zone_name: str
    valid_temp_fraction: float
    valve_open_fraction: float
    valve_transitions: int
    frozen_due_to_missing_data: bool = False
    frozen_by_selection: bool = False


@dataclass
class CalibrationDiagnostics:
    """Dataset quality metrics, warnings, and hard blocking errors."""

    total_hours: float
    usable_hours: float
    heating_hours: float
    cooling_excluded_hours: float
    t_out_min_c: float
    t_out_max_c: float
    t_out_span_c: float
    zone_stats: list[ZoneDataStats] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    blocking_errors: list[str] = field(default_factory=list)
    gain_excluded_hours: float = 0.0
    auto_disturbance_excluded_hours: float = 0.0
    gain_excluded_names: list[str] = field(default_factory=list)
    bound_hits: list[str] = field(default_factory=list)
    golden_episodes_used: int = 0
    golden_episodes_hours: float = 0.0


@dataclass
class ValidationMetrics:
    """Held-out evaluation metrics (RMSE in °C)."""

    rolling_4h_rmse_c: float
    rolling_6h_rmse_c: float
    open_loop_rmse_c: float
    per_zone_4h_rmse_c: dict[str, float] = field(default_factory=dict)
    per_zone_open_loop_rmse_c: dict[str, float] = field(default_factory=dict)


@dataclass
class CalibrationResult:
    """Complete outcome of historical model identification and validation."""

    success: bool
    improved: bool
    diagnostics: CalibrationDiagnostics
    baseline_metrics: ValidationMetrics | None = None
    calibrated_metrics: ValidationMetrics | None = None
    fitted_zones: list[ZoneConfig] = field(default_factory=list)
    fitted_uncontrolled_zones: list[UncontrolledZoneConfig] = field(default_factory=list)
    fitted_couplings: list[CouplingConfig] = field(default_factory=list)
    fitted_solar_mults: dict[str, float] = field(default_factory=dict)
    param_diffs: dict[str, Any] = field(default_factory=dict)
    iterations_run: int = 0
    elapsed_s: float = 0.0
    target_zones: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize result to JSON-compatible dict for HA service responses."""
        return {
            "success": self.success,
            "improved": self.improved,
            "target_zones": list(self.target_zones) if self.target_zones is not None else None,
            "iterations_run": self.iterations_run,
            "elapsed_s": round(self.elapsed_s, 3),
            "diagnostics": asdict(self.diagnostics),
            "baseline_metrics": asdict(self.baseline_metrics) if self.baseline_metrics else None,
            "calibrated_metrics": (
                asdict(self.calibrated_metrics) if self.calibrated_metrics else None
            ),
            "fitted_solar_mults": {
                k: round(v, 3) for k, v in self.fitted_solar_mults.items()
            },
            "param_diffs": self.param_diffs,
        }


@dataclass
class _ParamSlot:
    kind: str  # "log" | "linear" | "nonneg"
    idx: int
    theta0: float
    lo: float
    hi: float
    reg_weight: float
    orig_val: float
    active: bool = True


@dataclass
class _PassThroughSpec:
    zone_idx: int
    link_idx: int
    source: str
    src_ctrl_idx: int | None
    src_unctrl_idx: int | None
    prior_weight: float
    param_idx: int


@dataclass
class _ModelSpec:
    config: SystemConfig
    n_zones: int
    n_unctrl: int
    n_edges: int
    ao_w: float
    prior_weight_sum: float
    edge_pairs: list[tuple[int, int]]
    windowed_zones: list[bool]
    pt_specs: list[_PassThroughSpec]
    slots: list[_ParamSlot]
    w_ctrl_idx: list[int]
    w_unctrl_idx: list[int]
    c_slab_idx: list[int]
    c_air_idx: list[int]
    g_sa_idx: list[int]
    u_out_idx: list[int]
    g_amb_idx: list[int]
    g_edge_idx: list[int]
    sol_idx: list[int]
    b_int_idx: list[int]
    n_params: int
    frozen_zones: frozenset[int] = frozenset()


def analyze_dataset(
    config: SystemConfig,
    dataset: CalibrationDataset,
    zone_loss_mask: list[list[bool]] | None = None,
) -> tuple[CalibrationDiagnostics, set[int]]:
    """Inspect dataset coverage, identify bad sensors, and return diagnostics + frozen zones."""
    t_len = len(dataset.timestamps)
    n_zones = len(config.zones)
    dt_h = dataset.dt_s / 3600.0 if dataset.dt_s > 0 else 0.0
    total_hours = t_len * dt_h

    loss_mask = dataset.loss_mask
    valid_steps = [
        i
        for i, ok in enumerate(dataset.valid_step)
        if ok and (loss_mask is None or loss_mask[i])
    ]
    usable_hours = len(valid_steps) * dt_h
    heating_steps = sum(1 for i in valid_steps if dataset.hp_heat_w[i] > 1.0)
    heating_hours = heating_steps * dt_h
    cooling_hours = dataset.cooling_excluded_steps * dt_h
    gain_excluded_hours = dataset.gain_excluded_steps * dt_h

    t_outs = [dataset.t_out[i] for i in valid_steps if math.isfinite(dataset.t_out[i])]
    t_out_min = min(t_outs) if t_outs else 0.0
    t_out_max = max(t_outs) if t_outs else 0.0
    t_out_span = t_out_max - t_out_min

    warnings: list[str] = []
    blocking: list[str] = []
    frozen_zones: set[int] = set()
    zone_stats: list[ZoneDataStats] = []

    if n_zones == 0:
        blocking.append("No controlled zones are configured.")
    if usable_hours < 48.0:
        blocking.append(
            f"Only {usable_hours:.1f} h of usable heating/idle history found (minimum 48 h required)."
        )
    if heating_hours < 2.0:
        blocking.append(
            f"Only {heating_hours:.1f} h of active heating found (minimum 2.0 h required)."
        )

    n_valid_zones = 0
    eff_zm = zone_loss_mask if zone_loss_mask is not None else dataset.zone_loss_mask
    for zi, z in enumerate(config.zones):
        if not valid_steps:
            cov = 0.0
            open_frac = 0.0
            transitions = 0
        else:
            valid_cnt = sum(
                1
                for t in valid_steps
                if (eff_zm is None or eff_zm[t][zi])
                and dataset.t_meas[t][zi] is not None
                and math.isfinite(dataset.t_meas[t][zi])  # type: ignore[arg-type]
            )
            cov = valid_cnt / len(valid_steps)
            open_cnt = sum(1 for t in valid_steps if dataset.valve_open[t][zi])
            open_frac = open_cnt / len(valid_steps)
            transitions = 0
            prev = dataset.valve_open[valid_steps[0]][zi]
            for t in valid_steps[1:]:
                cur = dataset.valve_open[t][zi]
                if cur != prev:
                    transitions += 1
                prev = cur

        frozen = cov < 0.20
        if frozen:
            frozen_zones.add(zi)
            warnings.append(
                f"Zone '{z.name}' has only {cov * 100:.0f}% valid temperature readings; "
                "keeping its parameters at prior values."
            )
        else:
            n_valid_zones += 1
            if transitions == 0:
                warnings.append(
                    f"Zone '{z.name}' had 0 valve state transitions; its hydraulic weight "
                    "will remain tightly anchored to its prior."
                )

        zone_stats.append(
            ZoneDataStats(
                zone_id=z.id,
                zone_name=z.name,
                valid_temp_fraction=round(cov, 3),
                valve_open_fraction=round(open_frac, 3),
                valve_transitions=transitions,
                frozen_due_to_missing_data=frozen,
            )
        )

    if n_zones > 0 and n_valid_zones == 0:
        blocking.append(
            "No controlled zone has at least 20% valid temperature readings in the selected window."
        )

    if valid_steps and t_out_span < 4.0:
        warnings.append(
            f"Narrow outdoor temperature range ({t_out_span:.1f} °C span); "
            "heat loss and baseline gain separation relies more heavily on priors."
        )
    if not dataset.has_heat_output_sensor:
        warnings.append(
            "No live thermal output sensor configured; using nominal_hp_power_w during heating."
        )
    if dataset.cooling_excluded_steps > 0:
        warnings.append(
            f"Excluded {cooling_hours:.1f} h of cooling operation from heating calibration."
        )
    if dataset.gain_excluded_steps > 0:
        names_str = (
            f" ({', '.join(dataset.gain_excluded_names)})"
            if dataset.gain_excluded_names
            else ""
        )
        warnings.append(
            f"Excluded {gain_excluded_hours:.1f} h of high-wattage state-step gain events "
            f"+ cooldown{names_str}."
        )

    diag = CalibrationDiagnostics(
        total_hours=round(total_hours, 1),
        usable_hours=round(usable_hours, 1),
        heating_hours=round(heating_hours, 1),
        cooling_excluded_hours=round(cooling_hours, 1),
        t_out_min_c=round(t_out_min, 2),
        t_out_max_c=round(t_out_max, 2),
        t_out_span_c=round(t_out_span, 2),
        zone_stats=zone_stats,
        warnings=warnings,
        blocking_errors=blocking,
        gain_excluded_hours=round(gain_excluded_hours, 1),
        gain_excluded_names=list(dataset.gain_excluded_names),
    )
    return diag, frozen_zones


def _build_model_spec(
    config: SystemConfig,
    options: CalibrationOptions,
    frozen_zones: set[int],
    zone_transitions: list[int],
    unctrl_active_varies: list[bool],
    t_out_span_c: float,
    baseline_u_out_scales: dict[str, float] | None = None,
    baseline_solar_mults: dict[str, float] | None = None,
    zone_mean_solar: list[float] | None = None,
    missing_data_frozen: set[int] | None = None,
    user_frozen: set[int] | None = None,
) -> tuple[_ModelSpec, list[float]]:
    """Construct flat parameter specification and initial theta vector."""
    md_frozen = missing_data_frozen if missing_data_frozen is not None else frozen_zones
    u_frozen = user_frozen or set()
    n_zones = len(config.zones)
    n_unctrl = len(config.uncontrolled_zones)
    z_idx = config.zone_index()
    u_idx = {u.id: idx for idx, u in enumerate(config.uncontrolled_zones)}
    windowed_set = {w.zone_id for w in config.windows}
    windowed_zones = [z.id in windowed_set for z in config.zones]

    slots: list[_ParamSlot] = []
    theta0: list[float] = []

    def add_log(
        val0: float, lo: float, hi: float, reg_w: float, active: bool = True, orig_val: float | None = None
    ) -> int:
        idx = len(slots)
        raw_orig = val0 if orig_val is None else orig_val
        v_clamped = max(lo * 1.001, min(hi * 0.999, val0)) if hi > lo * 1.002 else val0
        t0 = math.log(max(1e-6, v_clamped))
        slots.append(_ParamSlot("log", idx, t0, lo, hi, reg_w, raw_orig, active))
        theta0.append(t0)
        return idx

    def add_linear(
        val0: float, lo: float, hi: float, reg_w: float, active: bool = True, orig_val: float | None = None
    ) -> int:
        idx = len(slots)
        raw_orig = val0 if orig_val is None else orig_val
        v_clamped = max(lo, min(hi, val0))
        t0 = v_clamped / 100.0
        slots.append(_ParamSlot("linear", idx, t0, lo, hi, reg_w, raw_orig, active))
        theta0.append(t0)
        return idx

    def add_nonneg(
        val0: float, prior0: float, hi: float, reg_w: float, active: bool = True, orig_val: float | None = None
    ) -> int:
        idx = len(slots)
        raw_orig = val0 if orig_val is None else orig_val
        slots.append(_ParamSlot("nonneg", idx, prior0, 0.0, hi, reg_w, raw_orig, active))
        theta0.append(max(0.0, min(hi, val0)))
        return idx

    # 1. Hydraulic weights (controlled + uncontrolled), bounded sensibly around priors
    w_ctrl_idx: list[int] = []
    for i, z in enumerate(config.zones):
        orig_w = float(z.hydraulic_weight)
        p0 = max(0.1, min(20.0, orig_w))
        lo = max(0.1, 0.35 * p0)
        hi = min(20.0, 3.0 * p0)
        active = options.fit_hydraulic_weights and (i not in frozen_zones)
        reg_w = 1.5e-2 if zone_transitions[i] == 0 else 4e-3
        w_ctrl_idx.append(add_log(p0, lo, hi, reg_w, active=active, orig_val=orig_w))

    w_unctrl_idx: list[int] = []
    for ui, uz in enumerate(config.uncontrolled_zones):
        orig_uw = float(uz.hydraulic_weight)
        p0 = max(0.1, min(20.0, orig_uw))
        lo = max(0.1, 0.35 * p0)
        hi = min(20.0, 3.0 * p0)
        active = options.fit_hydraulic_weights and unctrl_active_varies[ui] and not u_frozen
        w_unctrl_idx.append(add_log(p0, lo, hi, 4e-3, active=active, orig_val=orig_uw))

    ao_w = max(0.0, float(config.tuning.always_on_weight))

    # 2. Modern PassThroughLinks only, capped physically relative to prior & source loop weight
    pt_specs: list[_PassThroughSpec] = []
    for i, z in enumerate(config.zones):
        for li, link in enumerate(z.pass_through_links):
            if not link.source or link.weight <= 0.0:
                continue
            src = link.source
            src_c = z_idx.get(src) if src not in ("__aoz__", "__any__") else None
            src_u = u_idx.get(src) if src not in ("__aoz__", "__any__") else None
            if src not in ("__aoz__", "__any__") and src_c is None and src_u is None:
                continue
            if src_c == i:
                continue
            orig_pt = float(link.weight)
            p0 = max(0.05, min(5.0, orig_pt))
            lo_pt = max(0.05, 0.3 * p0)
            if src_c is not None:
                src_cap = max(0.25, 0.5 * float(config.zones[src_c].hydraulic_weight))
            elif src_u is not None:
                src_cap = max(0.25, 0.5 * float(config.uncontrolled_zones[src_u].hydraulic_weight))
            elif src == "__aoz__" and ao_w > 0.0:
                src_cap = max(0.25, 0.5 * ao_w)
            else:
                src_cap = 1.0
            hi_pt = max(p0, min(1.0, src_cap, max(0.35, 2.5 * p0)))
            active = options.fit_pass_through and (i not in frozen_zones)
            pidx = add_log(p0, lo_pt, hi_pt, 6e-3, active=active, orig_val=orig_pt)
            pt_specs.append(
                _PassThroughSpec(
                    zone_idx=i,
                    link_idx=li,
                    source=src,
                    src_ctrl_idx=src_c,
                    src_unctrl_idx=src_u,
                    prior_weight=p0,
                    param_idx=pidx,
                )
            )

    # 3. Slab / air / G_sa thermal dynamics (tightly bounded opt-in to avoid scale degeneracy)
    c_slab_idx: list[int] = []
    c_air_idx: list[int] = []
    g_sa_idx: list[int] = []
    for i, z in enumerate(config.zones):
        active_tm = options.fit_thermal_mass and (i not in frozen_zones)
        orig_cs = float(z.c_slab_mj_k)
        orig_ca = float(z.c_air_mj_k)
        orig_gsa = float(z.g_sa_wk)
        cs0 = max(0.5, orig_cs)
        ca0 = max(0.2, orig_ca)
        gsa0 = max(15.0, orig_gsa)
        c_slab_idx.append(
            add_log(cs0, max(0.5, 0.75 * cs0), min(120.0, 1.25 * cs0), 2e-2, active=active_tm, orig_val=orig_cs)
        )
        c_air_idx.append(
            add_log(ca0, max(0.2, 0.75 * ca0), min(40.0, 1.25 * ca0), 2e-2, active=active_tm, orig_val=orig_ca)
        )
        g_sa_idx.append(
            add_log(gsa0, max(15.0, 0.75 * gsa0), min(2500.0, 1.25 * gsa0), 2e-2, active=active_tm, orig_val=orig_gsa)
        )

    # 4. Outdoor heat loss conductance U_out (W/K), seeded from effective EKF-scaled U_out
    u_out_idx: list[int] = []
    for i, z in enumerate(config.zones):
        orig_u = float(z.u_out_wk)
        u_scale = (
            float(baseline_u_out_scales[z.id])
            if (baseline_u_out_scales and z.id in baseline_u_out_scales)
            else 1.0
        )
        eff_u = orig_u * max(0.5, min(2.0, u_scale))
        u0 = max(1.5, eff_u)
        active_u = i not in frozen_zones
        u_out_idx.append(
            add_log(u0, max(1.5, 0.3 * u0), min(200.0, 3.0 * u0), 1.5e-3, active=active_u, orig_val=orig_u)
        )

    # 4b. Opt-in unmodeled house-core / ambient coupling G_amb (W/K)
    g_amb_idx: list[int] = []
    for i, z in enumerate(config.zones):
        orig_ga = max(0.0, float(z.ambient_coupling_wk))
        if orig_ga <= 0.0:
            g_amb_idx.append(add_linear(0.0, 0.0, 1.0, 0.0, active=False, orig_val=0.0))
        else:
            ga0 = max(0.5, min(200.0, orig_ga))
            lo_ga = max(0.5, 0.25 * ga0)
            hi_ga = min(200.0, max(60.0, 3.0 * ga0))
            active_ga = options.fit_couplings and (i not in frozen_zones)
            g_amb_idx.append(add_log(ga0, lo_ga, hi_ga, 3e-3, active=active_ga, orig_val=orig_ga))

    # 5. Configured inter-room couplings G_ij (W/K) with prior-relative bounds
    edge_pairs: list[tuple[int, int]] = []
    g_edge_idx: list[int] = []
    for c in config.couplings:
        ia = z_idx.get(c.zone_a)
        ib = z_idx.get(c.zone_b)
        if ia is not None and ib is not None and ia != ib:
            edge_pairs.append((ia, ib))
            orig_g = float(c.conductance_wk)
            g0 = max(0.5, min(120.0, orig_g))
            lo_g = max(0.5, 0.25 * g0)
            hi_g = min(120.0, max(35.0, 2.5 * g0))
            if u_frozen:
                active_e = (
                    options.fit_couplings
                    and (ia not in md_frozen)
                    and (ib not in md_frozen)
                    and ((ia not in u_frozen) or (ib not in u_frozen))
                )
            else:
                active_e = (
                    options.fit_couplings
                    and (ia not in frozen_zones)
                    and (ib not in frozen_zones)
                )
            g_edge_idx.append(add_log(g0, lo_g, hi_g, 2.5e-3, active=active_e, orig_val=orig_g))

    # 6. Solar gain: solar_mult for windowed zones, fallback_solar_area_m2 for windowless
    # Guard against deep-winter / north-facing zones with negligible solar excitation
    sol_idx: list[int] = []
    for i, z in enumerate(config.zones):
        active_s = options.fit_solar and (i not in frozen_zones)
        ms = zone_mean_solar[i] if (zone_mean_solar is not None and i < len(zone_mean_solar)) else None
        if windowed_zones[i]:
            orig_sm = (
                float(baseline_solar_mults[z.id])
                if (baseline_solar_mults and z.id in baseline_solar_mults)
                else 1.0
            )
            if ms is not None and ms < 25.0:
                active_s = False
            sol_reg = 0.20 if (ms is not None and ms < 60.0) else 4e-3
            s0 = max(SOLAR_MULT_MIN, min(SOLAR_MULT_MAX, orig_sm))
            sol_idx.append(
                add_log(
                    s0,
                    SOLAR_MULT_MIN,
                    SOLAR_MULT_MAX,
                    sol_reg,
                    active=active_s,
                    orig_val=orig_sm,
                )
            )
        else:
            orig_area = float(z.fallback_solar_area_m2)
            if ms is not None and ms < 25.0:
                active_s = False
            sol_reg = 0.10 if (ms is not None and ms < 75.0) else 2e-3
            start_area = orig_area
            if active_s and start_area <= 0.0:
                # Start slightly positive so gradient is active while regularizing toward 0
                start_area = 0.15
            sol_idx.append(
                add_nonneg(start_area, 0.0, 12.0, sol_reg, active=active_s, orig_val=orig_area)
            )

    # 7. Baseline internal gain b_int (W) — physically non-negative
    b_int_idx: list[int] = []
    b_reg = 1.5e-2 if t_out_span_c < 4.0 else 6e-3
    for i, z in enumerate(config.zones):
        active_b = options.fit_base_gain and (i not in frozen_zones)
        orig_b = float(z.base_gain_w)
        b0 = max(0.0, min(600.0, orig_b))
        b_int_idx.append(add_linear(b0, 0.0, 600.0, b_reg, active=active_b, orig_val=orig_b))

    any_w_frozen = bool(frozen_zones) or any(not slots[idx].active for idx in w_ctrl_idx)
    active_w_prior_sum = (
        0.0
        if any_w_frozen
        else sum(
            slots[idx].orig_val for idx in (w_ctrl_idx + w_unctrl_idx) if slots[idx].active
        )
    )

    spec = _ModelSpec(
        config=config,
        n_zones=n_zones,
        n_unctrl=n_unctrl,
        n_edges=len(edge_pairs),
        ao_w=ao_w,
        prior_weight_sum=active_w_prior_sum,
        edge_pairs=edge_pairs,
        windowed_zones=windowed_zones,
        pt_specs=pt_specs,
        slots=slots,
        w_ctrl_idx=w_ctrl_idx,
        w_unctrl_idx=w_unctrl_idx,
        c_slab_idx=c_slab_idx,
        c_air_idx=c_air_idx,
        g_sa_idx=g_sa_idx,
        u_out_idx=u_out_idx,
        g_amb_idx=g_amb_idx,
        g_edge_idx=g_edge_idx,
        sol_idx=sol_idx,
        b_int_idx=b_int_idx,
        n_params=len(slots),
        frozen_zones=frozenset(frozen_zones),
    )
    return spec, theta0


def _unpack_theta(
    spec: _ModelSpec, theta: list[float]
) -> tuple[list[float], list[float]]:
    """Map unconstrained theta to bounded physical parameters and local derivatives dp/dtheta."""
    p = [0.0] * spec.n_params
    dp = [0.0] * spec.n_params
    for slot in spec.slots:
        i = slot.idx
        if not slot.active:
            p[i] = slot.orig_val
            dp[i] = 0.0
            continue
        th = theta[i]
        if slot.kind == "log":
            raw = math.exp(max(-12.0, min(12.0, th)))
            if raw < slot.lo - 1e-12:
                p[i] = slot.lo
                dp[i] = 0.0
            elif raw > slot.hi + 1e-12:
                p[i] = slot.hi
                dp[i] = 0.0
            else:
                p[i] = max(slot.lo, min(slot.hi, raw))
                dp[i] = p[i]
        elif slot.kind == "linear":
            raw = th * 100.0
            if raw < slot.lo - 1e-12:
                p[i] = slot.lo
                dp[i] = 0.0
            elif raw > slot.hi + 1e-12:
                p[i] = slot.hi
                dp[i] = 0.0
            else:
                p[i] = max(slot.lo, min(slot.hi, raw))
                dp[i] = 100.0
        else:  # nonneg
            if th < slot.lo - 1e-12:
                p[i] = slot.lo
                dp[i] = 0.0
            elif th > slot.hi + 1e-12:
                p[i] = slot.hi
                dp[i] = 0.0
            else:
                p[i] = max(slot.lo, min(slot.hi, th))
                dp[i] = 1.0
    return p, dp


def _build_windows(
    valid_step: list[bool],
    start_idx: int,
    end_idx: int,
    window_steps: int,
    stride_steps: int,
) -> list[tuple[int, int]]:
    """Collect contiguous valid training windows [s, e) within [start_idx, end_idx)."""
    windows: list[tuple[int, int]] = []
    # Identify contiguous valid segments in [start_idx, end_idx)
    segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    for t in range(start_idx, end_idx):
        if valid_step[t]:
            if seg_start is None:
                seg_start = t
        else:
            if seg_start is not None:
                segments.append((seg_start, t))
                seg_start = None
    if seg_start is not None:
        segments.append((seg_start, end_idx))

    min_len = max(12, min(window_steps, 36))
    for sa, sb in segments:
        seg_len = sb - sa
        if seg_len < min_len:
            continue
        if seg_len <= window_steps:
            windows.append((sa, sb))
            continue
        s = sa
        while s + window_steps <= sb:
            windows.append((s, s + window_steps))
            s += stride_steps
        if windows[-1][1] < sb and (sb - sa) >= window_steps:
            windows.append((sb - window_steps, sb))
    return windows


def _initial_air_from_dataset(
    dataset: CalibrationDataset, start_t: int, end_t: int, n_zones: int
) -> list[float]:
    """Initialize window T_air[0] from measurement at start_t or nearest valid measurement."""
    t0 = [21.0] * n_zones
    for i in range(n_zones):
        v = dataset.t_meas[start_t][i]
        if v is not None and math.isfinite(v):
            t0[i] = float(v)
            continue
        for t in range(start_t + 1, end_t):
            vt = dataset.t_meas[t][i]
            if vt is not None and math.isfinite(vt):
                t0[i] = float(vt)
                break
    return t0


def _detect_unmodeled_disturbances(
    config: SystemConfig,
    dataset: CalibrationDataset,
    cooldown_hours: float = 18.0,
) -> tuple[list[list[bool]] | None, list[list[bool]] | None, float]:
    """Detect per-zone unmodeled positive warming spikes (e.g. unmonitored fireplace/oven).

    Masks each detected spike (1h lookback + active rise + cooldown_hours tail) per zone
    and enables gentle T_air tracking during the spike itself so the 2-node slab trajectory
    does not drift while keeping the rest of the house intact.
    """
    n_steps = len(dataset.timestamps)
    n = len(config.zones)
    if n_steps == 0 or n == 0:
        return dataset.zone_loss_mask, dataset.air_track_zones, 0.0

    steps_per_hour = max(1, int(round(3600.0 / dataset.dt_s)))
    steps_1h = steps_per_hour
    steps_2h = 2 * steps_per_hour
    ufh_lookback = max(1, int(round(2.5 * 3600.0 / dataset.dt_s)))
    cooldown_steps = max(1, int(round(cooldown_hours * 3600.0 / dataset.dt_s)))

    z_idx = config.zone_index()
    u_idx = {u.id: idx for idx, u in enumerate(config.uncontrolled_zones)}
    windowed_set = {w.zone_id for w in config.windows}
    aoz_active = float(config.tuning.always_on_weight) > 1e-6

    # Build strong coupling neighbors (>= 8 W/K) to also mask immediate radiant/air bleed
    strong_neighbors: list[list[int]] = [[] for _ in range(n)]
    for c in config.couplings:
        if c.conductance_wk >= 8.0:
            ia = z_idx.get(c.zone_a)
            ib = z_idx.get(c.zone_b)
            if ia is not None and ib is not None and ia != ib:
                strong_neighbors[ia].append(ib)
                strong_neighbors[ib].append(ia)

    base_mask = dataset.zone_loss_mask
    loss_mask = dataset.loss_mask
    auto_masked = [[False] * n for _ in range(n_steps)]
    auto_air_track = [[False] * n for _ in range(n_steps)]
    any_auto = False

    # Precompute consecutive valid_step counts ending at each t so lookbacks
    # never bleed across Recorder gaps or Golden Episode boundary sentinels.
    contig_valid = [0] * n_steps
    run = 0
    for t in range(n_steps):
        if dataset.valid_step[t]:
            run += 1
        else:
            run = 0
        contig_valid[t] = run

    for t in range(steps_1h, n_steps):
        if not dataset.valid_step[t] or contig_valid[t] <= steps_1h:
            continue
        hp_on = dataset.hp_heat_w[t] > 0.0
        vo_t = dataset.valve_open[t]
        uo_t = dataset.uncontrolled_open[t]
        for i, z in enumerate(config.zones):
            if vo_t[i]:
                continue
            win_s = t - steps_1h
            if any(dataset.q_int[k][i] >= 500.0 for k in range(win_s, t + 1)):
                continue
            is_win = z.id in windowed_set
            if any(
                (dataset.q_sol_base[k][i] if is_win else dataset.ghi_eff[k]) >= 80.0
                for k in range(win_s, t + 1)
            ):
                continue
            # Skip if an active pass-through link could be heating this zone's slab in the 1h window
            pt_active = False
            if z.pass_through_links:
                for k in range(win_s, t + 1):
                    if dataset.hp_heat_w[k] <= 0.0:
                        continue
                    vo_k = dataset.valve_open[k]
                    uo_k = dataset.uncontrolled_open[k]
                    for lk in z.pass_through_links:
                        if lk.weight <= 0.0:
                            continue
                        if lk.source == "__aoz__" and aoz_active:
                            pt_active = True
                            break
                        if lk.source == "__any__" and (
                            aoz_active or any(uo_k) or any(vo_k[j] for j in range(n) if j != i)
                        ):
                            pt_active = True
                            break
                        sc = z_idx.get(lk.source)
                        if sc is not None and vo_k[sc]:
                            pt_active = True
                            break
                        su = u_idx.get(lk.source)
                        if su is not None and su < len(uo_k) and uo_k[su]:
                            pt_active = True
                            break
                    if pt_active:
                        break
            if pt_active:
                continue

            tm_now = dataset.t_meas[t][i]
            if tm_now is None or not math.isfinite(tm_now):
                continue
            tm_1h = dataset.t_meas[t - steps_1h][i]
            rise_1h = (tm_now - tm_1h) if (tm_1h is not None and math.isfinite(tm_1h)) else 0.0
            rise_2h = 0.0
            rise_2h_valid = False
            if t >= steps_2h and contig_valid[t] > steps_2h:
                tm_2h = dataset.t_meas[t - steps_2h][i]
                if tm_2h is not None and math.isfinite(tm_2h):
                    rise_2h = tm_now - tm_2h
                if rise_2h >= 0.75 and rise_1h > 0.0:
                    # Match the 2h rise lookback when checking modeled internal/solar
                    # exemptions so cooling down after a modeled gain does not false-trigger.
                    earlier_s = t - steps_2h
                    has_earlier_gain = any(
                        dataset.q_int[k][i] >= 500.0 for k in range(earlier_s, win_s)
                    )
                    has_earlier_sol = any(
                        (dataset.q_sol_base[k][i] if is_win else dataset.ghi_eff[k]) >= 80.0
                        for k in range(earlier_s, win_s)
                    )
                    rise_2h_valid = not has_earlier_gain and not has_earlier_sol

            if rise_1h >= 1.10 or (
                (rise_1h >= 0.50 or rise_2h_valid)
                and contig_valid[t] > ufh_lookback
                and not any(
                    dataset.valve_open[k][i] and dataset.hp_heat_w[k] > 0.0
                    for k in range(max(0, t - ufh_lookback), t + 1)
                )
            ):
                any_auto = True
                # Walk backward/forward only within the current contiguous valid segment
                # so cooldowns never bleed across Golden Episode gaps or Recorder breaks.
                s_min = max(0, t - steps_1h)
                s_idx = t
                while s_idx > s_min and dataset.valid_step[s_idx - 1]:
                    s_idx -= 1
                e_max = min(n_steps, t + cooldown_steps + 1)
                e_idx = t + 1
                while e_idx < e_max and dataset.valid_step[e_idx]:
                    e_idx += 1
                for k in range(s_idx, t + 1):
                    auto_air_track[k][i] = True
                targets = [i, *strong_neighbors[i]]
                for tgt in targets:
                    for k in range(s_idx, e_idx):
                        auto_masked[k][tgt] = True

    if not any_auto:
        return base_mask, dataset.air_track_zones, 0.0

    merged_mask: list[list[bool]] = []
    auto_steps = 0
    for t in range(n_steps):
        row_ok = dataset.valid_step[t] and (loss_mask is None or loss_mask[t])
        row: list[bool] = []
        any_new_t = False
        for i in range(n):
            prev_ok = row_ok and (base_mask is None or base_mask[t][i])
            if auto_masked[t][i] and prev_ok:
                any_new_t = True
            row.append(prev_ok and not auto_masked[t][i])
        if any_new_t:
            auto_steps += 1
        merged_mask.append(row)

    base_track = dataset.air_track_zones
    if base_track is not None:
        merged_track = [
            [base_track[t][i] or auto_air_track[t][i] for i in range(n)]
            for t in range(n_steps)
        ]
    else:
        merged_track = auto_air_track

    return merged_mask, merged_track, auto_steps * dataset.dt_s / 3600.0


def _estimate_whole_house_u_out(
    config: SystemConfig,
    dataset: CalibrationDataset,
    zone_loss_mask: list[list[bool]] | None,
    *,
    end_idx: int | None = None,
) -> float | None:
    """Estimate whole-house sum(U_out) from clean low-solar energy balance."""
    if not dataset.has_heat_output_sensor or not config.zones:
        return None
    n = len(config.zones)
    n_steps = (
        len(dataset.timestamps)
        if end_idx is None
        else max(0, min(len(dataset.timestamps), int(end_idx)))
    )
    steps_per_hour = max(1, int(round(3600.0 / dataset.dt_s)))
    min_seg_steps = 4 * steps_per_hour
    min_total_steps = 12 * steps_per_hour

    weights = [max(1.0, float(z.c_slab_mj_k)) for z in config.zones]
    inv_w_sum = 1.0 / sum(weights)
    c_total_j_k = sum(float(z.c_air_mj_k) + float(z.c_slab_mj_k) for z in config.zones) * 1e6
    b_int_sum = sum(max(0.0, float(z.base_gain_w)) for z in config.zones)
    prior_u_sum = sum(max(1.5, float(z.u_out_wk)) for z in config.zones)

    clean_t_mean: list[float | None] = [None] * n_steps
    loss_mask = dataset.loss_mask
    for t in range(n_steps):
        if not dataset.valid_step[t]:
            continue
        if loss_mask is not None and not loss_mask[t]:
            continue
        if zone_loss_mask is not None and not all(zone_loss_mask[t]):
            continue
        if dataset.ghi_eff[t] >= 40.0:
            continue
        tm_t = dataset.t_meas[t]
        num = 0.0
        ok = True
        for i in range(n):
            ym = tm_t[i]
            if ym is None or not math.isfinite(ym):
                ok = False
                break
            num += weights[i] * float(ym)
        if not ok:
            continue
        t_mean = num * inv_w_sum
        if (t_mean - dataset.t_out[t]) > 5.0:
            clean_t_mean[t] = t_mean

    segments: list[tuple[int, int]] = []
    seg_s: int | None = None
    for t in range(n_steps):
        if clean_t_mean[t] is not None:
            if seg_s is None:
                seg_s = t
        else:
            if seg_s is not None:
                if (t - seg_s) >= min_seg_steps:
                    segments.append((seg_s, t))
                seg_s = None
    if seg_s is not None and (n_steps - seg_s) >= min_seg_steps:
        segments.append((seg_s, n_steps))

    total_clean_steps = sum(eb - sa for sa, eb in segments)
    if total_clean_steps < min_total_steps:
        return None

    e_net_j = 0.0
    dt_deg_s = 0.0
    dt_s = dataset.dt_s
    ao_w = max(0.0, float(config.tuning.always_on_weight))
    z_weights = [max(0.1, float(z.hydraulic_weight)) for z in config.zones]
    u_weights = [max(0.1, float(uz.hydraulic_weight)) for uz in config.uncontrolled_zones]
    for sa, sb in segments:
        t_start = clean_t_mean[sa]
        t_end = clean_t_mean[sb - 1]
        assert t_start is not None and t_end is not None
        seg_e_in = 0.0
        for t in range(sa, sb - 1):
            t_m = clean_t_mean[t]
            assert t_m is not None
            hp_ctrl_w = 0.0
            if dataset.hp_heat_w[t] > 0.0:
                vo_t = dataset.valve_open[t]
                uo_t = dataset.uncontrolled_open[t]
                open_ctrl = sum(z_weights[i] for i in range(n) if vo_t[i])
                open_unctrl = sum(
                    u_weights[u] for u in range(len(u_weights)) if u < len(uo_t) and uo_t[u]
                )
                denom = ao_w + open_ctrl + open_unctrl
                if denom > 1e-6:
                    hp_ctrl_w = dataset.hp_heat_w[t] * (open_ctrl / denom)
            q_amb_in = 0.0
            tamb_t = dataset.t_amb[t] if dataset.t_amb is not None else config.ambient_temp_c
            tm_row = dataset.t_meas[t]
            for i, z in enumerate(config.zones):
                ga = max(0.0, float(z.ambient_coupling_wk))
                if ga > 0.0:
                    ti = tm_row[i] if (tm_row[i] is not None and math.isfinite(tm_row[i])) else t_m
                    q_amb_in += ga * (tamb_t - float(ti))
            q_in_t = hp_ctrl_w + sum(dataset.q_int[t]) + b_int_sum + q_amb_in
            seg_e_in += q_in_t * dt_s
            dt_deg_s += (t_m - dataset.t_out[t]) * dt_s
        e_net_j += seg_e_in - c_total_j_k * (t_end - t_start)

    if dt_deg_s <= 0.0 or e_net_j <= 0.0:
        return None
    u_est = e_net_j / dt_deg_s
    return max(0.4 * prior_u_sum, min(2.5 * prior_u_sum, u_est))


def _loss_and_adjoint(
    spec: _ModelSpec,
    dataset: CalibrationDataset,
    windows: list[tuple[int, int]],
    warmup_steps: int,
    huber_delta: float,
    theta: list[float],
    *,
    loss_mode: str = "huber",
    loss_scale: float | None = None,
    zone_loss_mask: list[list[bool]] | None = None,
    air_track_zones_override: list[list[bool]] | None = None,
    whole_house_u_target: float | None = None,
    whole_house_u_weight: float = 0.0,
    hydraulic_sum_anchor_weight: float = 0.0,
    active_override: frozenset[int] | None = None,
) -> tuple[float, list[float]]:
    """Compute regularized Huber/Cauchy loss across windows + exact reverse-mode gradient."""
    n = spec.n_zones
    nu = spec.n_unctrl
    ne = spec.n_edges
    dt_s = dataset.dt_s
    ao_w = spec.ao_w

    p, dp_dth = _unpack_theta(spec, theta)

    w_raw = [p[idx] for idx in spec.w_ctrl_idx]
    wu_raw = [p[idx] for idx in spec.w_unctrl_idx]
    w_pass = [p[ps.param_idx] for ps in spec.pt_specs]
    c_slab = [p[idx] for idx in spec.c_slab_idx]
    c_air = [p[idx] for idx in spec.c_air_idx]
    g_sa = [p[idx] for idx in spec.g_sa_idx]
    u_out = [p[idx] for idx in spec.u_out_idx]
    g_amb = [p[idx] for idx in spec.g_amb_idx]
    g_edge = [p[idx] for idx in spec.g_edge_idx]
    sol_p = [p[idx] for idx in spec.sol_idx]
    b_int = [p[idx] for idx in spec.b_int_idx]

    # Hydraulic normalization over active slots only when always_on_weight == 0
    if ao_w <= 1e-6 and spec.prior_weight_sum > 0.0:
        sum_raw = sum(
            w_raw[i] for i, idx in enumerate(spec.w_ctrl_idx) if spec.slots[idx].active
        ) + sum(
            wu_raw[u] for u, idx in enumerate(spec.w_unctrl_idx) if spec.slots[idx].active
        )
        alpha_w = spec.prior_weight_sum / max(1e-9, sum_raw)
        w_eff = [
            w_raw[i] * alpha_w if spec.slots[spec.w_ctrl_idx[i]].active else w_raw[i]
            for i in range(n)
        ]
        wu_eff = [
            wu_raw[u] * alpha_w if spec.slots[spec.w_unctrl_idx[u]].active else wu_raw[u]
            for u in range(nu)
        ]
    else:
        sum_raw = 1.0
        alpha_w = 1.0
        w_eff = w_raw
        wu_eff = wu_raw

    dt_c_slab = [dt_s / (cs * 1e6) for cs in c_slab]
    dt_c_air = [dt_s / (ca * 1e6) for ca in c_air]

    # Collect unique steps touched by windows
    t_min = min(sa for sa, _ in windows)
    t_max = max(sb for _, sb in windows)

    t_meas = dataset.t_meas
    valve_open = dataset.valve_open
    unctrl_open = dataset.uncontrolled_open
    hp_heat_w = dataset.hp_heat_w
    t_out = dataset.t_out
    q_sol_base = dataset.q_sol_base
    ghi_eff = dataset.ghi_eff
    q_int = dataset.q_int
    windowed_zones = spec.windowed_zones
    pt_specs = spec.pt_specs
    edge_pairs = spec.edge_pairs

    # Precompute per-step q_ufh, hydraulics cache, and air/slab exogenous inputs
    q_slab_in: list[list[float]] = [[] for _ in range(t_max)]
    q_air_const: list[list[float]] = [[] for _ in range(t_max)]
    hyd_denom: list[float] = [0.0] * t_max
    hyd_frac: list[list[float]] = [[] for _ in range(t_max)]
    pt_active_cache: list[list[bool]] = [[] for _ in range(t_max)]

    n_pt = len(pt_specs)
    aoz_active = ao_w > 1e-6

    for t in range(t_min, t_max):
        vo_t = valve_open[t]
        uo_t = unctrl_open[t]
        hp_w = hp_heat_w[t]

        if hp_w > 0.0:
            open_ctrl_w = 0.0
            for i in range(n):
                if vo_t[i]:
                    open_ctrl_w += w_eff[i]
            open_u_w = 0.0
            for u in range(nu):
                if uo_t[u]:
                    open_u_w += wu_eff[u]
            denom = ao_w + open_u_w + open_ctrl_w
            hyd_denom[t] = denom
            if denom > 1e-6:
                inv_d = 1.0 / denom
                pt_flags = [False] * n_pt
                pt_sum = [0.0] * n
                other_flow_base = ao_w + open_u_w
                for pi, ps in enumerate(pt_specs):
                    act = False
                    if ps.source == "__aoz__":
                        act = aoz_active
                    elif ps.source == "__any__":
                        if other_flow_base > 1e-6:
                            act = True
                        else:
                            # Any controlled zone other than ps.zone_idx open
                            for j in range(n):
                                if j != ps.zone_idx and vo_t[j]:
                                    act = True
                                    break
                    elif ps.src_unctrl_idx is not None:
                        act = uo_t[ps.src_unctrl_idx]
                    elif ps.src_ctrl_idx is not None:
                        act = vo_t[ps.src_ctrl_idx]
                    if act:
                        pt_flags[pi] = True
                        pt_sum[ps.zone_idx] += w_pass[pi]
                pt_active_cache[t] = pt_flags
                frac_t = [0.0] * n
                q_ufh_t = [0.0] * n
                for i in range(n):
                    num_i = (w_eff[i] if vo_t[i] else 0.0) + pt_sum[i]
                    f_i = num_i * inv_d
                    if f_i > 1.0:
                        f_i = 1.0
                    frac_t[i] = f_i
                    q_ufh_t[i] = hp_w * f_i
                hyd_frac[t] = frac_t
            else:
                q_ufh_t = [0.0] * n
                hyd_frac[t] = [0.0] * n
        else:
            q_ufh_t = [0.0] * n

        qsb_t = q_sol_base[t]
        ghi_t = ghi_eff[t]
        qi_t = q_int[t]
        qir_t = dataset.q_int_rad[t] if dataset.q_int_rad is not None else None
        qs_in = [0.0] * n
        qa_c = [0.0] * n
        for i in range(n):
            q_s_i = (qsb_t[i] if windowed_zones[i] else ghi_t) * sol_p[i]
            q_rad_slab_i = (
                RADIANT_GAIN_SLAB_FRACTION * min(max(0.0, qir_t[i]), max(0.0, qi_t[i]))
                if qir_t is not None
                else 0.0
            )
            qs_in[i] = q_ufh_t[i] + SOLAR_SLAB_FRACTION * q_s_i + q_rad_slab_i
            qa_c[i] = _AIR_SOLAR_FRACTION * q_s_i + (qi_t[i] - q_rad_slab_i) + b_int[i]
        q_slab_in[t] = qs_in
        q_air_const[t] = qa_c

    # Count total measured observations after warmup across all windows for loss averaging
    loss_mask = dataset.loss_mask
    eff_zone_mask = zone_loss_mask if zone_loss_mask is not None else dataset.zone_loss_mask
    air_track_zones = (
        air_track_zones_override
        if air_track_zones_override is not None
        else dataset.air_track_zones
    )
    zone_obs_count = [0] * n
    frozen_zones = spec.frozen_zones
    for sa, sb in windows:
        w_warmup = min(warmup_steps, max(0, (sb - sa) // 3))
        start_loss = sa + w_warmup
        for t in range(start_loss, sb):
            if loss_mask is not None and not loss_mask[t]:
                continue
            zm_t = eff_zone_mask[t] if eff_zone_mask is not None else None
            tm_t = t_meas[t]
            for i in range(n):
                if i in frozen_zones:
                    continue
                if zm_t is not None and not zm_t[i]:
                    continue
                ym = tm_t[i]
                if ym is not None and math.isfinite(ym):
                    zone_obs_count[i] += 1
    n_contrib_zones = max(1, sum(1 for c in zone_obs_count if c > 0))
    zone_inv_obs = [
        (1.0 / (n_contrib_zones * zone_obs_count[i])) if zone_obs_count[i] > 0 else 0.0
        for i in range(n)
    ]
    scale_c = max(1e-3, huber_delta if loss_scale is None else loss_scale)
    use_cauchy = loss_mode == "cauchy"
    inv_scale2 = 1.0 / (scale_c * scale_c)

    # Accumulators in physical parameter space
    adj_w_eff = [0.0] * n
    adj_wu_eff = [0.0] * nu
    adj_w_pass = [0.0] * n_pt
    adj_dt_c_slab = [0.0] * n
    adj_dt_c_air = [0.0] * n
    adj_g_sa = [0.0] * n
    adj_u_out = [0.0] * n
    adj_g_amb = [0.0] * n
    adj_g_edge = [0.0] * ne
    adj_sol_p = [0.0] * n
    adj_b_int = [0.0] * n

    adj_q_ufh_steps: list[list[float]] = [[0.0] * n for _ in range(t_max)]

    total_huber = 0.0

    for sa, sb in windows:
        w_len = sb - sa
        w_warmup = min(warmup_steps, max(0, w_len // 3))
        ta_0 = _initial_air_from_dataset(dataset, sa, sb, n)
        tout_0 = t_out[sa]
        tamb_0 = dataset.t_amb[sa] if dataset.t_amb is not None else spec.config.ambient_temp_c
        ts_0 = [0.0] * n
        ts0_unclamped = [False] * n
        for i in range(n):
            raw_ts0 = ta_0[i] + (
                u_out[i] * (ta_0[i] - tout_0) + g_amb[i] * (ta_0[i] - tamb_0) - b_int[i]
            ) / g_sa[i]
            lo0 = ta_0[i] - 0.5
            hi0 = ta_0[i] + 2.0
            if raw_ts0 <= lo0:
                ts_0[i] = lo0
            elif raw_ts0 >= hi0:
                ts_0[i] = hi0
            else:
                ts_0[i] = raw_ts0
                ts0_unclamped[i] = True

        ta_hist: list[list[float]] = [ta_0] + [[] for _ in range(w_len - 1)]
        ts_hist: list[list[float]] = [ts_0] + [[] for _ in range(w_len - 1)]
        ta_unclamped_hist: list[list[bool]] = [[] for _ in range(w_len - 1)]
        ts_unclamped_hist: list[list[bool]] = [[] for _ in range(w_len - 1)]
        air_tracked_hist: list[list[bool] | None] = [None] * (w_len - 1)

        ta_cur = ta_0
        ts_cur = ts_0
        for step in range(w_len - 1):
            t_abs = sa + step
            tout_t = t_out[t_abs]
            tamb_t = dataset.t_amb[t_abs] if dataset.t_amb is not None else spec.config.ambient_temp_c
            qs_in = q_slab_in[t_abs]
            qa_c = q_air_const[t_abs]

            q_cpl = [0.0] * n
            for k in range(ne):
                ia, ib = edge_pairs[k]
                flow = g_edge[k] * (ta_cur[ib] - ta_cur[ia])
                q_cpl[ia] += flow
                q_cpl[ib] -= flow

            ta_next = [0.0] * n
            ts_next = [0.0] * n
            ta_unc = [False] * n
            ts_unc = [False] * n
            for i in range(n):
                tai = ta_cur[i]
                tsi = ts_cur[i]
                q_sa_i = g_sa[i] * (tsi - tai)
                ts_raw = tsi + dt_c_slab[i] * (qs_in[i] - q_sa_i)
                ta_raw = tai + dt_c_air[i] * (
                    q_sa_i
                    - u_out[i] * (tai - tout_t)
                    - g_amb[i] * (tai - tamb_t)
                    + q_cpl[i]
                    + qa_c[i]
                )
                if ts_raw <= _SLAB_MIN_C:
                    ts_next[i] = _SLAB_MIN_C
                elif ts_raw >= _SLAB_MAX_C:
                    ts_next[i] = _SLAB_MAX_C
                else:
                    ts_next[i] = ts_raw
                    ts_unc[i] = True

                if ta_raw <= _TEMP_MIN_C:
                    ta_next[i] = _TEMP_MIN_C
                elif ta_raw >= _TEMP_MAX_C:
                    ta_next[i] = _TEMP_MAX_C
                else:
                    ta_next[i] = ta_raw
                    ta_unc[i] = True

            if air_track_zones is not None:
                at_next = air_track_zones[sa + step + 1]
                if any(at_next):
                    tm_next = t_meas[sa + step + 1]
                    tracked = [False] * n
                    for i in range(n):
                        if at_next[i]:
                            ym = tm_next[i]
                            if ym is not None and math.isfinite(ym):
                                ta_next[i] = ta_next[i] + _FIRE_AIR_TRACK_K * (ym - ta_next[i])
                                tracked[i] = True
                    air_tracked_hist[step] = tracked

            ta_hist[step + 1] = ta_next
            ts_hist[step + 1] = ts_next
            ta_unclamped_hist[step] = ta_unc
            ts_unclamped_hist[step] = ts_unc
            ta_cur = ta_next
            ts_cur = ts_next

        # Accumulate loss & initialize terminal adjoints
        adj_ta = [0.0] * n
        adj_ts = [0.0] * n
        last_step = w_len - 1
        t_abs_last = sa + last_step
        if last_step >= w_warmup and (loss_mask is None or loss_mask[t_abs_last]):
            tm_last = t_meas[t_abs_last]
            zm_last = eff_zone_mask[t_abs_last] if eff_zone_mask is not None else None
            ta_last = ta_hist[last_step]
            for i in range(n):
                if i in frozen_zones:
                    continue
                if zm_last is not None and not zm_last[i]:
                    continue
                ym = tm_last[i]
                if ym is not None and math.isfinite(ym):
                    w_obs = zone_inv_obs[i]
                    e = ta_last[i] - ym
                    if use_cauchy:
                        e2_s2 = e * e * inv_scale2
                        total_huber += 0.5 * scale_c * scale_c * math.log1p(e2_s2) * w_obs
                        adj_ta[i] += (e / (1.0 + e2_s2)) * w_obs
                    else:
                        ae = abs(e)
                        if ae <= scale_c:
                            total_huber += 0.5 * e * e * w_obs
                            adj_ta[i] += e * w_obs
                        else:
                            total_huber += scale_c * (ae - 0.5 * scale_c) * w_obs
                            adj_ta[i] += (scale_c if e > 0.0 else -scale_c) * w_obs

        # Reverse-mode adjoint sweep
        for step in range(w_len - 2, -1, -1):
            t_abs = sa + step
            tout_t = t_out[t_abs]
            tamb_t = dataset.t_amb[t_abs] if dataset.t_amb is not None else spec.config.ambient_temp_c
            ta_s = ta_hist[step]
            ts_s = ts_hist[step]
            ta_unc = ta_unclamped_hist[step]
            ts_unc = ts_unclamped_hist[step]
            qs_in = q_slab_in[t_abs]
            qa_c = q_air_const[t_abs]
            qsb_t = q_sol_base[t_abs]
            ghi_t = ghi_eff[t_abs]

            q_cpl = [0.0] * n
            for k in range(ne):
                ia, ib = edge_pairs[k]
                flow = g_edge[k] * (ta_s[ib] - ta_s[ia])
                q_cpl[ia] += flow
                q_cpl[ib] -= flow

            adj_ta_prev = [0.0] * n
            adj_ts_prev = [0.0] * n
            adj_q_cpl = [0.0] * n
            adj_q_ufh_t = adj_q_ufh_steps[t_abs]

            tracked_s = air_tracked_hist[step]
            for i in range(n):
                if tracked_s is not None and tracked_s[i]:
                    adj_ta_post = (1.0 - _FIRE_AIR_TRACK_K) * adj_ta[i]
                else:
                    adj_ta_post = adj_ta[i]
                adj_ta_raw = adj_ta_post if ta_unc[i] else 0.0
                adj_ts_raw = adj_ts[i] if ts_unc[i] else 0.0

                tai = ta_s[i]
                tsi = ts_s[i]
                q_sa_i = g_sa[i] * (tsi - tai)
                rhs_s = qs_in[i] - q_sa_i
                rhs_a = (
                    q_sa_i
                    - u_out[i] * (tai - tout_t)
                    - g_amb[i] * (tai - tamb_t)
                    + q_cpl[i]
                    + qa_c[i]
                )

                adj_dt_c_slab[i] += adj_ts_raw * rhs_s
                adj_dt_c_air[i] += adj_ta_raw * rhs_a

                adj_q_slab_in = adj_ts_raw * dt_c_slab[i]
                adj_rhs_a = adj_ta_raw * dt_c_air[i]

                adj_q_sa = adj_rhs_a - adj_q_slab_in
                adj_u_out[i] -= adj_rhs_a * (tai - tout_t)
                adj_g_amb[i] -= adj_rhs_a * (tai - tamb_t)
                adj_q_cpl[i] = adj_rhs_a
                adj_b_int[i] += adj_rhs_a

                adj_q_ufh_t[i] += adj_q_slab_in
                adj_q_sol_i = SOLAR_SLAB_FRACTION * adj_q_slab_in + _AIR_SOLAR_FRACTION * adj_rhs_a
                s_base = qsb_t[i] if windowed_zones[i] else ghi_t
                adj_sol_p[i] += adj_q_sol_i * s_base

                adj_g_sa[i] += adj_q_sa * (tsi - tai)
                adj_ts_prev[i] = adj_ts_raw + adj_q_sa * g_sa[i]
                adj_ta_prev[i] = (
                    adj_ta_raw - adj_q_sa * g_sa[i] - adj_rhs_a * (u_out[i] + g_amb[i])
                )

            for k in range(ne):
                ia, ib = edge_pairs[k]
                adj_flow = adj_q_cpl[ia] - adj_q_cpl[ib]
                adj_g_edge[k] += adj_flow * (ta_s[ib] - ta_s[ia])
                g_k = g_edge[k]
                adj_ta_prev[ib] += adj_flow * g_k
                adj_ta_prev[ia] -= adj_flow * g_k

            # Add observation loss contribution at step (if >= w_warmup and unmasked)
            if step >= w_warmup and (loss_mask is None or loss_mask[t_abs]):
                tm_s = t_meas[t_abs]
                zm_s = eff_zone_mask[t_abs] if eff_zone_mask is not None else None
                for i in range(n):
                    if i in frozen_zones:
                        continue
                    if zm_s is not None and not zm_s[i]:
                        continue
                    ym = tm_s[i]
                    if ym is not None and math.isfinite(ym):
                        w_obs = zone_inv_obs[i]
                        e = ta_s[i] - ym
                        if use_cauchy:
                            e2_s2 = e * e * inv_scale2
                            total_huber += 0.5 * scale_c * scale_c * math.log1p(e2_s2) * w_obs
                            adj_ta_prev[i] += (e / (1.0 + e2_s2)) * w_obs
                        else:
                            ae = abs(e)
                            if ae <= scale_c:
                                total_huber += 0.5 * e * e * w_obs
                                adj_ta_prev[i] += e * w_obs
                            else:
                                total_huber += scale_c * (ae - 0.5 * scale_c) * w_obs
                                adj_ta_prev[i] += (scale_c if e > 0.0 else -scale_c) * w_obs

            adj_ta = adj_ta_prev
            adj_ts = adj_ts_prev

        # Propagate adj_ts[0] through T_slab[0] initialization
        for i in range(n):
            if ts0_unclamped[i]:
                d_temp = ta_0[i] - tout_0
                d_amb0 = ta_0[i] - tamb_0
                adj_u_out[i] += adj_ts[i] * d_temp / g_sa[i]
                adj_g_amb[i] += adj_ts[i] * d_amb0 / g_sa[i]
                adj_b_int[i] -= adj_ts[i] / g_sa[i]
                adj_g_sa[i] -= (
                    adj_ts[i] * (u_out[i] * d_temp + g_amb[i] * d_amb0 - b_int[i]) / (g_sa[i] * g_sa[i])
                )

    # Propagate adj_q_ufh_steps back to hydraulic weights & pass-through weights
    for t in range(t_min, t_max):
        hp_w = hp_heat_w[t]
        denom = hyd_denom[t]
        if hp_w <= 0.0 or denom <= 1e-6:
            continue
        adj_q_t = adj_q_ufh_steps[t]
        frac_t = hyd_frac[t]
        vo_t = valve_open[t]
        uo_t = unctrl_open[t]
        inv_d = 1.0 / denom

        adj_num = [0.0] * n
        adj_denom = 0.0
        has_nonzero = False
        for i in range(n):
            if frac_t[i] < 1.0 - 1e-12 and adj_q_t[i] != 0.0:
                adj_f = hp_w * adj_q_t[i]
                adj_num[i] = adj_f * inv_d
                adj_denom -= adj_f * frac_t[i] * inv_d
                has_nonzero = True
        if not has_nonzero:
            continue

        for i in range(n):
            if vo_t[i]:
                adj_w_eff[i] += adj_num[i] + adj_denom
        for u in range(nu):
            if uo_t[u]:
                adj_wu_eff[u] += adj_denom
        pt_flags = pt_active_cache[t]
        if pt_flags:
            for pi, ps in enumerate(pt_specs):
                if pt_flags[pi]:
                    adj_w_pass[pi] += adj_num[ps.zone_idx]

    # Map hydraulic adjoints through active-only scale normalization if always_on_weight == 0
    if ao_w <= 1e-6 and spec.prior_weight_sum > 0.0:
        dot_w = 0.0
        for i in range(n):
            if spec.slots[spec.w_ctrl_idx[i]].active:
                dot_w += adj_w_eff[i] * w_raw[i]
        for u in range(nu):
            if spec.slots[spec.w_unctrl_idx[u]].active:
                dot_w += adj_wu_eff[u] * wu_raw[u]
        inv_s = 1.0 / max(1e-9, sum_raw)
        adj_w_raw = [
            alpha_w * (adj_w_eff[i] - dot_w * inv_s)
            if spec.slots[spec.w_ctrl_idx[i]].active
            else 0.0
            for i in range(n)
        ]
        adj_wu_raw = [
            alpha_w * (adj_wu_eff[u] - dot_w * inv_s)
            if spec.slots[spec.w_unctrl_idx[u]].active
            else 0.0
            for u in range(nu)
        ]
    else:
        adj_w_raw = adj_w_eff
        adj_wu_raw = adj_wu_eff

    # Soft log-sum anchor on total active hydraulic weights when always_on_weight > 0
    # to prevent unobserved AOZ heat-stealing without hard per-zone box tightening.
    w_sum_anchor_loss = 0.0
    if ao_w > 1e-6 and hydraulic_sum_anchor_weight > 0.0:
        active_ctrl_w = [
            i
            for i, idx in enumerate(spec.w_ctrl_idx)
            if spec.slots[idx].active and (active_override is None or idx in active_override)
        ]
        active_unctrl_w = [
            u
            for u, idx in enumerate(spec.w_unctrl_idx)
            if spec.slots[idx].active and (active_override is None or idx in active_override)
        ]
        w_active_sum = sum(w_raw[i] for i in active_ctrl_w) + sum(
            wu_raw[u] for u in active_unctrl_w
        )
        w_prior_sub = sum(spec.slots[spec.w_ctrl_idx[i]].orig_val for i in active_ctrl_w) + sum(
            spec.slots[spec.w_unctrl_idx[u]].orig_val for u in active_unctrl_w
        )
        if w_active_sum > 1e-6 and w_prior_sub > 1e-6:
            diff_w = math.log(w_active_sum / w_prior_sub)
            w_sum_anchor_loss = hydraulic_sum_anchor_weight * diff_w * diff_w
            d_anchor_dw = 2.0 * hydraulic_sum_anchor_weight * diff_w / w_active_sum
            for i in active_ctrl_w:
                adj_w_raw[i] += d_anchor_dw
            for u in active_unctrl_w:
                adj_wu_raw[u] += d_anchor_dw

    # Whole-house U_out energy-balance anchor (soft log-sum constraint)
    anchor_loss = 0.0
    if whole_house_u_target is not None and whole_house_u_target > 0.0 and whole_house_u_weight > 0.0:
        u_sum = max(1e-6, sum(u_out))
        diff_u = math.log(u_sum / whole_house_u_target)
        anchor_loss = whole_house_u_weight * diff_u * diff_u
        d_anchor_du = 2.0 * whole_house_u_weight * diff_u / u_sum
        for i in range(n):
            adj_u_out[i] += d_anchor_du

    # Assemble parameter-space adjoint vector adj_p
    adj_p = [0.0] * spec.n_params
    for i, idx in enumerate(spec.w_ctrl_idx):
        adj_p[idx] = adj_w_raw[i]
    for u, idx in enumerate(spec.w_unctrl_idx):
        adj_p[idx] = adj_wu_raw[u]
    for pi, ps in enumerate(pt_specs):
        adj_p[ps.param_idx] = adj_w_pass[pi]
    for i in range(n):
        adj_p[spec.c_slab_idx[i]] = -adj_dt_c_slab[i] * dt_c_slab[i] / c_slab[i]
        adj_p[spec.c_air_idx[i]] = -adj_dt_c_air[i] * dt_c_air[i] / c_air[i]
        adj_p[spec.g_sa_idx[i]] = adj_g_sa[i]
        adj_p[spec.u_out_idx[i]] = adj_u_out[i]
        adj_p[spec.g_amb_idx[i]] = adj_g_amb[i]
        adj_p[spec.sol_idx[i]] = adj_sol_p[i]
        adj_p[spec.b_int_idx[i]] = adj_b_int[i]
    for k, idx in enumerate(spec.g_edge_idx):
        adj_p[idx] = adj_g_edge[k]

    # Chain rule to theta + L2 prior regularization (scaled per active zone)
    grad = [0.0] * spec.n_params
    reg_loss = 0.0
    n_active_zones = max(1, sum(1 for i in range(n) if i not in frozen_zones))
    inv_reg_n = 1.0 / n_active_zones
    for slot in spec.slots:
        if not slot.active:
            continue
        if active_override is not None and slot.idx not in active_override:
            continue
        i = slot.idx
        diff = theta[i] - slot.theta0
        reg_loss += slot.reg_weight * diff * diff * inv_reg_n
        grad[i] = adj_p[i] * dp_dth[i] + 2.0 * slot.reg_weight * diff * inv_reg_n

    return total_huber + anchor_loss + w_sum_anchor_loss + reg_loss, grad


def _build_calibrated_components(
    spec: _ModelSpec, theta: list[float]
) -> tuple[
    list[ZoneConfig],
    list[UncontrolledZoneConfig],
    list[CouplingConfig],
    dict[str, float],
]:
    """Convert fitted theta back into ZoneConfig, UncontrolledZoneConfig, CouplingConfig, solar_mult."""
    p, _ = _unpack_theta(spec, theta)

    w_raw = [p[idx] for idx in spec.w_ctrl_idx]
    wu_raw = [p[idx] for idx in spec.w_unctrl_idx]
    if spec.ao_w <= 1e-6 and spec.prior_weight_sum > 0.0:
        sum_raw = sum(
            w_raw[i] for i, idx in enumerate(spec.w_ctrl_idx) if spec.slots[idx].active
        ) + sum(
            wu_raw[u] for u, idx in enumerate(spec.w_unctrl_idx) if spec.slots[idx].active
        )
        alpha_w = spec.prior_weight_sum / max(1e-9, sum_raw)
        w_eff = [
            min(20.0, max(0.1, w_raw[i] * alpha_w))
            if spec.slots[spec.w_ctrl_idx[i]].active
            else w_raw[i]
            for i in range(spec.n_zones)
        ]
        wu_eff = [
            min(20.0, max(0.1, wu_raw[u] * alpha_w))
            if spec.slots[spec.w_unctrl_idx[u]].active
            else wu_raw[u]
            for u in range(spec.n_unctrl)
        ]
    else:
        w_eff = w_raw
        wu_eff = wu_raw

    # Group fitted pass-through weights by (zone_idx, link_idx) — only when active
    pt_map: dict[tuple[int, int], float] = {
        (ps.zone_idx, ps.link_idx): p[ps.param_idx]
        for ps in spec.pt_specs
        if spec.slots[ps.param_idx].active
    }

    zones_out: list[ZoneConfig] = []
    solar_mults: dict[str, float] = {}
    for i, z in enumerate(spec.config.zones):
        new_links = [
            PassThroughLink(
                source=link.source,
                weight=(
                    round(pt_map[(i, li)], 3)
                    if (i, li) in pt_map
                    else link.weight
                ),
            )
            for li, link in enumerate(z.pass_through_links)
        ]
        sol_slot = spec.slots[spec.sol_idx[i]]
        if spec.windowed_zones[i]:
            solar_mults[z.id] = round(p[sol_slot.idx], 3) if sol_slot.active else sol_slot.orig_val
            fallback_area = z.fallback_solar_area_m2
        else:
            solar_mults[z.id] = 1.0
            if sol_slot.active:
                area_val = round(p[sol_slot.idx], 3)
                fallback_area = 0.0 if area_val < 0.03 else area_val
            else:
                fallback_area = z.fallback_solar_area_m2

        z_dict = z.to_dict()
        if spec.slots[spec.w_ctrl_idx[i]].active:
            z_dict["hydraulic_weight"] = round(w_eff[i], 3)
        z_dict["pass_through_links"] = [lnk.to_dict() for lnk in new_links]
        if spec.slots[spec.c_slab_idx[i]].active:
            z_dict["c_slab_mj_k"] = round(p[spec.c_slab_idx[i]], 2)
        if spec.slots[spec.c_air_idx[i]].active:
            z_dict["c_air_mj_k"] = round(p[spec.c_air_idx[i]], 2)
        if spec.slots[spec.g_sa_idx[i]].active:
            z_dict["g_sa_wk"] = round(p[spec.g_sa_idx[i]], 1)
        if spec.slots[spec.u_out_idx[i]].active:
            z_dict["u_out_wk"] = round(p[spec.u_out_idx[i]], 2)
        if spec.slots[spec.g_amb_idx[i]].active:
            z_dict["ambient_coupling_wk"] = round(p[spec.g_amb_idx[i]], 2)
        if spec.slots[spec.b_int_idx[i]].active:
            z_dict["base_gain_w"] = round(p[spec.b_int_idx[i]], 1)
        z_dict["fallback_solar_area_m2"] = fallback_area
        zones_out.append(ZoneConfig.from_dict(z_dict))

    unctrl_out: list[UncontrolledZoneConfig] = []
    for ui, uz in enumerate(spec.config.uncontrolled_zones):
        uz_dict = uz.to_dict()
        if spec.slots[spec.w_unctrl_idx[ui]].active:
            uz_dict["hydraulic_weight"] = round(wu_eff[ui], 3)
        unctrl_out.append(UncontrolledZoneConfig.from_dict(uz_dict))

    z_idx = spec.config.zone_index()
    edge_lookup: dict[int, float] = {}
    ei = 0
    for ci, c in enumerate(spec.config.couplings):
        ia = z_idx.get(c.zone_a)
        ib = z_idx.get(c.zone_b)
        if ia is not None and ib is not None and ia != ib:
            g_slot = spec.slots[spec.g_edge_idx[ei]]
            if g_slot.active:
                edge_lookup[ci] = round(p[g_slot.idx], 2)
            ei += 1

    couplings_out = [
        CouplingConfig(
            id=c.id,
            zone_a=c.zone_a,
            zone_b=c.zone_b,
            conductance_wk=edge_lookup.get(ci, c.conductance_wk),
        )
        for ci, c in enumerate(spec.config.couplings)
    ]
    return zones_out, unctrl_out, couplings_out, solar_mults


def _rollout_eval_states(
    config: SystemConfig,
    dataset: CalibrationDataset,
    start_t: int,
    end_t: int,
    u_out_scales: dict[str, float] | None,
    solar_mults: dict[str, float] | None,
    *,
    init_ta: list[float] | None = None,
    init_ts: list[float] | None = None,
    nudge_measurements: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Run forward rollout returning (ta_hist, ts_hist), optionally nudged by measurements."""
    n = len(config.zones)
    nu = len(config.uncontrolled_zones)
    dt_s = dataset.dt_s
    ao_w = max(0.0, float(config.tuning.always_on_weight))
    z_idx = config.zone_index()
    u_idx = {u.id: idx for idx, u in enumerate(config.uncontrolled_zones)}
    windowed_set = {w.zone_id for w in config.windows}
    windowed = [z.id in windowed_set for z in config.zones]

    w_ctrl = [max(0.05, float(z.hydraulic_weight)) for z in config.zones]
    w_unctrl = [max(0.05, float(u.hydraulic_weight)) for u in config.uncontrolled_zones]
    dt_c_slab = [dt_s / (z.c_slab_mj_k * 1e6) for z in config.zones]
    dt_c_air = [dt_s / (z.c_air_mj_k * 1e6) for z in config.zones]
    g_sa = [z.g_sa_wk for z in config.zones]
    u_out = [
        z.u_out_wk * (u_out_scales.get(z.id, 1.0) if u_out_scales else 1.0)
        for z in config.zones
    ]
    g_amb = [max(0.0, z.ambient_coupling_wk) for z in config.zones]
    b_int = [z.base_gain_w for z in config.zones]
    sol_mult = [
        max(0.2, min(2.0, solar_mults.get(z.id, 1.0) if solar_mults else 1.0))
        for z in config.zones
    ]
    fallback_area = [z.fallback_solar_area_m2 for z in config.zones]

    edges: list[tuple[int, int, float]] = []
    for c in config.couplings:
        ia = z_idx.get(c.zone_a)
        ib = z_idx.get(c.zone_b)
        if ia is not None and ib is not None and ia != ib:
            edges.append((ia, ib, c.conductance_wk))

    pt_rules: list[tuple[int, str, int | None, int | None, float]] = []
    for i, z in enumerate(config.zones):
        for link in z.pass_through_links:
            if not link.source or link.weight <= 0.0:
                continue
            sc = z_idx.get(link.source) if link.source not in ("__aoz__", "__any__") else None
            su = u_idx.get(link.source) if link.source not in ("__aoz__", "__any__") else None
            if sc != i:
                pt_rules.append((i, link.source, sc, su, link.weight))

    ta = init_ta[:] if init_ta is not None else _initial_air_from_dataset(dataset, start_t, end_t, n)
    tout_0 = dataset.t_out[start_t]
    tamb_0 = dataset.t_amb[start_t] if dataset.t_amb is not None else config.ambient_temp_c
    if init_ts is not None:
        ts = init_ts[:]
    else:
        ts = [
            max(
                ta[i] - 1.0,
                min(
                    ta[i] + 3.0,
                    ta[i]
                    + (u_out[i] * (ta[i] - tout_0) + g_amb[i] * (ta[i] - tamb_0) - b_int[i])
                    / g_sa[i],
                ),
            )
            for i in range(n)
        ]

    ta_hist: list[list[float]] = [ta[:]]
    ts_hist: list[list[float]] = [ts[:]]
    for t in range(start_t, end_t - 1):
        vo_t = dataset.valve_open[t]
        uo_t = dataset.uncontrolled_open[t]
        hp_w = dataset.hp_heat_w[t]

        q_ufh = [0.0] * n
        if hp_w > 0.0:
            open_c = sum(w_ctrl[i] for i in range(n) if vo_t[i])
            open_u = sum(w_unctrl[u] for u in range(nu) if uo_t[u])
            denom = ao_w + open_u + open_c
            if denom > 1e-6:
                inv_d = 1.0 / denom
                pt_sum = [0.0] * n
                for zi, src, sc, su, pw in pt_rules:
                    act = False
                    if src == "__aoz__":
                        act = ao_w > 1e-6
                    elif src == "__any__":
                        act = (ao_w + open_u > 1e-6) or any(
                            vo_t[j] for j in range(n) if j != zi
                        )
                    elif su is not None:
                        act = uo_t[su]
                    elif sc is not None:
                        act = vo_t[sc]
                    if act:
                        pt_sum[zi] += pw
                for i in range(n):
                    frac = ((w_ctrl[i] if vo_t[i] else 0.0) + pt_sum[i]) * inv_d
                    q_ufh[i] = hp_w * (1.0 if frac > 1.0 else frac)

        q_cpl = [0.0] * n
        for ia, ib, g_ij in edges:
            flow = g_ij * (ta[ib] - ta[ia])
            q_cpl[ia] += flow
            q_cpl[ib] -= flow

        tout_t = dataset.t_out[t]
        tamb_t = dataset.t_amb[t] if dataset.t_amb is not None else config.ambient_temp_c
        qsb_t = dataset.q_sol_base[t]
        ghi_t = dataset.ghi_eff[t]
        qi_t = dataset.q_int[t]
        qir_t = dataset.q_int_rad[t] if dataset.q_int_rad is not None else None

        ta_next = [0.0] * n
        ts_next = [0.0] * n
        for i in range(n):
            q_s_i = (
                qsb_t[i] * sol_mult[i]
                if windowed[i]
                else ghi_t * fallback_area[i] * sol_mult[i]
            )
            q_rad_slab_i = (
                RADIANT_GAIN_SLAB_FRACTION * min(max(0.0, qir_t[i]), max(0.0, qi_t[i]))
                if qir_t is not None
                else 0.0
            )
            q_sa_i = g_sa[i] * (ts[i] - ta[i])
            ts_v = ts[i] + dt_c_slab[i] * (
                q_ufh[i] + SOLAR_SLAB_FRACTION * q_s_i + q_rad_slab_i - q_sa_i
            )
            ta_v = ta[i] + dt_c_air[i] * (
                q_sa_i
                - u_out[i] * (ta[i] - tout_t)
                - g_amb[i] * (ta[i] - tamb_t)
                + q_cpl[i]
                + _AIR_SOLAR_FRACTION * q_s_i
                + (qi_t[i] - q_rad_slab_i)
                + b_int[i]
            )
            ts_next[i] = max(_SLAB_MIN_C, min(_SLAB_MAX_C, ts_v))
            ta_next[i] = max(_TEMP_MIN_C, min(_TEMP_MAX_C, ta_v))

        if nudge_measurements:
            tm_next = dataset.t_meas[t + 1]
            for i in range(n):
                ym = tm_next[i]
                if ym is not None and math.isfinite(ym):
                    innov = ym - ta_next[i]
                    ta_next[i] = max(_TEMP_MIN_C, min(_TEMP_MAX_C, ta_next[i] + _EVAL_OBS_K_AIR * innov))
                    ts_next[i] = max(_SLAB_MIN_C, min(_SLAB_MAX_C, ts_next[i] + _EVAL_OBS_K_SLAB * innov))
        elif dataset.air_track_zones is not None:
            at_next = dataset.air_track_zones[t + 1]
            if any(at_next):
                tm_next = dataset.t_meas[t + 1]
                for i in range(n):
                    if at_next[i]:
                        ym = tm_next[i]
                        if ym is not None and math.isfinite(ym):
                            ta_next[i] = max(
                                _TEMP_MIN_C,
                                min(_TEMP_MAX_C, ta_next[i] + _FIRE_AIR_TRACK_K * (ym - ta_next[i])),
                            )

        ta = ta_next
        ts = ts_next
        ta_hist.append(ta[:])
        ts_hist.append(ts[:])
    return ta_hist, ts_hist


def _rollout_eval(
    config: SystemConfig,
    dataset: CalibrationDataset,
    start_t: int,
    end_t: int,
    u_out_scales: dict[str, float] | None,
    solar_mults: dict[str, float] | None,
    *,
    init_ta: list[float] | None = None,
    init_ts: list[float] | None = None,
) -> list[list[float]]:
    """Open-loop forward simulation on [start_t, end_t) for held-out validation."""
    ta_hist, _ = _rollout_eval_states(
        config,
        dataset,
        start_t,
        end_t,
        u_out_scales,
        solar_mults,
        init_ta=init_ta,
        init_ts=init_ts,
        nudge_measurements=False,
    )
    return ta_hist


def _evaluate_held_out(
    config: SystemConfig,
    dataset: CalibrationDataset,
    val_start: int,
    val_end: int,
    frozen_zones: set[int],
    u_out_scales: dict[str, float] | None = None,
    solar_mults: dict[str, float] | None = None,
    zone_loss_mask: list[list[bool]] | None = None,
) -> ValidationMetrics:
    """Evaluate open-loop and rolling 4h/6h forecast RMSE on contiguous valid segments >= val_start."""
    n = len(config.zones)
    steps_per_hour = max(1, int(round(3600.0 / dataset.dt_s)))
    h4_steps = 4 * steps_per_hour
    h6_steps = 6 * steps_per_hour

    # Contiguous valid segments in [val_start, val_end)
    segments: list[tuple[int, int]] = []
    seg_s: int | None = None
    for t in range(val_start, val_end):
        if dataset.valid_step[t]:
            if seg_s is None:
                seg_s = t
        else:
            if seg_s is not None:
                segments.append((seg_s, t))
                seg_s = None
    if seg_s is not None:
        segments.append((seg_s, val_end))

    ol_sq = [0.0] * n
    ol_cnt = [0] * n
    r4_sq = [0.0] * n
    r4_cnt = [0] * n
    r6_sq = 0.0
    r6_cnt = 0

    loss_mask = dataset.loss_mask
    eff_zone_mask = zone_loss_mask if zone_loss_mask is not None else dataset.zone_loss_mask
    for sa, sb in segments:
        if sb - sa < 2:
            continue
        # Track latent slab temperature via lightweight 2-node observer (no d_bias)
        # so open-loop and rolling 4h/6h starts use realistic T_slab just like live MPC.
        obs_ta_hist, obs_ts_hist = _rollout_eval_states(
            config,
            dataset,
            sa,
            sb,
            u_out_scales,
            solar_mults,
            nudge_measurements=True,
        )

        burn_in = min(steps_per_hour * 3, max(0, (sb - sa) // 4))
        ol_start = sa + burn_in
        preds = _rollout_eval(
            config,
            dataset,
            ol_start,
            sb,
            u_out_scales,
            solar_mults,
            init_ta=obs_ta_hist[burn_in],
            init_ts=obs_ts_hist[burn_in],
        )
        for off in range(sb - ol_start):
            t_abs = ol_start + off
            if loss_mask is not None and not loss_mask[t_abs]:
                continue
            zm_t = eff_zone_mask[t_abs] if eff_zone_mask is not None else None
            for i in range(n):
                if i in frozen_zones:
                    continue
                if zm_t is not None and not zm_t[i]:
                    continue
                ym = dataset.t_meas[t_abs][i]
                if ym is not None and math.isfinite(ym):
                    err = preds[off][i] - ym
                    ol_sq[i] += err * err
                    ol_cnt[i] += 1

        # Rolling 4h
        if sb - sa >= burn_in + h4_steps:
            for s in range(sa + burn_in, sb - h4_steps + 1, steps_per_hour):
                if loss_mask is not None and not loss_mask[s]:
                    continue
                off_s = s - sa
                p4 = _rollout_eval(
                    config,
                    dataset,
                    s,
                    s + h4_steps,
                    u_out_scales,
                    solar_mults,
                    init_ta=obs_ta_hist[off_s],
                    init_ts=obs_ts_hist[off_s],
                )
                for off in range(h4_steps):
                    t_abs = s + off
                    if loss_mask is not None and not loss_mask[t_abs]:
                        continue
                    zm_t = eff_zone_mask[t_abs] if eff_zone_mask is not None else None
                    for i in range(n):
                        if i in frozen_zones:
                            continue
                        if zm_t is not None and not zm_t[i]:
                            continue
                        ym = dataset.t_meas[t_abs][i]
                        if ym is not None and math.isfinite(ym):
                            err = p4[off][i] - ym
                            r4_sq[i] += err * err
                            r4_cnt[i] += 1

        # Rolling 6h
        if sb - sa >= burn_in + h6_steps:
            for s in range(sa + burn_in, sb - h6_steps + 1, steps_per_hour):
                if loss_mask is not None and not loss_mask[s]:
                    continue
                off_s = s - sa
                p6 = _rollout_eval(
                    config,
                    dataset,
                    s,
                    s + h6_steps,
                    u_out_scales,
                    solar_mults,
                    init_ta=obs_ta_hist[off_s],
                    init_ts=obs_ts_hist[off_s],
                )
                for off in range(h6_steps):
                    t_abs = s + off
                    if loss_mask is not None and not loss_mask[t_abs]:
                        continue
                    zm_t = eff_zone_mask[t_abs] if eff_zone_mask is not None else None
                    for i in range(n):
                        if i in frozen_zones:
                            continue
                        if zm_t is not None and not zm_t[i]:
                            continue
                        ym = dataset.t_meas[t_abs][i]
                        if ym is not None and math.isfinite(ym):
                            err = p6[off][i] - ym
                            r6_sq += err * err
                            r6_cnt += 1

    # Fallback if segment was shorter than 4h/6h
    if sum(r4_cnt) == 0:
        r4_sq = ol_sq[:]
        r4_cnt = ol_cnt[:]
    if r6_cnt == 0:
        r6_sq = sum(ol_sq)
        r6_cnt = sum(ol_cnt)

    per_z_4h = {
        config.zones[i].id: round(math.sqrt(r4_sq[i] / r4_cnt[i]), 3)
        for i in range(n)
        if r4_cnt[i] > 0
    }
    per_z_ol = {
        config.zones[i].id: round(math.sqrt(ol_sq[i] / ol_cnt[i]), 3)
        for i in range(n)
        if ol_cnt[i] > 0
    }
    tot_r4_cnt = max(1, sum(r4_cnt))
    tot_ol_cnt = max(1, sum(ol_cnt))
    return ValidationMetrics(
        rolling_4h_rmse_c=round(math.sqrt(sum(r4_sq) / tot_r4_cnt), 3),
        rolling_6h_rmse_c=round(math.sqrt(r6_sq / max(1, r6_cnt)), 3),
        open_loop_rmse_c=round(math.sqrt(sum(ol_sq) / tot_ol_cnt), 3),
        per_zone_4h_rmse_c=per_z_4h,
        per_zone_open_loop_rmse_c=per_z_ol,
    )


def _compute_param_diffs(
    orig: SystemConfig,
    zones: list[ZoneConfig],
    unctrl: list[UncontrolledZoneConfig],
    couplings: list[CouplingConfig],
    solar_mults: dict[str, float],
    baseline_u_out_scales: dict[str, float] | None,
    baseline_solar_mults: dict[str, float] | None,
) -> dict[str, Any]:
    windowed_set = {w.zone_id for w in orig.windows}
    zone_diffs: list[dict[str, Any]] = []
    for oz, nz in zip(orig.zones, zones):
        u_scale = baseline_u_out_scales.get(oz.id, 1.0) if baseline_u_out_scales else 1.0
        s_old = baseline_solar_mults.get(oz.id, 1.0) if baseline_solar_mults else 1.0
        entry: dict[str, Any] = {
            "id": oz.id,
            "name": oz.name,
            "hydraulic_weight": [round(oz.hydraulic_weight, 2), round(nz.hydraulic_weight, 2)],
            "u_out_wk": [round(oz.u_out_wk * u_scale, 2), round(nz.u_out_wk, 2)],
            "ambient_coupling_wk": [
                round(oz.ambient_coupling_wk, 2),
                round(nz.ambient_coupling_wk, 2),
            ],
            "base_gain_w": [round(oz.base_gain_w, 1), round(nz.base_gain_w, 1)],
            "c_slab_mj_k": [round(oz.c_slab_mj_k, 2), round(nz.c_slab_mj_k, 2)],
            "c_air_mj_k": [round(oz.c_air_mj_k, 2), round(nz.c_air_mj_k, 2)],
            "g_sa_wk": [round(oz.g_sa_wk, 1), round(nz.g_sa_wk, 1)],
        }
        if oz.id in windowed_set:
            entry["solar_mult"] = [round(s_old, 2), round(solar_mults.get(oz.id, 1.0), 2)]
        else:
            entry["fallback_solar_area_m2"] = [
                round(oz.fallback_solar_area_m2, 2),
                round(nz.fallback_solar_area_m2, 2),
            ]
        if oz.pass_through_links:
            entry["pass_through_links"] = [
                {
                    "source": ol.source,
                    "before": round(ol.weight, 2),
                    "after": round(nl.weight, 2),
                }
                for ol, nl in zip(oz.pass_through_links, nz.pass_through_links)
            ]
        zone_diffs.append(entry)

    coupling_diffs = [
        {
            "id": oc.id,
            "zone_a": oc.zone_a,
            "zone_b": oc.zone_b,
            "conductance_wk": [round(oc.conductance_wk, 2), round(nc.conductance_wk, 2)],
        }
        for oc, nc in zip(orig.couplings, couplings)
    ]
    unctrl_diffs = [
        {
            "id": ou.id,
            "name": ou.name,
            "hydraulic_weight": [round(ou.hydraulic_weight, 2), round(nu.hydraulic_weight, 2)],
        }
        for ou, nu in zip(orig.uncontrolled_zones, unctrl)
    ]
    return {
        "zones": zone_diffs,
        "uncontrolled_zones": unctrl_diffs,
        "couplings": coupling_diffs,
    }


def _detect_bound_hits(spec: _ModelSpec, theta: list[float]) -> list[str]:
    """Return human-readable labels for active parameters pinned to an optimizer limit."""
    p, _ = _unpack_theta(spec, theta)
    labels: dict[int, str] = {}
    for i, z in enumerate(spec.config.zones):
        labels[spec.w_ctrl_idx[i]] = f"{z.name} w"
        labels[spec.c_slab_idx[i]] = f"{z.name} C_slab"
        labels[spec.c_air_idx[i]] = f"{z.name} C_air"
        labels[spec.g_sa_idx[i]] = f"{z.name} G_sa"
        labels[spec.u_out_idx[i]] = f"{z.name} U_out"
        labels[spec.g_amb_idx[i]] = f"{z.name} ambient_coupling"
        labels[spec.sol_idx[i]] = (
            f"{z.name} solar_mult" if spec.windowed_zones[i] else f"{z.name} solar_area"
        )
        labels[spec.b_int_idx[i]] = f"{z.name} base_gain"
    for ui, uz in enumerate(spec.config.uncontrolled_zones):
        labels[spec.w_unctrl_idx[ui]] = f"{uz.name} (uncontrolled) w"
    for ps in spec.pt_specs:
        zname = spec.config.zones[ps.zone_idx].name
        labels[ps.param_idx] = f"{zname} pass-through ({ps.source})"
    for k, (ia, ib) in enumerate(spec.edge_pairs):
        za = spec.config.zones[ia].name
        zb = spec.config.zones[ib].name
        labels[spec.g_edge_idx[k]] = f"{za} <-> {zb}"

    hits: list[str] = []
    for slot in spec.slots:
        if not slot.active:
            continue
        val = p[slot.idx]
        lbl = labels.get(slot.idx, f"param[{slot.idx}]")
        if slot.hi > 0.0 and val >= slot.hi * 0.985 and slot.orig_val < slot.hi * 0.985:
            hits.append(f"{lbl} ({val:.3g} at max)")
        elif slot.lo > 0.0 and val <= slot.lo * 1.015 and slot.orig_val > slot.lo * 1.015:
            hits.append(f"{lbl} ({val:.3g} at min)")
    return hits


def _run_adam_stage(
    spec: _ModelSpec,
    dataset: CalibrationDataset,
    train_windows: list[tuple[int, int]],
    warmup_steps: int,
    huber_delta: float,
    theta_init: list[float],
    *,
    active_override: frozenset[int] | None,
    loss_mode: str,
    loss_scale: float,
    n_iters: int,
    lr: float,
    t_start_wall: float,
    max_elapsed_s: float,
    zone_loss_mask: list[list[bool]] | None,
    air_track_zones_override: list[list[bool]] | None,
    whole_house_u_target: float | None,
    whole_house_u_weight: float,
    hydraulic_sum_anchor_weight: float = 0.0,
) -> tuple[list[float], float, int, bool]:
    """Run a single Adam optimization stage over the selected parameter subset."""
    theta = theta_init[:]
    m = [0.0] * spec.n_params
    v = [0.0] * spec.n_params
    b1 = 0.9
    b2 = 0.999
    eps = 1e-8

    best_loss, grad = _loss_and_adjoint(
        spec,
        dataset,
        train_windows,
        warmup_steps,
        huber_delta,
        theta,
        loss_mode=loss_mode,
        loss_scale=loss_scale,
        zone_loss_mask=zone_loss_mask,
        air_track_zones_override=air_track_zones_override,
        whole_house_u_target=whole_house_u_target,
        whole_house_u_weight=whole_house_u_weight,
        hydraulic_sum_anchor_weight=hydraulic_sum_anchor_weight,
        active_override=active_override,
    )
    best_theta = theta[:]
    no_improve = 0
    iters_run = 0
    hit_budget = False

    for it in range(1, n_iters + 1):
        if (time.monotonic() - t_start_wall) > max_elapsed_s:
            hit_budget = True
            break

        gnorm = math.sqrt(sum(g * g for g in grad))
        if gnorm > 5.0:
            scale = 5.0 / gnorm
            grad = [g * scale for g in grad]

        b1_corr = 1.0 - (b1 ** it)
        b2_corr = 1.0 - (b2 ** it)
        lr_it = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(1, n_iters))))
        for j, slot in enumerate(spec.slots):
            if not slot.active:
                continue
            if active_override is not None and j not in active_override:
                continue
            gj = grad[j]
            mj = b1 * m[j] + (1.0 - b1) * gj
            vj = b2 * v[j] + (1.0 - b2) * (gj * gj)
            m[j] = mj
            v[j] = vj
            m_hat = mj / b1_corr
            v_hat = vj / b2_corr
            th_new = theta[j] - lr_it * m_hat / (math.sqrt(v_hat) + eps)
            if slot.kind == "log":
                lo_t = math.log(max(1e-6, slot.lo))
                hi_t = math.log(max(1e-6, slot.hi))
            elif slot.kind == "linear":
                lo_t = slot.lo / 100.0
                hi_t = slot.hi / 100.0
            else:
                lo_t = slot.lo
                hi_t = slot.hi
            if th_new <= lo_t:
                th_new = lo_t
                if m[j] > 0.0:
                    m[j] = 0.0
            elif th_new >= hi_t:
                th_new = hi_t
                if m[j] < 0.0:
                    m[j] = 0.0
            theta[j] = th_new

        cur_loss, grad = _loss_and_adjoint(
            spec,
            dataset,
            train_windows,
            warmup_steps,
            huber_delta,
            theta,
            loss_mode=loss_mode,
            loss_scale=loss_scale,
            zone_loss_mask=zone_loss_mask,
            air_track_zones_override=air_track_zones_override,
            whole_house_u_target=whole_house_u_target,
            whole_house_u_weight=whole_house_u_weight,
            hydraulic_sum_anchor_weight=hydraulic_sum_anchor_weight,
            active_override=active_override,
        )
        iters_run = it
        if cur_loss < best_loss * (1.0 - 1e-4):
            no_improve = 0
        else:
            no_improve += 1
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_theta = theta[:]
        if it >= 30 and no_improve >= 20:
            break

    return best_theta, best_loss, iters_run, hit_budget


def fit_thermal_model(
    config: SystemConfig,
    dataset: CalibrationDataset,
    options: CalibrationOptions | None = None,
    *,
    baseline_u_out_scales: dict[str, float] | None = None,
    baseline_solar_mults: dict[str, float] | None = None,
) -> CalibrationResult:
    """Run pure-Python reverse-mode adjoint Adam identification and held-out validation."""
    t_start_wall = time.monotonic()
    opts = options or CalibrationOptions()
    target_zones_tuple: tuple[str, ...] | None = (
        tuple(opts.target_zones) if opts.target_zones else None
    )
    if target_zones_tuple:
        known_ids = {z.id for z in config.zones}
        unknown = [zid for zid in target_zones_tuple if zid not in known_ids]
        if unknown:
            raise ValueError(f"Unknown target zone(s): {', '.join(unknown)}")

    if opts.auto_detect_disturbances:
        eff_zone_mask, eff_air_track, auto_excl_h = _detect_unmodeled_disturbances(
            config,
            dataset,
            cooldown_hours=opts.high_watt_gain_cooldown_hours,
        )
    else:
        eff_zone_mask = dataset.zone_loss_mask
        eff_air_track = dataset.air_track_zones
        auto_excl_h = 0.0

    diag, missing_data_frozen = analyze_dataset(
        config, dataset, zone_loss_mask=eff_zone_mask
    )
    diag.auto_disturbance_excluded_hours = round(auto_excl_h, 2)
    if target_zones_tuple:
        target_set = set(target_zones_tuple)
        user_frozen = {i for i, z in enumerate(config.zones) if z.id not in target_set}
        for i, zs in enumerate(diag.zone_stats):
            zs.frozen_by_selection = i in user_frozen
        frozen_zones = missing_data_frozen | user_frozen
        if all(
            i in missing_data_frozen
            for i, z in enumerate(config.zones)
            if z.id in target_set
        ):
            raise ValueError(
                f"Selected target zone(s) ({', '.join(target_zones_tuple)}) lack sufficient valid temperature history."
            )
    else:
        user_frozen = set()
        frozen_zones = missing_data_frozen

    if diag.blocking_errors:
        return CalibrationResult(
            success=False,
            improved=False,
            diagnostics=diag,
            elapsed_s=time.monotonic() - t_start_wall,
            target_zones=target_zones_tuple,
        )

    total_steps = len(dataset.timestamps)
    split_idx = int(total_steps * max(0.5, min(0.85, opts.train_fraction)))

    # Freeze any zone with < 20% valid temperature coverage inside the training split
    # (e.g., a newly added zone that only has data near the end of the window).
    train_valid_steps = [
        t
        for t in range(split_idx)
        if dataset.valid_step[t] and (dataset.loss_mask is None or dataset.loss_mask[t])
    ]
    if train_valid_steps:
        n_train_valid = len(train_valid_steps)
        for i, z in enumerate(config.zones):
            if i in missing_data_frozen:
                continue
            train_valid_cnt = sum(
                1
                for t in train_valid_steps
                if (eff_zone_mask is None or eff_zone_mask[t][i])
                and dataset.t_meas[t][i] is not None
                and math.isfinite(dataset.t_meas[t][i])  # type: ignore[arg-type]
            )
            train_cov = train_valid_cnt / n_train_valid
            if train_cov < 0.20:
                missing_data_frozen.add(i)
                frozen_zones.add(i)
                diag.zone_stats[i].frozen_due_to_missing_data = True
                diag.warnings.append(
                    f"Zone '{z.name}' has only {train_cov * 100:.0f}% valid temperature readings "
                    "in the training split; keeping its parameters at prior values."
                )
        if target_zones_tuple and all(
            i in missing_data_frozen
            for i, z in enumerate(config.zones)
            if z.id in target_zones_tuple
        ):
            raise ValueError(
                f"Selected target zone(s) ({', '.join(target_zones_tuple)}) lack sufficient valid temperature history in the training split."
            )
        if len(missing_data_frozen) >= len(config.zones):
            diag.blocking_errors.append(
                "No controlled zone has at least 20% valid temperature readings in the training split."
            )
            return CalibrationResult(
                success=False,
                improved=False,
                diagnostics=diag,
                elapsed_s=time.monotonic() - t_start_wall,
                target_zones=target_zones_tuple,
            )
    steps_per_hour = max(1, int(round(3600.0 / dataset.dt_s)))
    win_steps = max(12, opts.window_hours * steps_per_hour)
    stride_steps = max(1, opts.window_stride_hours * steps_per_hour)
    warmup_steps = max(0, min(win_steps // 3, opts.warmup_hours * steps_per_hour))

    train_windows = _build_windows(dataset.valid_step, 0, split_idx, win_steps, stride_steps)
    if not train_windows:
        diag.blocking_errors.append(
            "No contiguous valid training window of sufficient length found in history."
        )
        return CalibrationResult(
            success=False,
            improved=False,
            diagnostics=diag,
            elapsed_s=time.monotonic() - t_start_wall,
        )

    val_windows = _build_windows(
        dataset.valid_step, split_idx, total_steps, max(4, 4 * steps_per_hour), steps_per_hour
    )
    if not val_windows:
        diag.blocking_errors.append(
            "No contiguous valid held-out validation segment found in recent history."
        )
        return CalibrationResult(
            success=False,
            improved=False,
            diagnostics=diag,
            elapsed_s=time.monotonic() - t_start_wall,
        )

    # Check uncontrolled zone variability
    loss_mask = dataset.loss_mask
    valid_steps = [
        i
        for i, ok in enumerate(dataset.valid_step)
        if ok and (loss_mask is None or loss_mask[i])
    ]
    unctrl_varies: list[bool] = []
    for ui in range(len(config.uncontrolled_zones)):
        vals = {dataset.uncontrolled_open[t][ui] for t in valid_steps}
        unctrl_varies.append(len(vals) > 1 or any(vals))

    windowed_set = {w.zone_id for w in config.windows}
    n_valid = max(1, len(valid_steps))
    zone_mean_solar: list[float] = []
    for zi, z in enumerate(config.zones):
        if z.id in windowed_set:
            zone_mean_solar.append(
                sum(dataset.q_sol_base[t][zi] for t in valid_steps) / n_valid
            )
        else:
            zone_mean_solar.append(
                sum(dataset.ghi_eff[t] for t in valid_steps) / n_valid
            )

    zone_transitions = [zs.valve_transitions for zs in diag.zone_stats]
    spec, theta0 = _build_model_spec(
        config,
        opts,
        frozen_zones,
        zone_transitions,
        unctrl_varies,
        diag.t_out_span_c,
        baseline_u_out_scales=baseline_u_out_scales,
        baseline_solar_mults=baseline_solar_mults,
        zone_mean_solar=zone_mean_solar,
        missing_data_frozen=missing_data_frozen,
        user_frozen=user_frozen,
    )

    whole_house_u_target = (
        _estimate_whole_house_u_out(config, dataset, eff_zone_mask, end_idx=split_idx)
        if (not frozen_zones and opts.whole_house_u_anchor_weight > 0.0)
        else None
    )

    cal_u_out_scales = (
        {
            z.id: baseline_u_out_scales.get(z.id, 1.0)
            for i, z in enumerate(config.zones)
            if i in frozen_zones and z.id in baseline_u_out_scales
        }
        if baseline_u_out_scales
        else None
    )

    # Seed optimization from theta0 (prior)
    best_theta = theta0[:]
    iters_run = 0
    hit_budget = False

    if opts.staged_fitting and opts.robust_loss == "annealed_cauchy":
        # Stage 1 (Huber warm-start): enter the right physical basin across all active parameters
        s1_iters = min(65, max(1, int(round(opts.n_iters * 0.4))))
        s2_iters = max(0, opts.n_iters - s1_iters)
        best_theta, _, it1, hit_budget = _run_adam_stage(
            spec,
            dataset,
            train_windows,
            warmup_steps,
            opts.huber_delta_c,
            best_theta,
            active_override=None,
            loss_mode="huber",
            loss_scale=opts.huber_delta_c,
            n_iters=s1_iters,
            lr=opts.learning_rate,
            t_start_wall=t_start_wall,
            max_elapsed_s=opts.max_elapsed_s,
            zone_loss_mask=eff_zone_mask,
            air_track_zones_override=eff_air_track,
            whole_house_u_target=whole_house_u_target,
            whole_house_u_weight=opts.whole_house_u_anchor_weight,
            hydraulic_sum_anchor_weight=opts.hydraulic_sum_anchor_weight,
        )
        iters_run += it1

        # Stage 2 (Cauchy refinement): suppress residual outlier tails (e.g. unmodeled wall heat)
        if s2_iters > 0 and not hit_budget:
            best_theta, _, it2, hit_budget = _run_adam_stage(
                spec,
                dataset,
                train_windows,
                warmup_steps,
                opts.huber_delta_c,
                best_theta,
                active_override=None,
                loss_mode="cauchy",
                loss_scale=opts.cauchy_scale_c,
                n_iters=s2_iters,
                lr=opts.learning_rate * 0.75,
                t_start_wall=t_start_wall,
                max_elapsed_s=opts.max_elapsed_s,
                zone_loss_mask=eff_zone_mask,
                air_track_zones_override=eff_air_track,
                whole_house_u_target=whole_house_u_target,
                whole_house_u_weight=opts.whole_house_u_anchor_weight,
                hydraulic_sum_anchor_weight=opts.hydraulic_sum_anchor_weight,
            )
            iters_run += it2
    else:
        single_mode = (
            "cauchy" if opts.robust_loss in ("cauchy", "annealed_cauchy") else "huber"
        )
        single_scale = opts.cauchy_scale_c if single_mode == "cauchy" else opts.huber_delta_c
        best_theta, _, iters_run, hit_budget = _run_adam_stage(
            spec,
            dataset,
            train_windows,
            warmup_steps,
            opts.huber_delta_c,
            best_theta,
            active_override=None,
            loss_mode=single_mode,
            loss_scale=single_scale,
            n_iters=opts.n_iters,
            lr=opts.learning_rate,
            t_start_wall=t_start_wall,
            max_elapsed_s=opts.max_elapsed_s,
            zone_loss_mask=eff_zone_mask,
            air_track_zones_override=eff_air_track,
            whole_house_u_target=whole_house_u_target,
            whole_house_u_weight=opts.whole_house_u_anchor_weight,
            hydraulic_sum_anchor_weight=opts.hydraulic_sum_anchor_weight,
        )

    if hit_budget:
        diag.warnings.append(
            f"Stopped early after {iters_run} iterations to respect {opts.max_elapsed_s:.0f}s time budget "
            "(slow convergence can indicate mismatched thermal mass priors or a long history window — "
            "consider shortening the calibration range or adjusting slab/envelope presets)."
        )

    zones_out, unctrl_out, couplings_out, solar_mults = _build_calibrated_components(
        spec, best_theta
    )
    cal_config = SystemConfig(
        latitude=config.latitude,
        longitude=config.longitude,
        zones=zones_out,
        uncontrolled_zones=unctrl_out,
        windows=config.windows,
        gains=config.gains,
        couplings=couplings_out,
        tuning=config.tuning,
        ambient_temp_c=config.ambient_temp_c,
    )

    baseline_metrics = _evaluate_held_out(
        config,
        dataset,
        split_idx,
        total_steps,
        frozen_zones,
        u_out_scales=baseline_u_out_scales,
        solar_mults=baseline_solar_mults,
        zone_loss_mask=eff_zone_mask,
    )
    calibrated_metrics = _evaluate_held_out(
        cal_config,
        dataset,
        split_idx,
        total_steps,
        frozen_zones,
        u_out_scales=cal_u_out_scales,
        solar_mults=solar_mults,
        zone_loss_mask=eff_zone_mask,
    )

    r4_improved = calibrated_metrics.rolling_4h_rmse_c < (baseline_metrics.rolling_4h_rmse_c - 1e-3)
    ol_regressed = calibrated_metrics.open_loop_rmse_c > (baseline_metrics.open_loop_rmse_c * 1.10 + 0.03)
    improved = r4_improved and not ol_regressed
    if not r4_improved:
        diag.warnings.append(
            f"Calibrated held-out 4h RMSE ({calibrated_metrics.rolling_4h_rmse_c:.3f} °C) "
            f"did not improve over baseline ({baseline_metrics.rolling_4h_rmse_c:.3f} °C)."
        )
    elif ol_regressed:
        diag.warnings.append(
            f"Held-out 4h RMSE improved slightly ({baseline_metrics.rolling_4h_rmse_c:.3f} -> "
            f"{calibrated_metrics.rolling_4h_rmse_c:.3f} °C), but open-loop RMSE regressed "
            f"({baseline_metrics.open_loop_rmse_c:.3f} -> {calibrated_metrics.open_loop_rmse_c:.3f} °C); "
            "marking calibration as not improved."
        )
    elif calibrated_metrics.open_loop_rmse_c > baseline_metrics.open_loop_rmse_c * 1.05 + 0.02:
        diag.warnings.append(
            f"Held-out 4h forecast improved, but long open-loop RMSE rose slightly "
            f"({baseline_metrics.open_loop_rmse_c:.3f} -> {calibrated_metrics.open_loop_rmse_c:.3f} °C)."
        )

    bound_hits = _detect_bound_hits(spec, best_theta)
    diag.bound_hits = bound_hits
    if bound_hits:
        diag.warnings.append(
            f"{len(bound_hits)} parameter(s) hit optimizer limits ({', '.join(bound_hits)}) — "
            "this can indicate an unmodeled heat source (e.g., fireplace, open doors) or tight priors."
        )

    diffs = _compute_param_diffs(
        config,
        zones_out,
        unctrl_out,
        couplings_out,
        solar_mults,
        baseline_u_out_scales,
        baseline_solar_mults,
    )
    return CalibrationResult(
        success=True,
        improved=improved,
        diagnostics=diag,
        baseline_metrics=baseline_metrics,
        calibrated_metrics=calibrated_metrics,
        fitted_zones=zones_out,
        fitted_uncontrolled_zones=unctrl_out,
        fitted_couplings=couplings_out,
        fitted_solar_mults=solar_mults,
        param_diffs=diffs,
        iterations_run=iters_run,
        elapsed_s=time.monotonic() - t_start_wall,
        target_zones=target_zones_tuple,
    )
