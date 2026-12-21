"""Tests for pure-Python reverse-mode adjoint calibration engine."""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.calibration import (  # noqa: E402
    CalibrationDataset,
    CalibrationOptions,
    _build_model_spec,
    _build_windows,
    _estimate_whole_house_u_out,
    _loss_and_adjoint,
    analyze_dataset,
    fit_thermal_model,
)
from engine.models import (  # noqa: E402
    CouplingConfig,
    PassThroughLink,
    SystemConfig,
    TuningConfig,
    UncontrolledZoneConfig,
    WindowConfig,
    ZoneConfig,
)
from engine.thermal import SOLAR_SLAB_FRACTION  # noqa: E402


def _make_synthetic_system(
    *,
    aoz: float = 6.0,
    with_windows: bool = True,
    with_uncontrolled: bool = True,
) -> SystemConfig:
    z1 = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=5.0,
        c_slab_mj_k=14.0,
        c_air_mj_k=3.0,
        g_sa_wk=350.0,
        u_out_wk=28.0,
        base_gain_w=120.0,
        fallback_solar_area_m2=0.0 if with_windows else 1.4,
    )
    z2 = ZoneConfig(
        id="bedroom",
        name="Bedroom",
        temp_entity="sensor.t_bed",
        valve_entities=["switch.v_bed"],
        hydraulic_weight=2.5,
        pass_through_links=[
            PassThroughLink(source="__aoz__" if aoz > 0 else "living", weight=0.45),
            *(
                [PassThroughLink(source="bath", weight=0.35)]
                if with_uncontrolled
                else []
            ),
        ],
        c_slab_mj_k=6.0,
        c_air_mj_k=1.5,
        g_sa_wk=150.0,
        u_out_wk=14.0,
        base_gain_w=40.0,
        fallback_solar_area_m2=0.0 if with_windows else 0.4,
    )
    windows = (
        [
            WindowConfig(
                id="w_liv",
                zone_id="living",
                name="Living S",
                height_cm=200,
                width_cm=250,
                azimuth_deg=180.0,
            ),
            WindowConfig(
                id="w_bed",
                zone_id="bedroom",
                name="Bed E",
                height_cm=140,
                width_cm=120,
                azimuth_deg=90.0,
            ),
        ]
        if with_windows
        else []
    )
    unctrl = (
        [
            UncontrolledZoneConfig(
                id="bath",
                name="Bathroom",
                state_entities=["switch.v_bath"],
                hydraulic_weight=1.8,
            )
        ]
        if with_uncontrolled
        else []
    )
    couplings = [
        CouplingConfig(id="c_lb", zone_a="living", zone_b="bedroom", conductance_wk=22.0)
    ]
    return SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z1, z2],
        uncontrolled_zones=unctrl,
        windows=windows,
        couplings=couplings,
        tuning=TuningConfig(always_on_weight=aoz, nominal_hp_power_w=10000.0),
    )


def _simulate_synthetic_dataset(
    cfg: SystemConfig,
    *,
    days: int = 10,
    solar_mults: dict[str, float] | None = None,
    noise_std: float = 0.0,
    outlier_step: int | None = None,
    seed: int = 42,
) -> CalibrationDataset:
    rng = random.Random(seed)
    dt_s = 300.0
    steps = days * 288
    n = len(cfg.zones)
    nu = len(cfg.uncontrolled_zones)
    ao_w = cfg.tuning.always_on_weight

    timestamps = [1700000000.0 + t * dt_s for t in range(steps)]
    t_out = [
        4.0 + 6.0 * math.sin(2.0 * math.pi * t / 288.0 - 1.2) + 2.5 * math.sin(2.0 * math.pi * t / (4 * 288.0))
        for t in range(steps)
    ]
    ghi_eff = [
        max(0.0, 480.0 * math.sin(2.0 * math.pi * (t % 288 - 84) / 288.0))
        if 84 <= (t % 288) <= 192
        else 0.0
        for t in range(steps)
    ]
    q_sol_base = [
        [ghi_eff[t] * (1.8 if i == 0 else 1.2) for i in range(n)]
        for t in range(steps)
    ]
    q_int = [
        [250.0 if (t % 288 in range(210, 234) and i == 0) else 0.0 for i in range(n)]
        for t in range(steps)
    ]

    valve_open = []
    unctrl_open = []
    hp_heat_w = []
    ta = [22.0 if i == 0 else 19.5 for i in range(n)]
    ts = [ta[i] + 0.8 for i in range(n)]
    t_meas: list[list[float | None]] = []

    z_idx = cfg.zone_index()
    u_idx = {u.id: idx for idx, u in enumerate(cfg.uncontrolled_zones)}
    windowed_set = {w.zone_id for w in cfg.windows}

    hp_on = False
    for t in range(steps):
        # Realistic thermostatic cycling with room setpoint contrast so couplings & weights are identifiable
        if ta[0] < 21.6 or (n > 1 and ta[1] < 19.2):
            hp_on = True
        elif ta[0] > 22.4 and (n <= 1 or ta[1] > 19.9):
            hp_on = False
        phase = (t // 16) % 4
        v0 = (phase in (0, 1, 2) and ta[0] < 22.3) or ta[0] < 21.5
        v1 = (phase in (1, 2, 3) and ta[min(1, n - 1)] < 20.1) or ta[min(1, n - 1)] < 19.1
        if not v0 and not v1:
            v0 = (t % 24) < 12
        valve_open.append([v0, v1][:n])
        u0 = ((t // 30) % 2) == 0
        unctrl_open.append([u0][:nu])
        hp_heat_w.append(3500.0 + 300.0 * math.sin(t / 40.0) if hp_on else 0.0)
        if outlier_step is not None and t == outlier_step:
            t_meas.append([ta[0] - 3.2 if i == 0 else ta[i] for i in range(n)])
        elif t % 97 == 50:
            t_meas.append([None if i == 1 else ta[i] + rng.gauss(0.0, noise_std) for i in range(n)])
        else:
            t_meas.append([ta[i] + rng.gauss(0.0, noise_std) for i in range(n)])

        if t == steps - 1:
            break

        q_ufh = [0.0] * n
        if hp_heat_w[t] > 0.0:
            open_c = sum(cfg.zones[i].hydraulic_weight for i in range(n) if valve_open[t][i])
            open_u = sum(
                cfg.uncontrolled_zones[u].hydraulic_weight
                for u in range(nu)
                if unctrl_open[t][u]
            )
            denom = ao_w + open_u + open_c
            if denom > 1e-6:
                for i, z in enumerate(cfg.zones):
                    pw = 0.0
                    for lnk in z.pass_through_links:
                        if lnk.source == "__aoz__" and ao_w > 1e-6:
                            pw += lnk.weight
                        elif lnk.source in u_idx and unctrl_open[t][u_idx[lnk.source]]:
                            pw += lnk.weight
                        elif lnk.source in z_idx and valve_open[t][z_idx[lnk.source]]:
                            pw += lnk.weight
                    own = z.hydraulic_weight if valve_open[t][i] else 0.0
                    q_ufh[i] = hp_heat_w[t] * min(1.0, (own + pw) / denom)

        q_cpl = [0.0] * n
        for c in cfg.couplings:
            ia, ib = z_idx[c.zone_a], z_idx[c.zone_b]
            fl = c.conductance_wk * (ta[ib] - ta[ia])
            q_cpl[ia] += fl
            q_cpl[ib] -= fl

        ta_next = [0.0] * n
        ts_next = [0.0] * n
        for i, z in enumerate(cfg.zones):
            sm = (solar_mults or {}).get(z.id, 1.0)
            q_s = (
                q_sol_base[t][i] * sm
                if z.id in windowed_set
                else ghi_eff[t] * z.fallback_solar_area_m2 * sm
            )
            q_sa = z.g_sa_wk * (ts[i] - ta[i])
            ts_next[i] = ts[i] + (dt_s / (z.c_slab_mj_k * 1e6)) * (
                q_ufh[i] + SOLAR_SLAB_FRACTION * q_s - q_sa
            )
            ta_next[i] = ta[i] + (dt_s / (z.c_air_mj_k * 1e6)) * (
                q_sa - z.u_out_wk * (ta[i] - t_out[t]) + q_cpl[i] + (1.0 - SOLAR_SLAB_FRACTION) * q_s + q_int[t][i] + z.base_gain_w
            )
        ta = ta_next
        ts = ts_next

    return CalibrationDataset(
        dt_s=dt_s,
        timestamps=timestamps,
        t_meas=t_meas,
        valve_open=valve_open,
        uncontrolled_open=unctrl_open,
        hp_heat_w=hp_heat_w,
        t_out=t_out,
        q_sol_base=q_sol_base,
        ghi_eff=ghi_eff,
        q_int=q_int,
        valid_step=[True] * steps,
        has_heat_output_sensor=True,
    )


def _check_adjoint_gradient(aoz: float, with_windows: bool) -> None:
    cfg = _make_synthetic_system(aoz=aoz, with_windows=with_windows, with_uncontrolled=True)
    ds = _simulate_synthetic_dataset(cfg, days=3, solar_mults={"living": 1.15, "bedroom": 0.85})
    # Also exercise loss_mask & air_track_zones in the finite-difference gradient check
    n_t = len(ds.timestamps)
    ds.loss_mask = [not (100 <= t < 130) for t in range(n_t)]
    ds.air_track_zones = [[(100 <= t < 112), False] for t in range(n_t)]
    opts = CalibrationOptions(
        fit_thermal_mass=True, huber_delta_c=0.4, window_hours=24, warmup_hours=3
    )
    spec, theta0 = _build_model_spec(
        cfg,
        opts,
        frozen_zones=set(),
        zone_transitions=[10, 10],
        unctrl_active_varies=[True],
        t_out_span_c=12.0,
    )
    # Perturb theta so residuals hit both quadratic and linear Huber regimes
    theta = [t + (0.07 if j % 2 == 0 else -0.05) for j, t in enumerate(theta0)]
    windows = _build_windows(ds.valid_step, 0, len(ds.timestamps), 24 * 12, 12 * 12)
    _, grad = _loss_and_adjoint(spec, ds, windows, 36, opts.huber_delta_c, theta)

    eps = 1e-6
    for j in range(spec.n_params):
        tp = theta[:]
        tm = theta[:]
        tp[j] += eps
        tm[j] -= eps
        lp, _ = _loss_and_adjoint(spec, ds, windows, 36, opts.huber_delta_c, tp)
        lm, _ = _loss_and_adjoint(spec, ds, windows, 36, opts.huber_delta_c, tm)
        fd = (lp - lm) / (2.0 * eps)
        denom = max(1e-5, abs(fd), abs(grad[j]))
        rel_err = abs(grad[j] - fd) / denom
        assert rel_err < 1e-4, f"slot {j} ({spec.slots[j]}): grad={grad[j]} fd={fd} rel_err={rel_err}"


def test_adjoint_gradients_match_finite_differences():
    _check_adjoint_gradient(aoz=6.0, with_windows=True)
    _check_adjoint_gradient(aoz=0.0, with_windows=False)


def test_parameter_recovery_with_perturbed_priors_and_outlier():
    true_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=True)
    ds = _simulate_synthetic_dataset(
        true_cfg, days=10, noise_std=0.03, outlier_step=600, seed=7
    )

    # Corrupt initial guesses significantly
    guess_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=True)
    guess_cfg.zones[0].hydraulic_weight = 2.5  # true 5.0
    guess_cfg.zones[0].u_out_wk = 45.0  # true 28.0
    guess_cfg.zones[0].base_gain_w = 20.0  # true 120.0
    guess_cfg.zones[0].fallback_solar_area_m2 = 0.2  # true 1.4
    guess_cfg.zones[1].u_out_wk = 8.0  # true 14.0
    guess_cfg.zones[1].pass_through_links[0].weight = 0.1  # true 0.45
    guess_cfg.couplings[0].conductance_wk = 6.0  # true 22.0

    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(
            n_iters=160,
            learning_rate=0.06,
            window_hours=96,
            window_stride_hours=48,
        ),
    )
    assert res.success is True
    assert res.improved is True
    assert res.baseline_metrics is not None and res.calibrated_metrics is not None
    assert res.calibrated_metrics.rolling_4h_rmse_c < res.baseline_metrics.rolling_4h_rmse_c * 0.5
    assert res.calibrated_metrics.open_loop_rmse_c < 0.30

    z0 = res.fitted_zones[0]
    assert abs(z0.u_out_wk - 28.0) < 6.0
    assert abs(z0.hydraulic_weight - 5.0) < 1.5
    assert abs(z0.fallback_solar_area_m2 - 1.4) < 0.35
    assert res.fitted_couplings[0].conductance_wk > 9.5


def test_locked_rotameter_weights_remain_constant():
    true_cfg = _make_synthetic_system(aoz=6.0, with_windows=True, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(
        true_cfg, days=10, solar_mults={"living": 1.35, "bedroom": 0.70}
    )

    guess_cfg = _make_synthetic_system(aoz=6.0, with_windows=True, with_uncontrolled=False)
    guess_cfg.zones[0].u_out_wk = 42.0
    guess_cfg.zones[1].u_out_wk = 8.0
    orig_w0 = guess_cfg.zones[0].hydraulic_weight
    orig_w1 = guess_cfg.zones[1].hydraulic_weight

    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(fit_hydraulic_weights=False, n_iters=120, learning_rate=0.06),
    )
    assert res.success is True
    assert res.improved is True
    assert res.fitted_zones[0].hydraulic_weight == orig_w0
    assert res.fitted_zones[1].hydraulic_weight == orig_w1
    assert res.fitted_solar_mults["living"] > 1.15
    assert res.fitted_solar_mults["bedroom"] < 0.85


def test_aoz_zero_normalizes_weights_and_improves_fit():
    true_cfg = _make_synthetic_system(aoz=0.0, with_windows=False, with_uncontrolled=False)
    # Remove pass-through & coupling in this 2-zone AOZ=0 fixture so w0/w1 ratio is directly identifiable
    true_cfg.zones[1].pass_through_links = []
    true_cfg.couplings = []
    ds = _simulate_synthetic_dataset(true_cfg, days=10, noise_std=0.02)

    guess_cfg = _make_synthetic_system(aoz=0.0, with_windows=False, with_uncontrolled=False)
    guess_cfg.zones[1].pass_through_links = []
    guess_cfg.couplings = []
    guess_cfg.zones[0].hydraulic_weight = 3.75  # sum=7.5, true ratio 5.0:2.5
    guess_cfg.zones[1].hydraulic_weight = 3.75
    guess_cfg.zones[0].u_out_wk = 40.0

    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(n_iters=140, learning_rate=0.06, fit_thermal_mass=False),
    )
    assert res.success is True
    assert res.improved is True
    total_w = sum(z.hydraulic_weight for z in res.fitted_zones)
    assert abs(total_w - 7.5) < 0.05
    ratio = res.fitted_zones[0].hydraulic_weight / res.fitted_zones[1].hydraulic_weight
    assert ratio > 1.40
    assert res.calibrated_metrics is not None
    assert res.calibrated_metrics.rolling_4h_rmse_c < 0.20
    assert res.calibrated_metrics.open_loop_rmse_c < 0.35


def test_safety_gates_block_short_or_cooling_datasets():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    short_ds = _simulate_synthetic_dataset(cfg, days=1)
    res_short = fit_thermal_model(cfg, short_ds)
    assert res_short.success is False
    assert any("48 h" in e for e in res_short.diagnostics.blocking_errors)

    # 5 days, but all marked cooling/invalid
    ds_cool = _simulate_synthetic_dataset(cfg, days=5)
    ds_cool.valid_step = [False] * len(ds_cool.valid_step)
    ds_cool.cooling_excluded_steps = len(ds_cool.valid_step)
    res_cool = fit_thermal_model(cfg, ds_cool)
    assert res_cool.success is False
    assert len(res_cool.diagnostics.blocking_errors) >= 1

    # Already-exact model should report improved=False
    exact_ds = _simulate_synthetic_dataset(cfg, days=8, noise_std=0.0)
    res_exact = fit_thermal_model(cfg, exact_ds, CalibrationOptions(n_iters=40))
    assert res_exact.success is True
    assert res_exact.improved is False


def test_frozen_zone_disabled_groups_bounds_and_nonfinite_tmeas():
    cfg = _make_synthetic_system(aoz=0.0, with_windows=True, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(
        cfg, days=8, solar_mults={"living": 1.2, "bedroom": 0.9}, noise_std=0.02
    )
    # Put zone 1 (bedroom) below 20% temp coverage (frozen) and inject nan/inf in living
    for t in range(len(ds.t_meas)):
        if t % 10 != 0:
            ds.t_meas[t][1] = None
    ds.t_meas[100][0] = float("nan")
    ds.t_meas[200][0] = float("inf")

    # Set unusual / out-of-optimizer-bound values on frozen zone & disabled groups
    cfg.zones[0].c_slab_mj_k = 14.23
    cfg.zones[0].c_air_mj_k = 0.15  # below 0.2 optimizer floor, disabled via fit_thermal_mass=False
    cfg.zones[0].base_gain_w = 650.0  # above 600 optimizer cap, disabled via fit_base_gain=False
    cfg.zones[1].hydraulic_weight = 2.5
    cfg.zones[1].u_out_wk = 14.37
    cfg.couplings[0].conductance_wk = 22.11

    res = fit_thermal_model(
        cfg,
        ds,
        CalibrationOptions(
            fit_thermal_mass=False,
            fit_couplings=False,
            fit_pass_through=False,
            fit_solar=False,
            fit_base_gain=False,
            n_iters=30,
        ),
        baseline_solar_mults={"living": 1.23, "bedroom": 0.87},
    )
    assert res.success is True
    assert res.diagnostics.zone_stats[1].frozen_due_to_missing_data is True

    # Disabled fit groups & frozen zone values must remain bit-for-bit untouched
    z0, z1 = res.fitted_zones[0], res.fitted_zones[1]
    assert z0.c_slab_mj_k == 14.23
    assert z0.c_air_mj_k == 0.15
    assert z0.base_gain_w == 650.0
    assert z1.hydraulic_weight == 2.5  # unchanged even with aoz=0!
    assert z1.u_out_wk == 14.37
    assert res.fitted_couplings[0].conductance_wk == 22.11
    assert res.fitted_solar_mults["living"] == 1.23
    assert res.fitted_solar_mults["bedroom"] == 0.87

    # Active zone bounds stay aligned with Options Flow NumberSelectors
    assert 0.1 <= z0.hydraulic_weight <= 20.0
    for lnk in z1.pass_through_links:
        assert 0.05 <= lnk.weight <= 5.0


def test_nonnegative_base_gain_relative_coupling_bounds_and_bound_warnings():
    true_cfg = _make_synthetic_system(aoz=6.0, with_windows=True, with_uncontrolled=False)
    true_cfg.zones[0].base_gain_w = 0.0
    true_cfg.zones[1].base_gain_w = 0.0
    true_cfg.couplings[0].conductance_wk = 60.0  # far above guess 10.0 (max 35.0)
    ds = _simulate_synthetic_dataset(
        true_cfg, days=8, solar_mults={"living": 2.2, "bedroom": 1.0}, noise_std=0.02
    )
    # Inject a strong extra cooling bias in living room to try pushing base_gain negative
    for t in range(len(ds.q_int)):
        ds.q_int[t][0] += 180.0  # model sees +180W extra input that isn't in T_meas

    guess_cfg = _make_synthetic_system(aoz=6.0, with_windows=True, with_uncontrolled=False)
    guess_cfg.zones[0].base_gain_w = 40.0
    guess_cfg.couplings[0].conductance_wk = 10.0  # prior-relative max = max(35, 2.5*10) = 35.0

    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(n_iters=100, learning_rate=0.08, fit_thermal_mass=False),
    )
    assert res.success is True
    # base_gain_w must never go negative
    for z in res.fitted_zones:
        assert z.base_gain_w >= 0.0
    # Coupling stays within prior-relative upper bound (35.0 W/K)
    assert 2.5 <= res.fitted_couplings[0].conductance_wk <= 35.01
    # Bound-hit warnings fire for ceiling hits (solar_mult / coupling) and NOT for base_gain == 0
    assert res.diagnostics.bound_hits
    assert not any("base_gain" in h and "at min" in h for h in res.diagnostics.bound_hits)
    assert any("hit optimizer limits" in w for w in res.diagnostics.warnings)
    # param_diffs includes c_air_mj_k and g_sa_wk
    zd0 = res.param_diffs["zones"][0]
    assert "c_air_mj_k" in zd0 and "g_sa_wk" in zd0
    # fit_thermal_mass defaults to True; when explicitly False, C_slab/C_air/G_sa stay unchanged
    assert CalibrationOptions().fit_thermal_mass is True
    assert res.fitted_zones[0].c_slab_mj_k == guess_cfg.zones[0].c_slab_mj_k
    # Pass-through link is capped physically relative to prior & source loop
    for lnk in res.fitted_zones[1].pass_through_links:
        assert lnk.weight <= 1.0


def test_low_solar_winter_guard_preserves_solar_mult():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=True, with_uncontrolled=False)
    # Simulate deep-winter low solar (true solar_mult = 1.0 on scaled q_sol_base: living ~10 W, bedroom ~35 W)
    ds = _simulate_synthetic_dataset(
        cfg, days=8, solar_mults={"living": 0.04, "bedroom": 0.25}, noise_std=0.05
    )
    for t in range(len(ds.q_sol_base)):
        ds.q_sol_base[t][0] *= 0.04
        ds.q_sol_base[t][1] *= 0.25
    # Add a mild unmodeled daytime bump in bedroom to verify strong regularization resists bound-slamming
    for t in range(len(ds.t_meas)):
        if ds.q_sol_base[t][1] > 5.0 and ds.t_meas[t][1] is not None:
            ds.t_meas[t][1] += 0.20

    res = fit_thermal_model(
        cfg,
        ds,
        CalibrationOptions(n_iters=100, learning_rate=0.06),
        baseline_solar_mults={"living": 0.92, "bedroom": 1.05},
    )
    assert res.success is True
    # Living (< 25 W mean solar) is frozen bit-for-bit at prior
    assert res.fitted_solar_mults["living"] == 0.92
    # Bedroom (< 60 W mean solar) stays tightly near prior and does not slam to 1.6
    assert 0.85 <= res.fitted_solar_mults["bedroom"] <= 1.35


def test_target_zones_freezes_non_selected_zones_and_fits_touching_couplings():
    import copy

    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=6, noise_std=0.05)

    # Perturb bedroom priors while keeping living at true params
    guess_cfg = copy.deepcopy(cfg)
    guess_cfg.zones[1].u_out_wk = 25.0
    guess_cfg.zones[1].hydraulic_weight = 4.0
    guess_cfg.couplings[0].conductance_wk = 30.0

    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(
            n_iters=80,
            learning_rate=0.08,
            target_zones=("bedroom",),
        ),
    )
    assert res.success is True
    assert res.target_zones == ("bedroom",)
    # Non-selected zone ('living') is frozen bit-for-bit
    assert res.diagnostics.zone_stats[0].frozen_by_selection is True
    assert res.diagnostics.zone_stats[1].frozen_by_selection is False
    assert res.fitted_zones[0].u_out_wk == guess_cfg.zones[0].u_out_wk
    assert res.fitted_zones[0].hydraulic_weight == guess_cfg.zones[0].hydraulic_weight
    # Selected zone ('bedroom') and touching coupling move toward truth
    assert abs(res.fitted_zones[1].u_out_wk - cfg.zones[1].u_out_wk) < abs(
        guess_cfg.zones[1].u_out_wk - cfg.zones[1].u_out_wk
    )
    assert res.fitted_couplings[0].conductance_wk != guess_cfg.couplings[0].conductance_wk

    # Unknown target zone raises ValueError
    try:
        fit_thermal_model(guess_cfg, ds, CalibrationOptions(target_zones=("nonexistent",)))
        assert False, "Expected ValueError for unknown target zone"
    except ValueError as err:
        assert "Unknown target zone" in str(err)


def test_target_zones_fits_hydraulic_weight_when_always_on_weight_is_zero():
    import copy

    cfg = _make_synthetic_system(aoz=0.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=6, noise_std=0.04)

    guess_cfg = copy.deepcopy(cfg)
    # Perturb bedroom hydraulic_weight significantly while living stays at truth
    guess_cfg.zones[1].hydraulic_weight = 5.0

    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(
            n_iters=100,
            learning_rate=0.08,
            fit_hydraulic_weights=True,
            target_zones=("bedroom",),
        ),
    )
    assert res.success is True
    assert res.fitted_zones[0].hydraulic_weight == guess_cfg.zones[0].hydraulic_weight
    assert abs(res.fitted_zones[1].hydraulic_weight - cfg.zones[1].hydraulic_weight) < abs(
        guess_cfg.zones[1].hydraulic_weight - cfg.zones[1].hydraulic_weight
    )


def test_cauchy_and_anchor_adjoint_gradients_match_finite_differences():
    cfg = _make_synthetic_system(aoz=0.0, with_windows=True, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.03, seed=13)
    spec, theta0 = _build_model_spec(
        cfg,
        CalibrationOptions(fit_thermal_mass=True),
        frozen_zones=set(),
        zone_transitions=[10, 10],
        unctrl_active_varies=[],
        t_out_span_c=8.0,
    )
    theta = [v + 0.04 * ((i % 3) - 1) for i, v in enumerate(theta0)]
    windows = _build_windows(ds.valid_step, 0, 200, 100, 100)
    n_steps = len(ds.timestamps)
    zone_mask = [[(t % 17 != 0) or (i != 0) for i in range(2)] for t in range(n_steps)]

    _, grad = _loss_and_adjoint(
        spec,
        ds,
        windows,
        warmup_steps=4,
        huber_delta=0.5,
        theta=theta,
        loss_mode="cauchy",
        loss_scale=0.30,
        zone_loss_mask=zone_mask,
        whole_house_u_target=45.0,
        whole_house_u_weight=0.05,
    )

    eps = 1e-5
    for j, slot in enumerate(spec.slots):
        if not slot.active:
            continue
        t_plus = theta[:]
        t_minus = theta[:]
        t_plus[j] += eps
        t_minus[j] -= eps
        l_plus, _ = _loss_and_adjoint(
            spec,
            ds,
            windows,
            warmup_steps=4,
            huber_delta=0.5,
            theta=t_plus,
            loss_mode="cauchy",
            loss_scale=0.30,
            zone_loss_mask=zone_mask,
            whole_house_u_target=45.0,
            whole_house_u_weight=0.05,
        )
        l_minus, _ = _loss_and_adjoint(
            spec,
            ds,
            windows,
            warmup_steps=4,
            huber_delta=0.5,
            theta=t_minus,
            loss_mode="cauchy",
            loss_scale=0.30,
            zone_loss_mask=zone_mask,
            whole_house_u_target=45.0,
            whole_house_u_weight=0.05,
        )
        fd = (l_plus - l_minus) / (2.0 * eps)
        assert abs(grad[j] - fd) < 1e-4 * max(1.0, abs(fd))


def test_sensorless_disturbance_detection_protects_u_out():
    true_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    true_cfg.couplings = []
    true_cfg.zones[1].pass_through_links = []
    ds = _simulate_synthetic_dataset(true_cfg, days=8, noise_std=0.02, seed=21)

    # Inject 3 unmonitored evening fireplace spikes (+1.4C rise over 1h + 12h wall tail) in zone 0
    for day in (1, 3, 5):
        base_t = day * 288 + 216  # 18:00
        for t in range(base_t, min(len(ds.timestamps), base_t + 160)):
            ds.valve_open[t][0] = False
            offset = t - base_t
            bump = 1.4 * min(1.0, offset / 12.0) * math.exp(-max(0, offset - 12) / 144.0)
            if ds.t_meas[t][0] is not None:
                ds.t_meas[t][0] = float(ds.t_meas[t][0]) + bump

    guess_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    guess_cfg.couplings = []
    guess_cfg.zones[1].pass_through_links = []
    guess_cfg.zones[0].u_out_wk = 38.0  # true 28.0

    res_auto = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(
            n_iters=140,
            learning_rate=0.06,
            robust_loss="huber",
            auto_detect_disturbances=True,
        ),
    )
    res_no_auto = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(
            n_iters=140,
            learning_rate=0.06,
            robust_loss="huber",
            auto_detect_disturbances=False,
        ),
    )
    assert res_auto.success is True
    assert res_auto.diagnostics.auto_disturbance_excluded_hours > 10.0
    assert abs(res_auto.fitted_zones[0].u_out_wk - 28.0) < abs(
        res_no_auto.fitted_zones[0].u_out_wk - 28.0
    )


def test_per_zone_masking_preserves_other_zones():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.01, seed=5)
    spec, theta0 = _build_model_spec(
        cfg,
        CalibrationOptions(),
        frozen_zones=set(),
        zone_transitions=[10, 10],
        unctrl_active_varies=[],
        t_out_span_c=8.0,
    )
    windows = _build_windows(ds.valid_step, 0, 200, 100, 100)
    # Mask zone 0 everywhere, keep zone 1 unmasked everywhere
    mask_z0_only = [[False, True] for _ in range(len(ds.timestamps))]
    loss, grad = _loss_and_adjoint(
        spec,
        ds,
        windows,
        warmup_steps=4,
        huber_delta=0.5,
        theta=theta0,
        zone_loss_mask=mask_z0_only,
    )
    assert math.isfinite(loss)
    # Zone 1 u_out gradient must still be non-zero even though zone 0 is fully masked
    assert abs(grad[spec.u_out_idx[1]]) > 0.0


def test_analyze_dataset_freezes_heavily_masked_zone():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.01, seed=9)
    n_steps = len(ds.timestamps)
    # Mask >85% of zone 0 observations via zone_loss_mask while keeping zone 1 unmasked
    ds.zone_loss_mask = [[(t < int(n_steps * 0.10)), True] for t in range(n_steps)]
    diag, frozen = analyze_dataset(cfg, ds)
    assert 0 in frozen
    assert 1 not in frozen
    assert diag.zone_stats[0].frozen_due_to_missing_data is True
    assert diag.zone_stats[0].valid_temp_fraction < 0.20


def test_staged_fitting_respects_n_iters_and_pure_cauchy():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.02, seed=10)
    guess_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    guess_cfg.zones[0].u_out_wk = 38.0

    res_annealed = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(n_iters=40, staged_fitting=True, robust_loss="annealed_cauchy"),
    )
    assert res_annealed.success is True
    assert res_annealed.iterations_run <= 40

    res_cauchy = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(n_iters=35, staged_fitting=True, robust_loss="cauchy"),
    )
    assert res_cauchy.success is True
    assert res_cauchy.iterations_run <= 35


def test_estimate_whole_house_u_out_scales_by_controlled_share():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.01, seed=12)
    # Make dataset uniformly cold and low-solar with clean measurements
    for t in range(len(ds.timestamps)):
        ds.ghi_eff[t] = 0.0
        ds.t_out[t] = 0.0
        ds.t_meas[t] = [20.0, 20.0]
        ds.valve_open[t] = [True, False]
        ds.hp_heat_w[t] = 4000.0
        ds.q_int[t] = [0.0, 0.0]
    u_est = _estimate_whole_house_u_out(cfg, ds, None)
    assert u_est is not None
    # With aoz=6.0 and living hydraulic_weight=5.0, controlled share is 5/11 of 4000W (~1818W)
    # Plus base_gain_w (120 + 60 = 180W) => ~2000W / 20K = ~100 W/K (much less than 4180/20 = 209 W/K)
    assert u_est < 115.0


def test_ambient_coupling_adjoint_and_unheated_gym_recovery():
    true_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    true_cfg.ambient_temp_c = 21.0
    # Turn zone 1 into an unheated attic gym: u_out=10, ambient_coupling=70, weight=2.1, base_gain=0
    true_cfg.zones[1].hydraulic_weight = 2.1
    true_cfg.zones[1].u_out_wk = 10.0
    true_cfg.zones[1].ambient_coupling_wk = 70.0
    true_cfg.zones[1].base_gain_w = 0.0

    # Simulate with t_amb oscillating mildly around 21C and zone 1 mostly unheated with brief heating pulses
    ds = _simulate_synthetic_dataset(true_cfg, days=8, noise_std=0.01, seed=21)
    n_t = len(ds.timestamps)
    ds.t_amb = [20.7 + 0.3 * ((t % 24) / 24.0) for t in range(n_t)]

    # Re-simulate zone temperatures cleanly with true physics + t_amb
    from engine.thermal import step_thermal_model

    ta = [20.0, 18.4]
    ts = [20.5, 18.4]
    db = [0.0, 0.0]
    for t in range(n_t):
        ds.t_out[t] = 0.0 + 2.0 * ((t % 48) / 48.0)
        ds.valve_open[t] = [True, (200 <= t < 260) or (800 <= t < 860)]
        ds.hp_heat_w[t] = 4500.0
        ds.q_int[t] = [0.0, 0.0]
        ds.ghi_eff[t] = 0.0
        ds.t_meas[t] = [ta[0], ta[1]]
        w0 = true_cfg.zones[0].hydraulic_weight if ds.valve_open[t][0] else 0.0
        w1 = true_cfg.zones[1].hydraulic_weight if ds.valve_open[t][1] else 0.0
        denom = true_cfg.tuning.always_on_weight + w0 + w1
        q_ufh = [4500.0 * w0 / denom, 4500.0 * w1 / denom]
        ta, ts, db = step_thermal_model(
            true_cfg, ta, ts, db, ds.dt_s, q_ufh, [0.0, 0.0], [0.0, 0.0], ds.t_out[t], t_amb=ds.t_amb[t]
        )

    # 1. Finite-difference gradient check for g_amb slot
    opts_fd = CalibrationOptions(
        fit_thermal_mass=False, fit_couplings=True, huber_delta_c=0.4, window_hours=24, warmup_hours=3
    )
    spec, theta0 = _build_model_spec(
        true_cfg,
        opts_fd,
        frozen_zones=set(),
        zone_transitions=[10, 4],
        unctrl_active_varies=[],
        t_out_span_c=2.0,
    )
    theta = [t + 0.05 for t in theta0]
    windows = _build_windows(ds.valid_step, 0, n_t, 24 * 12, 12 * 12)
    _, grad = _loss_and_adjoint(spec, ds, windows, 36, opts_fd.huber_delta_c, theta)
    g_amb_slot = spec.g_amb_idx[1]
    assert spec.slots[g_amb_slot].active is True
    assert spec.slots[spec.g_amb_idx[0]].active is False
    eps = 1e-6
    tp = theta[:]
    tm = theta[:]
    tp[g_amb_slot] += eps
    tm[g_amb_slot] -= eps
    lp, _ = _loss_and_adjoint(spec, ds, windows, 36, opts_fd.huber_delta_c, tp)
    lm, _ = _loss_and_adjoint(spec, ds, windows, 36, opts_fd.huber_delta_c, tm)
    fd = (lp - lm) / (2.0 * eps)
    assert abs(grad[g_amb_slot] - fd) / max(1e-5, abs(fd), abs(grad[g_amb_slot])) < 1e-4

    # 2. Recovery test: perturbed priors should NOT pin gym hydraulic_weight to 3x ceiling (6.3)
    guess_cfg = SystemConfig.from_dict(true_cfg.to_dict())
    guess_cfg.zones[1].ambient_coupling_wk = 35.0
    guess_cfg.zones[1].u_out_wk = 15.0
    res = fit_thermal_model(
        guess_cfg,
        ds,
        CalibrationOptions(n_iters=60, fit_thermal_mass=False, fit_couplings=True),
    )
    assert res.success is True
    cal_gym = res.fitted_zones[1]
    assert cal_gym.hydraulic_weight < 3.5
    assert cal_gym.ambient_coupling_wk > 35.0


def test_hydraulic_sum_anchor_adjoint_and_balanced_zone_loss():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=True)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.01, seed=11)
    opts = CalibrationOptions(hydraulic_sum_anchor_weight=0.04)
    spec, theta0 = _build_model_spec(
        cfg,
        opts,
        frozen_zones=set(),
        zone_transitions=[10, 10],
        unctrl_active_varies=[True],
        t_out_span_c=8.0,
    )
    theta = [t + 0.08 for t in theta0]
    windows = _build_windows(ds.valid_step, 0, len(ds.timestamps), 24 * 12, 24 * 12)
    asym_mask = [[(t % 2 == 0), True] for t in range(len(ds.timestamps))]
    _, grad = _loss_and_adjoint(
        spec,
        ds,
        windows,
        warmup_steps=12,
        huber_delta=0.5,
        theta=theta,
        zone_loss_mask=asym_mask,
        hydraulic_sum_anchor_weight=0.04,
    )
    eps = 1e-6
    for idx in (spec.w_ctrl_idx[0], spec.w_unctrl_idx[0], spec.u_out_idx[0]):
        tp = theta[:]
        tm = theta[:]
        tp[idx] += eps
        tm[idx] -= eps
        lp, _ = _loss_and_adjoint(
            spec,
            ds,
            windows,
            warmup_steps=12,
            huber_delta=0.5,
            theta=tp,
            zone_loss_mask=asym_mask,
            hydraulic_sum_anchor_weight=0.04,
        )
        lm, _ = _loss_and_adjoint(
            spec,
            ds,
            windows,
            warmup_steps=12,
            huber_delta=0.5,
            theta=tm,
            zone_loss_mask=asym_mask,
            hydraulic_sum_anchor_weight=0.04,
        )
        fd = (lp - lm) / (2.0 * eps)
        assert abs(grad[idx] - fd) / max(1e-5, abs(fd), abs(grad[idx])) < 1e-4


def test_train_split_coverage_freezes_late_appearing_zone():
    true_cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(true_cfg, days=5, noise_std=0.01, seed=12)
    n_t = len(ds.timestamps)
    # Zone 1 only appears in the last ~28% of data (>20% overall, 0% in the 70% training split)
    cutoff = int(n_t * 0.72)
    for t in range(cutoff):
        ds.t_meas[t][1] = None

    guess_cfg = SystemConfig.from_dict(true_cfg.to_dict())
    guess_cfg.zones[1].u_out_wk = 25.0
    guess_cfg.zones[1].hydraulic_weight = 4.2
    res = fit_thermal_model(guess_cfg, ds, CalibrationOptions(n_iters=15))
    assert res.success is True
    assert res.diagnostics.zone_stats[1].frozen_due_to_missing_data is True
    assert res.fitted_zones[1].u_out_wk == 25.0
    assert res.fitted_zones[1].hydraulic_weight == 4.2


def test_improved_gate_rejects_open_loop_regression():
    import engine.calibration as ec

    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.01, seed=13)

    calls = {"n": 0}
    orig_eval = ec._evaluate_held_out

    def fake_eval(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return ec.ValidationMetrics(
                rolling_4h_rmse_c=0.200,
                rolling_6h_rmse_c=0.250,
                open_loop_rmse_c=0.400,
            )
        return ec.ValidationMetrics(
            rolling_4h_rmse_c=0.195,
            rolling_6h_rmse_c=0.245,
            open_loop_rmse_c=0.600,
        )

    ec._evaluate_held_out = fake_eval
    try:
        res = fit_thermal_model(cfg, ds, CalibrationOptions(n_iters=5))
    finally:
        ec._evaluate_held_out = orig_eval

    assert res.success is True
    assert res.improved is False
    assert any("open-loop RMSE regressed" in w for w in res.diagnostics.warnings)


def test_whole_house_u_out_respects_end_idx_no_validation_leakage():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=6, noise_std=0.01, seed=14)
    split_idx = int(len(ds.timestamps) * 0.7)

    u_before = _estimate_whole_house_u_out(cfg, ds, None, end_idx=split_idx)
    assert u_before is not None

    for t in range(split_idx, len(ds.timestamps)):
        ds.hp_heat_w[t] = 50000.0 if ds.hp_heat_w[t] > 0.0 else 0.0
        ds.t_out[t] = -30.0

    u_after = _estimate_whole_house_u_out(cfg, ds, None, end_idx=split_idx)
    assert u_after == u_before


def test_hydraulic_sum_anchor_active_with_frozen_zone_and_override():
    cfg = _make_synthetic_system(aoz=6.0, with_windows=False, with_uncontrolled=False)
    ds = _simulate_synthetic_dataset(cfg, days=4, noise_std=0.01, seed=15)
    opts = CalibrationOptions(hydraulic_sum_anchor_weight=0.04)
    windows = _build_windows(ds.valid_step, 0, len(ds.timestamps), 24 * 12, 24 * 12)

    # 1. Frozen zone (prior_weight_sum == 0.0) still gets AOZ sum anchor on active weights + FD match
    spec_frozen, th0_f = _build_model_spec(
        cfg,
        opts,
        frozen_zones={1},
        zone_transitions=[10, 10],
        unctrl_active_varies=[],
        t_out_span_c=8.0,
    )
    assert spec_frozen.prior_weight_sum == 0.0
    th_f = th0_f[:]
    w0_idx = spec_frozen.w_ctrl_idx[0]
    th_f[w0_idx] += 0.3
    loss_with, grad_with = _loss_and_adjoint(
        spec_frozen,
        ds,
        windows,
        warmup_steps=12,
        huber_delta=0.5,
        theta=th_f,
        hydraulic_sum_anchor_weight=0.04,
    )
    loss_without, _ = _loss_and_adjoint(
        spec_frozen,
        ds,
        windows,
        warmup_steps=12,
        huber_delta=0.5,
        theta=th_f,
        hydraulic_sum_anchor_weight=0.0,
    )
    assert loss_with > loss_without + 1e-4

    eps = 1e-6
    tp = th_f[:]
    tm = th_f[:]
    tp[w0_idx] += eps
    tm[w0_idx] -= eps
    lp, _ = _loss_and_adjoint(
        spec_frozen, ds, windows, 12, 0.5, tp, hydraulic_sum_anchor_weight=0.04
    )
    lm, _ = _loss_and_adjoint(
        spec_frozen, ds, windows, 12, 0.5, tm, hydraulic_sum_anchor_weight=0.04
    )
    fd = (lp - lm) / (2.0 * eps)
    assert abs(grad_with[w0_idx] - fd) / max(1e-5, abs(fd), abs(grad_with[w0_idx])) < 1e-4

    # 2. active_override subset compares against subset prior sum (zero anchor penalty at theta0)
    spec_all, th0_all = _build_model_spec(
        cfg,
        opts,
        frozen_zones=set(),
        zone_transitions=[10, 10],
        unctrl_active_varies=[],
        t_out_span_c=8.0,
    )
    ov = frozenset({spec_all.w_ctrl_idx[0]})
    l_ov_anchor, _ = _loss_and_adjoint(
        spec_all,
        ds,
        windows,
        12,
        0.5,
        th0_all,
        hydraulic_sum_anchor_weight=0.04,
        active_override=ov,
    )
    l_ov_zero, _ = _loss_and_adjoint(
        spec_all,
        ds,
        windows,
        12,
        0.5,
        th0_all,
        hydraulic_sum_anchor_weight=0.0,
        active_override=ov,
    )
    assert abs(l_ov_anchor - l_ov_zero) < 1e-12







