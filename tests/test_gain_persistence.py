"""Tests for per-source internal heat gain persistence and habitual forecasting."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PARENT = ROOT / "custom_components" / "hydronic_mpc"
TESTS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(ENGINE_PARENT), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine.gain_persistence import (  # noqa: E402
    EXCESS_RELAX_TAU_H,
    GAIN_PROFILE_SCHEMA_VERSION,
    HABITUAL_CONSERVATIVE_SCALE,
    HABITUAL_OFF_RAMP_TAU_H,
    PRIOR_TAU_MAX_H,
    PRIOR_TAU_MIN_H,
    SURVIVAL_CAP_MAX,
    GainPersistenceProfile,
    blended_survival,
    effective_tau_h,
    forecast_gain_watts,
    habitual_expected_watts,
    learn_gain_persistence_profile,
    power_prior_tau_h,
)
from engine.models import (  # noqa: E402
    ForecastStep,
    GainConfig,
    SystemConfig,
    TelemetrySnapshot,
    ZoneConfig,
)
from engine.mpc.horizon import build_horizon_inputs  # noqa: E402
from engine.observer import CoupledThermalObserver  # noqa: E402


def _make_grid(days: int, step_h: float = 0.5, start_dt: datetime | None = None) -> list[float]:
    base = start_dt or datetime(2026, 11, 16, 0, 0, tzinfo=timezone.utc)  # Monday
    n = int(round(days * 24.0 / step_h))
    step_s = step_h * 3600.0
    return [base.timestamp() + i * step_s for i in range(n)]


def test_power_prior_tau_bounds_and_monotonicity():
    assert math.isclose(power_prior_tau_h(0.0), 2.0)
    assert math.isclose(power_prior_tau_h(-10.0), 2.0)
    assert math.isclose(power_prior_tau_h(50.0), PRIOR_TAU_MAX_H)
    assert math.isclose(power_prior_tau_h(10000.0), PRIOR_TAU_MIN_H)
    assert PRIOR_TAU_MIN_H < power_prior_tau_h(500.0) < PRIOR_TAU_MAX_H
    assert power_prior_tau_h(200.0) > power_prior_tau_h(600.0) > power_prior_tau_h(2000.0)


def test_learn_always_on_24_7_load():
    gain = GainConfig(id="g_nas", name="NAS", zone_id="office", entity_id="sensor.nas_w")
    ts = _make_grid(14, step_h=0.5)
    vals = [120.0 for _ in ts]
    prof = learn_gain_persistence_profile(gain, ts, vals, step_h=0.5, local_tz=timezone.utc)

    assert prof.duty_cycle > 0.99
    assert math.isclose(prof.p_active_w, 120.0)
    assert prof.n_eff >= 14.0
    assert all(math.isclose(p, SURVIVAL_CAP_MAX, abs_tol=1e-4) for p in prof.survival_probs)
    assert blended_survival(prof, 4.0, 120.0) > 0.84
    assert blended_survival(prof, 2.0, 120.0) > 0.88


def test_learn_short_appliance_caps_single_long_outlier():
    gain = GainConfig(
        id="g_oven",
        name="Oven",
        zone_id="living",
        entity_id="binary_sensor.oven",
        gain_type="state_step",
        fixed_watts=1200.0,
        efficiency=1.0,
    )
    ts = _make_grid(10, step_h=0.5)
    vals = [0.0] * len(ts)
    # 6 normal 30-minute runs on days 0..5 (1 bin each at hour 12)
    for d in range(6):
        idx = d * 48 + 24
        vals[idx] = 1200.0
    # One 6-hour slow-roast outlier on day 7 (12 consecutive bins)
    outlier_start = 7 * 48 + 20
    for k in range(12):
        vals[outlier_start + k] = 1200.0

    prof = learn_gain_persistence_profile(gain, ts, vals, step_h=0.5, local_tz=timezone.utc)
    assert math.isclose(prof.active_threshold_w, 600.0)
    assert math.isclose(prof.p_active_w, 1200.0)
    assert prof.n_eff == 7.0
    # Without the 4h per-episode cap, the single 12-bin roast would dominate the 6x1-bin runs.
    # With capping, 2h empirical survival stays modest (~0.25-0.45) and blended drops low by 4h.
    s_2h = blended_survival(prof, 2.0, 1200.0)
    s_4h = blended_survival(prof, 4.0, 1200.0)
    assert s_2h < 0.45
    assert s_4h < 0.25


def test_learn_medium_pc_sessions():
    gain = GainConfig(id="g_pc", name="PC", zone_id="kuba", entity_id="sensor.pc_w")
    ts = _make_grid(14, step_h=0.5)
    vals = [8.0] * len(ts)  # 8W standby floor
    for d in range(14):
        base = d * 48 + 34  # 17:00..22:00 (10 bins = 5h)
        for k in range(10):
            vals[base + k] = 140.0

    prof = learn_gain_persistence_profile(gain, ts, vals, step_h=0.5, local_tz=timezone.utc)
    assert prof.active_threshold_w >= 15.0
    assert math.isclose(prof.p_active_w, 140.0)
    assert prof.n_eff == 14.0
    assert blended_survival(prof, 2.0, 140.0) > 0.55
    assert blended_survival(prof, 6.0, 140.0) < 0.15
    assert effective_tau_h(prof, 140.0) > 2.5


def test_bayesian_shrinkage_blending():
    prior_only = blended_survival(None, 2.0, 300.0)
    expected_prior = math.exp(-2.0 / power_prior_tau_h(300.0))
    assert math.isclose(prior_only, expected_prior, rel_tol=1e-6)

    prof_zero = GainPersistenceProfile(
        gain_id="g",
        entity_id="sensor.x",
        active_threshold_w=20.0,
        p_active_w=300.0,
        n_eff=0.0,
        days_observed=5.0,
        duty_cycle=0.0,
        survival_probs=[0.95] * 16,
    )
    assert math.isclose(blended_survival(prof_zero, 2.0, 300.0), expected_prior, rel_tol=1e-6)

    prof_heavy = GainPersistenceProfile(
        gain_id="g",
        entity_id="sensor.x",
        active_threshold_w=20.0,
        p_active_w=300.0,
        n_eff=30.0,
        days_observed=30.0,
        duty_cycle=0.5,
        survival_probs=[0.90] * 16,
    )
    s_heavy = blended_survival(prof_heavy, 2.0, 300.0)
    assert s_heavy > 0.80
    assert s_heavy > expected_prior


def test_excess_power_relaxation_and_idle_no_inflation():
    gain = GainConfig(id="g_pc", name="PC", zone_id="kuba", entity_id="sensor.pc_w")
    prof = GainPersistenceProfile(
        gain_id="g_pc",
        entity_id="sensor.pc_w",
        active_threshold_w=20.0,
        p_active_w=150.0,
        n_eff=20.0,
        days_observed=20.0,
        duty_cycle=0.4,
        survival_probs=[0.95, 0.90, 0.85, 0.80] + [0.60] * 12,
    )
    dt_now = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)

    # Idle below p_active_w: must NEVER inflate above live_watts * surv
    live_idle = 80.0
    surv_2h = blended_survival(prof, 2.0, live_idle)
    w_idle_2h = forecast_gain_watts(gain, live_idle, prof, 2.0, dt_now)
    assert math.isclose(w_idle_2h, live_idle * surv_2h, rel_tol=1e-6)

    # Gaming spike above p_active_w: relaxes excess toward p_active_w
    live_gaming = 450.0
    w_game_2h = forecast_gain_watts(gain, live_gaming, prof, 2.0, dt_now)
    expected_2h = surv_2h * (150.0 + (450.0 - 150.0) * math.exp(-2.0 / EXCESS_RELAX_TAU_H))
    assert math.isclose(w_game_2h, expected_2h, rel_tol=1e-6)
    assert w_game_2h < live_gaming * surv_2h
    assert w_game_2h > 150.0 * surv_2h


def test_habitual_forecasting_gating_weekday_weekend_and_off_ramp():
    tz = ZoneInfo("Europe/Warsaw")
    gain_off = GainConfig(
        id="g_pc", name="PC", zone_id="kuba", entity_id="sensor.pc_w", predict_habitual=False
    )
    gain_on = GainConfig(
        id="g_pc", name="PC", zone_id="kuba", entity_id="sensor.pc_w", predict_habitual=True
    )

    # Build 14 days in Warsaw time: PC runs 18:00..22:00 on weekdays (200W), off on weekends
    start_local = datetime(2026, 11, 16, 0, 0, tzinfo=tz)  # Monday
    ts: list[float] = []
    vals: list[float] = []
    for k in range(14 * 48):
        dt_loc = start_local + timedelta(minutes=30 * k)
        ts.append(dt_loc.astimezone(timezone.utc).timestamp())
        if dt_loc.weekday() < 5 and 18 <= dt_loc.hour < 22:
            vals.append(200.0)
        else:
            vals.append(0.0)

    prof = learn_gain_persistence_profile(gain_on, ts, vals, step_h=0.5, local_tz=tz)
    assert prof.days_observed >= 13.5

    # Weekday 19:00 local while currently OFF
    fri_19 = datetime(2026, 12, 4, 19, 0, tzinfo=tz)
    assert forecast_gain_watts(gain_off, 0.0, prof, 3.0, fri_19) == 0.0
    w_hab_off = forecast_gain_watts(gain_on, 0.0, prof, 3.0, fri_19)
    expected_hab = 200.0 * HABITUAL_CONSERVATIVE_SCALE * (1.0 - math.exp(-3.0 / HABITUAL_OFF_RAMP_TAU_H))
    assert math.isclose(w_hab_off, expected_hab, rel_tol=1e-4)

    # Weekend 19:00 local -> weekend prob is 0%, all_prob is 10/14 = 0.71,
    # weekend_days == 4 -> w_day = 1.0 -> prob == 0.0 -> 0 W!
    sat_19 = datetime(2026, 12, 5, 19, 0, tzinfo=tz)
    assert habitual_expected_watts(prof, sat_19, 3.0, False) == 0.0

    # Gated off when days_observed < 7
    short_prof = GainPersistenceProfile.from_dict({**prof.to_dict(), "days_observed": 5.0})
    assert habitual_expected_watts(short_prof, fri_19, 3.0, False) == 0.0

    # Gated off when probability < 0.40
    low_prob_dict = prof.to_dict()
    low_prob_dict["habitual_weekday_prob"][19] = 0.30
    low_prob_dict["habitual_all_prob"][19] = 0.30
    low_prof = GainPersistenceProfile.from_dict(low_prob_dict)
    assert habitual_expected_watts(low_prof, fri_19, 3.0, False) == 0.0

    # Active max(w_live, w_hab)
    w_active = forecast_gain_watts(gain_on, 200.0, prof, 3.0, fri_19)
    assert w_active >= habitual_expected_watts(prof, fri_19, 3.0, True)


def test_profile_serialization_roundtrip():
    gain = GainConfig(id="g1", name="PC", zone_id="kuba", entity_id="sensor.pc")
    ts = _make_grid(8, step_h=0.5)
    vals = [100.0 if (i % 48) >= 30 else 0.0 for i in range(len(ts))]
    prof = learn_gain_persistence_profile(
        gain, ts, vals, step_h=0.5, local_tz=timezone.utc, updated_ts=123456.0
    )
    restored = GainPersistenceProfile.from_dict(prof.to_dict())
    assert restored.gain_id == prof.gain_id
    assert restored.entity_id == prof.entity_id
    assert math.isclose(restored.p_active_w, prof.p_active_w, rel_tol=1e-4)
    assert math.isclose(restored.n_eff, prof.n_eff, rel_tol=1e-4)
    assert len(restored.survival_probs) == len(prof.survival_probs)
    assert len(restored.habitual_weekday_prob) == 24


def test_build_horizon_inputs_per_source_and_bleed():
    z_kuba = ZoneConfig(
        id="kuba", name="Kuba", temp_entity="sensor.t_k", valve_entities=["switch.v_k"]
    )
    z_living = ZoneConfig(
        id="living", name="Living", temp_entity="sensor.t_l", valve_entities=["switch.v_l"]
    )
    gains = [
        GainConfig(
            id="g_oven",
            name="Oven",
            zone_id="living",
            entity_id="binary_sensor.oven",
            gain_type="state_step",
            fixed_watts=1000.0,
            secondary_zone_id="kuba",
            secondary_fraction=0.25,
        ),
        GainConfig(
            id="g_pc",
            name="PC",
            zone_id="kuba",
            entity_id="sensor.pc",
            gain_type="power_sensor",
        ),
    ]
    cfg = SystemConfig(latitude=52.23, longitude=21.01, zones=[z_kuba, z_living], gains=gains)
    obs = CoupledThermalObserver(cfg, {"kuba": 21.0, "living": 21.0})
    now_utc = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"kuba": 21.0, "living": 21.0},
        zone_humidities={"kuba": 45.0, "living": 45.0},
        valve_open={"kuba": False, "living": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    fc = [
        ForecastStep(
            timestamp_utc=now_utc + timedelta(hours=h),
            outdoor_temp=2.0,
            cloud_coverage_pct=80.0,
            weather_condition="cloudy",
        )
        for h in range(9)
    ]

    # Legacy fallback path when gain_watts_now is None
    _, _, q_legacy, _, _, _ = build_horizon_inputs(
        cfg, obs, tel, fc, {"kuba": 450.0, "living": 750.0}, q_int_burst_now={"kuba": 0.0}
    )
    assert math.isclose(q_legacy[0][0], 450.0 * math.exp(-0.25 / 2.0), rel_tol=1e-4)

    # Per-source path: PC (200W) decays with 4h prior, Oven (1000W) decays much faster and bleeds 25%
    _, _, q_new, _, _, _ = build_horizon_inputs(
        cfg,
        obs,
        tel,
        fc,
        {"kuba": 450.0, "living": 750.0},
        gain_watts_now={"g_oven": 1000.0, "g_pc": 200.0},
        gain_profiles={},
    )
    # At step k=4 (lag = 2.25h): Oven prior tau ~ 1.06h (<2h), PC prior tau ~ 3.27h (>2h)
    oven_2h25 = 1000.0 * math.exp(-2.25 / power_prior_tau_h(1000.0))
    pc_2h25 = 200.0 * math.exp(-2.25 / power_prior_tau_h(200.0))
    assert math.isclose(q_new[4][1], oven_2h25 * 0.75, rel_tol=1e-4)
    assert math.isclose(q_new[4][0], pc_2h25 + oven_2h25 * 0.25, rel_tol=1e-4)


def test_config_schema_and_payload_predict_habitual():
    from test_ha_integration import _install_ha_mocks

    _install_ha_mocks({})
    schemas = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
    zones = [{"id": "kuba", "name": "Kuba"}]

    schema_default = schemas.gain_details_schema(zones, "power_sensor")
    schema_dict = getattr(schema_default, "schema", schema_default)
    assert "predict_habitual" in schema_dict
    payload_default = schemas.gain_payload_from_input(
        "g_1",
        "power_sensor",
        {
            "name": "PC",
            "zone_id": "kuba",
            "entity_id": "sensor.pc",
            "efficiency": 1.0,
            "secondary_bleed": {"secondary_zone_id": "", "secondary_fraction": 0.0},
        },
    )
    assert payload_default["predict_habitual"] is False

    payload_enabled = schemas.gain_payload_from_input(
        "g_1",
        "power_sensor",
        {
            "name": "PC",
            "zone_id": "kuba",
            "entity_id": "sensor.pc",
            "efficiency": 1.0,
            "predict_habitual": True,
            "secondary_bleed": {"secondary_zone_id": "", "secondary_fraction": 0.0},
        },
    )
    assert payload_enabled["predict_habitual"] is True


def test_radiant_gain_thermal_split_horizon_and_schema():
    from engine.thermal import RADIANT_GAIN_SLAB_FRACTION, step_thermal_model
    from test_ha_integration import _install_ha_mocks

    z_kuba = ZoneConfig(
        id="kuba", name="Kuba", temp_entity="sensor.t_k", valve_entities=["switch.v_k"]
    )
    z_living = ZoneConfig(
        id="living", name="Living", temp_entity="sensor.t_l", valve_entities=["switch.v_l"]
    )
    gains = [
        GainConfig(
            id="g_fire",
            name="Fireplace",
            zone_id="living",
            entity_id="binary_sensor.fire",
            gain_type="state_step",
            fixed_watts=3000.0,
            secondary_zone_id="kuba",
            secondary_fraction=0.20,
            is_radiant=True,
        ),
        GainConfig(
            id="g_pc",
            name="PC",
            zone_id="kuba",
            entity_id="sensor.pc",
            gain_type="power_sensor",
            is_radiant=False,
        ),
    ]
    cfg = SystemConfig(latitude=52.23, longitude=21.01, zones=[z_kuba, z_living], gains=gains)

    # 1) Thermal split: radiant gain warms t_slab more and t_air slightly less, conserving total energy
    ta_conv, ts_conv, _ = step_thermal_model(
        cfg, [20.0, 20.0], [21.0, 21.0], [0.0, 0.0], 300.0, [0.0, 0.0], [0.0, 0.0], [0.0, 3000.0], 5.0
    )
    ta_rad, ts_rad, _ = step_thermal_model(
        cfg,
        [20.0, 20.0],
        [21.0, 21.0],
        [0.0, 0.0],
        300.0,
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 3000.0],
        5.0,
        q_int_rad=[0.0, 3000.0],
    )
    assert ts_rad[1] > ts_conv[1]
    assert ta_rad[1] < ta_conv[1]
    assert RADIANT_GAIN_SLAB_FRACTION == 0.25

    # 2) build_horizon_inputs populates out_q_int_rad_h only from radiant gains (with bleed)
    obs = CoupledThermalObserver(cfg, {"kuba": 20.0, "living": 20.0})
    now_utc = datetime(2026, 2, 10, 18, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"kuba": 20.0, "living": 20.0},
        zone_humidities={"kuba": 50.0, "living": 50.0},
        valve_open={"kuba": False, "living": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    fc = [
        ForecastStep(
            timestamp_utc=now_utc + timedelta(hours=h),
            outdoor_temp=2.0,
            cloud_coverage_pct=80.0,
            weather_condition="cloudy",
        )
        for h in range(9)
    ]
    q_rad_h: list[list[float]] = []
    _, _, q_int_h, _, _, _ = build_horizon_inputs(
        cfg,
        obs,
        tel,
        fc,
        {"kuba": 800.0, "living": 2400.0},
        gain_watts_now={"g_fire": 3000.0, "g_pc": 200.0},
        gain_profiles={},
        out_q_int_rad_h=q_rad_h,
    )
    assert len(q_rad_h) == len(q_int_h)
    # Living has only g_fire (80% of 3000W) -> q_rad_h[0][1] == q_int_h[0][1]
    assert math.isclose(q_rad_h[0][1], q_int_h[0][1], rel_tol=1e-6)
    # Kuba has 20% of g_fire + 200W PC -> q_rad_h[0][0] < q_int_h[0][0]
    assert 0.0 < q_rad_h[0][0] < q_int_h[0][0]

    # 3) Schema & payload round-trip for is_radiant
    _install_ha_mocks({})
    schemas = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
    zones = [{"id": "living", "name": "Living"}]
    s_def = schemas.gain_details_schema(zones, "state_step")
    assert "is_radiant" in getattr(s_def, "schema", s_def)
    p_true = schemas.gain_payload_from_input(
        "g_fire",
        "state_step",
        {
            "name": "Fireplace",
            "zone_id": "living",
            "entity_id": "binary_sensor.fire",
            "efficiency": 1.0,
            "fixed_watts": 3000.0,
            "active_states": "on",
            "is_radiant": True,
            "secondary_bleed": {"secondary_zone_id": "", "secondary_fraction": 0.0},
        },
    )
    assert p_true["is_radiant"] is True
    assert GainConfig.from_dict(p_true).is_radiant is True


def test_release_tau_precedence_and_profile_roundtrip():
    from engine.gain_persistence import (
        DEFAULT_POWER_GAIN_TAU_S,
        DEFAULT_RADIANT_GAIN_TAU_S,
        default_release_tau_s,
        effective_release_tau_s,
    )

    g_pow = GainConfig(id="g1", name="Coffee", zone_id="living", entity_id="sensor.coffee")
    g_rad = GainConfig(
        id="g2", name="Fire", zone_id="living", entity_id="binary_sensor.fire", is_radiant=True
    )
    g_step = GainConfig(
        id="g3", name="PC", zone_id="kuba", entity_id="binary_sensor.pc", gain_type="state_step"
    )
    g_man = GainConfig(
        id="g4",
        name="Manual",
        zone_id="living",
        entity_id="sensor.man",
        thermal_lag_min=90.0,
    )
    assert default_release_tau_s(g_pow) == DEFAULT_POWER_GAIN_TAU_S
    assert default_release_tau_s(g_rad) == DEFAULT_RADIANT_GAIN_TAU_S
    assert default_release_tau_s(g_step) == 0.0
    assert default_release_tau_s(g_man) == 5400.0

    prof = GainPersistenceProfile(
        gain_id="g1",
        entity_id="sensor.coffee",
        active_threshold_w=20.0,
        p_active_w=1200.0,
        n_eff=10.0,
        days_observed=10.0,
        duty_cycle=0.05,
        learned_tau_release_s=4500.0,
        tau_release_n_events=6,
    )
    assert effective_release_tau_s(g_pow, prof) == 4500.0
    # Manual override wins over learned
    assert effective_release_tau_s(g_man, prof) == 5400.0

    restored = GainPersistenceProfile.from_dict(prof.to_dict())
    assert restored.learned_tau_release_s == 4500.0
    assert restored.tau_release_n_events == 6


def test_learn_gain_release_tau_s_slow_fast_flat_and_confounded():
    from engine.gain_persistence import _ema_series, learn_gain_release_tau_s

    gain = GainConfig(id="coffee", name="Coffee", zone_id="living", entity_id="sensor.coffee")
    step_s = 300.0
    n_bins = 6 * 288  # 6 days at 5-min grid
    ts = [1700000000.0 + i * step_s for i in range(n_bins)]
    raw = [0.0] * n_bins
    # 6 isolated 15-min (3-bin) 1200W pulses spaced 1 day apart
    for day in range(6):
        start = day * 288 + 40
        for k in range(3):
            raw[start + k] = 1200.0

    # Case 1: Slow true release (tau=5400s = 90m) vs default ref (1200s = 20m)
    true_slow = _ema_series(raw, 5400.0, step_s)
    ref_20m = _ema_series(raw, 1200.0, step_s)
    # In EKF, d_bias absorbs (true_room_heat - modeled_heat)
    dbias_slow = [-100.0 + (true_slow[i] - ref_20m[i]) for i in range(n_bins)]
    learned_up, n_ev = learn_gain_release_tau_s(
        gain, ts, raw, dbias_slow, step_s=step_s, active_threshold_w=20.0, prev_tau_s=1200.0
    )
    assert n_ev == 6
    assert learned_up is not None and learned_up > 1800.0

    # Case 2: Flat d_bias when prev_tau already matches truth -> no drift/oscillation
    learned_flat, n_ev_flat = learn_gain_release_tau_s(
        gain, ts, raw, [-100.0] * n_bins, step_s=step_s, active_threshold_w=20.0, prev_tau_s=4500.0
    )
    assert n_ev_flat == 6
    assert learned_flat == 4500.0

    # Case 3: Fast true release (tau=300s = 5m) vs prev_tau=1200s -> shifts downward
    true_fast = _ema_series(raw, 300.0, step_s)
    dbias_fast = [true_fast[i] - ref_20m[i] for i in range(n_bins)]
    learned_down, _ = learn_gain_release_tau_s(
        gain, ts, raw, dbias_fast, step_s=step_s, active_threshold_w=20.0, prev_tau_s=1200.0
    )
    assert learned_down is not None and learned_down < 1200.0

    # Case 4: Confounded by another active gain -> events rejected (< 4 events) -> keeps prev_tau
    other_active = [200.0] * n_bins
    learned_conf, n_ev_conf = learn_gain_release_tau_s(
        gain,
        ts,
        raw,
        dbias_slow,
        other_zone_watts_series=other_active,
        step_s=step_s,
        active_threshold_w=20.0,
        prev_tau_s=1200.0,
    )
    assert n_ev_conf == 0
    assert learned_conf == 1200.0


def test_forecast_gain_watts_respects_release_tau_tail():
    gain = GainConfig(id="coffee", name="Coffee", zone_id="living", entity_id="sensor.coffee")
    prof = GainPersistenceProfile(
        gain_id="coffee",
        entity_id="sensor.coffee",
        active_threshold_w=20.0,
        p_active_w=1200.0,
        n_eff=20.0,
        days_observed=14.0,
        duty_cycle=0.03,
        survival_lags_h=[0.5, 1.0, 2.0, 4.0],
        survival_probs=[0.10, 0.02, 0.0, 0.0],  # device turns off quickly
        learned_tau_release_s=5400.0,  # 1.5h thermal release tail
    )
    w_1h = forecast_gain_watts(
        gain, 600.0, prof, 1.0, datetime(2026, 12, 15, 17, 0, tzinfo=timezone.utc)
    )
    # Tail floor: 600 * exp(-1.0 / 1.5) ≈ 308 W, much larger than survival (~12 W)
    assert w_1h > 250.0


def test_gain_profile_schema_version_round_trip():
    prof = GainPersistenceProfile(
        gain_id="pc",
        entity_id="sensor.pc_w",
        active_threshold_w=20.0,
        p_active_w=200.0,
        n_eff=10.0,
        days_observed=10.0,
        duty_cycle=0.3,
    )
    d = prof.to_dict()
    assert d["schema_version"] == GAIN_PROFILE_SCHEMA_VERSION
    assert GainPersistenceProfile.from_dict(d).schema_version == GAIN_PROFILE_SCHEMA_VERSION

    # Legacy stored dict without schema_version deserializes as v1
    legacy = dict(d)
    legacy.pop("schema_version")
    assert GainPersistenceProfile.from_dict(legacy).schema_version == 1

