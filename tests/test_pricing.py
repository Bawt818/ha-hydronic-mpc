"""Unit tests for dynamic electricity pricing parsing, normalization, and MPC behavior."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.models import (  # noqa: E402
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from engine.mpc.hp_control import compute_hp_offset_control  # noqa: E402
from engine.observer import CoupledThermalObserver  # noqa: E402
from engine.optimizer import HydronicMPCOptimizer  # noqa: E402
from engine.pricing import (  # noqa: E402
    PricePoint,
    build_price_horizon,
    parse_price_attributes,
)


def _make_system_config(**tuning_overrides) -> SystemConfig:
    z1 = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_living",
        valve_entities=["switch.v_living"],
        hydraulic_weight=4.0,
        target_heat_c=21.5,
        night_setback_c=0.0,
        pv_precharge_max_c=0.4,
        c_air_mj_k=0.6,
        c_slab_mj_k=14.0,
        g_sa_wk=220.0,
        u_out_wk=30.0,
    )
    z2 = ZoneConfig(
        id="office",
        name="Office",
        temp_entity="sensor.t_office",
        valve_entities=["switch.v_office"],
        hydraulic_weight=3.0,
        target_heat_c=21.5,
        night_setback_c=0.0,
        pv_precharge_max_c=0.4,
        c_air_mj_k=0.5,
        c_slab_mj_k=12.0,
        g_sa_wk=180.0,
        u_out_wk=25.0,
    )
    tuning = TuningConfig(
        always_on_weight=0.0,
        min_safe_flow_weight=0.0,
        min_active_flow_weight=2.0,
        nominal_hp_power_w=10000.0,
        heat_source_type="gshp_inverter",
        hp_target_temp_ref="return",
        hp_write_cooldown_hours=0.0,
        hp_max_writes_per_day=12,
        **tuning_overrides,
    )
    return SystemConfig(latitude=52.0, longitude=21.0, zones=[z1, z2], tuning=tuning)


def _make_observer(cfg: SystemConfig, t_air: float = 21.5, t_slab: float = 23.0) -> CoupledThermalObserver:
    obs = CoupledThermalObserver(cfg)
    obs.t_air = [t_air for _ in cfg.zones]
    obs.t_slab = [t_slab for _ in cfg.zones]
    return obs


def _make_forecast(now_utc: datetime, hours: int = 10, t_out: float = 4.0) -> list[ForecastStep]:
    return [
        ForecastStep(
            timestamp_utc=now_utc + timedelta(hours=h),
            outdoor_temp=t_out,
            cloud_coverage_pct=80.0,
        )
        for h in range(hours)
    ]


# ---------------- PARSER TESTS ----------------


def test_parse_nordpool_raw_today_tomorrow():
    now_utc = datetime(2026, 1, 15, 22, 15, tzinfo=timezone.utc)
    attrs = {
        "raw_today": [
            {"start": "2026-01-15T22:00:00+00:00", "end": "2026-01-15T23:00:00+00:00", "value": 0.12},
            {"start": "2026-01-15T23:00:00+00:00", "end": "2026-01-16T00:00:00+00:00", "value": 0.08},
        ],
        "raw_tomorrow": [
            {"start": "2026-01-16T00:00:00+00:00", "end": "2026-01-16T01:00:00+00:00", "value": 0.05},
        ],
    }
    cur, pts, src = parse_price_attributes("0.12", attrs, now_utc, timezone.utc)
    assert src == "forecast"
    assert cur == 0.12
    assert len(pts) == 3
    assert pts[0].price == 0.12
    assert pts[2].price == 0.05


def test_parse_nordpool_float_arrays_24_and_96_slots():
    now_utc = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
    today_24 = [0.10 + 0.01 * i for i in range(24)]
    tomorrow_24 = [0.20 for _ in range(24)]
    cur, pts24, src = parse_price_attributes(0.20, {"today": today_24, "tomorrow": tomorrow_24}, now_utc, timezone.utc)
    assert src == "forecast"
    assert len(pts24) == 48
    assert pts24[10].start_utc == datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
    assert pts24[10].end_utc == datetime(2026, 1, 15, 11, 0, tzinfo=timezone.utc)

    today_96 = [0.15 for _ in range(96)]
    _, pts96, src96 = parse_price_attributes(0.15, {"today": today_96}, now_utc, timezone.utc)
    assert src96 == "forecast"
    assert len(pts96) == 96
    assert (pts96[1].start_utc - pts96[0].start_utc) == timedelta(minutes=15)


def test_parse_generic_forecast_formats_and_fallbacks():
    now_utc = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    # Tibber / ENTSO-E style
    attrs_tibber = {
        "prices": [
            {"startsAt": "2026-01-15T12:00:00Z", "total": 0.25},
            {"startsAt": "2026-01-15T13:00:00Z", "total": 0.45},
        ]
    }
    cur, pts, src = parse_price_attributes("0.25", attrs_tibber, now_utc, timezone.utc)
    assert src == "forecast"
    assert len(pts) == 2
    assert pts[0].end_utc == datetime(2026, 1, 15, 13, 0, tzinfo=timezone.utc)
    assert pts[1].price == 0.45

    # Amber / Octopus style
    attrs_rates = {
        "rates": [
            {"valid_from": "2026-01-15T12:00:00Z", "valid_to": "2026-01-15T12:30:00Z", "value_inc_vat": 12.0},
            {"valid_from": "2026-01-15T12:30:00Z", "valid_to": "2026-01-15T13:00:00Z", "value_inc_vat": 30.0},
        ]
    }
    cur_r, pts_r, src_r = parse_price_attributes(12.0, attrs_rates, now_utc, timezone.utc)
    assert src_r == "forecast"
    assert cur_r == 12.0
    assert len(pts_r) == 2

    # Current-only fallback
    cur_only, pts_only, src_only = parse_price_attributes("0.33", {"unit_of_measurement": "EUR/kWh"}, now_utc)
    assert src_only == "current_only"
    assert cur_only == 0.33
    assert pts_only == []

    # Unavailable fallback
    cur_unavail, pts_unavail, src_unavail = parse_price_attributes("unavailable", attrs_tibber, now_utc)
    assert src_unavail == "unavailable"
    assert cur_unavail is None
    assert pts_unavail == []


# ---------------- NORMALIZATION TESTS ----------------


def test_build_price_horizon_normalization_variants():
    now_utc = datetime(2026, 1, 15, 0, 0, tzinfo=timezone.utc)
    base_tel = dict(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.5},
        zone_humidities={},
        valve_open={"living": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        outdoor_temp=10.0,
    )

    # 1. Flat prices -> has_variation=False, all 1.0
    flat_pts = [
        PricePoint(now_utc + timedelta(hours=h), now_utc + timedelta(hours=h + 1), 0.20)
        for h in range(8)
    ]
    h_flat = build_price_horizon(
        TelemetrySnapshot(**base_tel, price_source="forecast", price_forecast=flat_pts, price_current=0.20),
        now_utc, 16, 30, 2, 0.08,
    )
    assert h_flat.has_variation is False
    assert h_flat.current_tier == "flat"
    assert all(abs(f - 1.0) < 1e-6 for f in h_flat.factors)

    # 2. Negative prices -> factor=0.0 at <=0, positive above mean
    neg_pts = [
        PricePoint(now_utc + timedelta(hours=h), now_utc + timedelta(hours=h + 1), -0.05 if h < 2 else 0.25)
        for h in range(8)
    ]
    h_neg = build_price_horizon(
        TelemetrySnapshot(**base_tel, price_source="forecast", price_forecast=neg_pts, price_current=-0.05),
        now_utc, 16, 30, 2, 0.08,
    )
    assert h_neg.has_variation is True
    assert h_neg.current_tier == "cheap"
    assert h_neg.factors[0] == 0.0
    assert h_neg.factors[4] > 1.0

    # 3. Partial horizon padding -> no artificial midnight drop/spike
    partial_pts = [
        PricePoint(now_utc + timedelta(hours=0), now_utc + timedelta(hours=1), 0.10),
        PricePoint(now_utc + timedelta(hours=1), now_utc + timedelta(hours=2), 0.30),
    ]
    h_part = build_price_horizon(
        TelemetrySnapshot(**base_tel, price_source="forecast", price_forecast=partial_pts, price_current=0.10),
        now_utc, 16, 30, 2, 0.08,
    )
    assert h_part.has_variation is True
    assert abs(h_part.ref_price - 0.20) < 1e-6
    assert abs(h_part.factors[-1] - 1.0) < 1e-6

    # 4. Binary sensor
    h_bin_cheap = build_price_horizon(
        TelemetrySnapshot(**base_tel, price_source="binary", price_binary_is_cheap=True),
        now_utc, 16, 30, 2, 0.08,
    )
    assert h_bin_cheap.has_variation is True
    assert h_bin_cheap.current_tier == "cheap"
    assert h_bin_cheap.factors[:2] == [0.60, 0.60]
    assert h_bin_cheap.factors[2:] == [1.0] * 14

    h_bin_exp = build_price_horizon(
        TelemetrySnapshot(**base_tel, price_source="binary", price_binary_is_cheap=False),
        now_utc, 16, 30, 2, 0.08,
    )
    assert h_bin_exp.current_tier == "expensive"
    assert h_bin_exp.factors[:2] == [1.50, 1.50]


# ---------------- END-TO-END MPC BEHAVIOR TESTS ----------------


def test_mpc_cheap_precharge_and_peak_coast():
    now_utc = datetime(2026, 1, 15, 11, 0, tzinfo=timezone.utc)
    cfg = _make_system_config(price_weight=0.12, price_precharge_max_c=0.45)
    opt = HydronicMPCOptimizer()
    obs = _make_observer(cfg, t_air=21.75, t_slab=22.1)
    fc = _make_forecast(now_utc, hours=10, t_out=4.0)

    # Cheap now (0.05) for 2h, then expensive peak (0.40) for 6h
    pts_cheap_now = [
        PricePoint(
            now_utc + timedelta(hours=h),
            now_utc + timedelta(hours=h + 1),
            0.05 if h < 2 else 0.40,
        )
        for h in range(8)
    ]
    tel_cheap = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.52, "office": 21.52},
        zone_humidities={},
        valve_open={"living": True, "office": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=10.0,
        hp_offset_k=0.0,
        hp_target_temp=29.0,
        price_current=0.05,
        price_forecast=pts_cheap_now,
        price_source="forecast",
    )
    dec_cheap = opt.decide(cfg, obs, tel_cheap, fc, {"living": True, "office": True}, {}, now_utc.timestamp())
    assert dec_cheap.price_tier == "cheap"
    assert dec_cheap.price_source == "forecast"
    assert dec_cheap.effective_upper_target_c["living"] > 21.5 + 0.15
    assert any(dec_cheap.recommended_valves.values())
    assert any(r == "price_precharge" for r in dec_cheap.zone_reasons.values())

    # Now at expensive peak (0.45) for 3h, then normal (0.15); room is slightly above lower bound (21.42 vs 21.35)
    obs_peak = _make_observer(cfg, t_air=21.62, t_slab=22.10)
    fc_peak = _make_forecast(now_utc, hours=10, t_out=10.0)
    pts_peak_now = [
        PricePoint(
            now_utc + timedelta(hours=h),
            now_utc + timedelta(hours=h + 1),
            0.45 if h < 3 else 0.15,
        )
        for h in range(8)
    ]
    tel_peak = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.42, "office": 21.42},
        zone_humidities={},
        valve_open={"living": False, "office": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=None,
        flow_in_temp=35.0,
        flow_out_temp=31.0,
        outdoor_temp=10.0,
        hp_offset_k=0.0,
        hp_target_temp=29.0,
        price_current=0.45,
        price_forecast=pts_peak_now,
        price_source="forecast",
    )
    dec_peak = opt.decide(cfg, obs_peak, tel_peak, fc_peak, {"living": False, "office": False}, {}, now_utc.timestamp(), schedule_enabled=False)
    assert dec_peak.price_tier == "expensive"
    assert not any(dec_peak.recommended_valves.values())
    assert dec_peak.zone_reasons["living"] in ("peak_price_coast", "at_target")


def test_mpc_disabled_pricing_identical_and_pv_synergy():
    now_utc = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    cfg_base = _make_system_config(price_weight=0.08)
    cfg_zero_w = _make_system_config(price_weight=0.0)
    opt = HydronicMPCOptimizer()
    obs = _make_observer(cfg_base, t_air=21.45, t_slab=22.6)
    fc = _make_forecast(now_utc, hours=10, t_out=5.0)

    tel_disabled = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.45, "office": 21.45},
        zone_humidities={},
        valve_open={"living": False, "office": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=None,
        flow_in_temp=35.0,
        flow_out_temp=31.0,
        outdoor_temp=5.0,
        price_source="disabled",
    )
    pts_var = [
        PricePoint(now_utc + timedelta(hours=h), now_utc + timedelta(hours=h + 1), 0.10 if h < 3 else 0.40)
        for h in range(8)
    ]
    tel_zero_w = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.45, "office": 21.45},
        zone_humidities={},
        valve_open={"living": False, "office": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=None,
        flow_in_temp=35.0,
        flow_out_temp=31.0,
        outdoor_temp=5.0,
        price_current=0.10,
        price_forecast=pts_var,
        price_source="forecast",
    )
    dec_a = opt.decide(cfg_base, obs, tel_disabled, fc, {"living": False, "office": False}, {}, now_utc.timestamp())
    dec_b = opt.decide(cfg_zero_w, obs, tel_zero_w, fc, {"living": False, "office": False}, {}, now_utc.timestamp())
    assert dec_a.price_tier == "disabled"
    assert dec_b.price_tier == "disabled"
    assert dec_a.recommended_valves == dec_b.recommended_valves
    assert dec_a.effective_upper_target_c == dec_b.effective_upper_target_c


def test_hp_curve_price_boost_and_suppress():
    now_utc = datetime(2026, 1, 15, 4, 0, tzinfo=timezone.utc)
    cfg = _make_system_config(hp_boost_offset_k=1.0, hp_suppress_offset_k=-2.0)
    tel = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.4, "office": 21.4},
        zone_humidities={},
        valve_open={"living": True, "office": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=31.0,
        flow_out_temp=28.0,
        outdoor_temp=10.0,
        hp_offset_k=0.0,
        hp_target_temp=28.0,
    )
    res_boost = compute_hp_offset_control(
        cfg,
        tel,
        peaks_6h=[21.7, 21.7],
        low_0=[21.35, 21.35],
        high_0=[21.9, 21.9],
        now_ts=now_utc.timestamp(),
        write_history=[],
        pv_cov_0=0.0,
        all_open_valves={"living": True, "office": True},
        demand_open_valves={"living": True, "office": True},
        cur_ops=[21.4, 21.4],
        required_water_temp_c=28.0,
        demand_open_w=7.0,
        is_heating_now=True,
        price_precharge_0=True,
        price_factor_0=0.50,
        price_tier="cheap",
    )
    assert res_boost.recommended_offset_k == 1.0
    assert res_boost.reason == "price_cheap_boost"

    res_suppress = compute_hp_offset_control(
        cfg,
        tel,
        peaks_6h=[21.6, 21.6],
        low_0=[21.35, 21.35],
        high_0=[21.65, 21.65],
        now_ts=now_utc.timestamp(),
        write_history=[],
        pv_cov_0=0.0,
        all_open_valves={"living": True, "office": True},
        demand_open_valves={"living": True, "office": True},
        cur_ops=[21.5, 21.5],
        required_water_temp_c=28.0,
        demand_open_w=7.0,
        is_heating_now=True,
        price_precharge_0=False,
        price_factor_0=1.70,
        price_tier="expensive",
    )
    assert res_suppress.recommended_offset_k == -2.0
    assert res_suppress.reason == "price_peak_suppress"


def test_parse_rejects_nonfinite_and_handles_dst_arrays():
    now_utc = datetime(2026, 3, 29, 10, 0, tzinfo=timezone.utc)
    # Non-finite floats in state and forecast slots are rejected
    cur_inf, pts_inf, src_inf = parse_price_attributes(
        "inf",
        {
            "raw_today": [
                {"start": "2026-03-29T10:00:00Z", "value": float("inf")},
                {"start": "2026-03-29T11:00:00Z", "value": float("-inf")},
                {"start": "2026-03-29T12:00:00Z", "value": float("nan")},
                {"start": "2026-03-29T13:00:00Z", "value": 0.25},
            ]
        },
        now_utc,
        timezone.utc,
    )
    assert cur_inf is None
    assert src_inf == "forecast"
    assert len(pts_inf) == 1
    assert pts_inf[0].price == 0.25

    # DST spring-forward (23h) and fall-back (25h) hourly arrays, plus 92/100 15-min arrays
    for count, expected_td in (
        (23, timedelta(hours=1)),
        (25, timedelta(hours=1)),
        (92, timedelta(minutes=15)),
        (100, timedelta(minutes=15)),
    ):
        _, pts_dst, src_dst = parse_price_attributes(0.15, {"today": [0.15] * count}, now_utc, timezone.utc)
        assert src_dst == "forecast"
        assert len(pts_dst) == count
        for idx in range(count - 1):
            assert (pts_dst[idx + 1].start_utc - pts_dst[idx].start_utc) == expected_td


def test_pv_blending_with_cheap_and_negative_prices_and_eco_hold_reason():
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.horizon import build_horizon_inputs
    from engine.mpc.reasons import classify_zone_reasons
    from engine.mpc.rollout import evaluate_candidates
    from engine.schedule import ZoneScheduleStep

    now_utc = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    cfg = _make_system_config(price_weight=0.12, price_precharge_max_c=0.4)
    obs = _make_observer(cfg, t_air=21.7, t_slab=22.1)
    fc = _make_forecast(now_utc, hours=10, t_out=8.0)

    # Negative price now (pf=0.0) followed by peak (pf>1.5)
    pts_neg = [
        PricePoint(now_utc + timedelta(hours=h), now_utc + timedelta(hours=h + 1), -0.05 if h < 2 else 0.40)
        for h in range(8)
    ]
    tel_dark = TelemetrySnapshot(
        timestamp_utc=now_utc,
        zone_temps={"living": 21.7, "office": 21.7},
        zone_humidities={},
        valve_open={"living": True, "office": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=8.0,
        pv_power_w=0.0,
        price_current=-0.05,
        price_forecast=pts_neg,
        price_source="forecast",
    )
    tel_sunny = TelemetrySnapshot(
        **{**tel_dark.__dict__, "pv_power_w": 4500.0}
    )

    t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_dark = build_horizon_inputs(
        cfg, obs, tel_dark, fc, {"living": 0.0, "office": 0.0}, {"living": 0.0, "office": 0.0}, now_utc
    )
    _, _, _, _, _, pv_sunny = build_horizon_inputs(
        cfg, obs, tel_sunny, fc, {"living": 0.0, "office": 0.0}, {"living": 0.0, "office": 0.0}, now_utc
    )
    ctx_dark = build_heating_context(
        cfg, obs, tel_dark, t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_dark,
        schedule_enabled=True,
        current_valves={"living": True, "office": True},
        last_change_ts={},
        now_ts=now_utc.timestamp(),
    )
    ctx_sunny = build_heating_context(
        cfg, obs, tel_sunny, t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_sunny,
        schedule_enabled=True,
        current_valves={"living": True, "office": True},
        last_change_ts={},
        now_ts=now_utc.timestamp(),
    )
    b_dark = build_comfort_bounds(ctx_dark)
    b_sunny = build_comfort_bounds(ctx_sunny)
    r_dark = evaluate_candidates(ctx_dark, b_dark, [[True, True]])
    r_sunny = evaluate_candidates(ctx_sunny, b_sunny, [[True, True]])
    # Sunny PV coverage during negative spot prices must NOT make heating more expensive than dark
    assert r_sunny.best_cost <= r_dark.best_cost + 1e-9

    # Eco-hold zone held open during a cheap window must NOT be mislabeled as price_precharge
    n_steps = ctx_dark.n_steps
    eco_sched = [
        [
            ZoneScheduleStep(mode="eco", target_c=19.5, next_up_target_c=21.5, hrs_to_step_up=6.0),
            ZoneScheduleStep(mode="comfort", target_c=21.5, next_up_target_c=None, hrs_to_step_up=None),
        ]
        for _ in range(n_steps)
    ]
    ctx_eco = build_heating_context(
        cfg, obs, tel_dark, t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_dark,
        schedule_enabled=True,
        current_valves={"living": True, "office": True},
        last_change_ts={},
        now_ts=now_utc.timestamp(),
        zone_schedule_h=eco_sched,
    )
    b_eco = build_comfort_bounds(ctx_eco)
    reasons_eco = classify_zone_reasons(
        ctx_eco, b_eco, {"living": True, "office": True}, {"living": 21.6, "office": 21.6}, [False, False]
    )
    assert reasons_eco["living"] != "price_precharge"
    assert reasons_eco["office"] == "price_precharge"

