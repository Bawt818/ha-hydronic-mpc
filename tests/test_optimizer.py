"""Tests for centralized horizon MPC, cooling priority, dew-point lockout, and Luxtronik nudge."""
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
    WindowConfig,
    ZoneConfig,
)
from engine.observer import CoupledThermalObserver  # noqa: E402
from engine.optimizer import HydronicMPCOptimizer  # noqa: E402


def _build_test_cfg() -> SystemConfig:
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=8.0,
            c_slab_mj_k=20.0,
            c_air_mj_k=3.0,
            g_sa_wk=500.0,
            u_out_wk=28.0,
            target_heat_c=22.0,
            target_cool_c=24.0,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=6.0,
            c_air_mj_k=1.2,
            g_sa_wk=150.0,
            u_out_wk=9.0,
            target_heat_c=21.5,
            target_cool_c=24.0,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            humidity_entity="sensor.h_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=3.0,
            c_slab_mj_k=10.0,
            c_air_mj_k=1.8,
            g_sa_wk=250.0,
            u_out_wk=15.0,
            target_heat_c=21.5,
            target_cool_c=23.5,
            cooling_priority_offset_c=0.4,
        ),
    ]
    wins = [
        WindowConfig("w_liv", "living", "Living S", 220, 300, azimuth_deg=180, tilt_deg=90),
    ]
    return SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=zones,
        windows=wins,
        tuning=TuningConfig(min_active_flow_weight=4.5, min_dwell_minutes=25),
    )


def test_cold_cloudy_keeps_zones_open_and_avoids_solo_small_zone():
    cfg = _build_test_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.4, "office": 20.8, "pola": 20.9})
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.4, "office": 20.8, "pola": 20.9},
        zone_humidities={},
        valve_open={"living": True, "office": True, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=27.0,
        flow_out_temp=24.0,
        outdoor_temp=-5.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    fc = [
        ForecastStep(t0 + timedelta(hours=h), -5.0, 95.0, "cloudy")
        for h in range(1, 9)
    ]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "office": True, "pola": True},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
    )
    assert dec.recommended_valves["living"] is True
    assert dec.recommended_valves["pola"] is True
    assert dec.active_flow_fraction > 0.70


def test_high_solar_and_fireplace_closes_living():
    cfg = _build_test_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 22.3, "office": 21.0, "pola": 21.4})
    obs.t_slab[0] = 23.0
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 3, 20, 10, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.3, "office": 21.0, "pola": 21.4},
        zone_humidities={},
        valve_open={"living": True, "office": True, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=6.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 8.0, 0.0, "sunny") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "office": True, "pola": True},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        q_int_now={"living": 2500.0, "office": 0.0, "pola": 0.0},
    )
    assert dec.recommended_valves["living"] is False


def test_cooling_priority_and_dew_point_lockout():
    cfg = _build_test_cfg()
    for z in cfg.zones:
        z.hvac_mode = "cool"
    obs = CoupledThermalObserver(cfg, {"living": 23.3, "office": 23.3, "pola": 23.2})
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    # Pola has +0.4 offset -> 23.2 + 0.4 = 23.6 >= 23.5 -> opens!
    # Unsafe dew point (23.2 C @ 70% RH -> DP ~17.4 C; flow_in=17.0 <= 17.4 + 1.5) -> LOCKED OFF!
    tel_unsafe = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.3, "office": 23.3, "pola": 23.2},
        zone_humidities={"pola": 70.0},
        valve_open={"living": False, "office": False, "pola": True},
        compressor_on=False,
        hp_status="cooling",
        hp_heat_output_w=0.0,
        flow_in_temp=17.0,
        flow_out_temp=19.0,
        outdoor_temp=28.0,
        cooling_active=True,
    )
    # Default dew_point_guard_enabled=False -> defers to external flow-temp control, does NOT lock out
    dec_default = opt.decide(
        cfg, obs, tel_unsafe, [], {"living": False, "office": False, "pola": False}, {}, now_ts, season_mode="cooling"
    )
    assert dec_default.dew_point_locked["pola"] is False
    assert dec_default.recommended_valves["pola"] is True

    # Opt-in dew_point_guard_enabled=True -> locks out Pola when flow_in <= dew_point + margin
    cfg.tuning.dew_point_guard_enabled = True
    dec_unsafe = opt.decide(
        cfg, obs, tel_unsafe, [], {"living": False, "office": False, "pola": True}, {}, now_ts, season_mode="cooling"
    )
    assert dec_unsafe.dew_point_locked["pola"] is True
    assert dec_unsafe.recommended_valves["pola"] is False

    # Safe dew point -> Pola opens early while Living stays closed
    tel_safe = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.3, "office": 23.3, "pola": 23.2},
        zone_humidities={"pola": 45.0},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="cooling",
        hp_heat_output_w=0.0,
        flow_in_temp=17.5,
        flow_out_temp=19.0,
        outdoor_temp=28.0,
        cooling_active=True,
    )
    dec_safe = opt.decide(
        cfg, obs, tel_safe, [], {"living": False, "office": False, "pola": False}, {}, now_ts, season_mode="cooling"
    )
    assert dec_safe.dew_point_locked["pola"] is False
    assert dec_safe.recommended_valves["pola"] is True
    assert dec_safe.recommended_valves["living"] is False


def test_luxtronik_nudge_budget_enforced():
    cfg = _build_test_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 23.0, "office": 22.8, "pola": 22.8})
    obs.t_slab = [23.2, 23.0, 23.0]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 3, 20, 10, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.0, "office": 22.8, "pola": 22.8},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=8.0,
        luxtronik_offset_k=0.0,
    )
    # Within cooldown -> suppressed
    dec_cd = opt.decide(
        cfg, obs, tel, [], {"living": False, "office": False, "pola": False}, {}, now_ts,
        season_mode="heating", luxtronik_write_history=[now_ts - 600.0]
    )
    assert dec_cd.recommended_luxtronik_offset_k is None

    # No recent writes -> emits -1.5 K pre-suppression
    dec_ok = opt.decide(
        cfg, obs, tel, [], {"living": False, "office": False, "pola": False}, {}, now_ts,
        season_mode="heating", luxtronik_write_history=[]
    )
    assert dec_ok.recommended_luxtronik_offset_k == -1.5


def test_min_flow_avoids_solo_small_zone():
    cfg = _build_test_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 22.5, "office": 21.3, "pola": 21.6})
    obs.t_slab = [22.8, 21.3, 21.7]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.5, "office": 21.3, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=85.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 85.0, "cloudy") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
    )
    assert not (
        dec.recommended_valves["office"]
        and not dec.recommended_valves["living"]
        and not dec.recommended_valves["pola"]
    )


def test_min_flow_does_not_starve_genuinely_cold_solo_zone():
    cfg = _build_test_cfg()
    assert abs(cfg.tuning.min_flow_penalty - 0.20) < 1e-9
    obs = CoupledThermalObserver(cfg, {"living": 23.2, "office": 20.7, "pola": 22.7})
    obs.t_slab = [23.4, 20.7, 22.9]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.2, "office": 20.7, "pola": 22.7},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=85.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 85.0, "cloudy") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
    )
    assert dec.recommended_valves["office"] is True
    assert dec.recommended_valves["living"] is False
    assert dec.recommended_valves["pola"] is False

