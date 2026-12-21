"""Pure-engine unit tests for graceful degradation & hysteresis fallback."""
from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.fallback import build_fallback_decision, hysteresis_valve_step
from engine.models import (
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from engine.mpc.cooling import decide_cooling
from engine.observer import CoupledThermalObserver
from engine.optimizer import HydronicMPCOptimizer


def _make_system(
    *,
    timeout_min: int = 60,
    half_band_c: float = 0.3,
    min_dwell_min: int = 25,
    min_safe_flow_weight: float = 0.0,
    min_safe_flow_mode: str = "always",
    hard_overheat_c: float = 0.8,
    dew_point_guard_enabled: bool = False,
    living_mode: str = "heat",
    office_mode: str = "heat",
) -> tuple[SystemConfig, CoupledThermalObserver]:
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_living",
            valve_entities=["switch.v_living"],
            hydraulic_weight=3.0,
            c_air_mj_k=1.8,
            c_slab_mj_k=10.0,
            g_sa_wk=200.0,
            u_out_wk=35.0,
            target_heat_c=21.5,
            target_cool_c=24.0,
            hvac_mode=living_mode,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_office",
            valve_entities=["switch.v_office"],
            hydraulic_weight=2.0,
            c_air_mj_k=1.4,
            c_slab_mj_k=8.0,
            g_sa_wk=160.0,
            u_out_wk=28.0,
            target_heat_c=21.0,
            target_cool_c=24.5,
            hvac_mode=office_mode,
        ),
    ]
    tuning = TuningConfig(
        always_on_weight=0.0,
        nominal_hp_power_w=9000.0,
        min_safe_flow_weight=min_safe_flow_weight,
        min_safe_flow_mode=min_safe_flow_mode,
        min_dwell_minutes=min_dwell_min,
        hard_overheat_c=hard_overheat_c,
        dew_point_guard_enabled=dew_point_guard_enabled,
        sensor_unavailable_timeout_minutes=timeout_min,
        fallback_hysteresis_c=half_band_c,
    )
    cfg = SystemConfig(latitude=52.0, longitude=13.0, zones=zones, tuning=tuning)
    obs = CoupledThermalObserver(cfg)
    obs.t_air = [21.5, 21.0]
    obs.t_slab = [21.8, 21.3]
    return cfg, obs


def _make_telemetry(
    *,
    living_temp: float | None = 21.5,
    office_temp: float | None = 21.0,
    outdoor_temp: float = 5.0,
    flow_in_temp: float | None = 30.0,
    living_rh: float | None = 50.0,
    office_rh: float | None = 50.0,
    compressor_on: bool = False,
    cooling_active: bool = False,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp_utc=datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc),
        outdoor_temp=outdoor_temp,
        ambient_temp=20.0,
        flow_in_temp=flow_in_temp,
        flow_out_temp=26.0,
        hp_status="cooling" if cooling_active else ("heating" if compressor_on else "idle"),
        hp_heat_output_w=None,
        compressor_on=compressor_on,
        cooling_active=cooling_active,
        zone_temps={"living": living_temp, "office": office_temp},
        zone_humidities={"living": living_rh, "office": office_rh},
        valve_open={"living": False, "office": False},
    )


def test_hysteresis_valve_step_heating_deadband_dwell_and_overheat():
    # Cold below target - half_band opens after dwell
    on, reason = hysteresis_valve_step(
        21.1,
        21.5,
        False,
        half_band_c=0.3,
        mode="heat",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
        hard_overheat_c=0.8,
    )
    assert on is True and reason == "hysteresis_open"

    # Inside deadband holds current state (True stays True, False stays False)
    on_mid, _ = hysteresis_valve_step(
        21.5,
        21.5,
        True,
        half_band_c=0.3,
        mode="heat",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
        hard_overheat_c=0.8,
    )
    assert on_mid is True
    off_mid, _ = hysteresis_valve_step(
        21.5,
        21.5,
        False,
        half_band_c=0.3,
        mode="heat",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
        hard_overheat_c=0.8,
    )
    assert off_mid is False

    # Warm above target + half_band closes after dwell
    off, reason = hysteresis_valve_step(
        21.9,
        21.5,
        True,
        half_band_c=0.3,
        mode="heat",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
        hard_overheat_c=0.8,
    )
    assert off is False and reason == "hysteresis_closed"

    # Dwell prevents normal close right after transition
    held, _ = hysteresis_valve_step(
        21.9,
        21.5,
        True,
        half_band_c=0.3,
        mode="heat",
        now_ts=500.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
        hard_overheat_c=0.8,
    )
    assert held is True

    # hard_overheat_c bypasses dwell and closes immediately
    oh_off, oh_reason = hysteresis_valve_step(
        22.5,
        21.5,
        True,
        half_band_c=0.3,
        mode="heat",
        now_ts=100.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
        hard_overheat_c=0.8,
    )
    assert oh_off is False and oh_reason == "overheat"

    # Missing / NaN temp holds current valve state
    hold_none, r_none = hysteresis_valve_step(
        None,
        21.5,
        True,
        half_band_c=0.3,
        mode="heat",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
    )
    assert hold_none is True and r_none == "hold_no_temp"
    hold_nan, r_nan = hysteresis_valve_step(
        math.nan,
        21.5,
        False,
        half_band_c=0.3,
        mode="heat",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
    )
    assert hold_nan is False and r_nan == "hold_no_temp"


def test_hysteresis_valve_step_cooling_deadband_and_dwell():
    on, reason = hysteresis_valve_step(
        24.4,
        24.0,
        False,
        half_band_c=0.3,
        mode="cool",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
    )
    assert on is True and reason == "hysteresis_open"

    off, reason = hysteresis_valve_step(
        23.6,
        24.0,
        True,
        half_band_c=0.3,
        mode="cool",
        now_ts=2000.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
    )
    assert off is False and reason == "hysteresis_closed"

    # Dwell keeps cooling valve open
    held, _ = hysteresis_valve_step(
        23.6,
        24.0,
        True,
        half_band_c=0.3,
        mode="cool",
        now_ts=200.0,
        last_change_ts=0.0,
        dwell_s=1500.0,
    )
    assert held is True


def test_build_fallback_decision_heating_safe_flow_and_curve_untouched():
    cfg, _ = _make_system(min_safe_flow_weight=2.0, min_safe_flow_mode="always")
    # Both rooms warm -> hysteresis wants both closed, safe flow pads one open
    tel = _make_telemetry(living_temp=22.0, office_temp=21.5)
    dec = build_fallback_decision(
        cfg,
        tel,
        {"living": False, "office": False},
        {},
        5000.0,
        season_mode="heat",
        last_known_temps={"living": 20.0, "office": 20.0},
        solver_error="Optimizer RuntimeError: boom",
    )
    assert dec.fallback_active is True
    assert dec.fallback_reason == "solver_error"
    assert dec.recommended_hp_offset_k is None
    assert dec.recommended_target_temp_c is None
    assert dec.hp_control_reason == "fallback_disabled"
    assert dec.min_safe_flow_active is True
    assert any(dec.recommended_valves.values())
    assert "min_safe_flow_hold" in dec.zone_reasons.values()
    # Safe-flow hold alone must not assert thermal_demand
    assert dec.thermal_demand is False


def test_build_fallback_decision_temp_priority_and_cooling_dew_point():
    cfg, _ = _make_system(
        living_mode="cool", office_mode="cool", dew_point_guard_enabled=True
    )
    # Living live temp is None -> uses last_known (24.8 >= 24.3 -> open)
    # Office has high RH + cold flow -> dew-point locked closed
    tel = _make_telemetry(
        living_temp=None,
        office_temp=26.0,
        flow_in_temp=12.0,
        living_rh=35.0,
        office_rh=90.0,
        cooling_active=True,
    )
    dec = build_fallback_decision(
        cfg,
        tel,
        {"living": False, "office": True},
        {},
        5000.0,
        season_mode="cool",
        last_known_temps={"living": 24.8, "office": 25.0},
        degraded_zones=["living"],
    )
    assert dec.season_mode == "cooling"
    assert dec.fallback_active is True
    assert dec.fallback_reason == "sensor_unavailable"
    assert dec.recommended_valves["living"] is True
    assert dec.zone_reasons["living"] == "fallback_hysteresis_open"
    assert dec.recommended_valves["office"] is False
    assert dec.dew_point_locked["office"] is True
    assert dec.zone_reasons["office"] == "dew_point_locked"


def test_build_fallback_decision_off_mode():
    cfg, _ = _make_system()
    tel = _make_telemetry(living_temp=None, office_temp=None)
    dec = build_fallback_decision(
        cfg,
        tel,
        {"living": True, "office": True},
        {},
        5000.0,
        season_mode="off",
        last_known_temps={},
        solver_error="Observer ValueError: bad",
    )
    assert dec.season_mode == "off"
    assert dec.recommended_valves == {"living": False, "office": False}
    assert dec.fallback_active is True
    assert dec.fallback_reason == "solver_error"


def test_custom_timeout_in_observer_and_optimizer_and_ignores_off_zones():
    # 15-minute timeout
    cfg, obs = _make_system(timeout_min=15, half_band_c=0.3, living_mode="heat", office_mode="off")
    obs._last_seen_temp_ts["living"] = 1000.0
    obs._last_seen_temp_ts["office"] = 1000.0
    obs.t_air = [20.5, 19.0]
    obs.t_slab = [20.5, 19.0]

    # At t = 1950 (950s > 900s), both sensors are stale past 15 min
    tel = _make_telemetry(living_temp=None, office_temp=None, outdoor_temp=5.0)
    # Force observer timestamp check via predict_and_update with dt=0
    estimates = obs.predict_and_update(
        0.0,
        TelemetrySnapshot(
            timestamp_utc=datetime.fromtimestamp(1950.0, tz=timezone.utc),
            outdoor_temp=5.0,
            ambient_temp=20.0,
            flow_in_temp=30.0,
            flow_out_temp=26.0,
            hp_status="idle",
            hp_heat_output_w=None,
            compressor_on=False,
            zone_temps={"living": None, "office": None},
            zone_humidities={"living": 50.0, "office": 50.0},
            valve_open={"living": False, "office": False},
        ),
        {"living": 0.0, "office": 0.0},
        {"living": 0.0, "office": 0.0},
    )
    est_map = {e.zone_id: e for e in estimates}
    assert est_map["living"].sensor_healthy is False
    assert est_map["office"].sensor_healthy is False

    # Optimizer sees living (heat, cold EKF t_op) -> opens via hysteresis fallback
    # Office is off -> excluded from fallback_zones
    forecast = [
        ForecastStep(
            timestamp_utc=datetime.fromtimestamp(1950.0 + k * 1800, tz=timezone.utc),
            outdoor_temp=5.0,
            cloud_coverage_pct=100.0,
        )
        for k in range(16)
    ]
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        forecast,
        {"living": False, "office": False},
        {},
        1950.0,
        season_mode="heat",
    )
    assert dec.fallback_active is True
    assert dec.fallback_reason == "sensor_unavailable"
    assert dec.fallback_zones == ["living"]
    assert dec.recommended_valves["living"] is True
    assert dec.zone_reasons["living"] == "sensor_unhealthy_hysteresis_open"
    assert dec.recommended_valves["office"] is False
    assert dec.zone_reasons["office"] == "hvac_off"


def test_cooling_sensor_unhealthy_hysteresis_fallback():
    cfg, obs = _make_system(timeout_min=15, half_band_c=0.3, living_mode="cool", office_mode="cool")
    obs._last_seen_temp_ts["living"] = 0.0  # stale > 900s
    obs._last_seen_temp_ts["office"] = 2000.0
    obs.t_air = [24.8, 24.0]
    obs.t_slab = [24.8, 24.0]
    tel = _make_telemetry(
        living_temp=None,
        office_temp=24.0,
        outdoor_temp=28.0,
        flow_in_temp=18.0,
        living_rh=45.0,
        office_rh=45.0,
        cooling_active=True,
    )
    q_sol_h = [[0.0, 0.0] for _ in range(16)]
    dec = decide_cooling(
        cfg,
        obs,
        tel,
        q_sol_h,
        {"living": False, "office": False},
        {},
        2000.0,
        0.0,
    )
    assert dec.fallback_active is True
    assert dec.fallback_reason == "sensor_unavailable"
    assert dec.fallback_zones == ["living"]
    assert dec.recommended_valves["living"] is True
    assert dec.zone_reasons["living"] == "sensor_unhealthy_hysteresis_open"
    assert dec.recommended_valves["office"] is False


def test_build_fallback_decision_heating_eco_preset():
    cfg, _ = _make_system(half_band_c=0.3, living_mode="heat", office_mode="heat")
    # eco_heat_c=None -> falls back to max(15.0, target_heat_c - night_setback_c)
    cfg.zones[0].eco_heat_c = None
    cfg.zones[0].night_setback_c = 2.5  # 21.5 - 2.5 = 19.0
    # explicit eco_heat_c on office
    cfg.zones[1].eco_heat_c = 18.5
    tel = _make_telemetry(living_temp=19.4, office_temp=18.0, outdoor_temp=5.0)
    dec = build_fallback_decision(
        cfg,
        tel,
        {"living": True, "office": False},
        {},
        5000.0,
        season_mode="heat",
        last_known_temps={},
        zone_presets={"living": "eco", "office": "eco"},
        solver_error="Optimizer RuntimeError: boom",
    )
    # living: 19.4 >= 19.0 + 0.3 -> closes
    assert dec.recommended_valves["living"] is False
    assert dec.zone_reasons["living"] == "fallback_hysteresis_closed"
    # office: 18.0 <= 18.5 - 0.3 -> opens
    assert dec.recommended_valves["office"] is True
    assert dec.zone_reasons["office"] == "fallback_hysteresis_open"

    # zone_eco_heat dict overrides ZoneConfig.eco_heat_c
    dec2 = build_fallback_decision(
        cfg,
        tel,
        {"living": False, "office": False},
        {},
        5000.0,
        season_mode="heat",
        last_known_temps={},
        zone_presets={"living": "eco", "office": "eco"},
        zone_eco_heat={"living": 20.5, "office": 17.5},
        solver_error="Optimizer RuntimeError: boom",
    )
    assert dec2.recommended_valves["living"] is True
    assert dec2.recommended_valves["office"] is False


def test_build_fallback_decision_cooling_dew_point_guard_none_temp():
    cfg, _ = _make_system(
        dew_point_guard_enabled=True,
        min_safe_flow_weight=3.0,
        min_safe_flow_mode="always",
        living_mode="cool",
        office_mode="cool",
    )
    tel = _make_telemetry(
        living_temp=None,
        office_temp=24.0,
        outdoor_temp=28.0,
        flow_in_temp=18.0,
        living_rh=60.0,
        office_rh=45.0,
        cooling_active=True,
    )
    dec = build_fallback_decision(
        cfg,
        tel,
        {"living": True, "office": False},
        {},
        5000.0,
        season_mode="cool",
        last_known_temps={},
        degraded_zones=["living"],
    )
    assert dec.dew_point_locked["living"] is True
    assert dec.recommended_valves["living"] is False
    assert dec.zone_reasons["living"] == "dew_point_locked"
