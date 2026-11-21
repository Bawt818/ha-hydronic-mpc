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

    # No recent writes -> emits -0.5 K default pre-suppression
    dec_ok = opt.decide(
        cfg, obs, tel, [], {"living": False, "office": False, "pola": False}, {}, now_ts,
        season_mode="heating", luxtronik_write_history=[]
    )
    assert dec_ok.recommended_luxtronik_offset_k == -0.5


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
    assert abs(cfg.tuning.switch_penalty - 0.02) < 1e-9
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


def test_warm_bedroom_does_not_open_under_weather_curve():
    cfg = _build_test_cfg()
    cfg.zones.append(
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
            c_slab_mj_k=8.0,
            c_air_mj_k=2.7,
            g_sa_wk=136.0,
            u_out_wk=10.1,
            target_heat_c=19.8,
            target_cool_c=22.0,
        )
    )
    obs = CoupledThermalObserver(
        cfg, {"living": 21.8, "office": 21.3, "pola": 21.3, "bedroom": 21.1}
    )
    obs.t_slab = [22.2, 21.5, 21.6, 21.3]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.3, "pola": 21.3, "bedroom": 21.1},
        zone_humidities={},
        valve_open={"living": True, "office": True, "pola": True, "bedroom": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=3.0,
        cloud_coverage_pct=80.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 3.0, 80.0, "cloudy") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "office": True, "pola": True, "bedroom": True},
        {"living": 0.0, "office": 0.0, "pola": 0.0, "bedroom": 0.0},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec.recommended_valves["bedroom"] is False


def test_mid_cycle_open_blocked_after_startup_allowed_when_idle_or_dhw():
    cfg = _build_test_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.6, "office": 22.0, "pola": 21.45})
    obs.t_slab = [22.0, 22.2, 21.55]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    cur_valves = {"living": True, "office": False, "pola": False}
    last_chg = {"living": 0.0, "office": 0.0, "pola": 0.0}
    fc = [ForecastStep(t0 + timedelta(hours=h), 8.0, 50.0, "partlycloudy") for h in range(1, 9)]

    # 7 minutes into an active heating cycle -> Pola (just shy of target) waits for next cycle
    tel_mid = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.6, "office": 22.0, "pola": 21.45},
        zone_humidities={},
        valve_open=cur_valves,
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=28.0,
        flow_out_temp=24.0,
        outdoor_temp=8.0,
        cloud_coverage_pct=50.0,
        weather_condition="partlycloudy",
        heating_cycle_age_s=420.0,
    )
    dec_mid = opt.decide(cfg, obs, tel_mid, fc, cur_valves, last_chg, now_ts, season_mode="heating")
    assert dec_mid.recommended_valves["pola"] is False

    # When compressor is idle OR running DHW (hot_water), Pola CAN stage open normally
    tel_idle = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.6, "office": 22.0, "pola": 21.45},
        zone_humidities={},
        valve_open=cur_valves,
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=8.0,
        cloud_coverage_pct=50.0,
        weather_condition="partlycloudy",
    )
    dec_idle = opt.decide(cfg, obs, tel_idle, fc, cur_valves, last_chg, now_ts, season_mode="heating")
    assert dec_idle.recommended_valves["pola"] is True

    tel_dhw = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.6, "office": 22.0, "pola": 21.45},
        zone_humidities={},
        valve_open=cur_valves,
        compressor_on=True,
        hp_status="hot_water",
        hp_heat_output_w=10500.0,
        flow_in_temp=48.0,
        flow_out_temp=42.0,
        outdoor_temp=8.0,
        cloud_coverage_pct=50.0,
        weather_condition="partlycloudy",
    )
    dec_dhw = opt.decide(cfg, obs, tel_dhw, fc, cur_valves, last_chg, now_ts, season_mode="heating")
    assert dec_dhw.recommended_valves["pola"] is True


def _build_schedule_cfg() -> SystemConfig:
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=8.0,
            c_slab_mj_k=28.0,
            c_air_mj_k=6.0,
            g_sa_wk=500.0,
            u_out_wk=28.0,
            target_heat_c=22.6,
            night_setback_c=0.8,
            pv_precharge_max_c=0.35,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
            c_slab_mj_k=8.0,
            c_air_mj_k=2.7,
            g_sa_wk=150.0,
            u_out_wk=10.0,
            target_heat_c=19.8,
            night_setback_c=0.0,
            pv_precharge_max_c=0.0,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=3.0,
            c_slab_mj_k=12.0,
            c_air_mj_k=3.0,
            g_sa_wk=250.0,
            u_out_wk=15.0,
            target_heat_c=21.8,
            night_setback_c=0.8,
            pv_precharge_max_c=0.35,
        ),
    ]
    wins = [
        WindowConfig("w_liv", "living", "Living S", 220, 300, azimuth_deg=205, tilt_deg=90),
    ]
    return SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        windows=wins,
        tuning=TuningConfig(
            min_active_flow_weight=4.5,
            min_dwell_minutes=25,
            pv_installed_kwp=19.2,
            pv_hp_elec_power_w=2000.0,
            pv_baseload_w=400.0,
        ),
    )


def test_schedule_disabled_is_noop():
    cfg = _build_schedule_cfg()
    # Set up cold cloudy day at 10:30 CET (UTC 09:30) where setback would normally coast/defer
    t0 = datetime(2026, 11, 21, 9, 30, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    obs = CoupledThermalObserver(cfg, {"living": 22.1, "bedroom": 19.9, "pola": 21.3})
    obs.t_slab = [22.2, 20.0, 21.4]
    opt = HydronicMPCOptimizer()
    fc = [ForecastStep(t0 + timedelta(hours=h), 1.0, 95.0, "cloudy") for h in range(1, 9)]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.1, "bedroom": 19.9, "pola": 21.3},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=1.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        pv_power_w=2500.0,
        grid_export_w=2000.0,
    )
    dec_off = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "bedroom": False, "pola": True},
        {},
        now_ts,
        season_mode="heating",
        schedule_enabled=False,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_off.schedule_phase == "off"
    assert dec_off.recommended_valves["living"] is True
    assert dec_off.recommended_valves["pola"] is True

    # Confirm behavior matches zero-setback config when schedule_enabled=False
    cfg_plain = _build_schedule_cfg()
    for z in cfg_plain.zones:
        z.night_setback_c = 0.0
        z.pv_precharge_max_c = 0.0
    tel_nopv = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.1, "bedroom": 19.9, "pola": 21.3},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=1.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_plain = opt.decide(
        cfg_plain,
        obs,
        tel_nopv,
        fc,
        {"living": True, "bedroom": False, "pola": True},
        {},
        now_ts,
        season_mode="heating",
        schedule_enabled=False,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_off.recommended_valves == dec_plain.recommended_valves


def test_night_setback_coasts_after_2330_and_avoids_pre_2330_overheat():
    cfg = _build_schedule_cfg()
    opt = HydronicMPCOptimizer()

    # 1) 22:30 CET (UTC 21:30) at target: should NOT overheat into 23:30 despite cold_keep_open_bonus
    t_pre_night = datetime(2026, 11, 21, 21, 30, tzinfo=timezone.utc)
    obs_at_tgt = CoupledThermalObserver(cfg, {"living": 22.6, "bedroom": 19.9, "pola": 21.8})
    obs_at_tgt.t_slab = [22.8, 20.0, 22.0]
    fc_night = [ForecastStep(t_pre_night + timedelta(hours=h), 0.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_at_tgt = TelemetrySnapshot(
        timestamp_utc=t_pre_night,
        zone_temps={"living": 22.6, "bedroom": 19.9, "pola": 21.8},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=0.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_pre = opt.decide(
        cfg,
        obs_at_tgt,
        tel_at_tgt,
        fc_night,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_pre_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_pre.schedule_phase == "evening"
    assert dec_pre.recommended_valves["living"] is False
    assert dec_pre.recommended_valves["pola"] is False

    # 2) 22:30 CET below target (target - 0.45): still heats to hold evening setpoint until 23:30
    obs_cool_ev = CoupledThermalObserver(cfg, {"living": 22.15, "bedroom": 19.9, "pola": 21.35})
    obs_cool_ev.t_slab = [22.2, 20.0, 21.4]
    tel_cool_ev = TelemetrySnapshot(
        timestamp_utc=t_pre_night,
        zone_temps={"living": 22.15, "bedroom": 19.9, "pola": 21.35},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=0.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_cool_ev = opt.decide(
        cfg,
        obs_cool_ev,
        tel_cool_ev,
        fc_night,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_pre_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_cool_ev.recommended_valves["living"] is True
    assert dec_cool_ev.recommended_valves["pola"] is True

    # 3) 01:00 CET (UTC 00:00) coasting down: 0.4 C below target (above target - 0.8 floor) -> CLOSED
    t_night = datetime(2026, 11, 22, 0, 0, tzinfo=timezone.utc)
    obs_coast = CoupledThermalObserver(cfg, {"living": 22.2, "bedroom": 19.9, "pola": 21.4})
    obs_coast.t_slab = [22.2, 20.0, 21.4]
    fc_early = [ForecastStep(t_night + timedelta(hours=h), 0.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_coast = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living": 22.2, "bedroom": 19.9, "pola": 21.4},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=0.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_coast = opt.decide(
        cfg,
        obs_coast,
        tel_coast,
        fc_early,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_coast.schedule_phase == "night"
    assert dec_coast.recommended_valves["living"] is False
    assert dec_coast.recommended_valves["pola"] is False

    # 4) 02:00 CET freezing cloudy night at floor (target - 0.85): OPENS to protect night floor!
    t_freeze = datetime(2026, 11, 22, 1, 0, tzinfo=timezone.utc)
    obs_floor = CoupledThermalObserver(cfg, {"living": 21.7, "bedroom": 19.9, "pola": 20.9})
    obs_floor.t_slab = [21.7, 20.0, 20.9]
    fc_freeze = [ForecastStep(t_freeze + timedelta(hours=h), -4.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_floor = TelemetrySnapshot(
        timestamp_utc=t_freeze,
        zone_temps={"living": 21.7, "bedroom": 19.9, "pola": 20.9},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=-4.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_floor = opt.decide(
        cfg,
        obs_floor,
        tel_floor,
        fc_freeze,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_freeze.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_floor.recommended_valves["living"] is True
    assert dec_floor.recommended_valves["pola"] is True


def test_morning_solar_forgiveness_defers_grid_cycle():
    cfg = _build_schedule_cfg()
    opt = HydronicMPCOptimizer()
    # 05:30 CET (UTC 04:30) in late November; 6h ahead reaches 11:30 CET sun/PV peak
    t0 = datetime(2026, 11, 21, 4, 30, tzinfo=timezone.utc)
    obs_cloudy = CoupledThermalObserver(cfg, {"living": 21.55, "bedroom": 19.9, "pola": 21.35})
    obs_cloudy.t_slab = [21.60, 20.0, 21.40]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.55, "bedroom": 19.9, "pola": 21.35},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=0.0,
        cloud_coverage_pct=100.0,
        weather_condition="rainy",
    )
    fc_cloudy = [ForecastStep(t0 + timedelta(hours=h), 0.0, 100.0, "rainy") for h in range(1, 9)]
    dec_cloudy = opt.decide(
        cfg,
        obs_cloudy,
        tel,
        fc_cloudy,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_cloudy.recommended_valves["living"] is True

    # Same starting state, but clear sunny morning forecast ahead -> forgives the ~0.23 C dip
    obs_sunny = CoupledThermalObserver(cfg, {"living": 21.55, "bedroom": 19.9, "pola": 21.35})
    obs_sunny.t_slab = [21.60, 20.0, 21.40]
    fc_sunny = [ForecastStep(t0 + timedelta(hours=h), 3.0, 5.0, "sunny") for h in range(1, 9)]
    dec_sunny = opt.decide(
        cfg,
        obs_sunny,
        tel,
        fc_sunny,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_sunny.effective_lower_target_c["living"] < dec_cloudy.effective_lower_target_c["living"]
    assert dec_sunny.recommended_valves["living"] is False


def test_daytime_cloudy_defers_while_pv_surplus_precharges_within_cap():
    cfg = _build_schedule_cfg()
    cfg.tuning.pv_installed_kwp = 0.0  # Drive solely from PV telemetry + weather
    opt = HydronicMPCOptimizer()

    # 1) 10:30 CET cloudy (PV = 0, target - 0.6): defers heating and waits for afternoon ramp
    t_morn = datetime(2026, 11, 21, 9, 30, tzinfo=timezone.utc)
    obs = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 19.9, "pola": 21.2})
    obs.t_slab = [22.05, 20.0, 21.25]
    fc_day = [ForecastStep(t_morn + timedelta(hours=h), 2.0, 90.0, "cloudy") for h in range(1, 9)]
    tel_cloudy = TelemetrySnapshot(
        timestamp_utc=t_morn,
        zone_temps={"living": 22.0, "bedroom": 19.9, "pola": 21.2},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
        pv_power_w=100.0,
        grid_export_w=0.0,
    )
    dec_cloudy = opt.decide(
        cfg,
        obs,
        tel_cloudy,
        fc_day,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_morn.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_cloudy.schedule_phase == "day"
    assert dec_cloudy.recommended_valves["living"] is False
    assert dec_cloudy.recommended_valves["pola"] is False

    # 2) Same 10:30 state + 2000 W PV surplus -> OPENS to pre-charge slab!
    tel_pv = TelemetrySnapshot(
        timestamp_utc=t_morn,
        zone_temps={"living": 22.0, "bedroom": 19.9, "pola": 21.2},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=40.0,
        weather_condition="partlycloudy",
        pv_power_w=2500.0,
        grid_export_w=2000.0,
    )
    dec_pv = opt.decide(
        cfg,
        obs,
        tel_pv,
        fc_day,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_morn.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_pv.schedule_phase == "day_pv_precharge"
    assert dec_pv.recommended_valves["living"] is True
    assert dec_pv.recommended_valves["pola"] is True

    # 3) At pre-charge cap (target + pv_precharge_max_c): stays CLOSED even with 2000 W PV
    obs_cap = CoupledThermalObserver(cfg, {"living": 23.0, "bedroom": 19.9, "pola": 22.2})
    obs_cap.t_slab = [23.1, 20.0, 22.3]
    tel_cap = TelemetrySnapshot(
        timestamp_utc=t_morn,
        zone_temps={"living": 23.0, "bedroom": 19.9, "pola": 22.2},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=4.0,
        cloud_coverage_pct=40.0,
        weather_condition="partlycloudy",
        pv_power_w=2500.0,
        grid_export_w=2000.0,
    )
    dec_cap = opt.decide(
        cfg,
        obs_cap,
        tel_cap,
        fc_day,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_morn.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_cap.recommended_valves["living"] is False
    assert dec_cap.recommended_valves["pola"] is False

    # 4) 15:30 CET cloudy (2h before 17:30 evening window, room at target - 0.6): OPENS to recover in time!
    t_aft = datetime(2026, 11, 21, 14, 30, tzinfo=timezone.utc)
    fc_aft = [ForecastStep(t_aft + timedelta(hours=h), 1.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_aft = TelemetrySnapshot(
        timestamp_utc=t_aft,
        zone_temps={"living": 22.0, "bedroom": 19.9, "pola": 21.2},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=1.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_aft = opt.decide(
        cfg,
        obs,
        tel_aft,
        fc_aft,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_aft.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_aft.recommended_valves["living"] is True
    assert dec_aft.recommended_valves["pola"] is True


def test_pv_grid_export_compensation_when_compressor_on():
    cfg = _build_schedule_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.6, "bedroom": 19.9, "pola": 21.2})
    obs.t_slab = [21.7, 20.0, 21.3]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 21, 9, 30, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 3.0, 75.0, "cloudy") for h in range(1, 9)]

    # Compressor turns ON and consumes 2000 W of the 2000 W export -> grid export drops to 0, PV stays 2500 W
    tel_comp = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.6, "bedroom": 19.9, "pola": 21.2},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=28.0,
        flow_out_temp=24.0,
        outdoor_temp=3.0,
        cloud_coverage_pct=75.0,
        weather_condition="cloudy",
        pv_power_w=2500.0,
        grid_export_w=0.0,
    )
    dec = opt.decide(
        cfg,
        obs,
        tel_comp,
        fc,
        {"living": True, "bedroom": False, "pola": True},
        {},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec.pv_surplus_w == 2000.0
    assert dec.schedule_phase == "day_pv_precharge"
    assert dec.recommended_valves["living"] is True


def test_luxtronik_configurable_offsets_and_pv_boost():
    cfg = _build_schedule_cfg()
    assert cfg.tuning.luxtronik_suppress_offset_k == -0.5
    assert cfg.tuning.luxtronik_boost_offset_k == 0.5
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 21, 9, 30, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 3.0, 50.0, "partlycloudy") for h in range(1, 9)]

    # PV boost (+0.5 K default) when daytime surplus covers >=70% HP draw, compressor off, and headroom exists
    obs_pv = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 19.9, "pola": 21.2})
    obs_pv.t_slab = [22.1, 20.0, 21.3]
    tel_pv = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0, "bedroom": 19.9, "pola": 21.2},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=3.0,
        luxtronik_offset_k=0.0,
        pv_power_w=2500.0,
        grid_export_w=2000.0,
    )
    dec_pv = opt.decide(
        cfg,
        obs_pv,
        tel_pv,
        fc,
        {"living": True, "bedroom": False, "pola": True},
        {},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_pv.recommended_luxtronik_offset_k == 0.5

    # Custom suppress & boost offsets are honored
    cfg.tuning.luxtronik_suppress_offset_k = -0.7
    obs_hot = CoupledThermalObserver(cfg, {"living": 23.4, "bedroom": 20.6, "pola": 22.6})
    obs_hot.t_slab = [23.6, 20.7, 22.8]
    tel_hot = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.4, "bedroom": 20.6, "pola": 22.6},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=8.0,
        luxtronik_offset_k=0.0,
    )
    dec_hot = opt.decide(
        cfg, obs_hot, tel_hot, [], {"living": False, "bedroom": False, "pola": False}, {}, t0.timestamp(),
        season_mode="heating", luxtronik_write_history=[],
    )
    assert dec_hot.recommended_luxtronik_offset_k == -0.7

