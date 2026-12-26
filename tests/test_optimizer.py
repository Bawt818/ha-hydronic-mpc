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
    UncontrolledZoneConfig,
    WindowConfig,
    ZoneConfig,
)
from engine.mpc.hp_control import (  # noqa: E402
    compute_hp_offset_control,
    compute_required_water_temp,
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
        # Isolate legacy threshold fixtures; dedicated tests cover envelope_radiant_coeff=1.0
        tuning=TuningConfig(
            min_active_flow_weight=4.5,
            min_dwell_minutes=25,
            envelope_radiant_coeff=0.0,
        ),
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
        hp_offset_k=0.0,
    )
    # Within cooldown -> suppressed
    dec_cd = opt.decide(
        cfg, obs, tel, [], {"living": False, "office": False, "pola": False}, {}, now_ts,
        season_mode="heating", hp_write_history=[now_ts - 600.0]
    )
    assert dec_cd.recommended_hp_offset_k is None

    # No recent writes -> emits -2.0 K default pre-suppression
    dec_ok = opt.decide(
        cfg, obs, tel, [], {"living": False, "office": False, "pola": False}, {}, now_ts,
        season_mode="heating", hp_write_history=[]
    )
    assert dec_ok.recommended_hp_offset_k == -2.0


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
    assert abs(cfg.tuning.min_flow_penalty - 0.02) < 1e-9
    assert abs(cfg.tuning.switch_penalty - 0.015) < 1e-9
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

    # 12 minutes into an active heating cycle -> Pola (just shy of target) waits for next cycle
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
        heating_cycle_age_s=720.0,
    )
    dec_mid = opt.decide(cfg, obs, tel_mid, fc, cur_valves, last_chg, now_ts, season_mode="heating")
    assert dec_mid.recommended_valves["pola"] is False

    # 7 minutes into a cycle (< 10 min maturity) -> Pola CAN still join before cycle matures
    tel_early = TelemetrySnapshot(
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
    dec_early = opt.decide(cfg, obs, tel_early, fc, cur_valves, last_chg, now_ts, season_mode="heating")
    assert dec_early.recommended_valves["pola"] is True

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
            envelope_radiant_coeff=0.0,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
            adaptive_cold_setback=False,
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
    cfg.tuning.min_active_flow_weight = 4.5
    cfg.tuning.min_flow_penalty = 0.20
    cfg.tuning.mid_cycle_close_penalty = 0.25
    assert cfg.tuning.hp_suppress_offset_k == -2.0
    assert cfg.tuning.hp_boost_offset_k == 0.5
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
        hp_offset_k=0.0,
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
    assert dec_pv.recommended_hp_offset_k == 0.5

    # Custom suppress & boost offsets are honored
    cfg.tuning.hp_suppress_offset_k = -0.7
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
        hp_offset_k=0.0,
    )
    dec_hot = opt.decide(
        cfg, obs_hot, tel_hot, [], {"living": False, "bedroom": False, "pola": False}, {}, t0.timestamp(),
        season_mode="heating", hp_write_history=[],
    )
    assert dec_hot.recommended_hp_offset_k == -0.7


def test_overheated_large_zone_not_drafted_as_flow_buddy_for_small_zone():
    zones = [
        ZoneConfig(
            id="living_room",
            name="Living Room",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.04,
            c_air_mj_k=1.68,
            g_sa_wk=84.0,
            u_out_wk=7.8,
            target_heat_c=22.6,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=15.8,
            target_heat_c=21.8,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(min_active_flow_weight=4.5, min_flow_penalty=0.20, switch_penalty=0.02),
    )
    obs = CoupledThermalObserver(cfg, {"living_room": 23.0, "office": 22.2, "pola": 21.9})
    obs.t_slab = [23.08, 23.05, 22.29]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 21, 21, 24, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living_room": 23.0, "office": 22.2, "pola": 21.9},
        zone_humidities={},
        valve_open={"living_room": False, "office": False, "pola": False},
        compressor_on=True,
        hp_status="hot_water",
        hp_heat_output_w=10500.0,
        flow_in_temp=48.0,
        flow_out_temp=42.0,
        outdoor_temp=3.2,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.5, 95.0, "cloudy") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living_room": False, "office": False, "pola": False},
        {"living_room": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec.recommended_valves["living_room"] is False


def test_required_water_temp_physics_and_small_zone_cap():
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
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.0,
            c_air_mj_k=1.5,
            g_sa_wk=80.0,
            u_out_wk=15.0,
            target_heat_c=22.0,
        ),
    ]
    cfg = SystemConfig(latitude=51.8, longitude=19.6, zones=zones)
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 23, 20, 0, tzinfo=timezone.utc)

    def _run(
        t_out: float,
        d_bias: list[float],
        off_temp: float = 22.0,
        liv_temp: float = 22.0,
        ghi_cloud: float = 95.0,
        init_valves: dict[str, bool] | None = None,
    ):
        obs = CoupledThermalObserver(cfg, {"living": liv_temp, "office": off_temp})
        obs.t_slab = [liv_temp + 0.3, off_temp + 0.2]
        obs.d_bias = d_bias[:]
        valves_in = init_valves or {"living": False, "office": False}
        tel = TelemetrySnapshot(
            timestamp_utc=t0,
            zone_temps={"living": liv_temp, "office": off_temp},
            zone_humidities={},
            valve_open=valves_in,
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=25.0,
            flow_out_temp=24.0,
            outdoor_temp=t_out,
            cloud_coverage_pct=ghi_cloud,
            weather_condition="cloudy",
        )
        fc = [ForecastStep(t0 + timedelta(hours=h), t_out, ghi_cloud, "cloudy") for h in range(1, 9)]
        return opt.decide(
            cfg,
            obs,
            tel,
            fc,
            valves_in,
            {"living": 0.0, "office": 0.0},
            t0.timestamp(),
            season_mode="heating",
        )

    dec_mild = _run(10.0, [0.0, 0.0])
    dec_cold = _run(-5.0, [0.0, 0.0])
    assert dec_mild.required_water_temp_c is not None
    assert dec_cold.required_water_temp_c is not None
    assert dec_cold.required_water_temp_c > dec_mild.required_water_temp_c

    dec_gain = _run(2.0, [600.0, 200.0])
    dec_even = _run(2.0, [0.0, 0.0], liv_temp=21.6)
    assert dec_gain.required_water_temp_c < dec_even.required_water_temp_c

    # A single small cold zone (hydraulic_weight < 1.5) pulls required_water_temp up by at most +0.5 K
    # when both Living (primary) and Office (small) are calling together.
    obs_pair = CoupledThermalObserver(cfg, {"living": 21.6, "office": 22.0})
    obs_pair.t_slab = [21.9, 22.2]
    req_pair_even = compute_required_water_temp(
        cfg,
        obs_pair,
        [2.0] * 8,
        [[0.0, 0.0]] * 8,
        [[0.0, 0.0]] * 8,
        [[21.85, 21.85]] * 8,
        [[22.15, 22.15]] * 8,
        [21.6, 22.0],
        final_valves={"living": True, "office": True},
    )
    obs_pair_cold = CoupledThermalObserver(cfg, {"living": 21.6, "office": 18.5})
    obs_pair_cold.t_slab = [21.9, 18.7]
    req_pair_cold_small = compute_required_water_temp(
        cfg,
        obs_pair_cold,
        [2.0] * 8,
        [[0.0, 0.0]] * 8,
        [[0.0, 0.0]] * 8,
        [[21.85, 21.85]] * 8,
        [[22.15, 22.15]] * 8,
        [21.6, 18.5],
        final_valves={"living": True, "office": True},
    )
    assert req_pair_cold_small is not None and req_pair_even is not None
    assert req_pair_cold_small >= req_pair_even
    assert req_pair_cold_small - req_pair_even <= 0.51


def test_luxtronik_return_temp_tracking_and_no_oscillation():
    cfg = _build_test_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.85, "office": 22.0, "pola": 22.0})
    obs.t_slab = [21.95, 22.0, 22.0]
    obs.d_bias = [500.0, 150.0, 150.0]  # warm gains reduce required return temp
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 23, 19, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 8.0, 80.0, "cloudy") for h in range(1, 9)]

    # Tick 1: Living open (open_w > 0), cur_offset=0.0, Luxtronik curve reads 27.5 -> suppress by -0.5 K
    tel1 = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.85, "office": 22.0, "pola": 22.0},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=8.0,
        hp_offset_k=0.0,
        hp_target_temp=27.5,
    )
    dec1 = opt.decide(
        cfg,
        obs,
        tel1,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec1.recommended_valves["living"] is True
    assert dec1.recommended_hp_offset_k == -2.0

    # Tick 2 (after cooldown): Luxtronik now reflects offset=-0.5 so hp_target_temp=27.0
    # base_curve_temp remains 27.5 -> should hold -0.5 and NOT oscillate back to 0.0
    t1 = t0 + timedelta(hours=5)
    fc1 = [ForecastStep(t1 + timedelta(hours=h), 8.0, 80.0, "cloudy") for h in range(1, 9)]
    tel2 = TelemetrySnapshot(
        timestamp_utc=t1,
        zone_temps={"living": 21.85, "office": 22.0, "pola": 22.0},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=8.0,
        hp_offset_k=-2.0,
        hp_target_temp=25.5,
    )
    dec2 = opt.decide(
        cfg,
        obs,
        tel2,
        fc1,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t1.timestamp(),
        season_mode="heating",
        hp_write_history=[t0.timestamp()],
    )
    assert dec2.recommended_hp_offset_k is None

    # Cold non-PV deficit with hp_target_temp: suppress-only curve tracking does NOT boost above 0.0
    obs_cold = CoupledThermalObserver(cfg, {"living": 20.8, "office": 20.8, "pola": 20.6})
    obs_cold.t_slab = [21.0, 21.0, 20.8]
    tel_heat = TelemetrySnapshot(
        timestamp_utc=t1,
        zone_temps={"living": 20.8, "office": 20.8, "pola": 20.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=30.0,
        flow_out_temp=25.0,
        outdoor_temp=0.0,
        hp_offset_k=0.0,
        hp_target_temp=24.0,
    )
    dec_heating = opt.decide(
        cfg,
        obs_cold,
        tel_heat,
        fc1,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t1.timestamp(),
        season_mode="heating",
    )
    assert dec_heating.recommended_hp_offset_k is None

    tel_idle = TelemetrySnapshot(
        timestamp_utc=t1,
        zone_temps={"living": 20.8, "office": 20.8, "pola": 20.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=0.0,
        hp_offset_k=0.0,
        hp_target_temp=24.0,
    )
    dec_idle = opt.decide(
        cfg,
        obs_cold,
        tel_idle,
        fc1,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t1.timestamp(),
        season_mode="heating",
    )
    assert dec_idle.recommended_hp_offset_k is None

    # Daytime PV surplus while idle STILL boosts to +0.5 K even when hp_target_temp is linked
    t_pv = datetime(2026, 11, 21, 10, 0, tzinfo=timezone.utc)
    fc_pv = [ForecastStep(t_pv + timedelta(hours=h), 6.0, 80.0, "cloudy") for h in range(1, 9)]
    obs_pv = CoupledThermalObserver(cfg, {"living": 21.2, "office": 21.3, "pola": 21.2})
    obs_pv.t_slab = [21.3, 21.4, 21.3]
    tel_pv_boost = TelemetrySnapshot(
        timestamp_utc=t_pv,
        zone_temps={"living": 21.2, "office": 21.3, "pola": 21.2},
        zone_humidities={},
        valve_open={"living": True, "office": True, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=6.0,
        hp_offset_k=0.0,
        hp_target_temp=25.0,
        pv_power_w=3000.0,
        grid_export_w=2200.0,
    )
    dec_pv = opt.decide(
        cfg,
        obs_pv,
        tel_pv_boost,
        fc_pv,
        {"living": True, "office": True, "pola": True},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t_pv.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_pv.recommended_hp_offset_k == 0.5


def test_brine_drop_trim_trigger_hold_and_release_modes():
    cfg_off = _build_test_cfg()
    cfg_off.tuning.cycle_trim_enabled = False
    obs = CoupledThermalObserver(cfg_off, {"living": 21.8, "office": 21.8, "pola": 21.6})
    obs.t_slab = [22.5, 22.3, 22.1]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 23, 21, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]

    tel_long = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=32.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        heating_cycle_age_s=90 * 60.0,
        brine_in_temp=3.5,
        cycle_fatigue_min=85.0,
    )
    dec_off = opt.decide(
        cfg_off,
        obs,
        tel_long,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_off.cycle_trim_active is False

    # Enabled: too young (60 min) does NOT trigger
    cfg = _build_test_cfg()
    cfg.tuning.cycle_trim_enabled = True
    cfg.tuning.cycle_trim_hold_minutes = 60
    tel_young = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=32.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        heating_cycle_age_s=40 * 60.0,
        brine_in_temp=3.5,
        cycle_fatigue_min=30.0,
    )
    dec_young = opt.decide(
        cfg,
        obs,
        tel_young,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_young.cycle_trim_active is False

    # Triggers at >=75 min & >=2.2 K drop (even if a Priority 2 nudge ran 2h earlier within cooldown)
    dec_trig = opt.decide(
        cfg,
        obs,
        tel_long,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        hp_write_history=[t0.timestamp() - 7200.0],
    )
    assert dec_trig.cycle_trim_active is True
    assert dec_trig.recommended_hp_offset_k == -2.5
    assert dec_trig.cycle_trim_offset_k == -2.5

    # Post-stop hold (30 min rest, flow unchanged at 11.0 -> holds -2.0)
    tel_hold = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=25.0,
        flow_out_temp=24.0,
        outdoor_temp=2.0,
        hp_offset_k=-2.0,
        brine_in_temp=9.0,  # stagnant warm basement temp must be ignored
        cycle_fatigue_min=None,
    )
    dec_hold = opt.decide(
        cfg,
        obs,
        tel_hold,
        fc,
        {"living": True, "office": False, "pola": True},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        hp_write_history=[t0.timestamp() - 2400.0],
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=t0.timestamp() - 1800.0,
    )
    assert dec_hold.cycle_trim_active is True
    assert dec_hold.recommended_hp_offset_k is None

    # Release on >= 60 min post-compressor rest even inside 4h write cooldown (bypass_cooldown=True)
    tel_dhw_after_rest = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-2.0,
        hp_target_temp=23.5,
    )
    dec_rel_time = opt.decide(
        cfg,
        obs,
        tel_dhw_after_rest,
        fc,
        {"living": True, "office": False, "pola": True},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        hp_write_history=[t0.timestamp() - 4200.0],
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=t0.timestamp() - 3660.0,
    )
    assert dec_rel_time.cycle_trim_active is False
    assert dec_rel_time.recommended_hp_offset_k is not None
    assert dec_rel_time.recommended_hp_offset_k >= -0.5

    # Release early (only 15 min rest) when controlled open flow weight shifts by >= 3.0 (0 -> 8.0)
    tel_flow_shift = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.5, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-2.0,
        hp_target_temp=23.5,
    )
    dec_rel_flow = opt.decide(
        cfg,
        obs,
        tel_flow_shift,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        hp_write_history=[t0.timestamp() - 1200.0],
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=t0.timestamp() - 900.0,
    )
    # Opening more floor loops before cycle_trim_hold_minutes elapses must NOT release trim early
    assert dec_rel_flow.cycle_trim_active is True
    assert dec_rel_flow.recommended_hp_offset_k is None


def test_luxtronik_restore_never_blocked_and_reserves_return_slot():
    cfg = _build_test_cfg()
    cfg.tuning.hp_max_writes_per_day = 4
    cfg.tuning.cycle_trim_enabled = True
    cfg.tuning.cycle_trim_hold_minutes = 60
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 23, 22, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]

    # 3 recent writes in last 24h (all outside 4h cooldown) with max=4:
    # leaving 0.0 K is blocked so 1 write stays reserved to return to default.
    three_writes_old = [now_ts - 80000.0, now_ts - 50000.0, now_ts - 20000.0]

    # Priority 2 warm house wants -0.5 K from cur_offset=0.0 -> blocked
    obs_warm = CoupledThermalObserver(cfg, {"living": 23.0, "office": 22.8, "pola": 22.8})
    obs_warm.t_slab = [23.2, 23.0, 23.0]
    tel_warm_0 = TelemetrySnapshot(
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
        hp_offset_k=0.0,
    )
    dec_p2_blocked = opt.decide(
        cfg,
        obs_warm,
        tel_warm_0,
        fc,
        {"living": False, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=three_writes_old,
    )
    assert dec_p2_blocked.recommended_hp_offset_k is None

    # Priority 1 brine trim from cur_offset=0.0 -> also blocked when only 1 slot left
    obs_heat = CoupledThermalObserver(cfg, {"living": 21.8, "office": 21.8, "pola": 21.6})
    obs_heat.t_slab = [22.5, 22.3, 22.1]
    tel_brine_0 = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=32.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        heating_cycle_age_s=90 * 60.0,
        brine_in_temp=3.5,
        cycle_fatigue_min=85.0,
    )
    dec_p1_blocked = opt.decide(
        cfg,
        obs_heat,
        tel_brine_0,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=three_writes_old,
    )
    assert dec_p1_blocked.recommended_hp_offset_k is None
    assert dec_p1_blocked.cycle_trim_active is False

    # With 4 recent writes (budget completely exhausted):
    # 1) Releasing an active brine trim (-2.0 -> curve/0.0) STILL succeeds immediately
    four_writes_recent = [now_ts - 60000.0, now_ts - 40000.0, now_ts - 20000.0, now_ts - 4200.0]
    tel_brine_rel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-2.0,
        hp_target_temp=23.5,
    )
    dec_brine_rel = opt.decide(
        cfg,
        obs_heat,
        tel_brine_rel,
        fc,
        {"living": False, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=four_writes_recent,
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=now_ts - 3660.0,
    )
    assert dec_brine_rel.cycle_trim_active is False
    assert dec_brine_rel.recommended_hp_offset_k is not None
    assert dec_brine_rel.recommended_hp_offset_k >= -0.5

    # 2) Restoring back to 0.0 K from -0.5 K (outside cooldown) ALSO succeeds despite budget exhausted
    four_writes_old = [now_ts - 70000.0, now_ts - 50000.0, now_ts - 30000.0, now_ts - 20000.0]
    obs_neutral = CoupledThermalObserver(cfg, {"living": 22.0, "office": 21.5, "pola": 21.5})
    obs_neutral.t_slab = [22.2, 21.7, 21.7]
    tel_restore = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0, "office": 21.5, "pola": 21.5},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-0.5,
    )
    dec_restore = opt.decide(
        cfg,
        obs_neutral,
        tel_restore,
        fc,
        {"living": False, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=four_writes_old,
    )
    assert dec_restore.recommended_hp_offset_k == 0.0


def test_schedule_phase_clock_aligned_at_2330():
    cfg = _build_schedule_cfg()
    opt = HydronicMPCOptimizer()
    obs = CoupledThermalObserver(cfg, {"living": 22.6, "bedroom": 19.9, "pola": 21.8})
    obs.t_slab = [22.8, 20.0, 22.0]

    for utc_hr, utc_min, expected in [
        (22, 17, "evening"),  # 23:17 CET
        (22, 29, "evening"),  # 23:29 CET
        (22, 30, "night"),    # 23:30 CET exact transition
    ]:
        t_cur = datetime(2026, 11, 23, utc_hr, utc_min, tzinfo=timezone.utc)
        tel = TelemetrySnapshot(
            timestamp_utc=t_cur,
            zone_temps={"living": 22.6, "bedroom": 19.9, "pola": 21.8},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False, "pola": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=24.0,
            flow_out_temp=23.5,
            outdoor_temp=0.2,
            cloud_coverage_pct=95.0,
            weather_condition="cloudy",
        )
        fc = [ForecastStep(t_cur + timedelta(hours=h), 0.2, 95.0, "cloudy") for h in range(1, 9)]
        dec = opt.decide(
            cfg,
            obs,
            tel,
            fc,
            {"living": False, "bedroom": False, "pola": False},
            {},
            t_cur.timestamp(),
            season_mode="heating",
            schedule_enabled=True,
            local_tz_name="Europe/Warsaw",
        )
        assert dec.schedule_phase == expected


def test_night_coast_down_closes_open_setback_zones_above_floor():
    zones = [
        ZoneConfig(
            id="living_room",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            night_setback_c=0.3,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.04,
            c_air_mj_k=1.68,
            g_sa_wk=84.0,
            u_out_wk=7.8,
            target_heat_c=22.4,
            night_setback_c=0.4,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=21.7,
            night_setback_c=0.5,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(switch_penalty=0.02, min_active_flow_weight=2.5, min_flow_penalty=0.04),
    )
    opt = HydronicMPCOptimizer()
    t_night = datetime(2026, 11, 23, 22, 40, tzinfo=timezone.utc)  # 23:40 CET

    # 1) Pola & Office open and well above night floor -> both proactively close to coast down
    obs_above = CoupledThermalObserver(cfg, {"living_room": 22.5, "office": 22.2, "pola": 21.6})
    obs_above.t_slab = [23.4, 22.9, 22.2]
    tel_above = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living_room": 22.5, "office": 22.2, "pola": 21.6},
        zone_humidities={},
        valve_open={"living_room": False, "office": True, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=0.2,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t_night + timedelta(hours=h), 0.2, 95.0, "cloudy") for h in range(1, 9)]
    dec_coast = opt.decide(
        cfg,
        obs_above,
        tel_above,
        fc,
        {"living_room": False, "office": True, "pola": True},
        {"living_room": 0.0, "office": 0.0, "pola": 0.0},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
            adaptive_cold_setback=False,
    )
    assert dec_coast.schedule_phase == "night"
    assert dec_coast.recommended_valves["pola"] is False
    assert dec_coast.recommended_valves["office"] is False

    # 2) Pola already down near/below night floor (21.1 vs 21.2) -> NOT forced closed
    obs_low = CoupledThermalObserver(cfg, {"living_room": 22.5, "office": 22.2, "pola": 21.05})
    obs_low.t_slab = [23.4, 22.9, 21.15]
    tel_low = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living_room": 22.5, "office": 22.2, "pola": 21.05},
        zone_humidities={},
        valve_open={"living_room": False, "office": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=0.2,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_hold_floor = opt.decide(
        cfg,
        obs_low,
        tel_low,
        fc,
        {"living_room": False, "office": False, "pola": True},
        {"living_room": 0.0, "office": 0.0, "pola": 0.0},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
            adaptive_cold_setback=False,
    )
    assert dec_hold_floor.recommended_valves["pola"] is True


def test_required_water_temp_uses_open_zones_only_and_protects_ao_when_all_closed():
    zones = [
        ZoneConfig(
            id="living_room",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            night_setback_c=0.3,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=21.7,
            night_setback_c=0.5,
        ),
    ]
    cfg = SystemConfig(latitude=51.82, longitude=19.57, zones=zones)
    opt = HydronicMPCOptimizer()
    t_night = datetime(2026, 11, 23, 22, 40, tzinfo=timezone.utc)
    fc = [ForecastStep(t_night + timedelta(hours=h), 0.2, 95.0, "cloudy") for h in range(1, 9)]

    # 1) When Pola is open & calling and Living is closed+warm, Living must NOT drag down req_return
    obs = CoupledThermalObserver(cfg, {"living_room": 23.2, "pola": 21.0})
    obs.t_slab = [23.6, 21.2]
    tel = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living_room": 23.2, "pola": 21.0},
        zone_humidities={},
        valve_open={"living_room": False, "pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=0.2,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_pola_only = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living_room": False, "pola": True},
        {"living_room": 0.0, "pola": 0.0},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_pola_only.recommended_valves == {"living_room": False, "pola": True}

    # Even if Living becomes much hotter (25.0 C), req_return stays identical because Living is closed
    obs_hot = CoupledThermalObserver(cfg, {"living_room": 25.0, "pola": 21.0})
    obs_hot.t_slab = [25.2, 21.2]
    dec_pola_hot_liv = opt.decide(
        cfg,
        obs_hot,
        tel,
        fc,
        {"living_room": False, "pola": True},
        {"living_room": 0.0, "pola": 0.0},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_pola_hot_liv.required_water_temp_c == dec_pola_only.required_water_temp_c

    # 2) All controlled zones closed on a cold night (HASC night setback active):
    # uses nominal target_heat_c & non-negative steady demand so Always-On bathrooms stay warm
    obs_all_closed = CoupledThermalObserver(cfg, {"living_room": 22.5, "pola": 21.6})
    obs_all_closed.t_slab = [23.4, 22.3]
    tel_closed = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living_room": 22.5, "pola": 21.6},
        zone_humidities={},
        valve_open={"living_room": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=0.2,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_ao = opt.decide(
        cfg,
        obs_all_closed,
        tel_closed,
        fc,
        {"living_room": False, "pola": False},
        {"living_room": 0.0, "pola": 0.0},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_ao.recommended_valves == {"living_room": False, "pola": False}
    assert dec_ao.required_water_temp_c is not None
    assert dec_ao.required_water_temp_c >= 25.5

    # 3) Verify conservative gain discounts (0.8 solar / 0.9 internal) via direct helper call
    req_zero_q = compute_required_water_temp(
        cfg,
        obs_all_closed,
        [2.0] * 8,
        [[0.0, 0.0]] * 8,
        [[0.0, 0.0]] * 8,
        [[22.0, 21.2]] * 8,
        [[22.6, 21.7]] * 8,
        [22.5, 21.6],
        final_valves={"living_room": False, "pola": False},
    )
    req_with_q = compute_required_water_temp(
        cfg,
        obs_all_closed,
        [2.0] * 8,
        [[300.0, 200.0]] * 8,
        [[200.0, 100.0]] * 8,
        [[22.0, 21.2]] * 8,
        [[22.6, 21.7]] * 8,
        [22.5, 21.6],
        final_valves={"living_room": False, "pola": False},
    )
    # Full undiscounted 300+200=500W / 200+100=300W would lower more; discounted retains higher return temp
    req_full_q = compute_required_water_temp(
        cfg,
        obs_all_closed,
        [2.0] * 8,
        [[300.0 / 0.8, 200.0 / 0.8]] * 8,
        [[200.0 / 0.9, 100.0 / 0.9]] * 8,
        [[22.0, 21.2]] * 8,
        [[22.6, 21.7]] * 8,
        [22.5, 21.6],
        final_valves={"living_room": False, "pola": False},
    )
    assert req_zero_q > req_with_q > req_full_q


def test_brine_trim_not_released_when_valves_close_or_too_soon_after_stop():
    cfg = _build_test_cfg()
    cfg.tuning.cycle_trim_enabled = True
    cfg.tuning.cycle_trim_hold_minutes = 45
    cfg.tuning.hp_write_cooldown_hours = 1.0
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 24, 9, 30, 39, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    fc = [ForecastStep(t0 + timedelta(hours=h), 1.0, 80.0, "cloudy") for h in range(1, 9)]

    # Compressor just stopped and previously calling zones closed (open_w 4.0 -> 0.0):
    # Closing valves MUST NOT release brine trim either 3s or 20 min after stop.
    obs_warm = CoupledThermalObserver(cfg, {"living": 22.6, "office": 22.0, "pola": 22.0})
    obs_warm.t_slab = [23.2, 22.6, 22.6]
    tel_closed = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.6, "office": 22.0, "pola": 22.0},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=1.0,
        hp_offset_k=-2.0,
        hp_target_temp=24.7,
    )
    for rest_s in (3.0, 1200.0):
        dec_hold = opt.decide(
            cfg,
            obs_warm,
            tel_closed,
            fc,
            {"living": False, "office": False, "pola": False},
            {"living": 0.0, "office": 0.0, "pola": 0.0},
            now_ts,
            season_mode="heating",
            hp_write_history=[now_ts - rest_s],
            cycle_trim_active=True,
            cycle_trim_offset_k=-2.0,
            comp_stopped_ts=now_ts - rest_s,
        )
        assert dec_hold.cycle_trim_active is True
        assert dec_hold.recommended_hp_offset_k is None

    # Open flow increases significantly (4.0 -> 8.0 = +4.0 >= 3.0), but < 300s rest: still held
    obs_open = CoupledThermalObserver(cfg, {"living": 21.4, "office": 21.8, "pola": 21.7})
    obs_open.t_slab = [21.6, 22.0, 21.9]
    tel_open = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.4, "office": 21.8, "pola": 21.7},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=1.0,
        hp_offset_k=-2.0,
        hp_target_temp=23.5,
    )
    dec_too_soon = opt.decide(
        cfg,
        obs_open,
        tel_open,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=[now_ts - 120.0],
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=now_ts - 120.0,
    )
    assert dec_too_soon.cycle_trim_active is True
    assert dec_too_soon.recommended_hp_offset_k is None

    # Even when open flow increases significantly (+4.0 >= 3.0) at 6 min post-stop,
    # brine trim holds until cycle_trim_hold_minutes (45 min) has elapsed
    dec_early_shift = opt.decide(
        cfg,
        obs_open,
        tel_open,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=[now_ts - 360.0],
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=now_ts - 360.0,
    )
    assert dec_early_shift.cycle_trim_active is True
    assert dec_early_shift.recommended_hp_offset_k is None

    # Once >= 45 min post-stop rest elapsed -> releases cleanly
    dec_rel = opt.decide(
        cfg,
        obs_open,
        tel_open,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        now_ts,
        season_mode="heating",
        hp_write_history=[now_ts - 2760.0],
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=now_ts - 2760.0,
    )
    assert dec_rel.cycle_trim_active is False
    assert dec_rel.recommended_hp_offset_k is not None


def test_night_setback_behaves_as_true_setpoint_not_deadband_expansion():
    zones = [
        ZoneConfig(
            id="living_room",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            night_setback_c=0.3,
        ),
        ZoneConfig(
            id="kuba",
            name="Kuba",
            temp_entity="sensor.t_kuba",
            valve_entities=["switch.v_kuba"],
            hydraulic_weight=3.0,
            c_slab_mj_k=13.44,
            c_air_mj_k=4.48,
            g_sa_wk=239.4,
            u_out_wk=17.8,
            target_heat_c=20.8,
            night_setback_c=0.7,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(
            deadband_c=0.15,
            switch_penalty=0.02,
            mid_cycle_close_penalty=0.15,
            min_active_flow_weight=2.5,
            min_flow_penalty=0.04,
            hp_suppress_offset_k=-1.5,
            hp_boost_offset_k=0.5,
        ),
    )
    opt = HydronicMPCOptimizer()
    t_morn = datetime(2026, 11, 24, 5, 53, tzinfo=timezone.utc)  # 06:53 CET (night phase)
    fc = [ForecastStep(t_morn + timedelta(hours=h), 4.0, 95.0, "cloudy") for h in range(1, 9)]

    # 1) At 06:53 CET (+4 C outdoor => cold_setback_scale=1.0) with Kuba slightly below 20.1 night floor:
    #    opens Kuba, keeps night upper bound at 20.25 (NOT 20.85), and avoids +0.5 K spike
    obs_open = CoupledThermalObserver(cfg, {"living_room": 22.6, "kuba": 19.7})
    obs_open.t_slab = [23.0, 20.6]  # operative(19.7, 20.6, alpha=0.72) == 19.95
    tel_open = TelemetrySnapshot(
        timestamp_utc=t_morn,
        zone_temps={"living_room": 22.6, "kuba": 19.7},
        zone_humidities={},
        valve_open={"living_room": False, "kuba": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.6,
        flow_out_temp=24.5,
        outdoor_temp=4.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        hp_offset_k=0.0,
        hp_target_temp=25.4,
    )
    dec_open = opt.decide(
        cfg,
        obs_open,
        tel_open,
        fc,
        {"living_room": False, "kuba": False},
        {"living_room": 0.0, "kuba": 0.0},
        t_morn.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
            adaptive_cold_setback=False,
    )
    assert dec_open.schedule_phase == "night"
    assert dec_open.recommended_valves["kuba"] is True
    assert abs(dec_open.effective_upper_target_c["kuba"] - 20.25) < 0.01
    assert dec_open.required_water_temp_c is not None
    assert dec_open.required_water_temp_c < 27.5
    assert dec_open.recommended_hp_offset_k is None or dec_open.recommended_hp_offset_k <= 0.0

    # 2) Once Kuba warms above night_target + deadband (t_op > 20.25) even mid-heating cycle:
    #    Kuba closes cleanly rather than continuing to heat toward 20.8 C
    obs_done = CoupledThermalObserver(cfg, {"living_room": 22.6, "kuba": 19.95})
    obs_done.t_slab = [23.0, 21.4]  # operative(19.95, 21.4, alpha=0.72) == 20.36 > 20.25
    tel_heating = TelemetrySnapshot(
        timestamp_utc=t_morn + timedelta(minutes=30),
        zone_temps={"living_room": 22.6, "kuba": 19.95},
        zone_humidities={},
        valve_open={"living_room": False, "kuba": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=31.0,
        flow_out_temp=26.5,
        outdoor_temp=0.2,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=1800.0,
    )
    dec_done = opt.decide(
        cfg,
        obs_done,
        tel_heating,
        fc,
        {"living_room": False, "kuba": True},
        {"living_room": 0.0, "kuba": 0.0},
        (t_morn + timedelta(minutes=30)).timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
            adaptive_cold_setback=False,
    )
    assert dec_done.recommended_valves["kuba"] is False


def test_brine_trim_persists_and_triggers_across_heating_dhw_heating():
    cfg = _build_test_cfg()
    cfg.tuning.cycle_trim_enabled = True
    obs = CoupledThermalObserver(cfg, {"living": 21.8, "office": 21.8, "pola": 21.6})
    obs.t_slab = [22.5, 22.3, 22.1]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 24, 14, 15, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]

    # 1) Second heating sub-cycle right after DHW: heating_cycle_age_s only 10 min,
    #    but continuous compressor_cycle_age_s is 90 min and brine dropped 3.0 K -> triggers -2.0 K
    tel_post_dhw_heat = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=32.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        heating_cycle_age_s=600.0,
        compressor_cycle_age_s=5400.0,
        brine_in_temp=3.5,
        cycle_fatigue_min=85.0,
    )
    dec_heat = opt.decide(
        cfg,
        obs,
        tel_post_dhw_heat,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_heat.cycle_trim_active is True
    assert dec_heat.recommended_hp_offset_k == -2.5

    # 2) While DHW is still running (compressor_on=True), brine trim holds/triggers and never starts rest release
    tel_during_dhw = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8, "office": 21.8, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="hot_water",
        hp_heat_output_w=10500.0,
        flow_in_temp=48.0,
        flow_out_temp=42.0,
        outdoor_temp=2.0,
        hp_offset_k=-2.0,
        heating_cycle_age_s=None,
        compressor_cycle_age_s=5400.0,
        brine_in_temp=3.5,
        cycle_fatigue_min=65.0,
    )
    dec_dhw = opt.decide(
        cfg,
        obs,
        tel_during_dhw,
        fc,
        {"living": True, "office": False, "pola": False},
        {"living": 0.0, "office": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
        comp_stopped_ts=t0.timestamp() - 4000.0,
    )
    assert dec_dhw.cycle_trim_active is True
    assert dec_dhw.recommended_hp_offset_k is None


def test_power_sensor_burst_vs_sustained_internal_gain_decay():
    cfg = _build_schedule_cfg()
    cfg.tuning.evening_start_hour = 16.5
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 24, 14, 0, tzinfo=timezone.utc)  # 15:00 CET (afternoon ramp)
    obs = CoupledThermalObserver(cfg, {"living": 21.9, "bedroom": 19.8, "pola": 21.5})
    obs.t_slab = [23.0, 20.0, 21.8]  # t_op living = 22.21 C (< 22.6 evening target)
    fc = [ForecastStep(t0 + timedelta(hours=h), 1.8, 95.0, "cloudy") for h in range(1, 9)]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.9, "bedroom": 19.8, "pola": 21.5},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=31.0,
        flow_out_temp=26.5,
        outdoor_temp=1.8,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=7200.0,
    )

    # 1) 3579 W oven preheat burst (600 W sustained + 2979 W fast 15-min burst):
    #    must NOT cause phantom +0.5C peak spike or close Living Room during ramp
    dec_burst = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "bedroom": False, "pola": False},
        {"living": 0.0, "bedroom": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        q_int_now={"living": 3579.0},
        q_int_burst_now={"living": 2979.0},
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_burst.predicted_6h_peak_c["living"] < 22.85
    assert dec_burst.recommended_valves["living"] is True

    # 2) Same 3579 W treated as sustained state_step load (fireplace, burst=0):
    #    decays slowly (tau=2h), predicts higher peak and closes Living Room
    dec_sust = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "bedroom": False, "pola": False},
        {"living": 0.0, "bedroom": 0.0, "pola": 0.0},
        t0.timestamp(),
        season_mode="heating",
        q_int_now={"living": 3579.0},
        q_int_burst_now=None,
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_sust.predicted_6h_peak_c["living"] > dec_burst.predicted_6h_peak_c["living"] + 0.25
    assert dec_sust.recommended_valves["living"] is False

    # 3) Persistent 300 W PC load has zero burst and keeps full 2h decay
    _, _, q_int_h_pc, _, _, _ = opt._build_horizon_inputs(
        cfg, obs, tel, fc, {"pola": 300.0}, q_int_burst_now={"pola": 0.0}
    )
    # At step k=1 (midpoint 45 min = 2700s): 300 * exp(-2700/7200) ~= 206 W
    assert q_int_h_pc[1][2] > 195.0


def test_cold_weather_setback_scaling_and_synchronized_ramp_lead():
    zones = [
        ZoneConfig(
            id="living_room",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            night_setback_c=0.3,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.04,
            c_air_mj_k=1.68,
            g_sa_wk=84.0,
            u_out_wk=7.8,
            target_heat_c=22.4,
            night_setback_c=0.4,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=21.7,
            night_setback_c=0.5,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        windows=[WindowConfig("w_pola", "pola", "Pola S", 200, 300, azimuth_deg=180, tilt_deg=90)],
        tuning=TuningConfig(
            evening_start_hour=16.5,
            cycle_trim_enabled=True,
            deadband_c=0.15,
            switch_penalty=0.02,
            min_active_flow_weight=2.5,
            min_flow_penalty=0.04,
            pv_installed_kwp=0.0,
        ),
    )
    opt = HydronicMPCOptimizer()
    t_night = datetime(2026, 11, 24, 0, 0, tzinfo=timezone.utc)  # 01:00 CET

    def _eff_low(t_out: float, cloud: float = 95.0, sunny_cond: str = "cloudy"):
        obs = CoupledThermalObserver(cfg, {"living_room": 22.0, "office": 21.8, "pola": 21.0})
        obs.t_slab = [22.1, 21.9, 21.1]
        tel = TelemetrySnapshot(
            timestamp_utc=t_night,
            zone_temps={"living_room": 22.0, "office": 21.8, "pola": 21.0},
            zone_humidities={},
            valve_open={"living_room": False, "office": False, "pola": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=24.0,
            flow_out_temp=23.5,
            outdoor_temp=t_out,
            cloud_coverage_pct=cloud,
            weather_condition=sunny_cond,
        )
        fc = [ForecastStep(t_night + timedelta(hours=h), t_out, cloud, sunny_cond) for h in range(1, 9)]
        return opt.decide(
            cfg,
            obs,
            tel,
            fc,
            {"living_room": False, "office": False, "pola": False},
            {"living_room": 0.0, "office": 0.0, "pola": 0.0},
            t_night.timestamp(),
            season_mode="heating",
            schedule_enabled=True,
            local_tz_name="Europe/Warsaw",
        )

    # 1) Cold-weather setback scaling (cloudy): 100% at >= +3 C, 80.5% at 0 C, 35% at <= -7 C
    dec_mild = _eff_low(6.0)
    dec_mid = _eff_low(0.0)
    dec_arctic = _eff_low(-10.0)
    assert abs(dec_mild.effective_lower_target_c["pola"] - (21.7 - 0.5)) < 0.02
    assert abs(dec_mid.effective_lower_target_c["pola"] - (21.7 - 0.5 * 0.805)) < 0.03
    assert abs(dec_arctic.effective_lower_target_c["pola"] - (21.7 - 0.5 * 0.35)) < 0.02

    # Morning solar forgiveness restores full setback headroom even in sub-zero weather
    t_pre_dawn = datetime(2026, 6, 21, 1, 0, tzinfo=timezone.utc)  # 03:00 CEST before bright 06:00-09:00 sun
    obs_sun = CoupledThermalObserver(cfg, {"living_room": 22.0, "office": 21.8, "pola": 21.0})
    obs_sun.t_slab = [22.1, 21.9, 21.1]
    tel_sun = TelemetrySnapshot(
        timestamp_utc=t_pre_dawn,
        zone_temps={"living_room": 22.0, "office": 21.8, "pola": 21.0},
        zone_humidities={},
        valve_open={"living_room": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-5.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    fc_sun = [ForecastStep(t_pre_dawn + timedelta(hours=h), -5.0, 0.0, "sunny") for h in range(1, 9)]
    dec_sun = opt.decide(
        cfg,
        obs_sun,
        tel_sun,
        fc_sun,
        {"living_room": False, "office": False, "pola": False},
        {},
        t_pre_dawn.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_sun.effective_lower_target_c["pola"] < dec_mid.effective_lower_target_c["pola"] - 0.15

    # 2) Synchronized physics ramp lead > 3.5h in cold weather with brine trim enabled:
    #    At 12:30 CET (4.0h before 16:30), cold Living (21.9 C) triggers > 3.5h sync_ramp_h,
    #    synchronizing both Living and smaller Pola/Office to ramp up cleanly together.
    t_aft = datetime(2026, 11, 24, 11, 30, tzinfo=timezone.utc)  # 12:30 CET (4.0h before 16:30)
    obs_ramp = CoupledThermalObserver(cfg, {"living_room": 21.85, "office": 22.15, "pola": 21.45})
    obs_ramp.t_slab = [22.0, 22.2, 21.5]
    tel_ramp = TelemetrySnapshot(
        timestamp_utc=t_aft,
        zone_temps={"living_room": 21.85, "office": 22.15, "pola": 21.45},
        zone_humidities={},
        valve_open={"living_room": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-1.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    fc_ramp = [ForecastStep(t_aft + timedelta(hours=h), -1.0, 95.0, "cloudy") for h in range(1, 9)]
    dec_ramp = opt.decide(
        cfg,
        obs_ramp,
        tel_ramp,
        fc_ramp,
        {"living_room": False, "office": False, "pola": False},
        {"living_room": 0.0, "office": 0.0, "pola": 0.0},
        t_aft.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_ramp.recommended_valves["living_room"] is True
    assert dec_ramp.recommended_valves["pola"] is True


def test_post_dhw_alignment_bonus_window_decay_and_guards():
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 24, 17, 0, tzinfo=timezone.utc)  # 18:00 CET (evening, >5h to 23:30)
    fc = [ForecastStep(t0 + timedelta(hours=h), 12.0, 90.0, "cloudy") for h in range(1, 9)]

    def _run(
        *,
        enabled: bool,
        sec_since_dhw: float | None,
        liv_t: float = 21.98,
        office_t: float = 21.8,
        pola_t: float = 21.8,
        comp_on: bool = False,
        hp_status: str = "no_request",
        when_utc: datetime = t0,
        night_sb: float = 0.0,
        cloud_pct: float = 90.0,
        cond: str = "cloudy",
    ):
        cfg = _build_test_cfg()
        cfg.zones[0].night_setback_c = night_sb
        cfg.tuning.post_dhw_bonus_enabled = enabled
        obs = CoupledThermalObserver(cfg, {"living": liv_t, "office": office_t, "pola": pola_t})
        obs.t_slab = [liv_t, office_t, pola_t]
        fc_local = [ForecastStep(when_utc + timedelta(hours=h), 12.0, cloud_pct, cond) for h in range(1, 9)]
        tel = TelemetrySnapshot(
            timestamp_utc=when_utc,
            zone_temps={"living": liv_t, "office": office_t, "pola": pola_t},
            zone_humidities={},
            valve_open={"living": False, "office": False, "pola": False},
            compressor_on=comp_on,
            hp_status=hp_status,
            hp_heat_output_w=9000.0 if comp_on else 0.0,
            flow_in_temp=24.0,
            flow_out_temp=23.5,
            outdoor_temp=12.0,
            cloud_coverage_pct=cloud_pct,
            weather_condition=cond,
            seconds_since_dhw_end=sec_since_dhw,
        )
        return opt.decide(
            cfg,
            obs,
            tel,
            fc_local,
            {"living": False, "office": False, "pola": False},
            {},
            when_utc.timestamp(),
            season_mode="heating",
            schedule_enabled=True,
            local_tz_name="Europe/Warsaw",
        )

    # 1) Disabled by default -> borderline Living stays closed
    dec_disabled = _run(enabled=False, sec_since_dhw=720.0, liv_t=21.98)
    assert dec_disabled.post_dhw_bonus_active is False
    assert dec_disabled.recommended_valves["living"] is False

    # 2) At 5 min (< 10 min delay): brine still recovering -> bonus inactive, stays closed
    dec_too_soon = _run(enabled=True, sec_since_dhw=300.0, liv_t=21.98)
    assert dec_too_soon.post_dhw_bonus_active is False
    assert dec_too_soon.recommended_valves["living"] is False

    # 3) At 12 min (early in [10, 40] min window): gently opens borderline Living
    dec_early = _run(enabled=True, sec_since_dhw=720.0, liv_t=22.00)
    assert dec_early.post_dhw_bonus_active is True
    assert dec_early.recommended_valves["living"] is True

    # 4) Linear decay at 38 min (near 40 min end): bonus active but too gentle to tip 22.00
    dec_late_decay = _run(enabled=True, sec_since_dhw=2280.0, liv_t=22.00)
    assert dec_late_decay.post_dhw_bonus_active is True
    assert dec_late_decay.recommended_valves["living"] is False

    # 5) At 45 min (> 40 min end): expired -> inactive, stays closed
    dec_expired = _run(enabled=True, sec_since_dhw=2700.0, liv_t=21.98)
    assert dec_expired.post_dhw_bonus_active is False
    assert dec_expired.recommended_valves["living"] is False

    # 6) Warm zone (22.05 > low + 0.15) stays closed even at 12 min
    dec_warm = _run(enabled=True, sec_since_dhw=720.0, liv_t=22.05)
    assert dec_warm.post_dhw_bonus_active is True
    assert dec_warm.recommended_valves["living"] is False

    # 7) High daytime solar peak (peaks > high_h) blocks bonus opening
    t_sunny = datetime(2026, 3, 20, 10, 30, tzinfo=timezone.utc)
    dec_solar = _run(
        enabled=True,
        sec_since_dhw=720.0,
        liv_t=22.00,
        when_utc=t_sunny,
        night_sb=0.0,
        cloud_pct=0.0,
        cond="sunny",
    )
    assert dec_solar.recommended_valves["living"] is False

    # 8) Solo small zone below min_active_flow_weight (office=1.0 < 4.5) does not solo-open
    dec_small = _run(
        enabled=True,
        sec_since_dhw=720.0,
        liv_t=22.30,
        office_t=21.48,
        pola_t=21.90,
    )
    assert dec_small.post_dhw_bonus_active is True
    assert dec_small.recommended_valves["office"] is False

    # 9) Within 1h of night setback (22:45 CET, hrs_to_night=0.75 <= 1.0): setback zone stays closed
    t_pre_night = datetime(2026, 11, 24, 21, 45, tzinfo=timezone.utc)
    dec_pre_night = _run(
        enabled=True,
        sec_since_dhw=720.0,
        liv_t=21.98,
        when_utc=t_pre_night,
        night_sb=0.5,
    )
    assert dec_pre_night.recommended_valves["living"] is False

    # 10) Already running heating or DHW disables bonus flag
    dec_heating = _run(
        enabled=True,
        sec_since_dhw=720.0,
        liv_t=21.98,
        comp_on=True,
        hp_status="heating",
    )
    assert dec_heating.post_dhw_bonus_active is False


def test_luxtronik_no_suppress_when_all_closed_and_step_hysteresis():
    cfg = _build_test_cfg()
    cfg.tuning.hp_suppress_offset_k = -1.5
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 24, 18, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    peaks = [22.0, 21.5, 21.5]

    # 1) All controlled zones closed (open_w == 0.0): never suppress below 0.0
    tel_closed = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.4, "office": 22.4, "pola": 22.4},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_temp=27.5,
    )
    res_closed = compute_hp_offset_control(
        cfg,
        tel_closed,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=24.8,
        demand_open_w=0.0,
    )
    assert res_closed.recommended_offset_k is None

    # If currently suppressed while all controlled zones are closed, restores to 0.0 after cooldown
    tel_closed_restore = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.4, "office": 22.4, "pola": 22.4},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-1.5,
        hp_target_temp=26.0,
    )
    res_restore = compute_hp_offset_control(
        cfg,
        tel_closed_restore,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=24.8,
        demand_open_w=0.0,
    )
    assert res_restore.recommended_offset_k == 0.0

    # 2) Step-boundary hysteresis when open_w > 0.0:
    # At cur_offset=0.0, raw_offset=-0.30 K (past -0.25 rounding edge, < 0.45 hysteresis) -> hold 0.0
    tel_edge = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.85, "office": 22.0, "pola": 22.0},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_temp=26.0,
    )
    res_edge_hold = compute_hp_offset_control(
        cfg,
        tel_edge,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=25.70,
        demand_open_w=8.0,
    )
    assert res_edge_hold.recommended_offset_k is None

    # Once raw_offset reaches -0.50 K (>= 0.45), steps cleanly to -0.5 K
    res_step = compute_hp_offset_control(
        cfg,
        tel_edge,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=25.50,
        demand_open_w=8.0,
    )
    assert res_step.recommended_offset_k == -0.5

    # Once at -0.5 K, a small wobble to raw_offset=-0.20 K (delta=0.30 < 0.45) holds -0.5 K
    tel_hold = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.85, "office": 22.0, "pola": 22.0},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-0.5,
        hp_target_temp=25.5,
    )
    res_wobble_hold = compute_hp_offset_control(
        cfg,
        tel_hold,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=25.80,
        demand_open_w=8.0,
    )
    assert res_wobble_hold.recommended_offset_k is None


def test_night_predictive_shutoff_and_daytime_deferral_upper_cap():
    cfg = _build_schedule_cfg()
    opt = HydronicMPCOptimizer()

    # 1) Night heating: Pola has night_target = 21.8 - 0.8 = 21.0 C (deadband 0.15 -> upper 21.15 C).
    #    At cur_op ~ 21.16 C (at night_upper with warm slab), allow_night_close lets Pola close
    #    instead of charging further and coasting +0.3 C above night target.
    t_night = datetime(2026, 11, 25, 5, 0, tzinfo=timezone.utc)  # 06:00 CET (night)
    obs = CoupledThermalObserver(cfg, {"living": 21.2, "bedroom": 19.6, "pola": 21.12})
    obs.t_slab = [21.3, 19.65, 21.27]
    fc_night = [ForecastStep(t_night + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_night = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living": 21.2, "bedroom": 19.6, "pola": 21.12},
        zone_humidities={},
        valve_open={"living": False, "bedroom": True, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=600.0,
    )
    dec_night = opt.decide(
        cfg,
        obs,
        tel_night,
        fc_night,
        {"living": False, "bedroom": True, "pola": True},
        {"living": 0.0, "bedroom": 0.0, "pola": 0.0},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
            adaptive_cold_setback=False,
    )
    assert dec_night.recommended_valves["pola"] is False

    # 2) Cloudy daytime deferral (09:30 CET, hrs_to_ev=8.0 > sync_ramp_h):
    #    effective_upper_target_c stays capped at night_target + deadband (21.15 C), not 21.95 C.
    t_day = datetime(2026, 11, 25, 8, 30, tzinfo=timezone.utc)  # 09:30 CET
    cfg.tuning.pv_installed_kwp = 0.0
    fc_day = [ForecastStep(t_day + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]
    obs_day = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 19.9, "pola": 21.06})
    obs_day.t_slab = [22.1, 20.0, 21.15]
    tel_day = TelemetrySnapshot(
        timestamp_utc=t_day,
        zone_temps={"living": 22.0, "bedroom": 19.9, "pola": 21.06},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_day = opt.decide(
        cfg,
        obs_day,
        tel_day,
        fc_day,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_day.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        adaptive_cold_setback=False,
    )
    assert dec_day.effective_upper_target_c["pola"] <= 21.20


def test_synchronized_ramp_co_opens_cold_zones_and_allows_mid_cycle_join():
    cfg = _build_schedule_cfg()
    cfg.tuning.evening_start_hour = 16.5
    cfg.tuning.pv_installed_kwp = 0.0
    opt = HydronicMPCOptimizer()

    # 10:30 CET (6.0h before 16:30): Living is cold enough to trigger 6.0h sync_ramp_h.
    # Pola is at 21.66 C (above deadband floor 21.65 C, below day target 21.8 C).
    # 1) At cycle start (idle): both Living and Pola co-open together on tick 0.
    t_ramp = datetime(2026, 11, 25, 9, 30, tzinfo=timezone.utc)  # 10:30 CET
    obs_border = CoupledThermalObserver(cfg, {"living": 21.1, "bedroom": 19.9, "pola": 21.66})
    obs_border.t_slab = [21.15, 20.0, 21.67]
    fc = [ForecastStep(t_ramp + timedelta(hours=h), -3.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_idle = TelemetrySnapshot(
        timestamp_utc=t_ramp,
        zone_temps={"living": 21.1, "bedroom": 19.9, "pola": 21.66},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-3.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_sync = opt.decide(
        cfg,
        obs_border,
        tel_idle,
        fc,
        {"living": False, "bedroom": False, "pola": False},
        {},
        t_ramp.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_sync.recommended_valves["living"] is True
    assert dec_sync.recommended_valves["pola"] is True

    # 2) Within the 5-min startup grace period (240s < 300s): Pola (21.62 C) still co-opens.
    obs_shallow = CoupledThermalObserver(cfg, {"living": 21.1, "bedroom": 19.9, "pola": 21.62})
    obs_shallow.t_slab = [21.15, 20.0, 21.63]
    tel_grace = TelemetrySnapshot(
        timestamp_utc=t_ramp,
        zone_temps={"living": 21.1, "bedroom": 19.9, "pola": 21.62},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9500.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=-3.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=240.0,
    )
    dec_grace = opt.decide(
        cfg,
        obs_shallow,
        tel_grace,
        fc,
        {"living": True, "bedroom": False, "pola": False},
        {"living": t_ramp.timestamp() - 240.0},
        t_ramp.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_grace.recommended_valves["pola"] is True

    # 3) Mature cycle (35 min = 2100s >= 300s): exact same shallow dip (21.62 C)
    #    is blocked from barging in mid-cycle and plunging flow temperature.
    tel_shallow_mid = TelemetrySnapshot(
        timestamp_utc=t_ramp,
        zone_temps={"living": 21.1, "bedroom": 19.9, "pola": 21.62},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9500.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=-3.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=2100.0,
    )
    dec_shallow_mid = opt.decide(
        cfg,
        obs_shallow,
        tel_shallow_mid,
        fc,
        {"living": True, "bedroom": False, "pola": False},
        {"living": t_ramp.timestamp() - 2100.0},
        t_ramp.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_shallow_mid.recommended_valves["pola"] is False

    # 4) Mature cycle (35 min): a genuinely cold zone (21.25 C, >= 0.40 C below deadband)
    #    still joins mid-cycle so it does not starve.
    obs_cold = CoupledThermalObserver(cfg, {"living": 21.1, "bedroom": 19.9, "pola": 21.25})
    obs_cold.t_slab = [21.15, 20.0, 21.30]
    tel_cold_mid = TelemetrySnapshot(
        timestamp_utc=t_ramp,
        zone_temps={"living": 21.1, "bedroom": 19.9, "pola": 21.25},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9500.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=-3.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=2100.0,
    )
    dec_cold_mid = opt.decide(
        cfg,
        obs_cold,
        tel_cold_mid,
        fc,
        {"living": True, "bedroom": False, "pola": False},
        {"living": t_ramp.timestamp() - 2100.0},
        t_ramp.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_cold_mid.recommended_valves["pola"] is True


def test_cold_keep_open_skips_warm_closed_zone_and_evening_co_opens_small_zone():
    cfg = _build_test_cfg()
    opt = HydronicMPCOptimizer()
    t_ev = datetime(2026, 11, 25, 17, 20, tzinfo=timezone.utc)  # 18:20 CET (evening)
    fc = [ForecastStep(t_ev + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]

    # 1) A closed zone already above target_heat_c (Living at 22.12 vs 22.0 target,
    #    within +0.20 C) must NOT be opened by cold_keep_open_bonus.
    obs_warm = CoupledThermalObserver(cfg, {"living": 22.12, "office": 21.8, "pola": 21.8})
    obs_warm.t_slab = [22.25, 21.85, 21.85]
    tel_warm = TelemetrySnapshot(
        timestamp_utc=t_ev,
        zone_temps={"living": 22.12, "office": 21.8, "pola": 21.8},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_warm = opt.decide(
        cfg,
        obs_warm,
        tel_warm,
        fc,
        {"living": False, "office": False, "pola": False},
        {},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_warm.recommended_valves["living"] is False

    # 2) When Living calls genuinely in evening (21.65 < low_h 21.85), small Office
    #    inside its deadband (21.42 in [21.35, 21.65], < 21.5 target) co-opens with Living!
    obs_co = CoupledThermalObserver(cfg, {"living": 21.65, "office": 21.42, "pola": 21.8})
    obs_co.t_slab = [21.70, 21.44, 21.85]
    tel_co = TelemetrySnapshot(
        timestamp_utc=t_ev,
        zone_temps={"living": 21.65, "office": 21.42, "pola": 21.8},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
    )
    fc_mild = [ForecastStep(t_ev + timedelta(hours=h), 10.0, 90.0, "cloudy") for h in range(1, 9)]
    dec_co = opt.decide(
        cfg,
        obs_co,
        tel_co,
        fc_mild,
        {"living": False, "office": False, "pola": False},
        {},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_co.recommended_valves["living"] is True
    assert dec_co.recommended_valves["office"] is True


def test_zone_decision_reasons_and_coast_6h_peak():
    cfg = _build_test_cfg()
    cfg.tuning.min_flow_penalty = 0.20
    opt = HydronicMPCOptimizer()
    t_ev = datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc)
    fc_mild = [ForecastStep(t_ev + timedelta(hours=h), 10.0, 90.0, "cloudy") for h in range(1, 9)]

    # 1) Small solo Office cold (21.20 < 21.35) while Living (warm) & Pola are closed -> min_flow_blocked
    obs_mf = CoupledThermalObserver(cfg, {"living": 22.30, "office": 21.20, "pola": 21.9})
    obs_mf.t_slab = [22.35, 21.22, 21.95]
    tel_mf = TelemetrySnapshot(
        timestamp_utc=t_ev,
        zone_temps={"living": 22.30, "office": 21.20, "pola": 21.9},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
    )
    dec_mf = opt.decide(
        cfg,
        obs_mf,
        tel_mf,
        fc_mild,
        {"living": False, "office": False, "pola": False},
        {},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_mf.recommended_valves["office"] is False
    assert dec_mf.zone_reasons["office"] == "min_flow_blocked"

    # 1b) Zone comfortably inside band with mild weather -> at_target
    obs_at = CoupledThermalObserver(cfg, {"living": 22.02, "office": 21.55, "pola": 21.55})
    obs_at.t_slab = [22.05, 21.58, 21.58]
    fc_15 = [ForecastStep(t_ev + timedelta(hours=h), 15.0, 90.0, "cloudy") for h in range(1, 9)]
    tel_at = TelemetrySnapshot(
        timestamp_utc=t_ev,
        zone_temps={"living": 22.02, "office": 21.55, "pola": 21.55},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=15.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
    )
    dec_at = opt.decide(
        cfg,
        obs_at,
        tel_at,
        fc_15,
        {"living": False, "office": False, "pola": False},
        {},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_at.recommended_valves["living"] is False
    assert dec_at.zone_reasons["living"] == "at_target"

    # 2) Living genuinely cold -> heating_demand, and coast_6h_peak_c stays <= predicted_6h_peak_c
    obs_heat = CoupledThermalObserver(cfg, {"living": 21.50, "office": 21.85, "pola": 21.85})
    obs_heat.t_slab = [21.55, 21.90, 21.90]
    tel_heat = TelemetrySnapshot(
        timestamp_utc=t_ev,
        zone_temps={"living": 21.50, "office": 21.85, "pola": 21.85},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
    )
    dec_heat = opt.decide(
        cfg,
        obs_heat,
        tel_heat,
        fc_mild,
        {"living": False, "office": False, "pola": False},
        {},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_heat.recommended_valves["living"] is True
    assert dec_heat.zone_reasons["living"] == "heating_demand"
    assert dec_heat.coast_6h_peak_c["living"] <= dec_heat.predicted_6h_peak_c["living"]

    # 3) Sunny solar overheat guard on Living -> overheat_guard
    t_sun = datetime(2026, 3, 20, 10, 0, tzinfo=timezone.utc)
    obs_sun = CoupledThermalObserver(cfg, {"living": 22.10, "office": 21.85, "pola": 21.85})
    obs_sun.t_slab = [22.40, 21.90, 21.90]
    fc_sun = [ForecastStep(t_sun + timedelta(hours=h), 8.0, 0.0, "sunny") for h in range(1, 9)]
    tel_sun = TelemetrySnapshot(
        timestamp_utc=t_sun,
        zone_temps={"living": 22.10, "office": 21.85, "pola": 21.85},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=8.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    dec_sun = opt.decide(
        cfg,
        obs_sun,
        tel_sun,
        fc_sun,
        {"living": False, "office": False, "pola": False},
        {},
        t_sun.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_sun.recommended_valves["living"] is False
    assert dec_sun.zone_reasons["living"] == "overheat_guard"

    # 4) Mature cycle blocking shallow dip -> mid_cycle_open_blocked
    cfg_sb = _build_schedule_cfg()
    cfg_sb.tuning.evening_start_hour = 16.5
    cfg_sb.tuning.pv_installed_kwp = 0.0
    t_ramp = datetime(2026, 11, 25, 9, 30, tzinfo=timezone.utc)
    obs_mid = CoupledThermalObserver(cfg_sb, {"living": 21.1, "bedroom": 19.9, "pola": 21.62})
    obs_mid.t_slab = [21.15, 20.0, 21.63]
    fc_cold = [ForecastStep(t_ramp + timedelta(hours=h), -3.0, 95.0, "cloudy") for h in range(1, 9)]
    tel_mid = TelemetrySnapshot(
        timestamp_utc=t_ramp,
        zone_temps={"living": 21.1, "bedroom": 19.9, "pola": 21.62},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9500.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=-3.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=2100.0,
    )
    dec_mid = opt.decide(
        cfg_sb,
        obs_mid,
        tel_mid,
        fc_cold,
        {"living": True, "bedroom": False, "pola": False},
        {"living": t_ramp.timestamp() - 2100.0},
        t_ramp.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_mid.recommended_valves["pola"] is False
    assert dec_mid.zone_reasons["pola"] == "mid_cycle_open_blocked"

    # 5) Symmetric dwell reasons: dwell_hold_closed and dwell_hold_open
    dec_dwell_closed = opt.decide(
        cfg,
        obs_heat,
        tel_heat,
        fc_mild,
        {"living": False, "office": False, "pola": False},
        {"living": t_ev.timestamp() - 300.0},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_dwell_closed.recommended_valves["living"] is False
    assert dec_dwell_closed.zone_reasons["living"] == "dwell_hold_closed"

    dec_dwell_open = opt.decide(
        cfg,
        obs_at,
        tel_at,
        fc_15,
        {"living": True, "office": False, "pola": False},
        {"living": t_ev.timestamp() - 300.0},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec_dwell_open.recommended_valves["living"] is True
    assert dec_dwell_open.zone_reasons["living"] == "dwell_hold_open"


def test_luxtronik_nudge_ignores_unavailable_offset_and_target_temp():
    cfg = _build_test_cfg()
    cfg.tuning.cycle_trim_enabled = True
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 25, 22, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    peaks = [22.8, 22.8, 22.8]

    # 1) Unavailable hp_offset_k preserves brine trim state and emits no writes
    tel_no_off = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.5, "office": 22.5, "pola": 22.5},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=2.0,
        hp_offset_k=None,
        hp_target_temp=27.0,
    )
    res = compute_hp_offset_control(
        cfg,
        tel_no_off,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=24.5,
        demand_open_w=8.0,
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
    )
    assert res.recommended_offset_k is None
    assert res.cycle_trim_active is True
    assert res.cycle_trim_offset_k == -2.0

    # 2) Unavailable configured hp_target_temp must NOT fall back to legacy surplus/deficit writes
    tel_no_target = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.8, "office": 22.8, "pola": 22.8},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_temp=None,
        hp_target_temp_unavailable=True,
    )
    res2 = compute_hp_offset_control(
        cfg,
        tel_no_target,
        peaks,
        [21.85, 21.85, 21.85],
        [22.15, 22.15, 22.15],
        now_ts,
        [],
        required_water_temp_c=24.5,
        demand_open_w=8.0,
    )
    assert res2.recommended_offset_k is None
    assert res2.cycle_trim_active is False
    assert res2.cycle_trim_offset_k is None


def test_min_flow_blocked_not_reported_when_another_zone_open():
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.0,
            c_air_mj_k=11.5,
            g_sa_wk=750.0,
            u_out_wk=31.0,
            target_heat_c=22.6,
            night_setback_c=0.3,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.5,
            c_air_mj_k=5.2,
            g_sa_wk=287.0,
            u_out_wk=19.8,
            target_heat_c=21.8,
            night_setback_c=0.4,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.0,
            c_air_mj_k=1.7,
            g_sa_wk=84.0,
            u_out_wk=7.8,
            target_heat_c=22.5,
            night_setback_c=0.4,
        ),
    ]
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=zones,
        tuning=TuningConfig(
            min_active_flow_weight=4.5,
            min_flow_penalty=0.20,
            switch_penalty=0.02,
            deadband_c=0.20,
            solar_morning_forgiveness_c=0.0,
            envelope_radiant_coeff=0.0,
        ),
    )
    opt = HydronicMPCOptimizer()
    # 08:08 Europe/Warsaw -> night phase (morning_end_hour=9.0)
    t_night = datetime(2026, 11, 26, 7, 8, tzinfo=timezone.utc)
    fc = [ForecastStep(t_night + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]

    # Pola (weight 2.4 < 4.5) is already open; Office is slightly below low_h (~22.10)
    # while its warm slab pushes coast_6h_peak_c >= low_h (<= high_h 22.30), keeping Office closed
    # with reason coast_to_target (never min_flow_blocked or night_coast_down).
    cfg.tuning.min_flow_penalty = 0.04
    obs = CoupledThermalObserver(cfg, {"living": 22.8, "pola": 21.15, "office": 21.30})
    obs.t_slab = [23.0, 21.20, 24.05]
    tel = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps={"living": 22.8, "pola": 21.15, "office": 21.30},
        zone_humidities={},
        valve_open={"living": False, "pola": True, "office": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "pola": True, "office": False},
        {"living": t_night.timestamp() - 3600, "pola": t_night.timestamp() - 600, "office": t_night.timestamp() - 3600},
        t_night.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
            adaptive_cold_setback=False,
    )
    assert dec.recommended_valves["pola"] is True
    assert dec.recommended_valves["office"] is False
    assert dec.zone_reasons["office"] != "min_flow_blocked"
    assert dec.zone_reasons["office"] == "coast_to_target"


def test_mid_cycle_close_penalty_released_above_upper_target():
    cfg = _build_test_cfg()
    cfg.tuning.deadband_c = 0.15
    cfg.tuning.mid_cycle_close_penalty = 0.25
    cfg.tuning.hard_overheat_c = 0.8
    cfg.tuning.switch_penalty = 0.02
    opt = HydronicMPCOptimizer()
    t_now = datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t_now + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]
    old_change = {
        "living": t_now.timestamp() - 3600,
        "office": t_now.timestamp() - 3600,
        "pola": t_now.timestamp() - 3600,
    }

    # Case A: Pola is above upper deadband (op > 21.65) though well below comfort + hard_overheat_c (22.3)
    # -> mid_cycle_close_penalty releases while Living keeps total flow above min_active_flow_weight.
    obs_over = CoupledThermalObserver(cfg, {"living": 21.2, "office": 21.5, "pola": 21.75})
    obs_over.t_slab = [21.3, 21.5, 22.35]  # pola op = 21.93 > 21.65
    tel_over = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 21.2, "office": 21.5, "pola": 21.75},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=1800.0,
    )
    dec_over = opt.decide(
        cfg,
        obs_over,
        tel_over,
        fc,
        {"living": True, "office": False, "pola": True},
        old_change,
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec_over.recommended_valves["living"] is True
    assert dec_over.recommended_valves["pola"] is False
    assert dec_over.zone_reasons["pola"] != "mid_cycle_open_blocked"
    assert dec_over.zone_reasons["pola"] == "overheat_guard"

    # Case A2: Pola just above Comfort (21.50 <= op < 21.65) with warm slab & active heating -> closes cleanly before hitting high_h
    fc_mild = [ForecastStep(t_now + timedelta(hours=h), 9.0, 95.0, "cloudy") for h in range(1, 9)]
    obs_comfort = CoupledThermalObserver(cfg, {"living": 21.2, "office": 21.5, "pola": 21.40})
    obs_comfort.t_slab = [21.3, 21.5, 22.20]  # pola op = 0.7*21.40 + 0.3*22.20 = 21.640 in [21.50, 21.65)
    tel_comfort = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 21.2, "office": 21.5, "pola": 21.40},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=31.0,
        flow_out_temp=26.5,
        outdoor_temp=9.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=1800.0,
    )
    dec_comfort = opt.decide(
        cfg,
        obs_comfort,
        tel_comfort,
        fc_mild,
        {"living": True, "office": False, "pola": True},
        old_change,
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec_comfort.recommended_valves["living"] is True
    assert dec_comfort.recommended_valves["pola"] is False

    # Case B: Pola is below Comfort (op < 21.50) -> mid_cycle_close_penalty still holds it open.
    obs_in = CoupledThermalObserver(cfg, {"living": 21.2, "office": 21.5, "pola": 21.38})
    obs_in.t_slab = [21.3, 21.5, 21.45]  # pola op = 21.401 < 21.50
    tel_in = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 21.2, "office": 21.5, "pola": 21.38},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=1800.0,
    )
    dec_in = opt.decide(
        cfg,
        obs_in,
        tel_in,
        fc,
        {"living": True, "office": False, "pola": True},
        old_change,
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec_in.recommended_valves["living"] is True
    assert dec_in.recommended_valves["pola"] is True


def test_mid_cycle_hold_reason_omitted_when_penalty_zero():
    cfg = _build_test_cfg()
    cfg.tuning.deadband_c = 0.15
    cfg.tuning.mid_cycle_close_penalty = 0.0
    cfg.tuning.cold_keep_open_bonus = 0.22
    opt = HydronicMPCOptimizer()
    t_now = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t_now + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]
    old_change = {z.id: t_now.timestamp() - 3600 for z in cfg.zones}

    obs = CoupledThermalObserver(cfg, {"living": 21.1, "office": 21.5, "pola": 21.40})
    obs.t_slab = [21.2, 21.5, 21.45]
    tel = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 21.1, "office": 21.5, "pola": 21.40},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=1800.0,
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "office": False, "pola": True},
        old_change,
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec.recommended_valves["pola"] is True
    assert dec.zone_reasons["pola"] != "mid_cycle_hold"


def test_high_excess_slab_charge_tightens_upper_bound_and_blocks_flow_buddy_draft():
    cfg = _build_test_cfg()
    cfg.tuning.deadband_c = 0.15
    opt = HydronicMPCOptimizer()
    t_now = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t_now + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]
    old_change = {z.id: t_now.timestamp() - 3600 for z in cfg.zones}

    # 1) Normal equilibrium slab (excess_slab == 0) keeps full +0.15 upper deadband (22.15)
    obs_eq = CoupledThermalObserver(cfg, {"living": 22.0, "office": 21.5, "pola": 21.5})
    obs_eq.t_slab = [22.8, 21.7, 21.7]
    tel_eq = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 22.0, "office": 21.5, "pola": 21.5},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_eq = opt.decide(
        cfg,
        obs_eq,
        tel_eq,
        fc,
        {"living": False, "office": False, "pola": False},
        old_change,
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec_eq.effective_upper_target_c["living"] == 22.15

    # 2) Heavy slab charge ((23.38 - 21.55) - 1.125 = 0.705 >= 0.70) tapers upper bound to exact 22.00
    # and prevents Living (cur_op = 22.10 > 22.00) from being drafted as a flow buddy by Office.
    obs_hot = CoupledThermalObserver(cfg, {"living": 21.55, "office": 21.0, "pola": 21.8})
    obs_hot.t_slab = [23.38, 21.1, 22.0]
    tel_hot = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 21.55, "office": 21.0, "pola": 21.8},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
    )
    dec_hot = opt.decide(
        cfg,
        obs_hot,
        tel_hot,
        fc,
        {"living": False, "office": False, "pola": False},
        old_change,
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec_hot.effective_upper_target_c["living"] == 22.0
    assert dec_hot.recommended_valves["living"] is False


def test_small_zone_below_low_does_not_close_when_mid_cycle_close_penalty_zero():
    from engine.schedule import build_zone_schedule_horizon, make_scheduler_card_evaluator
    from zoneinfo import ZoneInfo

    cfg = _build_test_cfg()
    cfg.tuning.deadband_c = 0.15
    cfg.tuning.mid_cycle_close_penalty = 0.0
    cfg.tuning.switch_penalty = 0.02
    opt = HydronicMPCOptimizer()

    tz = ZoneInfo("Europe/Warsaw")
    t_ev_local = datetime(2026, 11, 30, 17, 0, tzinfo=tz)
    t_now = t_ev_local.astimezone(timezone.utc)
    dts = [
        t_ev_local if k == 0 else t_ev_local + timedelta(minutes=int((k + 0.5) * 30))
        for k in range(16)
    ]
    attrs_sched = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 16:00:00", "16:00:00 - 23:30:00", "23:30:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }
    zone_sched = [
        build_zone_schedule_horizon(
            dts,
            make_scheduler_card_evaluator([attrs_sched], z.target_heat_c, z.target_heat_c - 0.6),
            z.target_heat_c,
            z.target_heat_c - 0.6,
            "comfort",
        )
        for z in cfg.zones
    ]
    sched_h = [[zone_sched[i][k] for i in range(len(cfg.zones))] for k in range(len(dts))]

    fc = [ForecastStep(t_now + timedelta(hours=h), 2.0, 100.0, "cloudy") for h in range(1, 9)]
    # Evening Comfort heating cycle, dwell expired: small Office (weight 1.0, target 21.5, low 21.35)
    # is at op = 21.10 (< low_h) alongside open Living -> must stay open!
    obs = CoupledThermalObserver(cfg, {"living": 21.5, "office": 21.1, "pola": 21.6})
    obs.t_slab = [21.7, 21.1, 21.8]
    tel = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 21.5, "office": 21.1, "pola": 21.6},
        zone_humidities={},
        valve_open={"living": True, "office": True, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=6000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
        heating_cycle_age_s=1800.0,
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "office": True, "pola": False},
        {z.id: t_now.timestamp() - 3600.0 for z in cfg.zones},
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_h,
    )
    assert dec.recommended_valves["living"] is True
    assert dec.recommended_valves["office"] is True


def test_mid_cycle_open_penalty_applies_when_all_controlled_valves_closed():
    from engine.schedule import build_zone_schedule_horizon, make_scheduler_card_evaluator
    from zoneinfo import ZoneInfo

    cfg = _build_test_cfg()
    cfg.tuning.deadband_c = 0.15
    cfg.tuning.min_active_flow_weight = 2.5
    cfg.tuning.mid_cycle_open_penalty = 0.50
    opt = HydronicMPCOptimizer()
    tz = ZoneInfo("Europe/Warsaw")
    t_local = datetime(2026, 11, 30, 20, 9, tzinfo=tz)
    t_now = t_local.astimezone(timezone.utc)
    dts = [
        t_local if k == 0 else t_local + timedelta(minutes=int((k + 0.5) * 30))
        for k in range(16)
    ]
    attrs_sched = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 16:00:00", "16:00:00 - 23:30:00", "23:30:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }
    zone_sched = [
        build_zone_schedule_horizon(
            dts,
            make_scheduler_card_evaluator([attrs_sched], z.target_heat_c, z.target_heat_c - 0.6),
            z.target_heat_c,
            z.target_heat_c - 0.6,
            "comfort",
        )
        for z in cfg.zones
    ]
    sched_h = [[zone_sched[i][k] for i in range(len(cfg.zones))] for k in range(len(dts))]
    fc = [ForecastStep(t_now + timedelta(hours=h), 2.0, 100.0, "cloudy") for h in range(1, 9)]

    # Mature heating cycle with all controlled valves closed (cur_open_w == 0.0, AO-only tail):
    # Pola closed at op = 21.395 (target = 21.5, low_h = 21.35 -> above open_thresh) must be blocked!
    obs = CoupledThermalObserver(cfg, {"living": 22.4, "office": 21.9, "pola": 21.20})
    obs.t_slab = [22.8, 22.0, 21.85]  # pola op = 0.7*21.20 + 0.3*21.85 = 21.395 in [21.35, 21.50)
    tel = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"living": 22.4, "office": 21.9, "pola": 21.20},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
        heating_cycle_age_s=2100.0,
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False, "pola": False},
        {z.id: t_now.timestamp() - 3600.0 for z in cfg.zones},
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_h,
    )
    assert dec.recommended_valves["pola"] is False
    assert dec.zone_reasons["pola"] == "mid_cycle_open_blocked"


def test_warm_slab_small_zone_below_low_not_sacrificed_for_colder_zone():
    zones = [
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            c_slab_mj_k=10.0,
            c_air_mj_k=3.0,
            g_sa_wk=200.0,
            u_out_wk=22.0,
            target_heat_c=22.5,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
            c_slab_mj_k=10.0,
            c_air_mj_k=3.0,
            g_sa_wk=220.0,
            u_out_wk=24.0,
            target_heat_c=20.0,
        ),
        ZoneConfig(
            id="kuba",
            name="Kuba",
            temp_entity="sensor.t_kub",
            valve_entities=["switch.v_kub"],
            hydraulic_weight=3.0,
            c_slab_mj_k=12.0,
            c_air_mj_k=4.0,
            g_sa_wk=260.0,
            u_out_wk=18.0,
            target_heat_c=20.6,
        ),
    ]
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=zones,
        tuning=TuningConfig(
            always_on_weight=6.0,
            nominal_hp_power_w=10500.0,
            min_active_flow_weight=2.5,
            deadband_c=0.15,
            mid_cycle_close_penalty=0.0,
            switch_penalty=0.02,
        ),
    )
    opt = HydronicMPCOptimizer()
    t_now = datetime(2026, 11, 30, 18, 44, tzinfo=timezone.utc)
    fc = [ForecastStep(t_now + timedelta(hours=h), 2.0, 100.0, "cloudy") for h in range(1, 9)]

    obs = CoupledThermalObserver(cfg, {"office": 21.41, "bedroom": 18.59, "kuba": 20.19})
    obs.t_slab = [23.60, 20.13, 21.01]  # office op = 22.07 (< low 22.35, coast = 22.02) with warm slab
    tel = TelemetrySnapshot(
        timestamp_utc=t_now,
        zone_temps={"office": 21.41, "bedroom": 18.59, "kuba": 20.19},
        zone_humidities={},
        valve_open={"office": True, "bedroom": True, "kuba": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
        heating_cycle_age_s=600.0,
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"office": True, "bedroom": True, "kuba": True},
        {z.id: t_now.timestamp() - 3600.0 for z in cfg.zones},
        t_now.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec.recommended_valves["bedroom"] is True
    assert dec.recommended_valves["office"] is True


def test_envelope_radiant_cooling_triggers_heating_earlier_at_minus_6_c():
    living = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=9.0,
        c_slab_mj_k=35.0,
        c_air_mj_k=11.5,
        g_sa_wk=750.0,
        u_out_wk=40.0,
        base_gain_w=850.0,
        target_heat_c=22.0,
    )
    wins = [
        WindowConfig("w_liv", "living", "Living S", 240, 625, azimuth_deg=180, tilt_deg=90),
    ]

    def _run(outdoor_c: float, coeff: float):
        cfg = SystemConfig(
            latitude=52.23,
            longitude=21.01,
            zones=[living],
            windows=wins,
            tuning=TuningConfig(
                min_active_flow_weight=4.5,
                deadband_c=0.15,
                envelope_radiant_coeff=coeff,
            ),
        )
        obs = CoupledThermalObserver(cfg, {"living": 21.98})
        obs.t_slab = [22.15]  # base op = 22.03, safely above low_h (21.85) without envelope chill
        obs.t_out_slow = outdoor_c
        t0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
        tel = TelemetrySnapshot(
            timestamp_utc=t0,
            zone_temps={"living": 21.98},
            zone_humidities={},
            valve_open={"living": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=outdoor_c,
            cloud_coverage_pct=100.0,
            weather_condition="cloudy",
        )
        # First update observer at t0 so est.t_operative uses identical state/temp
        ests = obs.predict_and_update(0.0, tel, {"living": 0.0}, {"living": 0.0})
        fc = [ForecastStep(t0 + timedelta(hours=h), outdoor_c, 100.0, "cloudy") for h in range(1, 9)]
        opt = HydronicMPCOptimizer()
        dec = opt.decide(
            cfg,
            obs,
            tel,
            fc,
            {"living": False},
            {},
            t0.timestamp(),
            season_mode="heating",
            schedule_enabled=False,
        )
        return ests[0], dec

    est_freeze, dec_freeze = _run(-6.4, coeff=1.0)
    est_off, dec_off = _run(-6.4, coeff=0.0)
    est_mild, dec_mild = _run(15.0, coeff=1.0)

    # At -6.4 °C with default coeff=1.0, cold walls/windows lower t_op below low_h -> calls for heat
    assert est_freeze.env_radiant_offset_c < -0.18
    assert est_freeze.t_operative < 21.85
    assert dec_freeze.recommended_valves["living"] is True

    # Disabling (coeff=0.0) or mild weather (+15 °C) keeps the room satisfied and closed
    assert est_off.env_radiant_offset_c == 0.0
    assert dec_off.recommended_valves["living"] is False
    assert dec_mild.recommended_valves["living"] is False

    # Observer and optimizer k=0 peak operative temp align cleanly (no step mismatch)
    assert dec_off.coast_6h_peak_c["living"] >= est_off.t_operative - 0.01
    assert dec_freeze.coast_6h_peak_c["living"] < dec_off.coast_6h_peak_c["living"]


def test_cooling_uses_operative_temperature_including_envelope_and_slab():
    zone_cool = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=9.0,
        c_slab_mj_k=35.0,
        c_air_mj_k=11.5,
        g_sa_wk=750.0,
        u_out_wk=40.0,
        hvac_mode="cool",
        target_cool_c=23.5,
    )
    wins = [
        WindowConfig("w_liv", "living", "Living S", 240, 625, azimuth_deg=180, tilt_deg=90),
    ]
    t0 = datetime(2026, 7, 15, 22, 0, tzinfo=timezone.utc)  # Night: zero solar lead

    def _run_cool(t_slab: float, outdoor_c: float, coeff: float, rh: float = 45.0):
        cfg = SystemConfig(
            latitude=52.23,
            longitude=21.01,
            zones=[zone_cool],
            windows=wins,
            tuning=TuningConfig(
                min_dwell_minutes=25,
                dew_point_guard_enabled=True,
                dew_point_margin_c=1.5,
                envelope_radiant_coeff=coeff,
            ),
        )
        obs = CoupledThermalObserver(cfg, {"living": 23.40})
        obs.t_slab = [t_slab]
        obs.t_out_slow = outdoor_c
        tel = TelemetrySnapshot(
            timestamp_utc=t0,
            zone_temps={"living": 23.40},
            zone_humidities={"living": rh},
            valve_open={"living": False},
            compressor_on=False,
            hp_status="cooling",
            hp_heat_output_w=0.0,
            flow_in_temp=19.0,
            flow_out_temp=21.0,
            outdoor_temp=outdoor_c,
            cooling_active=True,
        )
        est = obs.predict_and_update(0.0, tel, {"living": 0.0}, {"living": 0.0})[0]
        dec = HydronicMPCOptimizer().decide(
            cfg,
            obs,
            tel,
            [],
            {"living": False},
            {},
            t0.timestamp(),
            season_mode="cooling",
        )
        return est, dec

    # Warm summer walls (+35 °C) + slightly warm slab (23.7 °C) push t_op >= 23.5 -> cools
    est_warm, dec_warm = _run_cool(t_slab=23.70, outdoor_c=35.0, coeff=1.0)
    assert est_warm.env_radiant_offset_c > 0.04
    assert est_warm.t_operative >= 23.5
    assert dec_warm.recommended_valves["living"] is True
    assert dec_warm.predicted_6h_peak_c["living"] == est_warm.t_operative

    # Disabling envelope radiant factor with neutral slab keeps t_op == 23.40 < 23.5 -> stays closed
    est_off, dec_off = _run_cool(t_slab=23.40, outdoor_c=35.0, coeff=0.0)
    assert est_off.env_radiant_offset_c == 0.0
    assert dec_off.recommended_valves["living"] is False

    # Already-chilled slab (22.0 °C) keeps operative temp < 23.5 despite 35 °C outside -> stays closed
    est_chill, dec_chill = _run_cool(t_slab=22.00, outdoor_c=35.0, coeff=1.0)
    assert est_chill.t_operative < 23.2
    assert dec_chill.recommended_valves["living"] is False


def test_overheat_guard_checks_future_step_ceiling_not_step0_eco():
    from zoneinfo import ZoneInfo
    from engine.schedule import build_zone_schedule_horizon, make_scheduler_card_evaluator

    cfg = _build_test_cfg()
    cfg.tuning.deadband_c = 0.15
    opt = HydronicMPCOptimizer()

    # 08:00 Europe/Warsaw (UTC 07:00): still Eco (target 21.4, high_h[0] = 21.55),
    # outside pre-heat ramp, switching to Comfort at 10:30 (target 22.0, high_h[k >= 5] = 22.15).
    tz = ZoneInfo("Europe/Warsaw")
    attrs_sched = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 10:30:00", "10:30:00 - 23:00:00", "23:00:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }

    # Living starts slightly above Eco band (21.42) so cur_op < high_h[0] (21.55),
    # while sunny December midday forecast warms coast_6h_peak_c above Eco high 21.55,
    # yet below Comfort high 22.15 once Comfort begins.
    t_sun = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
    t_sun_local = t_sun.astimezone(tz)
    dts_sun = [
        t_sun_local if k == 0 else t_sun_local + timedelta(minutes=int((k + 0.5) * 30))
        for k in range(16)
    ]
    zone_sched_sun = [
        build_zone_schedule_horizon(
            dts_sun,
            make_scheduler_card_evaluator([attrs_sched], z.target_heat_c, z.target_heat_c - 0.6),
            z.target_heat_c,
            z.target_heat_c - 0.6,
            "eco",
        )
        for z in cfg.zones
    ]
    sched_sun_h = [[zone_sched_sun[i][k] for i in range(len(cfg.zones))] for k in range(len(dts_sun))]

    fc = [ForecastStep(t_sun + timedelta(hours=h), -4.0, 75.0, "partlycloudy") for h in range(1, 9)]
    obs = CoupledThermalObserver(cfg, {"living": 21.42, "office": 22.0, "pola": 22.0})
    obs.t_slab = [21.45, 22.0, 22.0]
    tel = TelemetrySnapshot(
        timestamp_utc=t_sun,
        zone_temps={"living": 21.42, "office": 22.0, "pola": 22.0},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=-4.0,
        cloud_coverage_pct=75.0,
        weather_condition="partlycloudy",
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False, "pola": False},
        {"living": t_sun.timestamp() - 3600.0},
        t_sun.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_sun_h,
    )
    assert dec.coast_6h_peak_c["living"] > dec.effective_upper_target_c["living"]
    assert dec.coast_6h_peak_c["living"] <= cfg.zones[0].target_heat_c + cfg.tuning.deadband_c
    assert dec.zone_reasons["living"] != "overheat_guard"


def test_evening_comfort_not_starved_by_future_deep_eco_setback():
    from zoneinfo import ZoneInfo
    from engine.schedule import build_zone_schedule_horizon, make_scheduler_card_evaluator

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.0,
            c_slab_mj_k=35.0,
            c_air_mj_k=11.5,
            g_sa_wk=750.0,
            u_out_wk=31.0,
            target_heat_c=22.6,
            eco_heat_c=21.9,
            adaptive_cold_setback=True,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.5,
            c_slab_mj_k=12.0,
            c_air_mj_k=4.0,
            g_sa_wk=260.0,
            u_out_wk=20.0,
            target_heat_c=19.8,
            eco_heat_c=18.9,
            adaptive_cold_setback=False,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.5,
            c_air_mj_k=5.2,
            g_sa_wk=287.0,
            u_out_wk=19.8,
            target_heat_c=21.4,
            eco_heat_c=20.5,
            adaptive_cold_setback=False,
        ),
    ]
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=zones,
        tuning=TuningConfig(
            min_active_flow_weight=4.5,
            deadband_c=0.15,
            envelope_radiant_coeff=1.0,
        ),
    )
    tz = ZoneInfo("Europe/Warsaw")
    attrs_sched = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 16:00:00", "16:00:00 - 23:00:00", "23:00:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }

    def _build_sched(t_utc: datetime, preset: str):
        t_loc = t_utc.astimezone(tz)
        dts = [
            t_loc if k == 0 else t_loc + timedelta(minutes=int((k + 0.5) * 30))
            for k in range(16)
        ]
        per_z = [
            build_zone_schedule_horizon(
                dts,
                make_scheduler_card_evaluator([attrs_sched], z.target_heat_c, z.eco_heat_c or z.target_heat_c),
                z.target_heat_c,
                z.eco_heat_c or z.target_heat_c,
                preset,
            )
            for z in cfg.zones
        ]
        return [[per_z[i][k] for i in range(len(cfg.zones))] for k in range(len(dts))]

    opt = HydronicMPCOptimizer()

    # 1) 18:00 CET (UTC 17:00): 5.0 h before 23:00 Eco -> Bedroom (19.2 vs lo 19.65) and
    #    Pola (21.05 vs lo 21.25) must heat normally, NOT starve/pre-cool for bedtime Eco.
    t_ev = datetime(2026, 12, 2, 17, 0, tzinfo=timezone.utc)
    obs_ev = CoupledThermalObserver(cfg, {"living": 22.3, "bedroom": 19.0, "pola": 20.9})
    obs_ev.t_slab = [23.0, 20.2, 21.9]
    obs_ev.t_out_slow = -4.2
    fc_ev = [ForecastStep(t_ev + timedelta(hours=h), -4.2, 100.0, "cloudy") for h in range(1, 9)]
    tel_ev = TelemetrySnapshot(
        timestamp_utc=t_ev,
        zone_temps={"living": 22.3, "bedroom": 19.0, "pola": 20.9},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-4.2,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    dec_ev = opt.decide(
        cfg,
        obs_ev,
        tel_ev,
        fc_ev,
        {"living": True, "bedroom": False, "pola": False},
        {z.id: t_ev.timestamp() - 3600.0 for z in cfg.zones},
        t_ev.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=_build_sched(t_ev, "comfort"),
    )
    assert dec_ev.recommended_valves["bedroom"] is True
    assert dec_ev.recommended_valves["pola"] is True
    assert dec_ev.zone_reasons["bedroom"] == "heating_demand"
    assert dec_ev.zone_reasons["pola"] == "heating_demand"

    # 2) 23:15 CET (UTC 22:15): now inside Eco (k=0 is Eco, saw_comfort=False) ->
    #    rooms above Eco targets (19.4 vs 18.9, 21.0 vs 20.5) stay CLOSED and coast down.
    t_eco = datetime(2026, 12, 2, 22, 15, tzinfo=timezone.utc)
    obs_eco = CoupledThermalObserver(cfg, {"living": 22.4, "bedroom": 19.4, "pola": 21.0})
    obs_eco.t_slab = [22.6, 19.6, 21.2]
    obs_eco.t_out_slow = -4.2
    fc_eco = [ForecastStep(t_eco + timedelta(hours=h), -4.2, 100.0, "cloudy") for h in range(1, 9)]
    tel_eco = TelemetrySnapshot(
        timestamp_utc=t_eco,
        zone_temps={"living": 22.4, "bedroom": 19.4, "pola": 21.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=-4.2,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    dec_eco = opt.decide(
        cfg,
        obs_eco,
        tel_eco,
        fc_eco,
        {"living": False, "bedroom": False, "pola": False},
        {z.id: t_eco.timestamp() - 3600.0 for z in cfg.zones},
        t_eco.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=_build_sched(t_eco, "eco"),
    )
    assert dec_eco.recommended_valves["bedroom"] is False
    assert dec_eco.recommended_valves["pola"] is False


def test_no_aoz_min_safe_flow_always_mode_selects_fallback_and_keeps_demand_false():
    cfg = _build_test_cfg()
    # living=8.0 (target 22.0), office=1.0 (target 21.5), pola=3.0 (target 21.5)
    cfg.tuning = TuningConfig(
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="always",
        min_active_flow_weight=6.0,
        min_flow_penalty=0.25,
        envelope_radiant_coeff=0.0,
    )
    # All rooms warm above target; living is warmest (+0.8 C), office/pola less warm (+0.2 C)
    temps = {"living": 22.8, "office": 21.7, "pola": 21.7}
    obs = CoupledThermalObserver(cfg, temps)
    obs.t_slab = [23.0, 21.9, 21.9]
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 10.0, 50.0, "partlycloudy") for h in range(1, 9)]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps,
        zone_humidities={},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        cloud_coverage_pct=50.0,
        weather_condition="partlycloudy",
    )
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    open_w = sum(z.hydraulic_weight for z in cfg.zones if dec.recommended_valves[z.id])
    assert open_w >= 4.0
    assert dec.min_safe_flow_active is True
    assert dec.thermal_demand is False
    assert any(r == "min_safe_flow_hold" for r in dec.zone_reasons.values())
    assert dec.coast_6h_peak_c["living"] > 21.0
    # Must NOT draft living (w=8.0, very warm) just to satisfy soft min_active_flow_weight=6.0
    assert dec.recommended_valves["living"] is False
    assert dec.recommended_valves["office"] is True
    assert dec.recommended_valves["pola"] is True

    # Respects hvac_mode="off" (never drafts off zones) and season_mode="off" (all closed)
    cfg.zones[2].hvac_mode = "off"  # pola off -> must fall back to living (8.0 >= 4.0)
    dec_off_z = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_off_z.recommended_valves["pola"] is False
    open_w2 = sum(z.hydraulic_weight for z in cfg.zones if dec_off_z.recommended_valves[z.id])
    assert open_w2 >= 4.0

    dec_season_off = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {z.id: True for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="off",
    )
    assert all(not v for v in dec_season_off.recommended_valves.values())
    assert dec_season_off.thermal_demand is False
    assert dec_season_off.min_safe_flow_active is False


def test_no_aoz_min_safe_flow_when_active_mode():
    cfg = _build_test_cfg()
    cfg.tuning = TuningConfig(
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="when_active",
        min_active_flow_weight=4.5,
        envelope_radiant_coeff=0.0,
    )
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 8.0, 60.0, "cloudy") for h in range(1, 9)]
    opt = HydronicMPCOptimizer()

    # 1) All rooms warm + compressor off -> all valves closed
    warm = {"living": 22.8, "office": 22.2, "pola": 22.3}
    obs_w = CoupledThermalObserver(cfg, warm)
    obs_w.t_slab = [23.0, 22.4, 22.5]
    tel_idle = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=warm,
        zone_humidities={},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=8.0,
    )
    dec_idle = opt.decide(
        cfg,
        obs_w,
        tel_idle,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert all(not v for v in dec_idle.recommended_valves.values())
    assert dec_idle.thermal_demand is False
    assert dec_idle.min_safe_flow_active is False

    # 2) Compressor actively heating even while rooms warm -> enforces >= 4.0
    tel_run = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=warm,
        zone_humidities={},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10000.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=8.0,
    )
    dec_run = opt.decide(
        cfg,
        obs_w,
        tel_run,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    open_w_run = sum(z.hydraulic_weight for z in cfg.zones if dec_run.recommended_valves[z.id])
    assert open_w_run >= 4.0
    assert dec_run.min_safe_flow_active is True

    # 3) Solo small room (office w=1.0) cold + compressor off -> never opens solo (< 4.0);
    #    either stays closed (min_flow_blocked) or pairs with buddy to reach >= 4.0
    cold_office = {"living": 22.8, "office": 19.5, "pola": 22.3}
    obs_o = CoupledThermalObserver(cfg, cold_office)
    obs_o.t_slab = [23.0, 19.7, 22.5]
    tel_o = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=cold_office,
        zone_humidities={},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=8.0,
    )
    dec_o = opt.decide(
        cfg,
        obs_o,
        tel_o,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    open_w_o = sum(z.hydraulic_weight for z in cfg.zones if dec_o.recommended_valves[z.id])
    assert open_w_o == 0.0 or open_w_o >= 4.0
    if open_w_o == 0.0:
        assert dec_o.zone_reasons["office"] == "min_flow_blocked"
    else:
        assert dec_o.recommended_valves["office"] is True
        assert dec_o.thermal_demand is True

    # 4) Solo open zone (living w=8.0 >= 4.0) held open by dwell while idle in when_active ->
    #    must be classified as dwell_hold_open, NOT min_safe_flow_hold (all-closed is legal when idle)
    t_night = datetime(2026, 12, 5, 20, 0, tzinfo=timezone.utc)
    fc_night = [ForecastStep(t_night + timedelta(hours=h), 8.0, 100.0, "cloudy") for h in range(1, 9)]
    mild_warm = {"living": 22.05, "office": 22.2, "pola": 22.3}
    obs_dwell = CoupledThermalObserver(cfg, mild_warm)
    obs_dwell.t_slab = [22.15, 22.4, 22.5]
    tel_dwell = TelemetrySnapshot(
        timestamp_utc=t_night,
        zone_temps=mild_warm,
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=8.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    dec_dwell = opt.decide(
        cfg,
        obs_dwell,
        tel_dwell,
        fc_night,
        {"living": True, "office": False, "pola": False},
        {
            "living": t_night.timestamp() - 300.0,
            "office": t_night.timestamp() - 3600.0,
            "pola": t_night.timestamp() - 3600.0,
        },
        t_night.timestamp(),
        season_mode="heating",
    )
    assert dec_dwell.recommended_valves["living"] is True
    assert dec_dwell.zone_reasons["living"] == "dwell_hold_open"
    assert dec_dwell.min_safe_flow_active is False


def test_no_aoz_cooling_min_safe_flow_respects_dew_point_lockout():
    cfg = _build_test_cfg()
    for z in cfg.zones:
        z.hvac_mode = "cool"
        z.target_cool_c = 24.0
    cfg.tuning = TuningConfig(
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="always",
        dew_point_guard_enabled=True,
        dew_point_margin_c=1.5,
        envelope_radiant_coeff=0.0,
    )
    # Living is humid (dew point ~ 20.2 C > flow_in 18.0 C) -> MUST stay locked closed!
    temps = {"living": 23.0, "office": 22.5, "pola": 22.8}
    obs = CoupledThermalObserver(cfg, temps)
    obs.t_slab = [23.0, 22.5, 22.8]
    t0 = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps,
        zone_humidities={"living": 85.0, "office": 45.0, "pola": 45.0},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=False,
        hp_status="cooling",
        hp_heat_output_w=0.0,
        flow_in_temp=18.0,
        flow_out_temp=20.0,
        outdoor_temp=28.0,
        cooling_active=True,
    )
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        [],
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="cooling",
    )
    assert dec.dew_point_locked["living"] is True
    assert dec.recommended_valves["living"] is False
    assert dec.zone_reasons["living"] == "dew_point_locked"
    # Remaining safe zones (pola=3.0, office=1.0 -> 4.0) padded in warmest-first order >= 4.0
    open_w = sum(z.hydraulic_weight for z in cfg.zones if dec.recommended_valves[z.id])
    assert open_w >= 4.0
    assert dec.min_safe_flow_active is True
    assert dec.thermal_demand is False
    assert dec.zone_reasons["pola"] == "min_safe_flow_hold"

    # Tick 2 (5 minutes later, inside min_dwell_minutes, with tick-1 valves now physically open):
    # Must remain min_safe_flow_hold with thermal_demand=False (both below target-0.30 and in hysteresis band)
    t1 = t0 + timedelta(minutes=5)
    dec2 = opt.decide(
        cfg,
        obs,
        tel,
        [],
        dict(dec.recommended_valves),
        {z.id: t0.timestamp() for z in cfg.zones},
        t1.timestamp(),
        season_mode="cooling",
    )
    assert dec2.recommended_valves["pola"] is True
    assert dec2.recommended_valves["office"] is True
    assert dec2.zone_reasons["pola"] == "min_safe_flow_hold"
    assert dec2.zone_reasons["office"] == "min_safe_flow_hold"
    assert dec2.min_safe_flow_active is True
    assert dec2.thermal_demand is False

    # Also verify hysteresis band (cool_target - 0.30 < t_eff < cool_target) stays min_safe_flow_hold
    # (pola has cooling_priority_offset_c=0.4 -> 23.45 + 0.4 = 23.85 < 24.0)
    obs_hyst = CoupledThermalObserver(cfg, {"living": 23.0, "office": 23.85, "pola": 23.45})
    obs_hyst.t_slab = [23.0, 23.85, 23.45]
    dec3 = opt.decide(
        cfg,
        obs_hyst,
        tel,
        [],
        dict(dec.recommended_valves),
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t1.timestamp(),
        season_mode="cooling",
    )
    assert dec3.recommended_valves["pola"] is True
    assert dec3.zone_reasons["pola"] == "min_safe_flow_hold"
    assert dec3.zone_reasons["office"] == "min_safe_flow_hold"
    assert dec3.thermal_demand is False


def test_min_safe_flow_enforced_with_more_than_7_zones():
    zones = [
        ZoneConfig(
            id=f"z{i}",
            name=f"Zone {i}",
            temp_entity=f"sensor.t{i}",
            valve_entities=[f"switch.v{i}"],
            hydraulic_weight=1.5,
            target_heat_c=21.0,
        )
        for i in range(8)
    ]
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=zones,
        tuning=TuningConfig(
            always_on_weight=0.0,
            min_safe_flow_weight=5.0,
            min_safe_flow_mode="always",
            envelope_radiant_coeff=0.0,
        ),
    )
    temps = {z.id: 22.0 for z in zones}
    obs = CoupledThermalObserver(cfg, temps)
    obs.t_slab = [22.2] * 8
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps,
        zone_humidities={},
        valve_open={z.id: False for z in zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=5.0,
    )
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        [],
        {z.id: False for z in zones},
        {z.id: t0.timestamp() - 3600.0 for z in zones},
        t0.timestamp(),
        season_mode="heating",
    )
    open_w = sum(z.hydraulic_weight for z in zones if dec.recommended_valves[z.id])
    assert open_w >= 5.0
    assert dec.min_safe_flow_active is True
    assert dec.thermal_demand is False


def test_uncontrolled_zones_soft_vs_hard_flow_and_demand():
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 10.0, 50.0, "partlycloudy") for h in range(1, 9)]
    opt = HydronicMPCOptimizer()

    # A) Hard floor safety: open uncontrolled zone (w=5.0) must NOT satisfy min_safe_flow_weight=4.0
    cfg_hard = _build_test_cfg()
    cfg_hard.uncontrolled_zones = [
        UncontrolledZoneConfig("basement", "Basement", ["switch.base"], hydraulic_weight=5.0)
    ]
    cfg_hard.tuning = TuningConfig(
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="always",
        envelope_radiant_coeff=0.0,
    )
    warm = {"living": 22.8, "office": 22.2, "pola": 22.3}
    obs_h = CoupledThermalObserver(cfg_hard, warm)
    obs_h.t_slab = [23.0, 22.4, 22.5]
    tel_h = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=warm,
        zone_humidities={},
        valve_open={z.id: False for z in cfg_hard.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        uncontrolled_valve_open={"basement": True},
    )
    dec_h = opt.decide(
        cfg_hard,
        obs_h,
        tel_h,
        fc,
        {z.id: False for z in cfg_hard.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg_hard.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    open_ctrl_w = sum(z.hydraulic_weight for z in cfg_hard.zones if dec_h.recommended_valves[z.id])
    assert open_ctrl_w >= 4.0
    assert dec_h.min_safe_flow_active is True
    assert dec_h.open_uncontrolled_weight == 5.0
    # Uncontrolled zone IS open -> house thermal_demand is True
    assert dec_h.thermal_demand is True

    # B) Soft batching piggyback: AOZ=6.0, office (w=1.0, target 21.5, low 21.35) mildly cold at 21.3;
    #    closed uncontrolled -> office stays min_flow_blocked; open uncontrolled (w=5.0) -> office opens!
    cfg_soft = _build_test_cfg()
    cfg_soft.uncontrolled_zones = [
        UncontrolledZoneConfig("basement", "Basement", ["switch.base"], hydraulic_weight=5.0)
    ]
    cfg_soft.tuning = TuningConfig(
        always_on_weight=6.0,
        min_safe_flow_weight=0.0,
        min_active_flow_weight=4.5,
        min_flow_penalty=0.50,
        envelope_radiant_coeff=0.0,
    )
    temps_s = {"living": 23.2, "office": 21.3, "pola": 22.8}
    obs_s = CoupledThermalObserver(cfg_soft, temps_s)
    obs_s.t_slab = [23.4, 21.3, 23.0]
    tel_closed = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps_s,
        zone_humidities={},
        valve_open={z.id: False for z in cfg_soft.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        cloud_coverage_pct=50.0,
        weather_condition="partlycloudy",
        uncontrolled_valve_open={"basement": False},
    )
    dec_closed = opt.decide(
        cfg_soft,
        obs_s,
        tel_closed,
        fc,
        {z.id: False for z in cfg_soft.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg_soft.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_closed.recommended_valves["office"] is False
    assert dec_closed.zone_reasons["office"] == "min_flow_blocked"

    tel_open = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps_s,
        zone_humidities={},
        valve_open={z.id: False for z in cfg_soft.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=10.0,
        cloud_coverage_pct=50.0,
        weather_condition="partlycloudy",
        uncontrolled_valve_open={"basement": True},
    )
    dec_open = opt.decide(
        cfg_soft,
        obs_s,
        tel_open,
        fc,
        {z.id: False for z in cfg_soft.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg_soft.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_open.recommended_valves["office"] is True
    assert dec_open.recommended_valves["living"] is False
    assert dec_open.zone_reasons["office"] == "heating_demand"


def test_no_aoz_bidirectional_curve_tracking_and_zero_demand_suppression():
    cfg = _build_test_cfg()
    cfg.uncontrolled_zones = [
        UncontrolledZoneConfig("basement", "Basement", ["switch.base"], hydraulic_weight=4.0)
    ]
    cfg.tuning = TuningConfig(
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="always",
        hp_suppress_offset_k=-1.0,
        hp_boost_offset_k=1.0,
        envelope_radiant_coeff=0.0,
    )
    t0 = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 90.0, "cloudy") for h in range(1, 9)]
    opt = HydronicMPCOptimizer()

    # 1) All rooms warm (held open purely for min_safe_flow_hold), no uncontrolled open -> suppress to -1.0 K
    warm = {"living": 23.0, "office": 22.5, "pola": 22.6}
    obs_w = CoupledThermalObserver(cfg, warm)
    obs_w.t_slab = [23.2, 22.7, 22.8]
    tel_w = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=warm,
        zone_humidities={},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_temp=28.0,
        uncontrolled_valve_open={"basement": False},
    )
    dec_sup = opt.decide(
        cfg,
        obs_w,
        tel_w,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_sup.thermal_demand is False
    assert dec_sup.required_water_temp_c is None
    assert dec_sup.recommended_hp_offset_k == -1.0

    # 2) Same warm controlled rooms, but uncontrolled zone IS open -> restores to 0.0 (do not starve it)
    tel_unctrl = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=warm,
        zone_humidities={},
        valve_open={z.id: False for z in cfg.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        hp_offset_k=-1.0,
        hp_target_temp=27.0,
        uncontrolled_valve_open={"basement": True},
    )
    dec_u = opt.decide(
        cfg,
        obs_w,
        tel_unctrl,
        fc,
        {z.id: False for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_u.thermal_demand is True
    assert dec_u.required_water_temp_c is not None
    assert dec_u.recommended_hp_offset_k == 0.0

    # 3) Cold demanding rooms with HP curve target too low -> bidirectional boost up to +1.0 K when AOZ==0
    cold = {"living": 20.5, "office": 20.0, "pola": 20.0}
    obs_c = CoupledThermalObserver(cfg, cold)
    obs_c.t_slab = [20.7, 20.2, 20.2]
    tel_c = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=cold,
        zone_humidities={},
        valve_open={z.id: True for z in cfg.zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-5.0,
        hp_offset_k=0.0,
        hp_target_temp=25.0,
        uncontrolled_valve_open={"basement": False},
    )
    dec_boost = opt.decide(
        cfg,
        obs_c,
        tel_c,
        [ForecastStep(t0 + timedelta(hours=h), -5.0, 90.0, "cloudy") for h in range(1, 9)],
        {z.id: True for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_boost.required_water_temp_c is not None
    assert dec_boost.required_water_temp_c > 26.0
    assert dec_boost.recommended_hp_offset_k == 1.0

    # Contrast: with AOZ > 0, tracking stays suppress-only (no positive boost from required_water_temp)
    cfg.tuning.always_on_weight = 6.0
    dec_aoz = opt.decide(
        cfg,
        obs_c,
        tel_c,
        [ForecastStep(t0 + timedelta(hours=h), -5.0, 90.0, "cloudy") for h in range(1, 9)],
        {z.id: True for z in cfg.zones},
        {z.id: t0.timestamp() - 3600.0 for z in cfg.zones},
        t0.timestamp(),
        season_mode="heating",
    )
    assert dec_aoz.recommended_hp_offset_k is None


def test_eco_hold_below_floor_opens_despite_midday_solar_and_pv_forecast():
    """Zones below their Eco floor open promptly even with midday solar/PV in the 6h horizon."""
    from engine.schedule import ZoneScheduleStep

    zones = [
        ZoneConfig(
            id="living_room",
            name="Living Room",
            temp_entity="sensor.t_lr",
            valve_entities=["switch.v_lr"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            eco_heat_c=22.2,
            night_setback_c=0.4,
            pv_precharge_max_c=0.35,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_of",
            valve_entities=["switch.v_of"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.04,
            c_air_mj_k=1.68,
            g_sa_wk=84.0,
            u_out_wk=7.8,
            target_heat_c=22.3,
            eco_heat_c=21.7,
            night_setback_c=0.6,
            pv_precharge_max_c=0.35,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_po",
            valve_entities=["switch.v_po"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=21.4,
            eco_heat_c=20.6,
            night_setback_c=0.8,
            pv_precharge_max_c=0.35,
        ),
        ZoneConfig(
            id="kuba",
            name="Kuba",
            temp_entity="sensor.t_ku",
            valve_entities=["switch.v_ku"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=20.5,
            eco_heat_c=19.7,
            night_setback_c=0.8,
            pv_precharge_max_c=0.35,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_be",
            valve_entities=["switch.v_be"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=19.8,
            eco_heat_c=19.0,
            night_setback_c=0.8,
            pv_precharge_max_c=0.35,
        ),
    ]
    windows = [
        WindowConfig("w_lr", "living_room", "LR S", 200, 220, azimuth_deg=180, tilt_deg=90, shgc=0.5),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        windows=windows,
        tuning=TuningConfig(
            pv_installed_kwp=19.0,
            evening_start_hour=16.5,
            min_active_flow_weight=2.5,
        ),
    )
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 12, 9, 6, 0, tzinfo=timezone.utc)  # 07:00 CET
    fc = [ForecastStep(t0 + timedelta(hours=h), 0.2, 88.0, "cloudy") for h in range(1, 9)]
    sched = [
        [
            ZoneScheduleStep(
                mode="eco",
                target_c=z.eco_heat_c,
                hrs_to_step_up=9.0 - 0.5 * k,
                next_up_target_c=z.target_heat_c,
            )
            for z in zones
        ]
        for k in range(16)
    ]

    # Living Room & Office have fallen below their Eco floors while midday solar/PV is in the 6h horizon
    obs = CoupledThermalObserver(
        cfg,
        {"living_room": 21.85, "office": 21.35, "pola": 20.66, "kuba": 19.71, "bedroom": 19.20},
    )
    obs.t_slab = [22.35, 21.75, 20.80, 19.85, 19.35]
    obs.d_bias = [-125.0, -48.0, -48.0, 90.0, -45.0]
    obs.t_out_slow = -0.3
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living_room": 21.85, "office": 21.35, "pola": 20.66, "kuba": 19.71, "bedroom": 19.20},
        zone_humidities={},
        valve_open={z.id: False for z in zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=-0.3,
        cloud_coverage_pct=88.0,
        weather_condition="cloudy",
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {z.id: False for z in zones},
        {},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched,
        adaptive_cold_setback=True,
    )
    assert dec.recommended_valves["living_room"] is True
    assert dec.recommended_valves["office"] is True
    assert dec.zone_reasons["living_room"] == "heating_demand"
    assert dec.zone_reasons["office"] == "heating_demand"


def test_mid_cycle_open_not_bypassed_when_small_zones_close():
    """Closing small zones late in a heating cycle must not unlock cold large loops mid-cycle."""
    from engine.schedule import ZoneScheduleStep

    zones = [
        ZoneConfig(
            id="living_room",
            name="Living Room",
            temp_entity="sensor.t_lr",
            valve_entities=["switch.v_lr"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            eco_heat_c=22.2,
            night_setback_c=0.4,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_po",
            valve_entities=["switch.v_po"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=21.4,
            eco_heat_c=20.6,
            night_setback_c=0.8,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(
            always_on_weight=6.0,
            min_active_flow_weight=2.5,
            mid_cycle_open_penalty=0.50,
            min_dwell_minutes=25,
        ),
    )
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 12, 10, 10, 10, tzinfo=timezone.utc)  # 11:10 CET
    fc = [ForecastStep(t0 + timedelta(hours=h), 1.0, 70.0, "cloudy") for h in range(1, 9)]
    sched = [
        [
            ZoneScheduleStep(
                mode="eco",
                target_c=z.eco_heat_c,
                hrs_to_step_up=7.0 - 0.5 * k,
                next_up_target_c=z.target_heat_c,
            )
            for z in zones
        ]
        for k in range(16)
    ]

    # Only Pola (2.4 < min_active_flow_weight=2.5) is open late in a mature heating cycle (70 min).
    # Living Room (22.02 C vs low ~22.15 C, above low_h - 0.50 C) must stay mid_cycle_open_blocked.
    obs = CoupledThermalObserver(cfg, {"living_room": 22.02, "pola": 20.55})
    obs.t_slab = [22.10, 20.80]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living_room": 22.02, "pola": 20.55},
        zone_humidities={},
        valve_open={"living_room": False, "pola": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=1.0,
        cloud_coverage_pct=70.0,
        weather_condition="cloudy",
        heating_cycle_age_s=4200.0,
    )
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living_room": False, "pola": True},
        {"living_room": t0.timestamp() - 3600.0, "pola": t0.timestamp() - 3600.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched,
        adaptive_cold_setback=True,
    )
    assert dec.recommended_valves["living_room"] is False
    assert dec.zone_reasons["living_room"] == "mid_cycle_open_blocked"


def test_mid_cycle_warm_loop_fast_reopen_within_10_min():
    """A zone closed mid-cycle can reopen within 10 min once below floor, bypassing dwell & mid-cycle lock."""
    from engine.schedule import ZoneScheduleStep

    zones = [
        ZoneConfig(
            id="living_room",
            name="Living Room",
            temp_entity="sensor.t_lr",
            valve_entities=["switch.v_lr"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            eco_heat_c=22.2,
            night_setback_c=0.4,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_of",
            valve_entities=["switch.v_of"],
            hydraulic_weight=1.0,
            c_slab_mj_k=5.04,
            c_air_mj_k=1.68,
            g_sa_wk=84.0,
            u_out_wk=7.8,
            target_heat_c=22.3,
            eco_heat_c=21.7,
            night_setback_c=0.6,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(
            always_on_weight=6.0,
            min_active_flow_weight=2.5,
            mid_cycle_open_penalty=0.50,
            min_dwell_minutes=25,
        ),
    )
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 12, 10, 9, 15, tzinfo=timezone.utc)  # 10:15 CET
    fc = [ForecastStep(t0 + timedelta(hours=h), 1.0, 80.0, "cloudy") for h in range(1, 9)]
    sched = [
        [
            ZoneScheduleStep(
                mode="eco",
                target_c=z.eco_heat_c,
                hrs_to_step_up=6.0 - 0.5 * k,
                next_up_target_c=z.target_heat_c,
            )
            for z in zones
        ]
        for k in range(16)
    ]

    obs = CoupledThermalObserver(cfg, {"living_room": 21.95, "office": 21.95})
    obs.t_slab = [22.10, 22.05]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living_room": 21.95, "office": 21.95},
        zone_humidities={},
        valve_open={"living_room": False, "office": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=1.0,
        cloud_coverage_pct=80.0,
        weather_condition="cloudy",
        heating_cycle_age_s=2400.0,
    )

    # Closed 5 min ago (300s <= 600s) -> warm-loop grace bypasses 25m dwell and 0.50 mid-cycle open penalty
    dec_grace = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living_room": False, "office": True},
        {"living_room": t0.timestamp() - 300.0, "office": t0.timestamp() - 2400.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched,
        adaptive_cold_setback=True,
        mid_cycle_closed_ts={"living_room": t0.timestamp() - 300.0},
    )
    assert dec_grace.recommended_valves["living_room"] is True
    assert dec_grace.zone_reasons["living_room"] == "heating_demand"

    # Closed 15 min ago (900s > 600s) -> grace expired, stays locked mid-cycle
    dec_expired = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living_room": False, "office": True},
        {"living_room": t0.timestamp() - 900.0, "office": t0.timestamp() - 2400.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched,
        adaptive_cold_setback=True,
        mid_cycle_closed_ts={"living_room": t0.timestamp() - 900.0},
    )
    assert dec_expired.recommended_valves["living_room"] is False
    assert dec_expired.zone_reasons["living_room"] in ("dwell_hold_closed", "mid_cycle_open_blocked")


def test_morning_eco_co_open_kuba_with_living_room_keeps_overnight_bedrooms_cool():
    """Morning (>=07:00) Eco zones near floor co-open with calling zones up to +0.30 C; overnight stays strict."""
    from engine.schedule import ZoneScheduleStep

    zones = [
        ZoneConfig(
            id="living_room",
            name="Living Room",
            temp_entity="sensor.t_lr",
            valve_entities=["switch.v_lr"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            eco_heat_c=22.2,
            night_setback_c=0.4,
        ),
        ZoneConfig(
            id="kuba",
            name="Kuba",
            temp_entity="sensor.t_ku",
            valve_entities=["switch.v_ku"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=20.5,
            eco_heat_c=19.7,
            night_setback_c=0.8,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_be",
            valve_entities=["switch.v_be"],
            hydraulic_weight=2.4,
            c_slab_mj_k=15.54,
            c_air_mj_k=5.18,
            g_sa_wk=287.1,
            u_out_wk=19.8,
            target_heat_c=19.8,
            eco_heat_c=19.0,
            night_setback_c=0.8,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(
            always_on_weight=6.0,
            min_active_flow_weight=2.5,
            min_dwell_minutes=25,
            switch_penalty=0.015,
        ),
    )
    opt = HydronicMPCOptimizer()

    # 1) 08:57 CET: Living Room calls below floor (21.92 C), Kuba is right at Eco floor (19.68 vs 19.69 C),
    #    Bedroom is well above Eco (+0.30 C above floor). Kuba co-opens with ceiling eco+0.30; Bedroom stays closed.
    t_morn = datetime(2026, 12, 10, 7, 57, tzinfo=timezone.utc)  # 08:57 CET
    fc = [ForecastStep(t_morn + timedelta(hours=h), 0.5, 85.0, "cloudy") for h in range(1, 9)]
    sched_morn = [
        [
            ZoneScheduleStep(
                mode="eco",
                target_c=z.eco_heat_c,
                hrs_to_step_up=7.0 - 0.5 * k,
                next_up_target_c=z.target_heat_c,
            )
            for z in zones
        ]
        for k in range(16)
    ]
    obs_morn = CoupledThermalObserver(cfg, {"living_room": 21.92, "kuba": 19.68, "bedroom": 19.30})
    obs_morn.t_slab = [22.10, 19.80, 19.35]
    obs_morn.d_bias = [-120.0, -110.0, -40.0]
    tel_morn = TelemetrySnapshot(
        timestamp_utc=t_morn,
        zone_temps={"living_room": 21.92, "kuba": 19.68, "bedroom": 19.30},
        zone_humidities={},
        valve_open={z.id: False for z in zones},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=23.0,
        flow_out_temp=23.0,
        outdoor_temp=0.5,
        cloud_coverage_pct=85.0,
        weather_condition="cloudy",
    )
    dec_morn = opt.decide(
        cfg,
        obs_morn,
        tel_morn,
        fc,
        {z.id: False for z in zones},
        {},
        t_morn.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_morn,
        adaptive_cold_setback=False,
    )
    assert dec_morn.recommended_valves["living_room"] is True
    assert dec_morn.recommended_valves["kuba"] is True
    assert dec_morn.recommended_valves["bedroom"] is False
    assert abs(dec_morn.effective_upper_target_c["kuba"] - 20.00) < 0.02

    # 2) 03:30 CET & 06:00 CET: overnight Eco ceiling stays strictly eco_target + deadband (no morning relaxation)
    for utc_h in (2, 5):  # 03:30 CET, 06:30 CET? Wait: 05:00 UTC = 06:00 CET
        t_night = datetime(2026, 12, 10, utc_h, 30 if utc_h == 2 else 0, tzinfo=timezone.utc)
        sched_night = [
            [
                ZoneScheduleStep(
                    mode="eco",
                    target_c=z.eco_heat_c,
                    hrs_to_step_up=12.5 - 0.5 * k,
                    next_up_target_c=z.target_heat_c,
                )
                for z in zones
            ]
            for k in range(16)
        ]
        tel_night = TelemetrySnapshot(
            timestamp_utc=t_night,
            zone_temps={"living_room": 21.92, "kuba": 19.68, "bedroom": 19.30},
            zone_humidities={},
            valve_open={z.id: False for z in zones},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=23.0,
            flow_out_temp=23.0,
            outdoor_temp=0.5,
            cloud_coverage_pct=85.0,
            weather_condition="cloudy",
        )
        dec_night = opt.decide(
            cfg,
            obs_morn,
            tel_night,
            [ForecastStep(t_night + timedelta(hours=h), 0.5, 85.0, "cloudy") for h in range(1, 9)],
            {z.id: False for z in zones},
            {},
            t_night.timestamp(),
            season_mode="heating",
            schedule_enabled=True,
            local_tz_name="Europe/Warsaw",
            zone_schedule_h=sched_night,
            adaptive_cold_setback=False,
        )
        assert dec_night.effective_upper_target_c["kuba"] <= 19.86


def test_probe_actions_heat_piggyback_and_cool_overrides():
    from engine.probe import ZoneProbeAction

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.living_t",
            valve_entities=["switch.living_v"],
            hydraulic_weight=3.0,
            target_heat_c=21.5,
        ),
        ZoneConfig(
            id="gym",
            name="Gym",
            temp_entity="sensor.gym_t",
            valve_entities=["switch.gym_v"],
            hydraulic_weight=2.0,
            target_heat_c=20.0,
        ),
    ]
    cfg = SystemConfig(
        latitude=52.2,
        longitude=21.0,
        zones=zones,
        tuning=TuningConfig(
            always_on_weight=0.0,
            min_safe_flow_weight=3.5,
            min_safe_flow_mode="when_active",
        ),
    )
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    fcast = [ForecastStep(t0 + timedelta(hours=h), 2.0, 80.0, "cloudy") for h in range(1, 9)]

    # 1) Non-piggyback probe_heat when living is already warm -> opens gym, demands HP, pads living for min_safe_flow
    obs1 = CoupledThermalObserver(cfg, {"living": 24.0, "gym": 19.0})
    tel1 = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 24.0, "gym": 19.0},
        zone_humidities={},
        valve_open={"living": False, "gym": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=80.0,
        weather_condition="cloudy",
    )
    dec1 = opt.decide(
        cfg,
        obs1,
        tel1,
        fcast,
        {"living": False, "gym": False},
        {},
        t0.timestamp(),
        season_mode="heating",
        probe_actions={
            "gym": ZoneProbeAction("gym", "heat", force_valve=True, piggyback_only=False, exclude_from_safe_flow_padding=False)
        },
    )
    assert dec1.recommended_valves["gym"] is True
    assert dec1.zone_reasons["gym"] == "probe_heat"
    assert dec1.thermal_demand is True
    assert dec1.recommended_valves["living"] is True
    assert dec1.zone_reasons["living"] == "min_safe_flow_hold"

    # 2) Piggyback probe_heat when no other zone calls for heat -> waits closed
    dec2 = opt.decide(
        cfg,
        obs1,
        tel1,
        fcast,
        {"living": False, "gym": False},
        {},
        t0.timestamp(),
        season_mode="heating",
        probe_actions={
            "gym": ZoneProbeAction("gym", "heat", force_valve=True, piggyback_only=True, exclude_from_safe_flow_padding=False)
        },
    )
    assert dec2.recommended_valves["gym"] is False
    assert dec2.zone_reasons["gym"] == "probe_heat_waiting_hp"
    assert dec2.thermal_demand is False

    # 3) Piggyback probe_heat when living IS cold and demanding heat -> opens gym as piggyback
    obs3 = CoupledThermalObserver(cfg, {"living": 19.0, "gym": 19.0})
    tel3 = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 19.0, "gym": 19.0},
        zone_humidities={},
        valve_open={"living": False, "gym": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=80.0,
        weather_condition="cloudy",
    )
    dec3 = opt.decide(
        cfg,
        obs3,
        tel3,
        fcast,
        {"living": False, "gym": False},
        {},
        t0.timestamp(),
        season_mode="heating",
        probe_actions={
            "gym": ZoneProbeAction("gym", "heat", force_valve=True, piggyback_only=True, exclude_from_safe_flow_padding=False)
        },
    )
    assert dec3.recommended_valves["living"] is True
    assert dec3.recommended_valves["gym"] is True
    assert dec3.zone_reasons["gym"] == "probe_heat_piggyback"

    # 4) probe_cool -> forced closed and NOT padded by min_safe_flow_hold even when living is open (< 3.5)
    dec4 = opt.decide(
        cfg,
        obs3,
        tel3,
        fcast,
        {"living": True, "gym": False},
        {},
        t0.timestamp(),
        season_mode="heating",
        probe_actions={
            "gym": ZoneProbeAction("gym", "cool", force_valve=False, piggyback_only=False, exclude_from_safe_flow_padding=True)
        },
    )
    assert dec4.recommended_valves["gym"] is False
    assert dec4.zone_reasons["gym"] == "probe_cool"


def test_guided_probe_all_zones_end_to_end_no_deadlock():
    from engine.probe import create_guided_probe, step_guided_probe

    zones = [
        ZoneConfig("living", "Living", "s.t_l", ["v.l"], hydraulic_weight=2.0, target_heat_c=21.0),
        ZoneConfig("kitchen", "Kitchen", "s.t_k", ["v.k"], hydraulic_weight=2.0, target_heat_c=21.0),
        ZoneConfig("bedroom", "Bedroom", "s.t_b", ["v.b"], hydraulic_weight=2.0, target_heat_c=21.0),
    ]
    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=zones,
        uncontrolled_zones=[],
        windows=[],
        gains=[],
        couplings=[],
        tuning=TuningConfig(always_on_weight=0.0, min_safe_flow_weight=3.5, min_active_flow_weight=3.5),
    )
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc)
    fcast = [ForecastStep(t0 + timedelta(hours=h), 2.0, 80.0, "cloudy") for h in range(1, 9)]
    temps = {"living": 20.8, "kitchen": 20.8, "bedroom": 20.8}
    targets = {"living": 21.0, "kitchen": 21.0, "bedroom": 21.0}
    obs = CoupledThermalObserver(cfg, temps)

    # 1) piggyback_only=True while HP is idle -> step_guided_probe returns {}, normal MPC opens cold zones (no deadlock)
    gp_pb = create_guided_probe(
        ["living", "kitchen", "bedroom"],
        {"living": 2.0, "kitchen": 2.0, "bedroom": 2.0},
        t0.timestamp(),
        always_on_weight=0.0,
        min_flow_weight=3.5,
        piggyback_only=True,
    )
    _, acts_idle = step_guided_probe(gp_pb, t0.timestamp() + 300.0, temps, targets, piggyback_heating_active=False)
    assert acts_idle == {}
    tel_idle = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps,
        zone_humidities={},
        valve_open={"living": False, "kitchen": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    dec_idle = opt.decide(cfg, obs, tel_idle, fcast, {"living": False, "kitchen": False, "bedroom": False}, {}, t0.timestamp(), season_mode="heating", probe_actions=acts_idle)
    assert any(dec_idle.recommended_valves.values())
    assert dec_idle.thermal_demand is True

    # 2) piggyback_only=True while HP is heating -> active subset opens (weight >= 3.5), inactive closes
    _, acts_active = step_guided_probe(gp_pb, t0.timestamp() + 600.0, temps, targets, piggyback_heating_active=True)
    dec_active = opt.decide(cfg, obs, tel_idle, fcast, {"living": True, "kitchen": True, "bedroom": False}, {}, t0.timestamp(), season_mode="heating", probe_actions=acts_active)
    assert dec_active.recommended_valves["living"] is True
    assert dec_active.recommended_valves["kitchen"] is True
    assert dec_active.recommended_valves["bedroom"] is False
    open_w = sum(z.hydraulic_weight for z in zones if dec_active.recommended_valves[z.id])
    assert open_w >= 3.5

    # 3) piggyback_only=False -> opens active subset directly even when HP is idle
    gp_direct = create_guided_probe(
        ["living", "kitchen", "bedroom"],
        {"living": 2.0, "kitchen": 2.0, "bedroom": 2.0},
        t0.timestamp(),
        always_on_weight=0.0,
        min_flow_weight=3.5,
        piggyback_only=False,
    )
    _, acts_direct = step_guided_probe(gp_direct, t0.timestamp() + 300.0, temps, targets, piggyback_heating_active=False)
    dec_direct = opt.decide(cfg, obs, tel_idle, fcast, {"living": False, "kitchen": False, "bedroom": False}, {}, t0.timestamp(), season_mode="heating", probe_actions=acts_direct)
    assert dec_direct.recommended_valves["living"] is True
    assert dec_direct.recommended_valves["kitchen"] is True
    assert dec_direct.recommended_valves["bedroom"] is False


def test_fixed_speed_cycle_start_co_opening_with_mild_weather_headroom():
    """Fixed-speed HP co-opens ready comfort zones even if 1 commit step pushes peak slightly past high_h."""
    cfg = _build_test_cfg()
    # Set pola just below comfort (21.50 - 0.08 = 21.42) with warm slab so 1 commit step nudges peak ~0.04C > high_h (21.65),
    # while living is calling below lower bound (21.25 < 21.45).
    obs = CoupledThermalObserver(cfg, {"living": 21.25, "office": 22.2, "pola": 21.42})
    obs.t_slab = [21.6, 22.3, 21.85]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 12, 17, 17, 0, tzinfo=timezone.utc)
    cur_valves = {"living": False, "office": False, "pola": False}
    last_chg = {"living": 0.0, "office": 0.0, "pola": 0.0}
    fc = [ForecastStep(t0 + timedelta(hours=h), 5.0, 80.0, "cloudy") for h in range(1, 9)]

    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.25, "office": 22.2, "pola": 21.42},
        zone_humidities={},
        valve_open=cur_valves,
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=5.0,
        cloud_coverage_pct=80.0,
        weather_condition="cloudy",
    )
    dec = opt.decide(cfg, obs, tel, fc, cur_valves, last_chg, t0.timestamp(), season_mode="heating")
    assert dec.recommended_valves["living"] is True
    assert dec.recommended_valves["pola"] is True
    assert dec.recommended_valves["office"] is False


def _make_dwell_bypass_setup(
    *,
    zones: list[ZoneConfig],
    temps: dict[str, float],
    slabs: list[float],
    cur_valves: dict[str, bool],
    last_change_ago_s: float = 300.0,
    outdoor_temp: float = 5.0,
    gains=None,
    min_safe_flow_weight: float = 0.0,
    min_safe_flow_mode: str = "always",
    mid_cycle_close_penalty: float = 0.0,
    switch_penalty: float = 0.015,
    always_on_weight: float = 6.0,
):
    from engine.models import GainConfig

    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        gains=gains or [],
        tuning=TuningConfig(
            always_on_weight=always_on_weight,
            min_active_flow_weight=0.0,
            min_safe_flow_weight=min_safe_flow_weight,
            min_safe_flow_mode=min_safe_flow_mode,
            min_dwell_minutes=25,
            switch_penalty=switch_penalty,
            mid_cycle_close_penalty=mid_cycle_close_penalty,
            cold_keep_open_bonus=0.0,
        ),
    )
    t0 = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    obs = CoupledThermalObserver(cfg, temps)
    obs.t_slab = slabs[:]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps=temps,
        zone_humidities={},
        valve_open=cur_valves,
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=6000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=outdoor_temp,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
        heating_cycle_age_s=last_change_ago_s,
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), outdoor_temp, 90.0, "cloudy") for h in range(1, 9)]
    last_chg = {z.id: t0.timestamp() - last_change_ago_s for z in zones}
    return cfg, obs, tel, fc, last_chg, t0, GainConfig


def test_gain_dwell_bypass_fireplace_spike_closes_during_dwell():
    """Sustained radiant fireplace spike shortly after opening bypasses dwell and reports overheat_guard."""
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=4.0,
            c_slab_mj_k=12.0,
            c_air_mj_k=2.5,
            g_sa_wk=280.0,
            u_out_wk=20.0,
            target_heat_c=21.5,
        ),
        ZoneConfig(
            id="bed",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
            c_slab_mj_k=7.5,
            c_air_mj_k=1.2,
            g_sa_wk=190.0,
            u_out_wk=12.0,
            target_heat_c=21.0,
        ),
    ]
    from engine.models import GainConfig

    fireplace = GainConfig(
        id="fireplace",
        name="Fireplace",
        zone_id="living",
        entity_id="binary_sensor.fireplace",
        gain_type="state_step",
        fixed_watts=3500.0,
        is_radiant=True,
    )
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"living": 21.45, "bed": 20.9},
        slabs=[21.9, 21.2],
        cur_valves={"living": True, "bed": False},
        gains=[fireplace],
        mid_cycle_close_penalty=0.5,
    )
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "bed": False},
        last_chg,
        t0.timestamp(),
        season_mode="heating",
        gain_watts_now={"fireplace": 3500.0},
    )
    assert dec.recommended_valves["living"] is False
    assert dec.zone_reasons["living"] == "overheat_guard"


def test_gain_dwell_bypass_pc_spike_small_office_preventable_overheat():
    """Sustained 400 W PC load in a small office bypasses dwell when keeping open overheats."""
    from engine.models import GainConfig
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _compute_gain_dwell_bypass

    zones = [
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.5,
            c_slab_mj_k=4.0,
            c_air_mj_k=0.8,
            g_sa_wk=120.0,
            u_out_wk=8.0,
            target_heat_c=21.5,
        ),
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=6.0,
            c_slab_mj_k=15.0,
            c_air_mj_k=3.0,
            g_sa_wk=350.0,
            u_out_wk=24.0,
            target_heat_c=21.5,
        ),
    ]
    pc = GainConfig(
        id="pc",
        name="Office PC",
        zone_id="office",
        entity_id="sensor.pc_power",
        gain_type="power_sensor",
        thermal_lag_min=60.0,
    )
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"office": 21.55, "living": 21.0},
        slabs=[21.95, 22.0],
        cur_valves={"office": True, "living": True},
        gains=[pc],
    )
    opt = HydronicMPCOptimizer()
    t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_h = opt._build_horizon_inputs(
        cfg, obs, tel, fc, {}, gain_watts_now={"pc": 400.0}
    )
    ctx = build_heating_context(
        cfg,
        obs,
        tel,
        t_out_h,
        q_sol_h,
        q_int_h,
        mean_ghi,
        hrs,
        pv_h,
        False,
        {"office": True, "living": True},
        last_chg,
        t0.timestamp(),
    )
    bounds = build_comfort_bounds(ctx)
    bypass = _compute_gain_dwell_bypass(ctx, bounds)
    assert bypass[0] is True
    assert bypass[1] is False

    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"office": True, "living": True},
        last_chg,
        t0.timestamp(),
        season_mode="heating",
        gain_watts_now={"pc": 400.0},
    )
    assert dec.recommended_valves["office"] is False
    assert dec.zone_reasons["office"] == "overheat_guard"


def test_gain_dwell_bypass_ignores_short_kettle_burst():
    """High instantaneous power with short learned persistence must NOT bypass dwell."""
    from engine.gain_persistence import GainPersistenceProfile, SURVIVAL_LAGS_H
    from engine.models import GainConfig
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _compute_gain_dwell_bypass

    zones = [
        ZoneConfig(
            id="kitchen",
            name="Kitchen",
            temp_entity="sensor.t_kit",
            valve_entities=["switch.v_kit"],
            hydraulic_weight=2.0,
            c_slab_mj_k=6.0,
            c_air_mj_k=1.2,
            g_sa_wk=180.0,
            u_out_wk=10.0,
            target_heat_c=21.5,
        ),
    ]
    kettle = GainConfig(
        id="kettle",
        name="Kettle",
        zone_id="kitchen",
        entity_id="sensor.kettle_power",
        gain_type="power_sensor",
        thermal_lag_min=5.0,
    )
    profile = GainPersistenceProfile(
        gain_id="kettle",
        entity_id="sensor.kettle_power",
        days_observed=14.0,
        duty_cycle=0.05,
        p_active_w=2000.0,
        active_threshold_w=50.0,
        n_eff=20.0,
        survival_lags_h=list(SURVIVAL_LAGS_H),
        survival_probs=[0.01] * len(SURVIVAL_LAGS_H),
    )
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"kitchen": 21.55},
        slabs=[22.0],
        cur_valves={"kitchen": True},
        gains=[kettle],
    )
    opt = HydronicMPCOptimizer()
    t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_h = opt._build_horizon_inputs(
        cfg,
        obs,
        tel,
        fc,
        {},
        gain_watts_now={"kettle": 2000.0},
        gain_profiles={"kettle": profile},
    )
    ctx = build_heating_context(
        cfg,
        obs,
        tel,
        t_out_h,
        q_sol_h,
        q_int_h,
        mean_ghi,
        hrs,
        pv_h,
        False,
        {"kitchen": True},
        last_chg,
        t0.timestamp(),
    )
    bounds = build_comfort_bounds(ctx)
    bypass = _compute_gain_dwell_bypass(ctx, bounds)
    assert bypass == [False]


def test_gain_dwell_bypass_ignores_low_background_gain():
    """A 150 W TV in a large 2.5 MJ/K living room is below the zone-scaled threshold."""
    from engine.models import GainConfig
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _compute_gain_dwell_bypass

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=4.0,
            c_slab_mj_k=12.0,
            c_air_mj_k=2.5,
            g_sa_wk=280.0,
            u_out_wk=15.0,
            target_heat_c=21.5,
        ),
    ]
    tv = GainConfig(
        id="tv",
        name="TV",
        zone_id="living",
        entity_id="sensor.tv_power",
        gain_type="power_sensor",
        thermal_lag_min=60.0,
    )
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"living": 21.6},
        slabs=[22.2],
        cur_valves={"living": True},
        gains=[tv],
    )
    opt = HydronicMPCOptimizer()
    t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_h = opt._build_horizon_inputs(
        cfg, obs, tel, fc, {}, gain_watts_now={"tv": 150.0}
    )
    ctx = build_heating_context(
        cfg,
        obs,
        tel,
        t_out_h,
        q_sol_h,
        q_int_h,
        mean_ghi,
        hrs,
        pv_h,
        False,
        {"living": True},
        last_chg,
        t0.timestamp(),
    )
    bounds = build_comfort_bounds(ctx)
    assert _compute_gain_dwell_bypass(ctx, bounds) == [False]


def test_gain_dwell_bypass_ignores_cold_room_without_overheat():
    """High sustained gain in a cold room with no predicted overheat does NOT bypass dwell."""
    from engine.models import GainConfig
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _compute_gain_dwell_bypass

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=4.0,
            c_slab_mj_k=20.0,
            c_air_mj_k=3.0,
            g_sa_wk=400.0,
            u_out_wk=30.0,
            target_heat_c=22.0,
        ),
    ]
    pc = GainConfig(
        id="pc",
        name="Heater",
        zone_id="living",
        entity_id="sensor.heater_power",
        gain_type="state_step",
        fixed_watts=500.0,
        thermal_lag_min=60.0,
    )
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"living": 18.0},
        slabs=[18.2],
        cur_valves={"living": True},
        outdoor_temp=-5.0,
        gains=[pc],
    )
    opt = HydronicMPCOptimizer()
    t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_h = opt._build_horizon_inputs(
        cfg, obs, tel, fc, {}, gain_watts_now={"pc": 500.0}
    )
    ctx = build_heating_context(
        cfg,
        obs,
        tel,
        t_out_h,
        q_sol_h,
        q_int_h,
        mean_ghi,
        hrs,
        pv_h,
        False,
        {"living": True},
        last_chg,
        t0.timestamp(),
    )
    bounds = build_comfort_bounds(ctx)
    assert _compute_gain_dwell_bypass(ctx, bounds) == [False]


def test_gain_dwell_bypass_keeps_switch_penalty_and_skips_mid_cycle_close_penalty():
    """_score_candidate_terminal still applies switch_penalty while skipping dwell and mid_cycle_close."""
    from engine.models import GainConfig
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _score_candidate_terminal

    zones = [
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=2.0,
            c_slab_mj_k=4.0,
            c_air_mj_k=0.8,
            g_sa_wk=120.0,
            u_out_wk=8.0,
            target_heat_c=21.5,
        ),
    ]
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"office": 21.4},
        slabs=[21.7],
        cur_valves={"office": True},
        switch_penalty=0.05,
        mid_cycle_close_penalty=0.4,
    )
    opt = HydronicMPCOptimizer()
    t_out_h, q_sol_h, q_int_h, mean_ghi, hrs, pv_h = opt._build_horizon_inputs(
        cfg, obs, tel, fc, {}, gain_watts_now={}
    )
    ctx = build_heating_context(
        cfg,
        obs,
        tel,
        t_out_h,
        q_sol_h,
        q_int_h,
        mean_ghi,
        hrs,
        pv_h,
        False,
        {"office": True},
        last_chg,
        t0.timestamp(),
    )
    bounds = build_comfort_bounds(ctx)
    close_cost_no_bypass = _score_candidate_terminal(
        ctx, bounds, [False], [21.5], False, [False], gain_dwell_bypass=[False]
    )
    close_cost_bypass = _score_candidate_terminal(
        ctx, bounds, [False], [21.5], False, [False], gain_dwell_bypass=[True]
    )
    # Without bypass: switch_penalty (0.05) + dwell (0.35) + mid_cycle_close (0.40) = 0.80
    assert abs(close_cost_no_bypass - 0.80) < 1e-9
    # With bypass: only switch_penalty (0.05)
    assert abs(close_cost_bypass - 0.05) < 1e-9


def test_gain_dwell_bypass_respects_safe_flow_and_avoids_dwell_hold_open_label():
    """Hard min_safe_flow_weight keeps the valve open and does not mislabel it dwell_hold_open."""
    from engine.models import GainConfig

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=4.0,
            c_slab_mj_k=12.0,
            c_air_mj_k=2.5,
            g_sa_wk=280.0,
            u_out_wk=20.0,
            target_heat_c=21.5,
        ),
    ]
    fireplace = GainConfig(
        id="fireplace",
        name="Fireplace",
        zone_id="living",
        entity_id="binary_sensor.fireplace",
        gain_type="state_step",
        fixed_watts=3500.0,
        is_radiant=True,
    )
    cfg, obs, tel, fc, last_chg, t0, _ = _make_dwell_bypass_setup(
        zones=zones,
        temps={"living": 21.55},
        slabs=[21.9],
        cur_valves={"living": True},
        gains=[fireplace],
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="always",
    )
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True},
        last_chg,
        t0.timestamp(),
        season_mode="heating",
        gain_watts_now={"fireplace": 3500.0},
    )
    assert dec.recommended_valves["living"] is True
    assert dec.zone_reasons["living"] == "min_safe_flow_hold"


def test_solo_small_zone_closes_instead_of_flow_buddy_when_idle():
    """Already-open solo sub-min_active_flow zone at target closes instead of staying stranded."""
    cfg = _build_test_cfg()
    # office weight=0.8 < min_active_flow_weight=2.5; cur_op=21.65 >= low(21.45), dwell elapsed
    obs = CoupledThermalObserver(cfg, {"living": 22.8, "office": 21.65, "pola": 22.6})
    obs.t_slab = [23.0, 21.8, 22.8]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.8, "office": 21.65, "pola": 22.6},
        zone_humidities={},
        valve_open={"living": False, "office": True, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=10.0,
        cloud_coverage_pct=85.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 10.0, 85.0, "cloudy") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": True, "pola": False},
        {"living": now_ts - 7200.0, "office": now_ts - 7200.0, "pola": now_ts - 7200.0},
        now_ts,
        season_mode="heating",
    )
    assert dec.recommended_valves["office"] is False


def test_post_dhw_align_blocked_during_down_1h_and_solo_large_zone_labeled_deadband_hold():
    """post_dhw_align must not fire within 1h of eco setback; solo open deadband zone gets deadband_hold."""
    cfg = _build_test_cfg()
    cfg.tuning.post_dhw_bonus_enabled = True
    cfg.zones[0].night_setback_c = 1.0  # living has setback -> down_1h at 22:30 local (21:30 UTC)
    cfg.zones[1].night_setback_c = 1.0
    t_pre_eco = datetime(2026, 11, 24, 21, 35, tzinfo=timezone.utc)  # 22:35 CET, 55m before 23:30
    obs = CoupledThermalObserver(cfg, {"living": 22.00, "office": 21.80, "pola": 22.60})
    obs.t_slab = [22.1, 21.9, 22.8]
    fc = [ForecastStep(t_pre_eco + timedelta(hours=h), 12.0, 90.0, "cloudy") for h in range(1, 9)]
    tel = TelemetrySnapshot(
        timestamp_utc=t_pre_eco,
        zone_temps={"living": 22.00, "office": 21.80, "pola": 22.60},
        zone_humidities={},
        valve_open={"living": False, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=12.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
        seconds_since_dhw_end=720.0,
    )
    opt = HydronicMPCOptimizer()
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False, "pola": False},
        {},
        t_pre_eco.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
    )
    assert dec.recommended_valves["living"] is False
    assert dec.zone_reasons["living"] != "post_dhw_align"

    # Solo large zone (weight=4.0 >= min_active_flow_weight=2.5) held open in deadband
    # by switch_penalty with no other zones open -> labeled deadband_hold, not flow_buddy.
    cfg2 = _build_test_cfg()
    cfg2.tuning.mid_cycle_close_penalty = 0.0
    obs2 = CoupledThermalObserver(cfg2, {"living": 22.02, "office": 22.50, "pola": 22.50})
    obs2.t_slab = [22.10, 22.60, 22.60]
    t_day = datetime(2026, 11, 24, 17, 0, tzinfo=timezone.utc)
    fc2 = [ForecastStep(t_day + timedelta(hours=h), 12.0, 90.0, "cloudy") for h in range(1, 9)]
    tel2 = TelemetrySnapshot(
        timestamp_utc=t_day,
        zone_temps={"living": 22.02, "office": 22.50, "pola": 22.50},
        zone_humidities={},
        valve_open={"living": True, "office": False, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=12.0,
        cloud_coverage_pct=90.0,
        weather_condition="cloudy",
    )
    dec2 = opt.decide(
        cfg2,
        obs2,
        tel2,
        fc2,
        {"living": True, "office": False, "pola": False},
        {"living": t_day.timestamp() - 7200.0},
        t_day.timestamp(),
        season_mode="heating",
        schedule_enabled=False,
    )
    assert dec2.recommended_valves["living"] is True
    assert dec2.zone_reasons["living"] == "deadband_hold"


def test_modulating_idle_solo_small_zone_closes_instead_of_sticking():
    """In modulating mode with 0 < min_flow_scale < 0.75, idle solo small zone still closes."""
    cfg = _build_test_cfg()
    cfg.tuning.heat_source_type = "ashp_modulating"
    cfg.tuning.hp_modulation_type = "modulating"
    cfg.tuning.nominal_hp_power_w = 10000.0
    cfg.tuning.min_hp_power_w = 3500.0
    # Give office weight=2.0 -> ~1667W vs 3500W -> cand_low_load_scale ~0.52 (< 0.75)
    cfg.zones[1].hydraulic_weight = 2.0
    obs = CoupledThermalObserver(cfg, {"living": 22.8, "office": 21.65, "pola": 22.6})
    obs.t_slab = [23.0, 21.8, 22.8]
    opt = HydronicMPCOptimizer()
    t0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.8, "office": 21.65, "pola": 22.6},
        zone_humidities={},
        valve_open={"living": False, "office": True, "pola": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=10.0,
        cloud_coverage_pct=85.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(t0 + timedelta(hours=h), 10.0, 85.0, "cloudy") for h in range(1, 9)]
    dec = opt.decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": True, "pola": False},
        {"living": now_ts - 7200.0, "office": now_ts - 7200.0, "pola": now_ts - 7200.0},
        now_ts,
        season_mode="heating",
    )
    assert dec.recommended_valves["office"] is False













