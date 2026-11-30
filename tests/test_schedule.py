"""Tests for unified schedule evaluation, lookahead, and MPC optimizer integration."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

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
from engine.observer import CoupledThermalObserver  # noqa: E402
from engine.optimizer import HydronicMPCOptimizer  # noqa: E402
from engine.schedule import (  # noqa: E402
    build_zone_schedule_horizon,
    evaluate_ha_schedule_at,
    evaluate_scheduler_card_at,
    make_scheduler_card_evaluator,
)


def test_scheduler_card_and_ha_schedule_evaluation():
    # Workday scheduler card with preset + set_temperature actions
    attrs = {
        "weekdays": ["workday"],
        "timeslots": ["00:00:00 - 07:00:00", "07:00:00 - 16:00:00", "16:00:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_temperature", "data": {"temperature": 22.4}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }
    tz = ZoneInfo("Europe/Warsaw")
    # 2026-11-27 is Friday (workday)
    assert evaluate_scheduler_card_at(attrs, datetime(2026, 11, 27, 6, 30, tzinfo=tz), 22.5, 21.2) == (21.2, "eco")
    assert evaluate_scheduler_card_at(attrs, datetime(2026, 11, 27, 10, 0, tzinfo=tz), 22.5, 21.2) == (22.4, "comfort")
    # Weekend returns None directly, and make_scheduler_card_evaluator falls back to eco
    assert evaluate_scheduler_card_at(attrs, datetime(2026, 11, 28, 10, 0, tzinfo=tz), 22.5, 21.2) is None
    ev = make_scheduler_card_evaluator([attrs], 22.5, 21.2)
    assert ev(datetime(2026, 11, 28, 10, 0, tzinfo=tz)) == (21.2, "eco")

    # Native HA schedule.get_schedule weekly blocks
    week_blocks = {
        "friday": [
            {"from": "16:00:00", "to": "22:30:00"},
        ],
        "saturday": [
            {"from": "09:00:00", "to": "22:00:00", "data": {"temperature": 23.0}},
        ],
    }
    assert evaluate_ha_schedule_at(week_blocks, datetime(2026, 11, 27, 14, 0, tzinfo=tz), 22.0, 21.0) == (21.0, "eco")
    assert evaluate_ha_schedule_at(week_blocks, datetime(2026, 11, 27, 18, 0, tzinfo=tz), 22.0, 21.0) == (22.0, "comfort")
    assert evaluate_ha_schedule_at(week_blocks, datetime(2026, 11, 28, 12, 0, tzinfo=tz), 22.0, 21.0) == (23.0, "comfort")


def test_build_zone_schedule_horizon_lead_times_and_override():
    tz = ZoneInfo("Europe/Warsaw")
    attrs = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 16:00:00", "16:00:00 - 22:00:00", "22:00:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }
    ev = make_scheduler_card_evaluator([attrs], 22.5, 21.0)
    t0 = datetime(2026, 11, 27, 13, 0, tzinfo=tz)
    dts = [t0 + timedelta(minutes=30 * k) for k in range(16)]

    # 1) Normal eco at 13:00 -> sees step-up at 16:00 (3.0 h ahead)
    h_eco = build_zone_schedule_horizon(dts, ev, 22.5, 21.0, "eco")
    assert h_eco[0].mode == "eco"
    assert h_eco[0].target_c == 21.0
    assert h_eco[0].hrs_to_step_up == 3.0
    assert h_eco[0].next_up_target_c == 22.5
    # At step k=10 (18:00, inside Comfort) -> sees step-down at 22:00 (4.0 h ahead)
    assert h_eco[10].mode == "comfort"
    assert h_eco[10].hrs_to_step_down == 4.0

    # 2) Manual Comfort override at 13:00 holds Comfort until next transition (16:00)
    h_ov = build_zone_schedule_horizon(dts, ev, 22.5, 21.0, "comfort")
    assert h_ov[0].mode == "comfort"
    assert h_ov[0].target_c == 22.5
    assert h_ov[6].mode == "comfort"  # 16:00Comfort block continues cleanly

    # 3) No external schedule -> constant Comfort 24/7 by default
    h_const = build_zone_schedule_horizon(dts, None, 22.5, 21.0, "comfort")
    assert all(s.mode == "comfort" and s.target_c == 22.5 and s.hrs_to_step_up is None for s in h_const)


def test_optimizer_unified_schedule_ramp_anti_overheat_and_adaptive_cold():
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=6.0,
            c_slab_mj_k=24.0,
            c_air_mj_k=8.0,
            g_sa_wk=520.0,
            u_out_wk=24.0,
            target_heat_c=22.5,
            eco_heat_c=21.2,
            night_setback_c=0.0,
        )
    ]
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=zones,
        tuning=TuningConfig(
            min_active_flow_weight=4.5,
            deadband_c=0.15,
            solar_morning_forgiveness_c=0.0,
        ),
    )
    opt = HydronicMPCOptimizer()
    tz = ZoneInfo("Europe/Warsaw")

    # A) 13:00 local with step-up to 22.5 at 15:00 (2.0h <= sync_ramp_h) -> pre-heat ramp opens valve!
    t_ramp = datetime(2026, 11, 27, 13, 0, tzinfo=tz)
    dts_ramp = [t_ramp if k == 0 else t_ramp + timedelta(minutes=int((k + 0.5) * 30)) for k in range(16)]
    attrs_ramp = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 15:00:00", "15:00:00 - 22:00:00", "22:00:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }
    ev_ramp = make_scheduler_card_evaluator([attrs_ramp], 22.5, 21.2)
    sched_ramp = [[s] for s in build_zone_schedule_horizon(dts_ramp, ev_ramp, 22.5, 21.2, "eco")]

    obs = CoupledThermalObserver(cfg, {"living": 21.4})
    obs.t_slab = [21.4]
    tel = TelemetrySnapshot(
        timestamp_utc=t_ramp.astimezone(timezone.utc),
        zone_temps={"living": 21.4},
        zone_humidities={},
        valve_open={"living": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    fc = [ForecastStep(tel.timestamp_utc + timedelta(hours=h), 2.0, 100.0, "cloudy") for h in range(1, 9)]
    dec_ramp = opt.decide(
        cfg, obs, tel, fc, {"living": False}, {}, tel.timestamp_utc.timestamp(),
        season_mode="heating", schedule_enabled=True, local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_ramp, adaptive_cold_setback=False,
    )
    assert dec_ramp.recommended_valves["living"] is True
    assert dec_ramp.zone_reasons["living"] in ("ramp_co_open", "heating_demand")

    # B) Late Comfort 0.5h before Eco step-down -> upper bound tightens to target + 0.08
    t_late = datetime(2026, 11, 27, 21, 30, tzinfo=tz)
    dts_late = [t_late if k == 0 else t_late + timedelta(minutes=int((k + 0.5) * 30)) for k in range(16)]
    sched_late = [[s] for s in build_zone_schedule_horizon(dts_late, ev_ramp, 22.5, 21.2, "comfort")]
    tel_late = TelemetrySnapshot(
        timestamp_utc=t_late.astimezone(timezone.utc),
        zone_temps={"living": 22.45},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=8000.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    dec_late = opt.decide(
        cfg, obs, tel_late, fc, {"living": True}, {}, tel_late.timestamp_utc.timestamp(),
        season_mode="heating", schedule_enabled=True, local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_late, adaptive_cold_setback=False,
    )
    assert dec_late.effective_upper_target_c["living"] == 22.58

    # C) adaptive_cold_setback toggle at -10 °C: False keeps full 21.2, True shrinks setback
    t_night = datetime(2026, 11, 27, 23, 0, tzinfo=tz)
    dts_night = [t_night if k == 0 else t_night + timedelta(minutes=int((k + 0.5) * 30)) for k in range(16)]
    sched_night = [[s] for s in build_zone_schedule_horizon(dts_night, ev_ramp, 22.5, 21.2, "eco")]
    fc_cold = [ForecastStep(t_night.astimezone(timezone.utc) + timedelta(hours=h), -10.0, 100.0, "cloudy") for h in range(1, 9)]
    tel_cold = TelemetrySnapshot(
        timestamp_utc=t_night.astimezone(timezone.utc),
        zone_temps={"living": 21.8},
        zone_humidities={},
        valve_open={"living": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-10.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    dec_strict = opt.decide(
        cfg, obs, tel_cold, fc_cold, {"living": False}, {}, tel_cold.timestamp_utc.timestamp(),
        season_mode="heating", schedule_enabled=True, local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_night, adaptive_cold_setback=False,
    )
    dec_adapt = opt.decide(
        cfg, obs, tel_cold, fc_cold, {"living": False}, {}, tel_cold.timestamp_utc.timestamp(),
        season_mode="heating", schedule_enabled=True, local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_night, adaptive_cold_setback=True,
    )
    assert dec_strict.effective_lower_target_c["living"] == 21.2
    assert dec_adapt.effective_lower_target_c["living"] > 21.8


def test_schedule_horizon_clock_alignment_refinement_flat_and_long_lookahead():
    tz = ZoneInfo("Europe/Warsaw")
    attrs_1600 = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 16:00:00", "16:00:00 - 23:30:00", "23:30:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }

    # 1) Non-aligned t0 (12:52:40) -> exact 16:00:00 transition
    ev = make_scheduler_card_evaluator([attrs_1600], 22.5, 21.0)
    t_unaligned = datetime(2026, 11, 28, 12, 52, 40, tzinfo=tz)
    dts_unaligned = [t_unaligned + timedelta(minutes=30 * k) for k in range(16)]
    h1 = build_zone_schedule_horizon(dts_unaligned, ev, 22.5, 21.0, "eco")
    assert h1[0].next_change_dt == datetime(2026, 11, 28, 16, 0, tzinfo=tz)
    assert h1[0].next_change_mode == "comfort"
    assert h1[0].next_change_is_flat is False

    # 2) Non-5-minute boundary (16:02:00) -> 1-min refinement resolves exact 16:02:00
    attrs_1602 = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 16:02:00", "16:02:00 - 23:30:00", "23:30:00 - 00:00:00"],
        "actions": attrs_1600["actions"],
    }
    ev_02 = make_scheduler_card_evaluator([attrs_1602], 22.5, 21.0)
    h2 = build_zone_schedule_horizon(dts_unaligned, ev_02, 22.5, 21.0, "eco")
    assert h2[0].next_change_dt == datetime(2026, 11, 28, 16, 2, tzinfo=tz)
    assert h2[0].next_change_mode == "comfort"
    assert h2[0].next_change_is_flat is False

    # 3) Equal comfort & eco (22.3 == 22.3) -> no MPC temp step, but flat preset transition visible
    ev_flat = make_scheduler_card_evaluator([attrs_1600], 22.3, 22.3)
    h_flat = build_zone_schedule_horizon(dts_unaligned, ev_flat, 22.3, 22.3, "eco")
    assert h_flat[0].hrs_to_step_up is None
    assert h_flat[0].hrs_to_step_down is None
    assert h_flat[0].next_change_dt == datetime(2026, 11, 28, 16, 0, tzinfo=tz)
    assert h_flat[0].next_change_mode == "comfort"
    assert h_flat[0].next_change_is_flat is True

    # 4) Transition >12h ahead (00:10 -> 16:00 = 15.83h): hrs_to_step_up stays None (12h MPC cutoff),
    # while diagnostic next_change_dt still resolves 16:00 within 24h display lookahead
    t_night = datetime(2026, 11, 28, 0, 10, tzinfo=tz)
    dts_night = [t_night + timedelta(minutes=30 * k) for k in range(16)]
    h_long = build_zone_schedule_horizon(dts_night, ev, 22.5, 21.0, "eco")
    assert h_long[0].hrs_to_step_up is None
    assert h_long[0].next_change_dt == datetime(2026, 11, 28, 16, 0, tzinfo=tz)
    assert h_long[0].next_change_mode == "comfort"
    assert h_long[0].next_change_is_flat is False


def test_preheat_ramp_upper_bound_and_per_zone_adaptive_cold_setback():
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=6.0,
            c_slab_mj_k=24.0,
            c_air_mj_k=8.0,
            g_sa_wk=520.0,
            u_out_wk=24.0,
            target_heat_c=22.5,
            eco_heat_c=21.2,
            adaptive_cold_setback=True,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=3.0,
            c_slab_mj_k=10.0,
            c_air_mj_k=4.0,
            g_sa_wk=220.0,
            u_out_wk=14.0,
            target_heat_c=20.0,
            eco_heat_c=18.8,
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
            solar_morning_forgiveness_c=0.0,
        ),
    )
    opt = HydronicMPCOptimizer()
    tz = ZoneInfo("Europe/Warsaw")
    attrs_sched = {
        "weekdays": ["daily"],
        "timeslots": ["00:00:00 - 15:00:00", "15:00:00 - 22:00:00", "22:00:00 - 00:00:00"],
        "actions": [
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
            {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
        ],
    }
    ev_liv = make_scheduler_card_evaluator([attrs_sched], 22.5, 21.2)
    ev_bed = make_scheduler_card_evaluator([attrs_sched], 20.0, 18.8)

    # 1) Pre-heat ramp upper bound tightens to exact comfort target (22.5, no +0.15 deadband)
    t_ramp = datetime(2026, 11, 27, 13, 0, tzinfo=tz)
    dts_ramp = [t_ramp if k == 0 else t_ramp + timedelta(minutes=int((k + 0.5) * 30)) for k in range(16)]
    h_liv_r = build_zone_schedule_horizon(dts_ramp, ev_liv, 22.5, 21.2, "eco")
    h_bed_r = build_zone_schedule_horizon(dts_ramp, ev_bed, 20.0, 18.8, "eco")
    sched_ramp = [[h_liv_r[k], h_bed_r[k]] for k in range(len(dts_ramp))]

    obs = CoupledThermalObserver(cfg, {"living": 21.4, "bedroom": 19.0})
    obs.t_slab = [21.4, 19.0]
    tel_r = TelemetrySnapshot(
        timestamp_utc=t_ramp.astimezone(timezone.utc),
        zone_temps={"living": 21.4, "bedroom": 19.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=2.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    fc_mild = [ForecastStep(tel_r.timestamp_utc + timedelta(hours=h), 2.0, 100.0, "cloudy") for h in range(1, 9)]
    dec_ramp = opt.decide(
        cfg, obs, tel_r, fc_mild, {"living": False, "bedroom": False}, {}, tel_r.timestamp_utc.timestamp(),
        season_mode="heating", schedule_enabled=True, local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_ramp, adaptive_cold_setback=True,
    )
    assert dec_ramp.effective_upper_target_c["living"] == 22.5

    # 2) At -10 °C night Eco hold with hub adaptive_cold_setback=True:
    # Living (adaptive=True) shrinks setback (>21.8), Bedroom (adaptive=False) cools all way to 18.8!
    t_night = datetime(2026, 11, 27, 23, 0, tzinfo=tz)
    dts_night = [t_night if k == 0 else t_night + timedelta(minutes=int((k + 0.5) * 30)) for k in range(16)]
    h_liv_n = build_zone_schedule_horizon(dts_night, ev_liv, 22.5, 21.2, "eco")
    h_bed_n = build_zone_schedule_horizon(dts_night, ev_bed, 20.0, 18.8, "eco")
    sched_night = [[h_liv_n[k], h_bed_n[k]] for k in range(len(dts_night))]

    obs_n = CoupledThermalObserver(cfg, {"living": 21.8, "bedroom": 19.3})
    obs_n.t_slab = [21.8, 19.3]
    tel_n = TelemetrySnapshot(
        timestamp_utc=t_night.astimezone(timezone.utc),
        zone_temps={"living": 21.8, "bedroom": 19.3},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.5,
        outdoor_temp=-10.0,
        cloud_coverage_pct=100.0,
        weather_condition="cloudy",
    )
    fc_cold = [ForecastStep(tel_n.timestamp_utc + timedelta(hours=h), -10.0, 100.0, "cloudy") for h in range(1, 9)]
    dec_night = opt.decide(
        cfg, obs_n, tel_n, fc_cold, {"living": False, "bedroom": False}, {}, tel_n.timestamp_utc.timestamp(),
        season_mode="heating", schedule_enabled=True, local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_night, adaptive_cold_setback=True,
    )
    assert dec_night.effective_lower_target_c["living"] > 21.8
    assert dec_night.effective_lower_target_c["bedroom"] == 18.8

