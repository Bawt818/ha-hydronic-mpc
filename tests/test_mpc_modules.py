"""Focused unit tests for the decomposed engine/mpc submodules."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.models import (  # noqa: E402
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from engine.mpc.bounds import (  # noqa: E402
    build_comfort_bounds,
    build_heating_context,
)
from engine.mpc.horizon import (  # noqa: E402
    compute_safe_flow_bounds,
    pad_to_safe_flow,
)
from engine.mpc.reasons import (  # noqa: E402
    apply_unhealthy_fallback,
    classify_schedule_phase,
    classify_zone_reasons,
)
from engine.mpc.rollout import (  # noqa: E402
    compute_step_ufh_power,
    run_coast_rollout,
)
from engine.observer import CoupledThermalObserver  # noqa: E402
from engine.schedule import ZoneScheduleStep  # noqa: E402


def _make_two_zone_system(**tuning_overrides) -> tuple[SystemConfig, CoupledThermalObserver]:
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.living",
            valve_entities=["switch.living"],
            hydraulic_weight=3.0,
            c_slab_mj_k=8.0,
            c_air_mj_k=1.5,
            g_sa_wk=200.0,
            u_out_wk=20.0,
            target_heat_c=21.5,
            night_setback_c=1.0,
            pv_precharge_max_c=0.45,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.office",
            valve_entities=["switch.office"],
            hydraulic_weight=2.0,
            c_slab_mj_k=5.0,
            c_air_mj_k=1.0,
            g_sa_wk=150.0,
            u_out_wk=14.0,
            target_heat_c=21.0,
            night_setback_c=0.0,
            pv_precharge_max_c=0.35,
        ),
    ]
    tuning = TuningConfig(**tuning_overrides)
    config = SystemConfig(latitude=52.23, longitude=21.01, zones=zones, tuning=tuning)
    obs = CoupledThermalObserver(config)
    obs.t_air = [21.5, 21.0]
    obs.t_slab = [22.0, 21.5]
    obs.d_bias = [0.0, 0.0]
    obs.t_out_slow = 5.0
    return config, obs


def _make_telemetry(
    ts: datetime,
    outdoor_temp: float = 5.0,
    compressor_on: bool = False,
    hp_status: str = "no_request",
    living_temp: float | None = 21.5,
    office_temp: float | None = 21.0,
    **kwargs,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp_utc=ts,
        zone_temps={"living": living_temp, "office": office_temp},
        zone_humidities={"living": 45.0, "office": 45.0},
        valve_open={"living": False, "office": False},
        compressor_on=compressor_on,
        hp_status=hp_status,
        hp_heat_output_w=kwargs.pop("hp_heat_output_w", 9000.0 if compressor_on else 0.0),
        flow_in_temp=28.0 if compressor_on else 22.0,
        flow_out_temp=25.0 if compressor_on else 22.0,
        outdoor_temp=outdoor_temp,
        **kwargs,
    )


def _make_ctx(
    config: SystemConfig,
    obs: CoupledThermalObserver,
    tel: TelemetrySnapshot,
    *,
    n_steps: int = 16,
    t_out_val: float = 5.0,
    q_sol_val: float = 0.0,
    mean_ghi: float = 200.0,
    local_hours: list[float] | None = None,
    pv_surplus: list[float] | None = None,
    schedule_enabled: bool = False,
    current_valves: dict[str, bool] | None = None,
    last_change_ts: dict[str, float] | None = None,
    now_ts: float = 10_000.0,
    zone_schedule_h: list[list[ZoneScheduleStep]] | None = None,
    adaptive_cold_setback: bool = True,
):
    n = len(config.zones)
    return build_heating_context(
        config=config,
        observer=obs,
        telemetry=tel,
        t_out_h=[t_out_val] * n_steps,
        q_sol_h=[[q_sol_val] * n for _ in range(n_steps)],
        q_int_h=[[0.0] * n for _ in range(n_steps)],
        mean_ghi=mean_ghi,
        step_local_hours=local_hours if local_hours is not None else [12.0 + 0.5 * k for k in range(n_steps)],
        pv_surplus_h=pv_surplus if pv_surplus is not None else [0.0] * n_steps,
        schedule_enabled=schedule_enabled,
        current_valves=current_valves or {"living": False, "office": False},
        last_change_ts=last_change_ts or {},
        now_ts=now_ts,
        zone_schedule_h=zone_schedule_h,
        adaptive_cold_setback=adaptive_cold_setback,
    )


def test_safe_flow_bounds_and_greedy_padding():
    config, _ = _make_two_zone_system(
        always_on_weight=0.0,
        min_safe_flow_weight=4.0,
        min_safe_flow_mode="when_active",
    )
    ao_w, need_w, eff_w, force_always = compute_safe_flow_bounds(
        config, eligible=[True, True], active_now=False
    )
    assert ao_w == 0.0
    assert need_w == 4.0
    assert eff_w == 4.0
    assert force_always is False

    _, _, eff_w_active, force_active = compute_safe_flow_bounds(
        config, eligible=[True, True], active_now=True
    )
    assert eff_w_active == 4.0
    assert force_active is True

    # Capped when only one zone (weight 2.0) is eligible
    _, _, eff_capped, _ = compute_safe_flow_bounds(
        config, eligible=[False, True], active_now=True
    )
    assert eff_capped == 2.0

    # Greedy padding picks highest priority first
    padded = pad_to_safe_flow(
        vec=[False, False],
        config=config,
        eligible=[True, True],
        min_ctrl_w=2.0,
        priorities=[0.1, 0.8],
    )
    assert padded == [False, True]


def test_build_comfort_bounds_adaptive_cold_setback_and_pv_precharge():
    ts = datetime(2026, 1, 15, 2, 0, tzinfo=timezone.utc)
    config, obs = _make_two_zone_system(deadband_c=0.15, pv_hp_elec_power_w=2000.0)

    # Very cold night (-7°C or below): adaptive cold setback scales setback down to 35%
    obs.t_out_slow = -8.0
    tel_cold = _make_telemetry(ts, outdoor_temp=-8.0)
    ctx_cold = _make_ctx(
        config,
        obs,
        tel_cold,
        t_out_val=-8.0,
        local_hours=[2.0 + 0.5 * k for k in range(16)],
        schedule_enabled=True,
        adaptive_cold_setback=True,
    )
    b_cold = build_comfort_bounds(ctx_cold)
    assert abs(b_cold.eff_setback_h[0][0] - 0.35) < 1e-6

    # Blended reference: 6h smoothed outdoor EMA (t_out_slow=5.0) + 25% forecast (-7.0) -> 2.0°C -> scale 0.935
    obs.t_out_slow = 5.0
    ctx_blend = _make_ctx(
        config,
        obs,
        _make_telemetry(ts, outdoor_temp=5.0),
        t_out_val=-7.0,
        local_hours=[2.0 + 0.5 * k for k in range(16)],
        schedule_enabled=True,
        adaptive_cold_setback=True,
    )
    b_blend = build_comfort_bounds(ctx_blend)
    expected_scale = 0.35 + 0.65 * ((2.0 + 7.0) / 10.0)
    assert abs(b_blend.eff_setback_h[0][0] - expected_scale) < 1e-6
    obs.t_out_slow = 5.0

    # Floor check: small setback (0.2°C) at -8°C -> max(0.35 * 0.2, 0.1) = 0.1°C
    config.zones[0].night_setback_c = 0.2
    b_floor = build_comfort_bounds(ctx_cold)
    assert abs(b_floor.eff_setback_h[0][0] - 0.10) < 1e-6
    config.zones[0].night_setback_c = 1.0
    assert b_cold.is_eco_hold_h[0][0] is True
    assert b_cold.is_mode_eco_h[0][0] is True

    # Mild daytime with full PV surplus: expands upper bound by pv_precharge_max_c
    tel_mild = _make_telemetry(ts, outdoor_temp=8.0)
    ctx_pv = _make_ctx(
        config,
        obs,
        tel_mild,
        t_out_val=8.0,
        local_hours=[11.0 + 0.5 * k for k in range(16)],
        pv_surplus=[2200.0] * 16,
        schedule_enabled=True,
    )
    b_pv = build_comfort_bounds(ctx_pv)
    assert b_pv.has_pv_in_horizon is True
    assert abs(b_pv.high_h[0][0] - (21.5 + 0.45)) < 1e-6
    assert abs(b_pv.high_h[0][1] - (21.0 + 0.35)) < 1e-6


def test_build_comfort_bounds_zone_schedule_coast_down_and_ramp():
    ts = datetime(2026, 1, 15, 19, 0, tzinfo=timezone.utc)
    config, obs = _make_two_zone_system(deadband_c=0.15)
    # Zone 0 transitions Comfort -> Eco after step 2; Zone 1 is Eco ramping up in 2h
    sched_h: list[list[ZoneScheduleStep]] = []
    for k in range(16):
        if k < 2:
            s0 = ZoneScheduleStep(
                mode="comfort", target_c=21.5, hrs_to_step_down=1.0 - 0.5 * k
            )
        else:
            s0 = ZoneScheduleStep(mode="eco", target_c=20.0)
        s1 = ZoneScheduleStep(
            mode="eco", target_c=20.0, hrs_to_step_up=2.0, next_up_target_c=21.0
        )
        sched_h.append([s0, s1])

    tel = _make_telemetry(ts, outdoor_temp=4.0)
    ctx = _make_ctx(
        config,
        obs,
        tel,
        schedule_enabled=True,
        zone_schedule_h=sched_h,
    )
    bounds = build_comfort_bounds(ctx)
    # Step 0 for zone 0 is within 1h of step-down -> tightened upper deadband <= 0.08
    assert bounds.is_down_1h_h[0][0] is True
    assert bounds.high_h[0][0] <= 21.5 + 0.08 + 1e-9
    # Step 2 for zone 0 is Eco after Comfort was seen -> high_h kept at comfort_ref (no false pre-cooling)
    assert bounds.high_h[2][0] == 21.5
    # Zone 1 is within sync_ramp_h of step-up -> marked as ramp
    assert bounds.is_ramp_h[0][1] is True


def test_compute_step_ufh_power_and_coast_rollout():
    ts = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    # Zero AOZ with all valves closed -> strictly 0 W
    config_zero, obs_zero = _make_two_zone_system(always_on_weight=0.0, nominal_hp_power_w=8000.0)
    tel_idle = _make_telemetry(ts, outdoor_temp=0.0, compressor_on=False)
    ctx_zero = _make_ctx(config_zero, obs_zero, tel_idle, t_out_val=0.0)
    assert compute_step_ufh_power(ctx_zero, [False, False], obs_zero.t_slab, 0) == [0.0, 0.0]

    # Active compressor floor toggles cleanly via include_active_floor
    config_aoz, obs_aoz = _make_two_zone_system(always_on_weight=2.0, nominal_hp_power_w=10000.0)
    tel_heat = _make_telemetry(
        ts, outdoor_temp=12.0, compressor_on=True, hp_status="heating", hp_heat_output_w=10000.0
    )
    ctx_heat = _make_ctx(
        config_aoz,
        obs_aoz,
        tel_heat,
        t_out_val=12.0,
        current_valves={"living": True, "office": False},
    )
    q_with_floor = compute_step_ufh_power(
        ctx_heat, [True, False], obs_aoz.t_slab, 0, include_active_floor=True
    )
    q_no_floor = compute_step_ufh_power(
        ctx_heat, [True, False], obs_aoz.t_slab, 0, include_active_floor=False
    )
    assert q_with_floor[0] > q_no_floor[0] > 0.0
    assert q_with_floor[1] == 0.0
    assert sum(q_with_floor) <= config_aoz.tuning.nominal_hp_power_w + 1e-6

    # Coast rollout detects strong solar overheat
    obs_hot = CoupledThermalObserver(config_zero)
    obs_hot.t_air = [21.5, 21.0]
    obs_hot.t_slab = [22.0, 21.5]
    obs_hot.d_bias = [0.0, 0.0]
    obs_hot.t_out_slow = 10.0
    tel_sun = _make_telemetry(ts, outdoor_temp=10.0)
    ctx_sun = _make_ctx(config_zero, obs_hot, tel_sun, t_out_val=10.0, q_sol_val=1500.0)
    bounds_sun = build_comfort_bounds(ctx_sun)
    coast_peaks, coast_oh = run_coast_rollout(ctx_sun, bounds_sun)
    assert coast_peaks[0] > ctx_sun.cur_ops[0] + 0.5
    assert coast_oh[0] is True


def test_unhealthy_fallback_reasons_and_schedule_phase():
    ts = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    config, obs = _make_two_zone_system(
        always_on_weight=0.0,
        min_safe_flow_weight=3.0,
        min_safe_flow_mode="always",
        hard_overheat_c=0.8,
    )
    # Zone 0 unhealthy & overheated (> 21.5 + 0.8), Zone 1 healthy and open for safe flow
    obs.t_air = [22.6, 21.6]
    obs.t_slab = [22.6, 21.6]
    obs._last_seen_temp_ts["living"] = 0.0  # stale > 3600s
    tel = _make_telemetry(ts, outdoor_temp=6.0, living_temp=None, office_temp=21.6)
    ctx = _make_ctx(
        config,
        obs,
        tel,
        t_out_val=6.0,
        current_valves={"living": True, "office": True},
        now_ts=10_000.0,
    )
    bounds = build_comfort_bounds(ctx)
    final_valves = apply_unhealthy_fallback(ctx, [False, True])
    assert final_valves == {"living": False, "office": True}

    coast_map = {"living": 22.6, "office": 21.6}
    reasons = classify_zone_reasons(ctx, bounds, final_valves, coast_map, [True, False])
    assert reasons["living"] == "sensor_unhealthy_overheat"
    assert reasons["office"] == "min_safe_flow_hold"
    assert classify_schedule_phase(ctx, bounds, final_valves) == "off"

    # Verify per-zone schedule phase labels ("mixed" and "pv_precharge")
    sched_mixed = [
        [
            ZoneScheduleStep(mode="comfort", target_c=21.5),
            ZoneScheduleStep(mode="eco", target_c=20.0),
        ]
        for _ in range(16)
    ]
    obs.t_air = [21.0, 21.0]
    obs.t_slab = [21.2, 21.2]
    obs._last_seen_temp_ts["living"] = 10_000.0
    tel_ok = _make_telemetry(ts, outdoor_temp=6.0, living_temp=21.0, office_temp=21.0)
    ctx_mixed = _make_ctx(
        config,
        obs,
        tel_ok,
        schedule_enabled=True,
        zone_schedule_h=sched_mixed,
    )
    bounds_mixed = build_comfort_bounds(ctx_mixed)
    assert classify_schedule_phase(ctx_mixed, bounds_mixed, {"living": True, "office": False}) == "mixed"

    ctx_pv = _make_ctx(
        config,
        obs,
        tel_ok,
        schedule_enabled=True,
        zone_schedule_h=sched_mixed,
        pv_surplus=[2200.0] * 16,
    )
    bounds_pv = build_comfort_bounds(ctx_pv)
    assert classify_schedule_phase(ctx_pv, bounds_pv, {"living": True, "office": False}) == "pv_precharge"


def test_tuning_config_legacy_migration():
    """Legacy luxtronik_* and brine_trim_* keys migrate cleanly into new fields."""
    from engine.models import TuningConfig

    legacy = {
        "max_luxtronik_writes_per_day": 6,
        "luxtronik_cooldown_hours": 2.5,
        "luxtronik_suppress_offset_k": -2.5,
        "luxtronik_boost_offset_k": 1.5,
        "brine_cycle_trim_enabled": True,
        "brine_trim_min_minutes": 80,
        "brine_trim_max_offset_k": -3.0,
        "brine_trim_hold_minutes": 45,
    }
    t = TuningConfig.from_dict(legacy)
    assert t.hp_max_writes_per_day == 6
    assert t.hp_write_cooldown_hours == 2.5
    assert t.hp_suppress_offset_k == -2.5
    assert t.hp_boost_offset_k == 1.5
    assert t.cycle_trim_enabled is True
    assert t.cycle_trim_heavy_minutes == 80
    assert t.cycle_trim_drop_k == -3.0
    assert t.cycle_trim_hold_minutes == 45

    # Also migrates v2 two-tier keys into the simplified load-aware fields
    v2 = TuningConfig.from_dict(
        {
            "cycle_trim_enabled": True,
            "cycle_soft_trim_minutes": 50,
            "cycle_soft_trim_offset_k": -2.0,
            "cycle_hard_trim_minutes": 95,
            "cycle_hard_trim_offset_k": -3.0,
            "cycle_trim_hold_minutes": 30,
        }
    )
    assert v2.cycle_trim_mild_minutes == 50
    assert v2.cycle_trim_heavy_minutes == 95
    assert v2.cycle_trim_drop_k == -3.0
    assert v2.cycle_trim_hold_minutes == 30


def test_load_aware_cycle_shaper_interpolation_and_relative_drop():
    """Single load-aware pulse scales trigger time mild->heavy and applies a relative drop without staircasing."""
    from datetime import datetime, timezone
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_hp_offset_control

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[ZoneConfig(id="living", name="Living", temp_entity="sensor.t", valve_entities=["switch.v"], target_heat_c=22.0)],
        tuning=TuningConfig(
            cycle_trim_enabled=True,
            cycle_trim_mild_minutes=45,
            cycle_trim_heavy_minutes=90,
            cycle_trim_drop_k=-2.5,
            cycle_trim_hold_minutes=60,
        ),
    )
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    # 1) Mild day (curve_excess_k = 3.0 -> load_frac = 0.0 -> trigger at 45 min)
    tel_mild = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=6.0,
        hp_offset_k=0.0,
        hp_target_temp=28.0,
        compressor_cycle_age_s=46 * 60.0,
        cycle_fatigue_min=46.0,
    )
    res_mild = compute_hp_offset_control(
        cfg,
        tel_mild,
        [22.3],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=25.0,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_mild.cycle_trim_active is True
    assert res_mild.recommended_offset_k == -2.5
    assert res_mild.reason == "cycle_split_mild"

    # 2) Shoulder day (curve_excess_k = 1.5 -> load_frac = 0.5 -> trigger at 67.5 min)
    tel_shoulder_early = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_temp=26.5,
        compressor_cycle_age_s=65 * 60.0,
        cycle_fatigue_min=65.0,
    )
    res_shoulder_early = compute_hp_offset_control(
        cfg,
        tel_shoulder_early,
        [22.1],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=25.0,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_shoulder_early.cycle_trim_active is False

    tel_shoulder_fire = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_temp=26.5,
        compressor_cycle_age_s=68 * 60.0,
        cycle_fatigue_min=68.0,
    )
    res_shoulder_fire = compute_hp_offset_control(
        cfg,
        tel_shoulder_fire,
        [22.1],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=25.0,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_shoulder_fire.cycle_trim_active is True
    assert res_shoulder_fire.recommended_offset_k == -2.5
    assert res_shoulder_fire.reason == "cycle_fatigue_trim"

    # 3) Heavy / cold-slab day (curve_excess_k <= 0.0 -> load_frac = 1.0 -> waits until 90 min)
    tel_heavy_early = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.65},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=-2.0,
        hp_offset_k=0.0,
        hp_target_temp=26.0,
        compressor_cycle_age_s=85 * 60.0,
        cycle_fatigue_min=85.0,
    )
    res_heavy_early = compute_hp_offset_control(
        cfg,
        tel_heavy_early,
        [22.0],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        cur_ops=[21.65],
        required_water_temp_c=26.5,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_heavy_early.cycle_trim_active is False

    # 4) Once active/latched, subsequent ticks hold latched offset without staircasing
    tel_latched = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=6.0,
        hp_offset_k=-2.5,
        hp_target_temp=25.5,
        compressor_cycle_age_s=95 * 60.0,
        cycle_fatigue_min=95.0,
    )
    res_latched = compute_hp_offset_control(
        cfg,
        tel_latched,
        [22.3],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=25.0,
        demand_open_w=2.0,
        is_heating_now=True,
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.5,
    )
    assert res_latched.cycle_trim_active is True
    assert res_latched.recommended_offset_k is None
    assert res_latched.cycle_trim_offset_k == -2.5

    # 5) Relative drop when Layer 1 already suppressed (-2.0 + -2.5 -> -4.5 K; -3.0 + -2.5 -> clamped -5.0 K)
    tel_sup2 = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=8.0,
        hp_offset_k=-2.0,
        hp_target_temp=26.0,
        compressor_cycle_age_s=50 * 60.0,
        cycle_fatigue_min=50.0,
    )
    res_sup2 = compute_hp_offset_control(
        cfg,
        tel_sup2,
        [22.3],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=24.0,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_sup2.cycle_trim_active is True
    assert res_sup2.recommended_offset_k == -4.5
    assert res_sup2.cycle_trim_offset_k == -4.5

    tel_sup3 = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=8.0,
        hp_offset_k=-3.0,
        hp_target_temp=25.0,
        compressor_cycle_age_s=50 * 60.0,
        cycle_fatigue_min=50.0,
    )
    res_sup3 = compute_hp_offset_control(
        cfg,
        tel_sup3,
        [22.3],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=24.0,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_sup3.cycle_trim_active is True
    assert res_sup3.recommended_offset_k == -5.0
    assert res_sup3.cycle_trim_offset_k == -5.0


def test_inverter_mode_flow_ref_and_decoupled_pv_boost():
    """Inverter mode disables cycle shaper, allows mid-cycle upward moves, uses flow ref, and allows PV boost while running."""
    from datetime import datetime, timezone
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_hp_offset_control, compute_required_water_temp
    from engine.observer import CoupledThermalObserver

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[
            ZoneConfig(
                id="living",
                name="Living",
                temp_entity="sensor.t",
                valve_entities=["switch.v"],
                target_heat_c=22.0,
                pv_precharge_max_c=0.8,
            )
        ],
        tuning=TuningConfig(
            hp_modulation_type="inverter",
            hp_target_temp_ref="flow",
            hp_max_writes_per_day=0,
            hp_write_cooldown_hours=0.0,
            hp_suppress_offset_k=-2.0,
            hp_boost_offset_k=1.5,
            hp_water_temp_margin_k=0.5,
            cycle_trim_enabled=True,  # Must be ignored in inverter mode
            min_active_flow_weight=1.0,
        ),
    )
    obs = CoupledThermalObserver(cfg, {"living": 21.5})
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.5},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=3500.0,
        flow_in_temp=31.0,
        flow_out_temp=26.5,  # live dT = 4.5 K
        outdoor_temp=2.0,
        hp_offset_k=-1.0,
        hp_target_temp=26.0,  # base curve = 27.0 C
        compressor_cycle_age_s=120 * 60.0,
        cycle_fatigue_min=120.0,
    )
    req_flow = compute_required_water_temp(
        cfg,
        obs,
        [2.0] * 4,
        [[0.0]] * 4,
        [[0.0]] * 4,
        [[21.85]] * 4,
        [[22.15]] * 4,
        [21.5],
        final_valves={"living": True},
        telemetry=tel,
    )
    assert req_flow is not None and req_flow > 27.0

    # Upward move allowed mid-cycle, cycle shaper stays off, PV boost works while running
    res = compute_hp_offset_control(
        cfg,
        tel,
        [21.7],
        [21.85],
        [22.15],
        t0.timestamp(),
        [t0.timestamp() - 300.0] * 10,  # unlimited writes & 0 cooldown
        pv_cov_0=0.90,
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        cur_ops=[21.5],
        required_water_temp_c=req_flow,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res.cycle_trim_active is False
    assert res.recommended_offset_k == 1.5
    assert res.reason == "pv_surplus_boost"


def test_zero_aoz_min_safe_flow_hold_proportional_suppression():
    """0-AOZ system with min_safe_flow_hold zones suppresses proportionally to predicted overshoot."""
    from datetime import datetime, timezone
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_hp_offset_control

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[
            ZoneConfig(id="living", name="Living", temp_entity="sensor.t1", valve_entities=["switch.v1"], target_heat_c=22.0),
            ZoneConfig(id="bedroom", name="Bedroom", temp_entity="sensor.t2", valve_entities=["switch.v2"], target_heat_c=20.0),
        ],
        tuning=TuningConfig(
            always_on_weight=0.0,
            hp_suppress_offset_k=-3.0,
        ),
    )
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.7, "bedroom": 20.5},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=8000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=5.0,
        hp_offset_k=0.0,
        hp_target_temp=27.0,
    )
    res = compute_hp_offset_control(
        cfg,
        tel,
        [22.8, 20.5],  # living predicted 0.65 K above high_0 (22.15)
        [21.85, 19.85],
        [22.15, 20.15],
        t0.timestamp(),
        [],
        all_open_valves={"living": True, "bedroom": False},
        demand_open_valves={"living": False, "bedroom": False},
        demand_open_w=0.0,
        is_heating_now=True,
    )
    assert res.reason == "min_safe_flow_suppress"
    assert res.recommended_offset_k is not None
    assert -3.0 <= res.recommended_offset_k <= -1.5


def test_cycle_trim_never_raises_offset_when_already_suppressed():
    """Soft cycle trim (-2.0 K) must never raise cur_offset when Layer 1 already suppressed to -3.0 K."""
    from datetime import datetime, timezone
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_hp_offset_control

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[ZoneConfig(id="living", name="Living", temp_entity="sensor.t", valve_entities=["switch.v"], target_heat_c=22.0)],
        tuning=TuningConfig(
            hp_suppress_offset_k=-4.0,
            cycle_trim_enabled=True,
            cycle_trim_mild_minutes=45,
            cycle_trim_heavy_minutes=90,
            cycle_trim_drop_k=-2.0,
        ),
    )
    t0 = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=6.0,
        hp_offset_k=-3.0,
        hp_target_temp=25.0,
        compressor_cycle_age_s=65 * 60.0,
        cycle_fatigue_min=65.0,
    )
    res_enter = compute_hp_offset_control(
        cfg,
        tel,
        [22.3],
        [21.85],
        [22.15],
        t0.timestamp(),
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=24.0,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_enter.cycle_trim_active is True
    assert res_enter.recommended_offset_k == -5.0
    assert res_enter.cycle_trim_offset_k == -5.0

    # Active hold with a warmer stored trim (-2.0 K) must never raise cur_offset (-3.0 K)
    res_hold = compute_hp_offset_control(
        cfg,
        tel,
        [22.3],
        [21.85],
        [22.15],
        t0.timestamp(),
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        required_water_temp_c=24.0,
        demand_open_w=2.0,
        is_heating_now=True,
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
    )
    assert res_hold.recommended_offset_k is None
    assert res_hold.cycle_trim_offset_k == -3.0


def test_tuning_config_normalizes_inverted_legacy_trim_thresholds():
    """Legacy migration with smaller min_minutes or weaker max_offset stays normalized."""
    from engine.models import TuningConfig

    t = TuningConfig.from_dict(
        {
            "brine_cycle_trim_enabled": True,
            "brine_trim_min_minutes": 50,
            "brine_trim_max_offset_k": -1.5,
        }
    )
    assert t.cycle_trim_mild_minutes <= t.cycle_trim_heavy_minutes
    assert -4.0 <= t.cycle_trim_drop_k <= -0.5


def test_negative_hp_water_temp_margin_k_shifts_required_temp_down():
    """Negative hp_water_temp_margin_k (down to -3.0 K) lowers required_water_temp_c."""
    from engine.models import SystemConfig, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_required_water_temp
    from engine.observer import CoupledThermalObserver

    zones = [ZoneConfig(id="living", name="Living", temp_entity="sensor.t", valve_entities=["switch.v"], target_heat_c=22.0)]
    cfg_zero = SystemConfig(latitude=52.0, longitude=21.0, zones=zones, tuning=TuningConfig(hp_water_temp_margin_k=0.0))
    cfg_neg = SystemConfig(latitude=52.0, longitude=21.0, zones=zones, tuning=TuningConfig.from_dict({"hp_water_temp_margin_k": -1.5}))
    assert cfg_neg.tuning.hp_water_temp_margin_k == -1.5

    obs = CoupledThermalObserver(cfg_zero, {"living": 21.8})
    req_zero = compute_required_water_temp(
        cfg_zero, obs, [2.0] * 4, [[0.0]] * 4, [[0.0]] * 4, [[21.85]] * 4, [[22.15]] * 4, [21.8], final_valves={"living": True}
    )
    req_neg = compute_required_water_temp(
        cfg_neg, obs, [2.0] * 4, [[0.0]] * 4, [[0.0]] * 4, [[21.85]] * 4, [[22.15]] * 4, [21.8], final_valves={"living": True}
    )
    assert req_zero is not None and req_neg is not None
    assert abs((req_zero - req_neg) - 1.5) < 0.02


def test_precomputed_thermal_passthrough_and_comfort_equivalence():
    """Prepared thermal steps, compiled pass-through rules, and operative coeffs match reference functions."""
    import math
    from engine.comfort import prepare_operative_temp_coeffs
    from engine.models import (
        CouplingConfig,
        PassThroughLink,
        SystemConfig,
        TuningConfig,
        UncontrolledZoneConfig,
        ZoneConfig,
    )
    from engine.mpc.horizon import zone_operative_temp
    from engine.thermal import (
        compile_pass_through_plan,
        compute_ufh_power_w,
        eval_pass_through_weight,
        prepare_thermal_step_params,
        resolve_zone_pass_through_weight,
        step_thermal_model,
        step_thermal_model_prepared,
    )

    zones = [
        ZoneConfig(
            id="z0",
            name="Z0",
            temp_entity="sensor.t0",
            valve_entities=["switch.v0"],
            hydraulic_weight=2.0,
            pass_through_links=[
                PassThroughLink(source="z1", weight=0.3),
                PassThroughLink(source="__aoz__", weight=0.15),
                PassThroughLink(source="bath", weight=0.2),
            ],
        ),
        ZoneConfig(
            id="z1",
            name="Z1",
            temp_entity="sensor.t1",
            valve_entities=["switch.v1"],
            hydraulic_weight=1.5,
            pass_through_links=[PassThroughLink(source="__any__", weight=0.25)],
        ),
        ZoneConfig(
            id="z2",
            name="Z2",
            temp_entity="sensor.t2",
            valve_entities=["switch.v2"],
            hydraulic_weight=2.5,
            pass_through_weight=0.2,
        ),
    ]
    uz = [UncontrolledZoneConfig(id="bath", name="Bath", state_entities=["switch.bath"], hydraulic_weight=1.0)]
    couplings = [CouplingConfig(id="c0", zone_a="z0", zone_b="z1", conductance_wk=25.0)]

    for ao_w in (0.0, 4.0):
        for unctrl_open in (frozenset(), frozenset({"bath"})):
            unctrl_w = 1.0 if "bath" in unctrl_open else 0.0
            cfg = SystemConfig(
                latitude=52.0,
                longitude=21.0,
                zones=zones,
                uncontrolled_zones=uz,
                couplings=couplings,
                tuning=TuningConfig(always_on_weight=ao_w),
            )
            plan = compile_pass_through_plan(
                cfg,
                open_uncontrolled_ids=unctrl_open,
                open_uncontrolled_weight=unctrl_w,
            )
            for mask in range(1 << len(zones)):
                vec = [bool((mask >> i) & 1) for i in range(len(zones))]
                open_w = sum(z.hydraulic_weight for z, u in zip(zones, vec) if u)
                for i, z in enumerate(zones):
                    ref_w = resolve_zone_pass_through_weight(
                        cfg,
                        i,
                        vec,
                        open_uncontrolled_ids=unctrl_open,
                        open_uncontrolled_weight=unctrl_w,
                    )
                    fast_w = eval_pass_through_weight(plan[i], i, vec, open_w, z.hydraulic_weight)
                    assert abs(fast_w - ref_w) < 1e-12
                q_ref = compute_ufh_power_w(
                    cfg, vec, 6000.0, open_uncontrolled_weight=unctrl_w, open_uncontrolled_ids=unctrl_open
                )
                q_fast = compute_ufh_power_w(
                    cfg,
                    vec,
                    6000.0,
                    open_uncontrolled_weight=unctrl_w,
                    open_uncontrolled_ids=unctrl_open,
                    pass_through_plan=plan,
                )
                assert all(abs(a - b) < 1e-12 for a, b in zip(q_ref, q_fast))

    # Thermal prepared vs un-prepared (with and without couplings)
    for cpls in (couplings, []):
        cfg = SystemConfig(latitude=52.0, longitude=21.0, zones=zones, couplings=cpls)
        params = prepare_thermal_step_params(cfg, 1800.0, u_out_scales=[1.1, 0.9, 1.0])
        ta0, ts0, db0 = [20.5, 21.0, 19.8], [23.0, 22.5, 21.5], [100.0, -50.0, 0.0]
        q_ufh, q_sol, q_int = [1200.0, 0.0, 800.0], [150.0, 50.0, 0.0], [100.0, 50.0, 20.0]
        ref_out = step_thermal_model(cfg, ta0, ts0, db0, 1800.0, q_ufh, q_sol, q_int, 1.5, u_out_scales=[1.1, 0.9, 1.0])
        fast_out = step_thermal_model_prepared(params, ta0, ts0, db0, q_ufh, q_sol, q_int, 1.5)
        for r_vec, f_vec in zip(ref_out, fast_out):
            assert all(abs(a - b) < 1e-12 for a, b in zip(r_vec, f_vec))

    # Operative temperature coefficients vs reference (finite and non-finite inputs)
    tuning = TuningConfig()
    z0 = zones[0]
    for rh in (None, 35.0, 60.0):
        coeffs = prepare_operative_temp_coeffs(
            alpha=z0.operative_alpha,
            rh_pct=rh,
            rh_coeff=tuning.rh_comfort_coeff,
            u_out_eff_wk=z0.u_out_wk,
            c_slab_mj_k=z0.c_slab_mj_k,
            window_eff_u_wk=2.1,
            coeff=tuning.envelope_radiant_coeff,
            window_base_u_wk=3.0,
        )
        for t_win, t_wall in ((-5.0, 0.0), (15.0, 12.0), (math.nan, 2.0), (2.0, math.inf)):
            ref_op = zone_operative_temp(z0, 21.0, 23.0, t_win, t_wall, z0.u_out_wk, rh, 3.0, 2.1, tuning)
            fast_op = coeffs.compute(21.0, 23.0, t_win, t_wall)
            assert abs(fast_op - ref_op) < 1e-12


def test_compute_future_valves_pre_ops_matches_fallback():
    """Passing precomputed operative temperatures matches computing them inline."""
    from datetime import datetime, timezone
    from engine.mpc.rollout import compute_future_valves

    ts = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
    config, obs = _make_two_zone_system(
        always_on_weight=0.0, min_safe_flow_weight=3.0, min_safe_flow_mode="always"
    )
    tel = _make_telemetry(ts, outdoor_temp=2.0, living_temp=21.0, office_temp=21.3)
    for sched in (False, True):
        ctx = _make_ctx(config, obs, tel, schedule_enabled=sched)
        bounds = build_comfort_bounds(ctx)
        ta, ts_s = [21.1, 21.4], [22.5, 22.0]
        k = ctx.commit_steps + 1
        t_win_pre = ctx.t_out_h[k - 1]
        t_wall_pre = ctx.t_out_wall_h[k - 1]
        pre_ops = [ctx.zone_t_op(i, ta[i], ts_s[i], t_win_pre, t_wall_pre) for i in range(2)]
        for cand in ([False, False], [True, False], [True, True]):
            u_inline = compute_future_valves(ctx, bounds, cand, ta, ts_s, k, t_win_pre, t_wall_pre)
            u_pre = compute_future_valves(
                ctx, bounds, cand, ta, ts_s, k, t_win_pre, t_wall_pre, pre_ops=pre_ops
            )
            assert u_pre == u_inline


def test_classify_zone_reasons_never_reports_coast_down_or_day_deferral_below_floor():
    """Closed zones below low_h[0] report coast_to_target/deferred, never night_coast_down/day_deferral."""
    ts = datetime(2026, 12, 9, 7, 30, tzinfo=timezone.utc)  # 08:30 CET
    config, obs = _make_two_zone_system(min_active_flow_weight=0.0)
    config.zones[0].target_heat_c = 22.6
    config.zones[0].eco_heat_c = 22.2
    config.zones[0].night_setback_c = 0.4
    config.zones[1].target_heat_c = 22.3
    config.zones[1].eco_heat_c = 21.7
    config.zones[1].night_setback_c = 0.6

    # 1) Per-zone schedule Eco hold: zone 0 below floor with high 6h coast peak, zone 1 below floor with low coast peak
    sched_eco = [
        [
            ZoneScheduleStep(mode="eco", target_c=22.2, hrs_to_step_up=7.5, next_up_target_c=22.6),
            ZoneScheduleStep(mode="eco", target_c=21.7, hrs_to_step_up=7.5, next_up_target_c=22.3),
        ]
        for _ in range(16)
    ]
    obs.t_air = [21.9, 21.4]
    obs.t_slab = [21.9, 21.4]
    tel = _make_telemetry(ts, outdoor_temp=0.0, living_temp=21.9, office_temp=21.4)
    ctx_eco = _make_ctx(
        config,
        obs,
        tel,
        t_out_val=0.0,
        schedule_enabled=True,
        zone_schedule_h=sched_eco,
        adaptive_cold_setback=False,
    )
    bounds_eco = build_comfort_bounds(ctx_eco)
    assert ctx_eco.cur_ops[0] < bounds_eco.low_h[0][0]
    assert ctx_eco.cur_ops[1] < bounds_eco.low_h[0][1]
    reasons_below = classify_zone_reasons(
        ctx_eco,
        bounds_eco,
        {"living": False, "office": False},
        {"living": bounds_eco.low_h[0][0] + 0.25, "office": bounds_eco.low_h[0][1] - 0.10},
        [False, False],
    )
    assert reasons_below["living"] == "coast_to_target"
    assert reasons_below["office"] == "deferred"

    # 2) Per-zone schedule Eco hold above floor -> night_coast_down (never day_deferral)
    obs.t_air = [22.4, 21.9]
    obs.t_slab = [22.4, 21.9]
    tel_hi = _make_telemetry(ts, outdoor_temp=0.0, living_temp=22.4, office_temp=21.9)
    ctx_eco_hi = _make_ctx(
        config,
        obs,
        tel_hi,
        t_out_val=0.0,
        schedule_enabled=True,
        zone_schedule_h=sched_eco,
        adaptive_cold_setback=False,
    )
    bounds_eco_hi = build_comfort_bounds(ctx_eco_hi)
    reasons_above = classify_zone_reasons(
        ctx_eco_hi,
        bounds_eco_hi,
        {"living": False, "office": False},
        {"living": 22.4, "office": 21.9},
        [False, False],
    )
    assert reasons_above["living"] == "night_coast_down"
    assert reasons_above["office"] == "night_coast_down"

    # 3) Legacy 3-phase "day" mode: above low_h -> day_deferral; below low_h -> deferred
    ts_day = datetime(2026, 12, 9, 9, 30, tzinfo=timezone.utc)  # 10:30 CET ("day")
    obs.t_air = [22.45, 21.3]
    obs.t_slab = [22.45, 21.3]
    tel_day = _make_telemetry(ts_day, outdoor_temp=0.0, living_temp=22.45, office_temp=21.3)
    ctx_day = _make_ctx(
        config,
        obs,
        tel_day,
        t_out_val=0.0,
        schedule_enabled=True,
        zone_schedule_h=None,
        adaptive_cold_setback=False,
    )
    bounds_day = build_comfort_bounds(ctx_day)
    assert bounds_day.phase_h[0] == "day"
    assert ctx_day.cur_ops[0] >= bounds_day.low_h[0][0]
    assert ctx_day.cur_ops[1] < bounds_day.low_h[0][1]
    reasons_day = classify_zone_reasons(
        ctx_day,
        bounds_day,
        {"living": False, "office": False},
        {"living": 22.3, "office": 21.3},
        [False, False],
    )
    assert reasons_day["living"] == "day_deferral"
    assert reasons_day["office"] == "deferred"


def test_negative_d_bias_decays_slower_than_positive():
    """Negative d_bias decays with 12h tau while positive d_bias uses 3h tau."""
    import math
    from engine.thermal import prepare_thermal_step_params, step_thermal_model_prepared

    config, obs = _make_two_zone_system()
    dt_s = 3600.0
    params = prepare_thermal_step_params(config, dt_s)
    _, _, db_out = step_thermal_model_prepared(
        params,
        [21.0, 21.0],
        [21.0, 21.0],
        [-200.0, 200.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        0.0,
    )
    assert abs(db_out[0] - (-200.0 * math.exp(-dt_s / 43200.0))) < 1e-6
    assert abs(db_out[1] - (200.0 * math.exp(-dt_s / 10800.0))) < 1e-6

    obs.d_bias = [-150.0, 150.0]
    F = obs._build_jacobian(300.0)
    assert abs(F[4][4] - math.exp(-300.0 / 43200.0)) < 1e-9
    assert abs(F[5][5] - math.exp(-300.0 / 10800.0)) < 1e-9


def test_pv_forecast_does_not_trigger_morning_floor_forgiveness():
    """PV surplus forecast alone must not drop Eco floor or undo cold-weather setback."""
    ts = datetime(2026, 12, 9, 6, 30, tzinfo=timezone.utc)  # 07:30 CET
    config, obs = _make_two_zone_system()
    config.zones[0].target_heat_c = 22.6
    config.zones[0].eco_heat_c = 22.2
    config.zones[0].night_setback_c = 0.4
    sched = [
        [
            ZoneScheduleStep(mode="eco", target_c=22.2, hrs_to_step_up=8.5, next_up_target_c=22.6),
            ZoneScheduleStep(mode="eco", target_c=21.7, hrs_to_step_up=8.5, next_up_target_c=22.3),
        ]
        for _ in range(16)
    ]
    tel = _make_telemetry(ts, outdoor_temp=0.0, living_temp=22.1, office_temp=21.7)
    ctx_no_pv = _make_ctx(
        config,
        obs,
        tel,
        t_out_val=0.0,
        schedule_enabled=True,
        zone_schedule_h=sched,
        pv_surplus=[0.0] * 16,
        adaptive_cold_setback=True,
    )
    ctx_with_pv = _make_ctx(
        config,
        obs,
        tel,
        t_out_val=0.0,
        schedule_enabled=True,
        zone_schedule_h=sched,
        pv_surplus=[0.0, 0.0, 0.0, 0.0, 2500.0, 2500.0, 2500.0, 2500.0] + [0.0] * 8,
        adaptive_cold_setback=True,
    )
    b_no_pv = build_comfort_bounds(ctx_no_pv)
    b_with_pv = build_comfort_bounds(ctx_with_pv)
    assert abs(b_with_pv.low_h[0][0] - b_no_pv.low_h[0][0]) < 1e-9
    assert abs(b_with_pv.eff_setback_h[0][0] - b_no_pv.eff_setback_h[0][0]) < 1e-9

    # Window solar gain ahead still triggers forgiveness
    ctx_sun = _make_ctx(
        config,
        obs,
        tel,
        t_out_val=0.0,
        q_sol_val=1500.0,
        schedule_enabled=True,
        zone_schedule_h=sched,
        pv_surplus=[0.0] * 16,
        adaptive_cold_setback=True,
    )
    b_sun = build_comfort_bounds(ctx_sun)
    assert b_sun.low_h[0][0] < b_no_pv.low_h[0][0] - 0.15


def test_pv_precharge_ceiling_carries_over_after_pv_ends():
    """PV pre-charge upper bound carries across later Eco steps so stored slab heat does not trip overheat_guard."""
    ts = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)  # 10:00 CET
    config, obs = _make_two_zone_system()
    config.zones[0].target_heat_c = 22.6
    config.zones[0].eco_heat_c = 22.2
    config.zones[0].night_setback_c = 0.4
    config.zones[0].pv_precharge_max_c = 0.35
    sched = [
        [
            ZoneScheduleStep(mode="eco", target_c=22.2, hrs_to_step_up=6.0 - 0.5 * k, next_up_target_c=22.6)
            for _ in config.zones
        ]
        for k in range(16)
    ]
    # PV surplus active for k=0..2 (1.5h), then drops below threshold (0 W) for k>=3 while still Eco
    pv = [1500.0, 1200.0, 800.0] + [0.0] * 13
    tel = _make_telemetry(ts, outdoor_temp=1.0, living_temp=22.1, office_temp=21.7)
    ctx = _make_ctx(
        config,
        obs,
        tel,
        t_out_val=1.0,
        schedule_enabled=True,
        zone_schedule_h=sched,
        pv_surplus=pv,
        adaptive_cold_setback=False,
    )
    bounds = build_comfort_bounds(ctx)
    assert bounds.high_h[0][0] >= 22.80
    # Step k=4 (Eco hold after PV drops) must retain the PV pre-charge ceiling instead of snapping to 22.35
    assert bounds.high_h[4][0] >= bounds.high_h[0][0] - 1e-9


def test_aoz_minor_zone_baseline_anchor_vs_zero_aoz():
    """Solo minor open zone (<1.5 weight) stays anchored to AOZ baseline when AOZ > 0, but drives 0-AOZ."""
    from engine.models import SystemConfig, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_required_water_temp
    from engine.observer import CoupledThermalObserver

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=8.0,
            g_sa_wk=550.0,
            u_out_wk=28.0,
            target_heat_c=22.0,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            g_sa_wk=70.0,
            u_out_wk=18.0,
            target_heat_c=22.0,
        ),
    ]
    cfg_aoz = SystemConfig(52.0, 21.0, zones=zones, tuning=TuningConfig(always_on_weight=6.0))
    cfg_no_aoz = SystemConfig(52.0, 21.0, zones=zones, tuning=TuningConfig(always_on_weight=0.0))
    obs = CoupledThermalObserver(cfg_aoz, {"living": 22.0, "office": 21.7})
    obs.t_slab = [22.5, 22.0]
    obs.d_bias = [0.0, -300.0]  # noisy small room negative bias (clamped in formula)

    kwargs = dict(
        t_out_h=[2.0] * 8,
        q_sol_h=[[0.0, 0.0]] * 8,
        q_int_h=[[0.0, 0.0]] * 8,
        low_h=[[21.85, 21.85]] * 8,
        high_h=[[22.15, 22.15]] * 8,
        cur_ops=[22.0, 21.7],
        final_valves={"living": False, "office": True},
    )
    req_aoz = compute_required_water_temp(cfg_aoz, obs, **kwargs)
    req_no_aoz = compute_required_water_temp(cfg_no_aoz, obs, **kwargs)
    assert req_aoz is not None and req_no_aoz is not None
    # Unbounded negative d_bias + high dt_sa drives 0-AOZ solo office much higher; AOZ caps pull to +0.5 K
    assert req_no_aoz - req_aoz >= 1.5


def test_linear_morning_ramp_and_cold_slab_pacing():
    """Morning schedule ramp climbs progressively and cold-slab pacing softens early water targets."""
    from engine.models import SystemConfig, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_required_water_temp
    from engine.observer import CoupledThermalObserver

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[
            ZoneConfig(
                id="living",
                name="Living",
                temp_entity="sensor.t_liv",
                valve_entities=["switch.v_liv"],
                hydraulic_weight=8.0,
                g_sa_wk=450.0,
                u_out_wk=30.0,
                target_heat_c=22.0,
                eco_heat_c=20.0,
            )
        ],
        tuning=TuningConfig(always_on_weight=4.0),
    )
    obs = CoupledThermalObserver(cfg, {"living": 20.4})
    obs.t_slab = [22.8]  # neutral/warm slab for schedule ramp monotonicity check

    def _sched(start_hrs: float) -> list[list[ZoneScheduleStep]]:
        steps = []
        for k in range(8):
            rem = start_hrs - 0.5 * k
            if rem > 0.0:
                steps.append([ZoneScheduleStep(mode="eco", target_c=20.0, hrs_to_step_up=rem, next_up_target_c=22.0)])
            else:
                steps.append([ZoneScheduleStep(mode="comfort", target_c=22.0)])
        return steps

    req_early = compute_required_water_temp(
        cfg,
        obs,
        [2.0] * 8,
        [[0.0]] * 8,
        [[0.0]] * 8,
        [[20.0]] * 8,
        [[22.0]] * 8,
        [20.4],
        final_valves={"living": True},
        schedule_enabled=True,
        eff_setback_h=[[2.0]] * 8,
        is_eco_hold_h=[[False]] * 8,
        comfort_h=[[22.0]] * 8,
        use_zone_sched=True,
        zone_schedule_h=_sched(3.5),
        is_ramp_h=[[True]] * 8,
    )
    req_late = compute_required_water_temp(
        cfg,
        obs,
        [2.0] * 8,
        [[0.0]] * 8,
        [[0.0]] * 8,
        [[20.0]] * 8,
        [[22.0]] * 8,
        [21.4],
        final_valves={"living": True},
        schedule_enabled=True,
        eff_setback_h=[[2.0]] * 8,
        is_eco_hold_h=[[False]] * 8,
        comfort_h=[[22.0]] * 8,
        use_zone_sched=True,
        zone_schedule_h=_sched(1.0),
        is_ramp_h=[[True]] * 8,
    )
    assert req_early is not None and req_late is not None
    assert req_late > req_early + 0.3

    # Cold-slab pacing: cold slab lowers target during mild/ramp; bypassed when deeply underheated outside ramp
    obs_cold_slab = CoupledThermalObserver(cfg, {"living": 21.8})
    obs_cold_slab.t_slab = [20.5]
    obs_warm_slab = CoupledThermalObserver(cfg, {"living": 21.8})
    obs_warm_slab.t_slab = [23.8]
    req_paced = compute_required_water_temp(
        cfg, obs_cold_slab, [0.0] * 8, [[0.0]] * 8, [[0.0]] * 8,
        [[21.85]] * 8, [[22.15]] * 8, [21.8], final_valves={"living": True},
    )
    req_unpaced = compute_required_water_temp(
        cfg, obs_warm_slab, [0.0] * 8, [[0.0]] * 8, [[0.0]] * 8,
        [[21.85]] * 8, [[22.15]] * 8, [21.8], final_valves={"living": True},
    )
    assert req_paced is not None and req_unpaced is not None
    assert req_paced < req_unpaced - 0.5

    obs_deep_cold = CoupledThermalObserver(cfg, {"living": 20.5})
    obs_deep_cold.t_slab = [20.5]
    req_deep_underheat = compute_required_water_temp(
        cfg, obs_deep_cold, [0.0] * 8, [[0.0]] * 8, [[0.0]] * 8,
        [[21.85]] * 8, [[22.15]] * 8, [20.5], final_valves={"living": True},
    )
    assert req_deep_underheat is not None
    assert req_deep_underheat > req_paced + 0.8


def test_required_water_temp_temporal_ema_smoothing():
    """HydronicMPCOptimizer applies 25-min EMA smoothing when previous temperature is provided."""
    from datetime import timedelta
    from engine.models import ForecastStep
    from engine.optimizer import HydronicMPCOptimizer

    ts = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    config, obs = _make_two_zone_system()
    tel = _make_telemetry(ts, outdoor_temp=-2.0, living_temp=21.2, office_temp=21.0)
    fc = [ForecastStep(ts + timedelta(hours=h), -2.0, 90.0, "cloudy") for h in range(1, 9)]
    opt = HydronicMPCOptimizer()

    dec_raw = opt.decide(
        config, obs, tel, fc, {"living": True, "office": False}, {"living": 0.0, "office": 0.0}, ts.timestamp(),
        season_mode="heating", prev_required_water_temp_c=None,
    )
    assert dec_raw.raw_required_water_temp_c is not None
    assert dec_raw.required_water_temp_c == dec_raw.raw_required_water_temp_c

    dec_ema = opt.decide(
        config, obs, tel, fc, {"living": True, "office": False}, {"living": 0.0, "office": 0.0}, ts.timestamp(),
        season_mode="heating", prev_required_water_temp_c=24.0, tick_dt_s=300.0,
    )
    assert dec_ema.raw_required_water_temp_c == dec_raw.raw_required_water_temp_c
    assert dec_ema.required_water_temp_c is not None
    assert 24.0 < dec_ema.required_water_temp_c < dec_ema.raw_required_water_temp_c


def test_cycle_trim_comfort_deficit_guard_and_default_hold():
    """Layer 2 cycle trim stands aside under cold-weather deficit and releases severe deficits after 20 min."""
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_hp_offset_control

    assert TuningConfig().cycle_trim_hold_minutes == 25

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[
            ZoneConfig(
                id="living",
                name="Living",
                temp_entity="sensor.t",
                valve_entities=["switch.v"],
                target_heat_c=22.0,
            )
        ],
        tuning=TuningConfig(
            cycle_trim_enabled=True,
            cycle_trim_mild_minutes=45,
            cycle_trim_heavy_minutes=90,
        ),
    )
    t0 = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    tel_run = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.4},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=-6.0,
        hp_offset_k=0.0,
        hp_target_temp=27.0,
        compressor_cycle_age_s=90 * 60.0,
        cycle_fatigue_min=90.0,
    )
    # Cold room (cur_ops=21.4 vs low_0=21.85 -> weighted_deficit=0.45 >= 0.30) blocks trim entry
    res_blocked = compute_hp_offset_control(
        cfg,
        tel_run,
        [21.9],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        cur_ops=[21.4],
        required_water_temp_c=26.5,
        demand_open_w=2.0,
        is_heating_now=True,
    )
    assert res_blocked.cycle_trim_active is False

    # Already active trim holds without escalating under deficit guard
    tel_active = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.4},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.5,
        outdoor_temp=-6.0,
        hp_offset_k=-2.0,
        hp_target_temp=25.0,
        compressor_cycle_age_s=90 * 60.0,
        cycle_fatigue_min=95.0,
    )
    res_hold_def = compute_hp_offset_control(
        cfg,
        tel_active,
        [21.9],
        [21.85],
        [22.15],
        now_ts,
        [],
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        cur_ops=[21.4],
        required_water_temp_c=26.5,
        demand_open_w=2.0,
        is_heating_now=True,
        cycle_trim_active=True,
        cycle_trim_offset_k=-2.0,
    )
    assert res_hold_def.cycle_trim_active is True
    assert res_hold_def.recommended_offset_k is None
    assert res_hold_def.reason == "cycle_trim_deficit_hold"

    # Post-stop: at 21 min rest (< 25 min default hold), holds on mild deficit, releases on severe deficit
    tel_stop = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.8},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=25.0,
        flow_out_temp=24.0,
        outdoor_temp=-6.0,
        hp_offset_k=-2.0,
        hp_target_temp=25.0,
    )
    res_still_hold = compute_hp_offset_control(
        cfg, tel_stop, [22.0], [21.85], [22.15], now_ts, [],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[21.8], required_water_temp_c=26.5, demand_open_w=2.0,
        cycle_trim_active=True, cycle_trim_offset_k=-2.0, comp_stopped_ts=now_ts - 1260.0,
    )
    assert res_still_hold.cycle_trim_active is True

    res_early_rel = compute_hp_offset_control(
        cfg, tel_stop, [22.0], [21.85], [22.15], now_ts, [],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[21.2], required_water_temp_c=26.5, demand_open_w=2.0,
        cycle_trim_active=True, cycle_trim_offset_k=-2.0, comp_stopped_ts=now_ts - 1260.0,
    )
    assert res_early_rel.cycle_trim_active is False
    assert res_early_rel.recommended_offset_k == 0.0


def test_sync_ramp_h_slowest_primary_slab_air_and_curve_duty():
    """sync_ramp_h tracks slowest primary (>=1.5) zone with slab+air deficit and curve duty."""
    from engine.models import SystemConfig, TuningConfig, ZoneConfig
    from engine.observer import CoupledThermalObserver

    ts = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
    living = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=8.0,
        c_slab_mj_k=22.0,
        c_air_mj_k=3.0,
        g_sa_wk=500.0,
        u_out_wk=28.0,
        target_heat_c=22.0,
        night_setback_c=0.4,
    )
    pola = ZoneConfig(
        id="pola",
        name="Pola",
        temp_entity="sensor.t_pola",
        valve_entities=["switch.v_pola"],
        hydraulic_weight=2.4,
        c_slab_mj_k=16.0,
        c_air_mj_k=5.0,
        g_sa_wk=220.0,
        u_out_wk=20.0,
        target_heat_c=21.8,
        night_setback_c=1.0,
    )
    minor = ZoneConfig(
        id="bath",
        name="Bath",
        temp_entity="sensor.t_bath",
        valve_entities=["switch.v_bath"],
        hydraulic_weight=0.8,
        c_slab_mj_k=35.0,
        c_air_mj_k=2.0,
        g_sa_wk=100.0,
        u_out_wk=12.0,
        target_heat_c=24.0,
        night_setback_c=3.0,
    )

    cfg_prim = SystemConfig(
        52.0,
        21.0,
        zones=[living, pola],
        tuning=TuningConfig(always_on_weight=4.0, nominal_hp_power_w=10500.0, cycle_trim_enabled=False),
    )
    cfg_minor = SystemConfig(
        52.0,
        21.0,
        zones=[living, minor],
        tuning=TuningConfig(always_on_weight=4.0, nominal_hp_power_w=10500.0, cycle_trim_enabled=False),
    )

    # Slowest primary zone (Pola cold at 20.6 C) lengthens sync_ramp_h even when heavy Living is warm
    obs_warm_liv_cold_pola = CoupledThermalObserver(cfg_prim, {"living": 21.95, "pola": 20.6})
    obs_warm_liv_cold_pola.t_slab = [22.4, 20.8]
    tel_no_ctrl = _make_telemetry(ts, outdoor_temp=0.0, living_temp=21.95, office_temp=20.6)
    ctx_prim = _make_ctx(cfg_prim, obs_warm_liv_cold_pola, tel_no_ctrl, t_out_val=0.0, schedule_enabled=True)
    b_prim = build_comfort_bounds(ctx_prim)
    assert b_prim.sync_ramp_h > 3.5

    # Cold minor zone (< 1.5 weight) does NOT hijack sync_ramp_h away from warm primary Living (clamped to 2.5 in mild)
    obs_warm_liv_cold_minor = CoupledThermalObserver(cfg_minor, {"living": 21.95, "bath": 18.0})
    obs_warm_liv_cold_minor.t_slab = [22.4, 18.0]
    tel_mild = _make_telemetry(ts, outdoor_temp=12.0, living_temp=21.95, office_temp=18.0)
    ctx_minor = _make_ctx(cfg_minor, obs_warm_liv_cold_minor, tel_mild, t_out_val=12.0, schedule_enabled=True)
    b_minor = build_comfort_bounds(ctx_minor)
    assert abs(b_minor.sync_ramp_h - 2.5) < 1e-6

    # Cold slab increases sync_ramp_h relative to warm slab at identical air/outdoor temps
    obs_cold_slab = CoupledThermalObserver(cfg_prim, {"living": 21.8, "pola": 21.2})
    obs_cold_slab.t_slab = [21.9, 20.5]
    obs_warm_slab = CoupledThermalObserver(cfg_prim, {"living": 21.8, "pola": 21.2})
    obs_warm_slab.t_slab = [22.5, 22.4]
    b_cs = build_comfort_bounds(_make_ctx(cfg_prim, obs_cold_slab, tel_no_ctrl, t_out_val=0.0, schedule_enabled=True))
    b_ws = build_comfort_bounds(_make_ctx(cfg_prim, obs_warm_slab, tel_no_ctrl, t_out_val=0.0, schedule_enabled=True))
    assert b_cs.sync_ramp_h > b_ws.sync_ramp_h

    # Fixed-speed with hp_offset_k configured lowers effective duty to 0.45 vs 0.55 -> longer sync_ramp_h
    obs_mid_duty = CoupledThermalObserver(cfg_prim, {"living": 21.90, "pola": 21.60})
    obs_mid_duty.t_slab = [22.2, 22.0]
    tel_mid = _make_telemetry(ts, outdoor_temp=6.0, living_temp=21.90, office_temp=21.60)
    b_no_curve = build_comfort_bounds(
        _make_ctx(cfg_prim, obs_mid_duty, tel_mid, t_out_val=6.0, schedule_enabled=True)
    )
    tel_curve = _make_telemetry(ts, outdoor_temp=6.0, living_temp=21.90, office_temp=21.60)
    tel_curve.hp_offset_k = -1.0
    b_curve = build_comfort_bounds(
        _make_ctx(cfg_prim, obs_mid_duty, tel_curve, t_out_val=6.0, schedule_enabled=True)
    )
    assert 2.5 < b_no_curve.sync_ramp_h < b_curve.sync_ramp_h <= 6.0


def test_daytime_opportunistic_eco_ceiling_and_morning_end_hour():
    """After morning_end_hour, Eco zones with Comfort inside horizon co-open up to Comfort when another zone calls."""
    from datetime import timedelta
    from engine.models import ForecastStep, SystemConfig, TuningConfig, ZoneConfig
    from engine.optimizer import HydronicMPCOptimizer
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
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
            c_slab_mj_k=12.0,
            c_air_mj_k=4.0,
            g_sa_wk=200.0,
            u_out_wk=14.0,
            target_heat_c=19.8,
            eco_heat_c=19.0,
            night_setback_c=0.8,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(always_on_weight=6.0, morning_end_hour=9.0, pv_installed_kwp=0.0),
    )
    opt = HydronicMPCOptimizer()
    t_1035 = datetime(2026, 12, 11, 9, 35, tzinfo=timezone.utc)  # 10:35 CET
    fc = [ForecastStep(t_1035 + timedelta(hours=h), 1.0, 90.0, "cloudy") for h in range(1, 9)]

    def _sched(step_up_h: float) -> list[list[ZoneScheduleStep]]:
        return [
            [
                ZoneScheduleStep(
                    mode="eco",
                    target_c=z.eco_heat_c,
                    hrs_to_step_up=step_up_h - 0.5 * k,
                    next_up_target_c=z.target_heat_c,
                )
                for z in zones
            ]
            for k in range(16)
        ]

    # 1) 10:35 CET (>= 9.0): Living calls (22.05), Pola at 20.95 (> eco+0.15) with Comfort in 6.5h (outside ramp, <= 8h);
    #    Bedroom (19.9) already above comfort_ref (19.8). Pola relaxes to 21.4 and co-opens; Bedroom stays closed.
    obs_call = CoupledThermalObserver(cfg, {"living_room": 22.05, "pola": 20.95, "bedroom": 19.9})
    obs_call.t_slab = [22.15, 21.15, 19.95]
    tel_call = _make_telemetry(t_1035, outdoor_temp=1.0, living_temp=22.05, office_temp=20.95)
    tel_call.zone_temps["living_room"] = 22.05
    tel_call.zone_temps["pola"] = 20.95
    tel_call.zone_temps["bedroom"] = 19.9
    dec_open = opt.decide(
        cfg,
        obs_call,
        tel_call,
        fc,
        {z.id: False for z in zones},
        {},
        t_1035.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=_sched(6.5),
        adaptive_cold_setback=False,
    )
    assert dec_open.recommended_valves["living_room"] is True
    assert dec_open.recommended_valves["pola"] is True
    assert dec_open.recommended_valves["bedroom"] is False
    assert abs(dec_open.effective_upper_target_c["pola"] - 21.4) < 0.02

    # 2) Same time & Pola temp, but Living is warm (22.50 -> not calling): Pola stays closed with Eco ceiling
    obs_idle = CoupledThermalObserver(cfg, {"living_room": 22.50, "pola": 20.95, "bedroom": 19.9})
    obs_idle.t_slab = [22.60, 21.15, 19.95]
    tel_idle = _make_telemetry(t_1035, outdoor_temp=1.0, living_temp=22.50, office_temp=20.95)
    tel_idle.zone_temps = {"living_room": 22.50, "pola": 20.95, "bedroom": 19.9}
    dec_idle = opt.decide(
        cfg,
        obs_idle,
        tel_idle,
        fc,
        {z.id: False for z in zones},
        {},
        t_1035.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=_sched(6.5),
        adaptive_cold_setback=False,
    )
    assert dec_idle.recommended_valves["pola"] is False
    assert dec_idle.effective_upper_target_c["pola"] <= 20.76

    # 3) Setting morning_end_hour = 11.0 keeps 10:35 CET in strict morning Eco mode (20.83 > low+0.15 stays closed)
    cfg.tuning.morning_end_hour = 11.0
    dec_late_morn = opt.decide(
        cfg,
        obs_call,
        tel_call,
        fc,
        {z.id: False for z in zones},
        {},
        t_1035.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=_sched(6.5),
        adaptive_cold_setback=False,
    )
    assert dec_late_morn.recommended_valves["pola"] is False
    assert dec_late_morn.effective_upper_target_c["pola"] <= 20.76

    # 4) Restoring morning_end_hour = 9.0, but Comfort step-up is > horizon_hours (10.0h > 8h): stays strict Eco
    cfg.tuning.morning_end_hour = 9.0
    dec_far = opt.decide(
        cfg,
        obs_call,
        tel_call,
        fc,
        {z.id: False for z in zones},
        {},
        t_1035.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=_sched(10.0),
        adaptive_cold_setback=False,
    )
    assert dec_far.recommended_valves["pola"] is False
    assert dec_far.effective_upper_target_c["pola"] <= 20.76


def test_primary_max_prevents_cool_bedroom_diluting_warmer_room():
    """Low-setpoint primary rooms must not dilute required_water_temp for warmer open primary zones."""
    from engine.models import SystemConfig, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_required_water_temp
    from engine.observer import CoupledThermalObserver

    zones = [
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
            g_sa_wk=220.0,
            u_out_wk=15.0,
            target_heat_c=19.8,
        ),
        ZoneConfig(
            id="pola",
            name="Pola",
            temp_entity="sensor.t_pola",
            valve_entities=["switch.v_pola"],
            hydraulic_weight=2.4,
            g_sa_wk=287.0,
            u_out_wk=19.8,
            target_heat_c=21.4,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=1.0,
            g_sa_wk=80.0,
            u_out_wk=16.0,
            target_heat_c=23.5,
        ),
    ]
    cfg = SystemConfig(52.0, 21.0, zones=zones, tuning=TuningConfig(always_on_weight=6.0))
    obs = CoupledThermalObserver(cfg, {"bedroom": 19.65, "pola": 21.0, "office": 23.0})
    obs.t_slab = [19.8, 21.3, 23.4]

    low_h = [[19.65, 21.25, 23.35]] * 8
    high_h = [[19.95, 21.55, 23.65]] * 8
    req_pola_only = compute_required_water_temp(
        cfg, obs, [2.0] * 8, [[0.0, 0.0, 0.0]] * 8, [[0.0, 0.0, 0.0]] * 8,
        low_h, high_h, [19.65, 21.0, 23.0],
        final_valves={"bedroom": False, "pola": True, "office": False},
    )
    req_bed_and_pola = compute_required_water_temp(
        cfg, obs, [2.0] * 8, [[0.0, 0.0, 0.0]] * 8, [[0.0, 0.0, 0.0]] * 8,
        low_h, high_h, [19.65, 21.0, 23.0],
        final_valves={"bedroom": True, "pola": True, "office": False},
    )
    req_with_minor = compute_required_water_temp(
        cfg, obs, [2.0] * 8, [[0.0, 0.0, 0.0]] * 8, [[0.0, 0.0, 0.0]] * 8,
        low_h, high_h, [19.65, 21.0, 23.0],
        final_valves={"bedroom": True, "pola": True, "office": True},
    )
    assert req_pola_only is not None and req_bed_and_pola is not None and req_with_minor is not None
    assert req_bed_and_pola == req_pola_only
    assert 0.0 < (req_with_minor - req_bed_and_pola) <= 0.51


def test_aoz_fixed_speed_releases_negative_offset_on_idle_underheat():
    """AOZ fixed-speed HP idle at -2.0 K releases suppression toward 0.0 K (bypassing cooldown) when zones are cold."""
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.hp_control import compute_hp_offset_control

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[
            ZoneConfig(
                id="pola",
                name="Pola",
                temp_entity="sensor.t_pola",
                valve_entities=["switch.v_pola"],
                hydraulic_weight=2.4,
                target_heat_c=21.4,
            )
        ],
        tuning=TuningConfig(
            always_on_weight=6.0,
            hp_modulation_type="fixed_speed",
            hp_write_cooldown_hours=3.0,
            hp_suppress_offset_k=-2.0,
            hp_boost_offset_k=1.0,
        ),
    )
    t0 = datetime(2026, 12, 11, 15, 30, tzinfo=timezone.utc)
    now_ts = t0.timestamp()
    tel_idle = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"pola": 20.93},
        zone_humidities={},
        valve_open={"pola": True},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=24.0,
        outdoor_temp=2.0,
        hp_offset_k=-2.0,
        hp_target_temp=24.7,  # base_curve_temp = 26.7 C
    )
    # Within 3h cooldown (45 min since last write); pola is 0.32 C below low_0 (21.25) -> releases upward, capped at 0.0 K
    res = compute_hp_offset_control(
        cfg,
        tel_idle,
        [21.07],
        [21.25],
        [21.55],
        now_ts,
        [now_ts - 2700.0],
        all_open_valves={"pola": True},
        demand_open_valves={"pola": True},
        cur_ops=[20.93],
        required_water_temp_c=25.0,
        demand_open_w=2.4,
        is_heating_now=False,
    )
    assert res.recommended_offset_k is not None
    assert -2.0 < res.recommended_offset_k <= 0.0


def test_learned_duty_cycle_in_bounds_and_rollout_power():
    """Learned d(T_out) controls sync_ramp_h and caps future-step sustained power while preserving k==0 active ceiling."""
    from engine.duty_cycle import DutyCycleLearner
    from engine.models import SystemConfig, TelemetrySnapshot, TuningConfig, ZoneConfig
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import compute_step_ufh_power
    from engine.observer import CoupledThermalObserver

    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[
            ZoneConfig(
                id="living",
                name="Living",
                temp_entity="sensor.t_liv",
                valve_entities=["switch.v_liv"],
                hydraulic_weight=6.0,
                target_heat_c=21.5,
                night_setback_c=1.5,
                c_slab_mj_k=2.5,
                c_air_mj_k=0.5,
                u_out_wk=120.0,
                g_sa_wk=180.0,
            )
        ],
        tuning=TuningConfig(
            heat_source_type="gshp_fixed",
            nominal_hp_power_w=10000.0,
            always_on_weight=0.0,
            cycle_trim_enabled=False,
        ),
    )
    obs = CoupledThermalObserver(cfg)
    obs.t_air[0] = 20.0
    obs.t_slab[0] = 21.0
    t0 = datetime(2026, 12, 12, 5, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 20.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9500.0,
        flow_in_temp=34.0,
        flow_out_temp=29.0,
        outdoor_temp=2.0,
    )
    n_steps = 12
    t_out_h = [2.0] * n_steps
    q_sol_h = [[0.0] for _ in range(n_steps)]
    q_int_h = [[100.0] for _ in range(n_steps)]
    hours = [5.0 + 0.5 * k for k in range(n_steps)]
    pv = [0.0] * n_steps

    # 1) Day-1 default parity for gshp_fixed (0.55 without cycle_trim/offset, 0.45 with cycle_trim)
    ctx_default = build_heating_context(
        cfg, obs, tel, t_out_h, q_sol_h, q_int_h, 0.0, hours, pv,
        True, {"living": True}, {"living": 0.0}, t0.timestamp(),
    )
    assert abs(ctx_default.eff_duty_mean - 0.55) < 1e-4
    bounds_default = build_comfort_bounds(ctx_default)

    # 2) Learned low duty -> longer sync_ramp_h; learned high duty -> shorter sync_ramp_h
    low_learner = DutyCycleLearner("gshp_fixed")
    low_learner.bin_means[2] = 0.25
    low_learner.bin_hours[2] = 48.0
    ctx_low = build_heating_context(
        cfg, obs, tel, t_out_h, q_sol_h, q_int_h, 0.0, hours, pv,
        True, {"living": True}, {"living": 0.0}, t0.timestamp(),
        duty_learner=low_learner,
    )
    bounds_low = build_comfort_bounds(ctx_low)

    high_learner = DutyCycleLearner("gshp_fixed")
    high_learner.bin_means[2] = 0.90
    high_learner.bin_hours[2] = 48.0
    ctx_high = build_heating_context(
        cfg, obs, tel, t_out_h, q_sol_h, q_int_h, 0.0, hours, pv,
        True, {"living": True}, {"living": 0.0}, t0.timestamp(),
        duty_learner=high_learner,
    )
    bounds_high = build_comfort_bounds(ctx_high)

    assert bounds_low.sync_ramp_h > bounds_default.sync_ramp_h > bounds_high.sync_ramp_h

    # 3) Rollout power capping: k >= 1 capped at sustained_cap_w = eff_duty * nom_hp_w;
    #    k == 0 when is_heating_now allowed up to min(nom_hp_w, max(sustained_cap_w, active_actual_w)).
    cold_slab = [18.0]  # large deficit to push raw power up
    q_k0 = compute_step_ufh_power(ctx_low, [True], cold_slab, k=0)
    q_k1 = compute_step_ufh_power(ctx_low, [True], cold_slab, k=1)
    sustained_cap_low = ctx_low.eff_duty_h[1] * cfg.tuning.nominal_hp_power_w
    assert q_k1[0] <= sustained_cap_low + 1e-3
    assert q_k0[0] > sustained_cap_low
    assert q_k0[0] >= 0.40 * ctx_low.active_actual_w - 1e-3


def test_ashp_defrost_holds_open_valves_in_optimizer():
    from datetime import timedelta
    from engine.optimizer import HydronicMPCOptimizer
    from engine.models import ForecastStep

    z = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=4.0,
        target_heat_c=21.0,
        c_air_mj_k=2.0,
        c_slab_mj_k=10.0,
        g_sa_wk=220.0,
        u_out_wk=60.0,
    )
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z],
        tuning=TuningConfig(heat_source_type="ashp_inverter", nominal_hp_power_w=10000.0),
    )
    obs = CoupledThermalObserver(cfg, {"living": 23.0})  # well above target, would normally close
    t0 = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.0},
        zone_humidities={"living": 45.0},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="defrost",
        hp_heat_output_w=0.0,
        flow_in_temp=28.0,
        flow_out_temp=27.0,
        outdoor_temp=1.0,
        hp_defrost_on=True,
    )
    fc = [
        ForecastStep(timestamp_utc=t0 + timedelta(minutes=30 * k), outdoor_temp=1.0, cloud_coverage_pct=80.0)
        for k in range(16)
    ]
    dec = HydronicMPCOptimizer().decide(
        cfg, obs, tel, fc, {"living": True}, {"living": 0.0}, t0.timestamp(), q_int_now={"living": 0.0}
    )
    assert dec.reason == "defrost_hold"
    assert dec.recommended_valves["living"] is True
    assert dec.zone_reasons["living"] == "defrost_flow_hold"


def test_ashp_cop_shifting_and_inverter_hydraulic_relaxation():
    from datetime import timedelta
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _score_candidate_terminal, compute_step_ufh_power

    z_small = ZoneConfig(
        id="bath",
        name="Bath",
        temp_entity="sensor.t_bath",
        valve_entities=["switch.v_bath"],
        hydraulic_weight=1.0,  # below min_active_flow_weight=2.5
        target_heat_c=21.0,
        c_air_mj_k=1.5,
        c_slab_mj_k=8.0,
        g_sa_wk=150.0,
        u_out_wk=50.0,
    )
    z_big = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=6.0,
        target_heat_c=21.0,
        c_air_mj_k=2.0,
        c_slab_mj_k=12.0,
        g_sa_wk=260.0,
        u_out_wk=80.0,
    )
    t0 = datetime(2026, 2, 10, 8, 0, tzinfo=timezone.utc)
    # Cold morning (-2C) rising to warm afternoon (+11C)
    t_out_h = [-2.0] * 4 + [3.0] * 4 + [11.0] * 8
    hours = [(t0 + timedelta(minutes=30 * k)).hour + (t0 + timedelta(minutes=30 * k)).minute / 60.0 for k in range(16)]
    q_sol_h = [[0.0, 0.0] for _ in range(16)]
    q_int_h = [[0.0, 0.0] for _ in range(16)]
    pv = [0.0] * 16

    # 1) ASHP has COP variation & afternoon preheat ceiling bump; GSHP has flat COP
    cfg_ashp = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z_small, z_big],
        tuning=TuningConfig(heat_source_type="ashp_inverter", nominal_hp_power_w=10000.0, min_hp_power_w=2500.0),
    )
    cfg_gshp = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z_small, z_big],
        tuning=TuningConfig(heat_source_type="gshp_fixed", nominal_hp_power_w=10000.0),
    )
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"bath": 21.0, "living": 21.0},
        zone_humidities={"bath": 45.0, "living": 45.0},
        valve_open={"bath": True, "living": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=4000.0,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=-2.0,
    )
    obs_a = CoupledThermalObserver(cfg_ashp, {"bath": 21.0, "living": 21.0})
    obs_g = CoupledThermalObserver(cfg_gshp, {"bath": 21.0, "living": 21.0})

    ctx_ashp = build_heating_context(
        cfg_ashp, obs_a, tel, t_out_h, q_sol_h, q_int_h, 0.0, hours, pv,
        False, {"bath": True, "living": False}, {"bath": 0.0, "living": 0.0}, t0.timestamp(),
    )
    ctx_gshp = build_heating_context(
        cfg_gshp, obs_g, tel, t_out_h, q_sol_h, q_int_h, 0.0, hours, pv,
        False, {"bath": True, "living": False}, {"bath": 0.0, "living": 0.0}, t0.timestamp(),
    )
    assert ctx_ashp.has_cop_variation is True
    assert ctx_gshp.has_cop_variation is False
    assert ctx_ashp.cop_h[12] > ctx_ashp.cop_h[0] * 1.25

    bounds_ashp = build_comfort_bounds(ctx_ashp)
    bounds_gshp = build_comfort_bounds(ctx_gshp)
    assert bounds_ashp.high_h[12][1] > bounds_gshp.high_h[12][1]

    # 2) Power-aware hydraulic relaxation:
    #    When AOZ + open zones demand >= min_hp_power_w (2500W), solo small zone (bath) gets no min_flow_penalty.
    #    When demand is well below min_hp_power_w (e.g. mild +10C), penalty re-engages.
    ctx_warm = build_heating_context(
        cfg_ashp, obs_a, tel, [10.0] * 16, q_sol_h, q_int_h, 0.0, hours, pv,
        False, {"bath": True, "living": False}, {"bath": 0.0, "living": 0.0}, t0.timestamp(),
    )
    bounds_warm = build_comfort_bounds(ctx_warm)
    c_cold = _score_candidate_terminal(ctx_ashp, bounds_ashp, [True, False], [21.0, 21.0], True)
    c_warm = _score_candidate_terminal(ctx_warm, bounds_warm, [True, False], [21.0, 21.0], True)
    # Cold case has higher demand (>= min_hp_power_w) -> lower hydraulic penalty than mild low-load case
    assert c_cold < c_warm

    # 3) Modulating active floor is capped at 0.25 * min(active_actual_w, min_hp_power_w)
    q_mod = compute_step_ufh_power(ctx_ashp, [True, False], [22.0, 22.0], k=0)
    assert q_mod[0] > 0.0


def test_ashp_active_cooling_margin_pv_precool_and_no_flow_reason():
    from datetime import timedelta
    from engine.optimizer import HydronicMPCOptimizer
    from engine.models import ForecastStep

    z = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        humidity_entity="sensor.rh_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=4.0,
        target_cool_c=24.0,
        hvac_mode="cool",
        c_air_mj_k=2.0,
        c_slab_mj_k=10.0,
        g_sa_wk=220.0,
        u_out_wk=60.0,
    )
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z],
        tuning=TuningConfig(
            heat_source_type="ashp_inverter",
            dew_point_guard_enabled=True,
            pv_installed_kwp=6.0,
            pv_hp_elec_power_w=2000.0,
        ),
    )
    obs = CoupledThermalObserver(cfg, {"living": 23.8})
    t0 = datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc)
    fc = [
        ForecastStep(timestamp_utc=t0 + timedelta(minutes=30 * k), outdoor_temp=29.0, cloud_coverage_pct=10.0)
        for k in range(16)
    ]

    # 1) Missing flow_in_temp emits active_cooling_no_flow_temp & PV pre-cool triggers at 23.8C (< 24.0, >= 23.65)
    tel_no_flow = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 23.8},
        zone_humidities={"living": 50.0},
        valve_open={"living": False},
        compressor_on=False,
        hp_status="cooling",
        hp_heat_output_w=0.0,
        flow_in_temp=None,
        flow_out_temp=None,
        outdoor_temp=29.0,
        cooling_active=True,
        pv_power_w=3500.0,  # surplus > 0.5 * 2000W
    )
    dec1 = HydronicMPCOptimizer().decide(
        cfg, obs, tel_no_flow, fc, {"living": False}, {"living": 0.0}, t0.timestamp(), season_mode="cooling"
    )
    assert dec1.reason == "active_cooling_no_flow_temp"
    assert dec1.recommended_valves["living"] is True

    # 2) Active cooling uses 2.0C default dew-point margin (at 24C, 55% RH -> DP ~14.4C; flow_in=16.2C < 16.4C -> locked!)
    tel_dp = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 24.0},
        zone_humidities={"living": 55.0},
        valve_open={"living": False},
        compressor_on=True,
        hp_status="cooling",
        hp_heat_output_w=0.0,
        flow_in_temp=16.2,
        flow_out_temp=18.0,
        outdoor_temp=29.0,
        cooling_active=True,
    )
    obs_hot = CoupledThermalObserver(cfg, {"living": 24.0})
    dec2 = HydronicMPCOptimizer().decide(
        cfg, obs_hot, tel_dp, fc, {"living": False}, {"living": 0.0}, t0.timestamp(), season_mode="cooling"
    )
    assert dec2.reason == "active_cooling"
    assert dec2.dew_point_locked["living"] is True
    assert dec2.recommended_valves["living"] is False

    # 3) Empty-forecast cooling fallback calls _compute_pv_surplus_now(telemetry, config.tuning) without TypeError
    dec_empty = HydronicMPCOptimizer().decide(
        cfg, obs, tel_no_flow, [], {"living": False}, {"living": 0.0}, t0.timestamp(), season_mode="cooling"
    )
    assert dec_empty.reason == "active_cooling_no_flow_temp"

    # 4) Non-Tuning dataclasses must not expose TuningConfig helper methods
    from engine.models import WindowConfig, GainConfig, CouplingConfig, PassThroughLink, UncontrolledZoneConfig
    for cls_obj in (WindowConfig, GainConfig, CouplingConfig, PassThroughLink, ZoneConfig, UncontrolledZoneConfig):
        assert not hasattr(cls_obj, "effective_min_hp_power_w")
        assert not hasattr(cls_obj, "heat_source_profile")

    # 5) High-COP ceiling bump must never clamp down higher PV precharge bounds
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    z_pv = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=4.0,
        target_heat_c=21.0,
        pv_precharge_max_c=1.5,  # > hard_overheat_c (0.8)
    )
    cfg_pv = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z_pv],
        tuning=TuningConfig(heat_source_type="ashp_inverter", pv_installed_kwp=8.0, hard_overheat_c=0.8),
    )
    obs_pv = CoupledThermalObserver(cfg_pv, {"living": 21.0})
    t_out_h = [-2.0] * 4 + [11.0] * 12
    hours = [(t0 + timedelta(minutes=30 * k)).hour + (t0 + timedelta(minutes=30 * k)).minute / 60.0 for k in range(16)]
    pv_h = [4000.0] * 16
    ctx_pv = build_heating_context(
        cfg_pv, obs_pv, tel_no_flow, t_out_h, [[0.0]] * 16, [[0.0]] * 16, 0.0, hours, pv_h,
        True, {"living": True}, {"living": 0.0}, t0.timestamp(),
    )
    b_pv = build_comfort_bounds(ctx_pv)
    assert b_pv.high_h[12][0] > 21.0 + 1.0


def test_closed_zone_above_comfort_not_drafted_as_flow_buddy():
    """Closed zone already >= comfort must not earn min_active_flow credit as a flow_buddy."""
    from datetime import timedelta
    from engine.models import ForecastStep
    from engine.optimizer import HydronicMPCOptimizer
    from engine.schedule import ZoneScheduleStep

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            night_setback_c=0.6,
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
            target_heat_c=22.3,
            night_setback_c=0.5,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(
            min_active_flow_weight=4.5,
            min_flow_penalty=0.20,
            switch_penalty=0.02,
            deadband_c=0.15,
            pv_installed_kwp=0.0,
        ),
    )
    # Living is closed at cur_op > comfort (22.6) and <= high_h (22.75) with warm slab so it won't need heat in 8h;
    # Office is cold (< low_h 22.15).
    obs = CoupledThermalObserver(cfg, {"living": 22.75, "office": 21.80})
    obs.t_slab = [23.00, 21.85]
    t0 = datetime(2026, 12, 14, 17, 45, tzinfo=timezone.utc)  # 18:45 CET
    fc = [ForecastStep(t0 + timedelta(hours=h), 4.0, 95.0, "cloudy") for h in range(1, 9)]
    tel = _make_telemetry(t0, outdoor_temp=4.0, living_temp=22.75, office_temp=21.80)
    tel.zone_temps = {"living": 22.75, "office": 21.80}
    sched_h = [
        [
            ZoneScheduleStep(mode="comfort", target_c=22.6, hrs_to_step_down=4.25),
            ZoneScheduleStep(mode="comfort", target_c=22.3, hrs_to_step_down=4.25),
        ]
        for _ in range(16)
    ]
    dec = HydronicMPCOptimizer().decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False},
        {"living": t0.timestamp() - 3600.0, "office": t0.timestamp() - 3600.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_h,
        adaptive_cold_setback=False,
    )
    assert dec.recommended_valves["living"] is False
    assert dec.recommended_valves["office"] is True
    assert dec.zone_reasons["living"] != "overheat_guard"


def test_morning_eco_co_open_zone_not_closed_mid_cycle_by_allow_night_close():
    """An eco_co_open zone must use bounds.high_h as night_upper so it stays open mid-cycle."""
    from datetime import timedelta
    from engine.models import ForecastStep
    from engine.optimizer import HydronicMPCOptimizer
    from engine.schedule import ZoneScheduleStep

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=9.1,
            c_slab_mj_k=35.28,
            c_air_mj_k=11.76,
            g_sa_wk=752.2,
            u_out_wk=30.9,
            target_heat_c=22.6,
            night_setback_c=0.6,
        ),
        ZoneConfig(
            id="kuba",
            name="Kuba",
            temp_entity="sensor.t_kuba",
            valve_entities=["switch.v_kuba"],
            hydraulic_weight=1.5,
            c_slab_mj_k=10.0,
            c_air_mj_k=3.5,
            g_sa_wk=180.0,
            u_out_wk=12.0,
            target_heat_c=20.5,
            night_setback_c=0.8,
        ),
    ]
    cfg = SystemConfig(
        latitude=51.82,
        longitude=19.57,
        zones=zones,
        tuning=TuningConfig(
            min_active_flow_weight=2.5,
            mid_cycle_close_penalty=0.18,
            deadband_c=0.15,
            pv_installed_kwp=0.0,
        ),
    )
    # 08:10 CET (morning): Living is calling at 21.80, Kuba is already open at 19.88 (> eco_target+deadband=19.85,
    # < relaxed eco_co_open high_h=20.00). Kuba should stay open mid-cycle instead of closing via allow_night_close.
    obs = CoupledThermalObserver(cfg, {"living": 21.80, "kuba": 19.88})
    obs.t_slab = [22.10, 19.95]
    t0 = datetime(2026, 12, 14, 7, 10, tzinfo=timezone.utc)  # 08:10 CET
    fc = [ForecastStep(t0 + timedelta(hours=h), 1.0, 95.0, "cloudy") for h in range(1, 9)]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.80, "kuba": 19.88},
        zone_humidities={},
        valve_open={"living": True, "kuba": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=9000.0,
        flow_in_temp=29.0,
        flow_out_temp=25.0,
        outdoor_temp=1.0,
        cloud_coverage_pct=95.0,
        weather_condition="cloudy",
        heating_cycle_age_s=600.0,
    )
    sched_h = [
        [
            ZoneScheduleStep(mode="eco", target_c=22.0, hrs_to_step_up=7.8 - 0.5 * k, next_up_target_c=22.6),
            ZoneScheduleStep(mode="eco", target_c=19.7, hrs_to_step_up=7.8 - 0.5 * k, next_up_target_c=20.5),
        ]
        for k in range(16)
    ]
    dec = HydronicMPCOptimizer().decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "kuba": True},
        {"living": t0.timestamp() - 1200.0, "kuba": t0.timestamp() - 1200.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_h,
        adaptive_cold_setback=False,
    )
    assert dec.recommended_valves["living"] is True
    assert dec.recommended_valves["kuba"] is True


def test_ramp_mid_cycle_hold_tolerates_small_peak_graze():
    """Already-open ramp zone below comfort_ref keeps mid_cycle_close_penalty on a small (+0.04 C) peak graze."""
    from datetime import timedelta
    from engine.models import ForecastStep
    from engine.optimizer import HydronicMPCOptimizer
    from engine.schedule import ZoneScheduleStep

    cfg, _ = _make_two_zone_system(
        deadband_c=0.15,
        mid_cycle_close_penalty=0.22,
        min_active_flow_weight=0.0,
        pv_installed_kwp=0.0,
    )
    # Living is open mid-cycle in ramp (< comfort 22.0), with slab warm enough to graze ~22.05 (<= 22.08).
    obs = CoupledThermalObserver(cfg, {"living": 22.02, "office": 22.25})
    obs.t_slab = [22.95, 22.35]
    t0 = datetime(2026, 12, 14, 11, 0, tzinfo=timezone.utc)  # 12:00 CET
    fc = [ForecastStep(t0 + timedelta(hours=h), 2.0, 95.0, "cloudy") for h in range(1, 9)]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.02, "office": 22.25},
        zone_humidities={},
        valve_open={"living": True, "office": False},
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
    sched_h = [
        [
            ZoneScheduleStep(
                mode="eco" if k < 4 else "comfort",
                target_c=21.4 if k < 4 else 22.0,
                hrs_to_step_up=(4 - k) * 0.5 if k < 4 else None,
                next_up_target_c=22.0,
            ),
            ZoneScheduleStep(
                mode="eco" if k < 4 else "comfort",
                target_c=21.4 if k < 4 else 22.0,
                hrs_to_step_up=(4 - k) * 0.5 if k < 4 else None,
                next_up_target_c=22.0,
            ),
        ]
        for k in range(16)
    ]
    dec = HydronicMPCOptimizer().decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": True, "office": False},
        {"living": t0.timestamp() - 1200.0, "office": t0.timestamp() - 1200.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_h,
        adaptive_cold_setback=False,
    )
    assert abs(dec.effective_upper_target_c["living"] - 22.0) < 0.005
    assert 22.0 < dec.predicted_6h_peak_c["living"] <= 22.08
    assert dec.recommended_valves["living"] is True


def test_down_1h_closed_setback_zone_stays_closed_and_reasons_align():
    """Closed setback zone in final 1h before Eco stays closed; eco/down_1h zones not tagged cold_keep_open."""
    from datetime import timedelta
    from engine.models import ForecastStep
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.reasons import classify_zone_reasons
    from engine.optimizer import HydronicMPCOptimizer
    from engine.schedule import ZoneScheduleStep

    cfg, obs = _make_two_zone_system(
        deadband_c=0.15,
        min_active_flow_weight=0.0,
        cold_keep_open_bonus=0.22,
        pv_installed_kwp=0.0,
    )
    cfg.zones[1].target_heat_c = 22.0
    cfg.zones[1].night_setback_c = 0.5
    obs = CoupledThermalObserver(cfg, {"living": 22.5, "office": 22.12})
    obs.t_slab = [22.6, 22.18]
    t0 = datetime(2026, 12, 14, 21, 40, tzinfo=timezone.utc)  # 22:40 CET, 20 min before 23:00 Eco
    fc = [ForecastStep(t0 + timedelta(hours=h), 5.0, 95.0, "cloudy") for h in range(1, 9)]
    tel = _make_telemetry(t0, outdoor_temp=5.0, living_temp=22.5, office_temp=22.12)
    tel.zone_temps = {"living": 22.5, "office": 22.12}
    sched_h = [
        [
            ZoneScheduleStep(mode="comfort" if k == 0 else "eco", target_c=22.0 if k == 0 else 21.4, hrs_to_step_down=0.33 if k == 0 else None),
            ZoneScheduleStep(mode="comfort" if k == 0 else "eco", target_c=22.0 if k == 0 else 21.5, hrs_to_step_down=0.33 if k == 0 else None),
        ]
        for k in range(16)
    ]
    dec = HydronicMPCOptimizer().decide(
        cfg,
        obs,
        tel,
        fc,
        {"living": False, "office": False},
        {"living": t0.timestamp() - 3600.0, "office": t0.timestamp() - 3600.0},
        t0.timestamp(),
        season_mode="heating",
        schedule_enabled=True,
        local_tz_name="Europe/Warsaw",
        zone_schedule_h=sched_h,
        adaptive_cold_setback=False,
    )
    assert dec.recommended_valves["office"] is False

    # Verify classify_zone_reasons never tags a down_1h zone as cold_keep_open even if forced open
    hours = [(t0 + timedelta(minutes=30 * k)).hour + (t0 + timedelta(minutes=30 * k)).minute / 60.0 for k in range(16)]
    ctx = build_heating_context(
        cfg, obs, tel, [0.0] * 16, [[0.0, 0.0]] * 16, [[0.0, 0.0]] * 16, 0.0, hours, [0.0] * 16,
        True, {"living": False, "office": False}, {"living": 0.0, "office": 0.0}, t0.timestamp(),
        zone_schedule_h=sched_h,
    )
    bounds = build_comfort_bounds(ctx)
    reasons = classify_zone_reasons(
        ctx,
        bounds,
        {"living": False, "office": True},
        {"living": 22.5, "office": 21.95},
        [False, False],
    )
    assert reasons["office"] != "cold_keep_open"


def test_closed_ramp_zone_with_future_comfort_peak_keeps_flow_credit():
    """Closed zone in ramp->comfort with peaks > high_h[0] and overheats_6h=False keeps flow credit."""
    from datetime import timedelta
    from engine.mpc.bounds import build_comfort_bounds, build_heating_context
    from engine.mpc.rollout import _score_candidate_terminal
    from engine.schedule import ZoneScheduleStep

    cfg, _ = _make_two_zone_system(
        deadband_c=0.15,
        min_active_flow_weight=4.5,
        min_flow_penalty=0.20,
        switch_penalty=0.02,
        pv_installed_kwp=0.0,
    )
    # Living (w=4.0) + Office (w=1.0) >= 4.5. Living is closed in ramp at 21.94 (< comfort 22.0, <= high_h[0] 22.0),
    # and its 6h peak reaches 22.02 during later comfort (high_h[k]=22.15) so overheats_6h[0] is False.
    obs = CoupledThermalObserver(cfg, {"living": 22.10, "office": 21.50})
    obs.t_slab = [22.15, 21.55]
    t0 = datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)
    tel = _make_telemetry(t0, outdoor_temp=2.0, living_temp=22.10, office_temp=21.50)
    hours = [(t0 + timedelta(minutes=30 * k)).hour + (t0 + timedelta(minutes=30 * k)).minute / 60.0 for k in range(16)]
    sched_h = [
        [
            ZoneScheduleStep(mode="eco" if k < 3 else "comfort", target_c=21.4 if k < 3 else 22.0, hrs_to_step_up=(3 - k) * 0.5 if k < 3 else None, next_up_target_c=22.0),
            ZoneScheduleStep(mode="eco" if k < 3 else "comfort", target_c=21.4 if k < 3 else 22.0, hrs_to_step_up=(3 - k) * 0.5 if k < 3 else None, next_up_target_c=22.0),
        ]
        for k in range(16)
    ]
    ctx = build_heating_context(
        cfg, obs, tel, [2.0] * 16, [[0.0, 0.0]] * 16, [[0.0, 0.0]] * 16, 0.0, hours, [0.0] * 16,
        True, {"living": False, "office": False}, {"living": t0.timestamp() - 3600.0, "office": t0.timestamp() - 3600.0},
        t0.timestamp(), zone_schedule_h=sched_h,
    )
    b = build_comfort_bounds(ctx)
    assert ctx.cur_ops[0] < b.comfort_h[0][0]
    assert b.high_h[0][0] == 22.0

    # With overheats_6h=[False, False], [True, True] earns full flow credit (no min_flow_penalty).
    # With overheats_6h=[True, False], [True, True] loses Living's flow credit and pays min_flow_penalty.
    c_ok = _score_candidate_terminal(ctx, b, [True, True], [22.02, 21.80], True, [False, False])
    c_oh = _score_candidate_terminal(ctx, b, [True, True], [22.02, 21.80], True, [True, False])
    assert c_ok < c_oh - 0.10


def test_zone_steady_heat_w_includes_ambient_coupling():
    from engine.mpc.hp_control import _zone_steady_heat_w

    z_gym = ZoneConfig(
        id="gym",
        name="Gym",
        temp_entity="sensor.gym",
        valve_entities=["switch.gym"],
        u_out_wk=10.0,
        ambient_coupling_wk=70.0,
    )
    cfg = SystemConfig(latitude=52.23, longitude=21.01, zones=[z_gym], ambient_temp_c=21.0)
    obs = CoupledThermalObserver(cfg)
    obs.d_bias = [0.0]

    # Cool gym (18.5 C) vs warmer house core (21.0 C) at t_out=0.0:
    # 10*(18.5 - 0) + 70*(18.5 - 21.0) = 185 - 175 = 10 W
    q_cool = _zone_steady_heat_w(z_gym, 0, 18.5, 0.0, 0.0, 0.0, obs, t_amb=21.0)
    assert abs(q_cool - 10.0) < 1e-9

    # Warm target (22.0 C) vs house core (21.0 C) at t_out=0.0:
    # 10*(22.0 - 0) + 70*(22.0 - 21.0) = 220 + 70 = 290 W
    q_warm = _zone_steady_heat_w(z_gym, 0, 22.0, 0.0, 0.0, 0.0, obs, t_amb=21.0)
    assert abs(q_warm - 290.0) < 1e-9


def test_unified_ashp_cop_price_thermal_cost_and_regimes():
    from datetime import timedelta
    from engine.models import PricePoint

    z1 = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=4.0,
        u_out_wk=120.0,
        target_heat_c=21.0,
    )
    z2 = ZoneConfig(
        id="bed",
        name="Bedroom",
        temp_entity="sensor.t_bed",
        valve_entities=["switch.v_bed"],
        hydraulic_weight=2.0,
        u_out_wk=60.0,
        target_heat_c=21.0,
    )
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z1, z2],
        tuning=TuningConfig(
            heat_source_type="ashp_inverter",
            nominal_hp_power_w=10000.0,
            min_hp_power_w=2500.0,
            always_on_weight=0.0,
            price_weight=0.08,
            price_precharge_max_c=0.5,
        ),
    )
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bed": 21.0})
    t0 = datetime(2026, 1, 15, 3, 0, tzinfo=timezone.utc)
    hours = [((t0 + timedelta(minutes=30 * k)).hour + (t0 + timedelta(minutes=30 * k)).minute / 60.0) for k in range(24)]

    # Cold night (-8 C) -> warm afternoon (+12 C) -> cold evening (-8 C)
    t_out_h = [-8.0 if (k < 10 or k >= 18) else 12.0 for k in range(24)]

    # Quadrant test: when price spike (2.40 vs 0.80 = 3x) dominates COP gain (+12C vs -8C ~ 2x),
    # warm afternoon spike must NOT precharge.
    prices = [
        PricePoint(
            start_utc=t0 + timedelta(minutes=30 * k),
            end_utc=t0 + timedelta(minutes=30 * (k + 1)),
            price=(0.80 if (k < 10 or k >= 18) else 2.40),
        )
        for k in range(24)
    ]
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bed": 21.0},
        zone_humidities={"living": 45.0, "bed": 45.0},
        valve_open={"living": True, "bed": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=None,
        flow_in_temp=35.0,
        flow_out_temp=30.0,
        outdoor_temp=-8.0,
        price_source="forecast",
        price_current=0.80,
        price_forecast=prices,
    )
    ctx_cold = build_heating_context(
        cfg, obs, tel, t_out_h, [[0.0, 0.0]] * 24, [[0.0, 0.0]] * 24, 0.0, hours, [0.0] * 24,
        False, {"living": True, "bed": False}, {"living": 0.0, "bed": 0.0}, t0.timestamp(),
    )
    bounds_cold = build_comfort_bounds(ctx_cold)
    # Cold night net demand >> P_min -> Regime A ("modulating")
    assert ctx_cold.modulation_regime == "modulating"
    assert ctx_cold.mod_regime_frac == 1.0
    assert ctx_cold.has_thermal_cost_var is True
    # Cheap price (0.80) at freezing COP vs expensive (1.60) at high COP -> warm afternoon spike must not precharge
    assert bounds_cold.price_precharge_h[12] is False

    # Now flip: cheap (+12C warm afternoon) vs expensive (-8C cold night/evening) -> warm afternoon MUST precharge
    prices_good = [
        PricePoint(
            start_utc=t0 + timedelta(minutes=30 * k),
            end_utc=t0 + timedelta(minutes=30 * (k + 1)),
            price=(1.50 if (k < 10 or k >= 18) else 0.70),
        )
        for k in range(24)
    ]
    tel_good = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bed": 21.0},
        zone_humidities={"living": 45.0, "bed": 45.0},
        valve_open={"living": True, "bed": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=None,
        flow_in_temp=35.0,
        flow_out_temp=30.0,
        outdoor_temp=-8.0,
        price_source="forecast",
        price_current=1.50,
        price_forecast=prices_good,
    )
    ctx_good = build_heating_context(
        cfg, obs, tel_good, t_out_h, [[0.0, 0.0]] * 24, [[0.0, 0.0]] * 24, 0.0, hours, [0.0] * 24,
        False, {"living": True, "bed": False}, {"living": 0.0, "bed": 0.0}, t0.timestamp(),
    )
    bounds_good = build_comfort_bounds(ctx_good)
    assert ctx_good.thermal_cost_h[12] < ctx_good.thermal_cost_h[0] * 0.45
    assert bounds_good.price_precharge_h[12] is True
    assert bounds_good.high_h[12][0] > 21.3

    # Mild shoulder season (+14 C, high P_min) -> Regime B ("low_load_batching")
    tel_mild = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bed": 21.0},
        zone_humidities={"living": 45.0, "bed": 45.0},
        valve_open={"living": False, "bed": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        outdoor_temp=14.0,
    )
    ctx_mild = build_heating_context(
        cfg, obs, tel_mild, [14.0] * 24, [[0.0, 0.0]] * 24, [[0.0, 0.0]] * 24, 0.0, hours, [0.0] * 24,
        False, {"living": False, "bed": False}, {"living": 0.0, "bed": 0.0}, t0.timestamp(),
    )
    assert ctx_mild.modulation_regime == "low_load_batching"
    assert ctx_mild.mod_regime_frac == 0.0
    assert ctx_mild.eff_min_hp_power_w > 2500.0


def test_ashp_no_buffer_defrost_pads_to_min_active_flow():
    from datetime import timedelta
    from engine.optimizer import HydronicMPCOptimizer
    from engine.models import ForecastStep

    z1 = ZoneConfig(
        id="living", name="Living", temp_entity="sensor.t_liv", valve_entities=["switch.v_liv"], hydraulic_weight=3.0
    )
    z2 = ZoneConfig(
        id="bath", name="Bath", temp_entity="sensor.t_bath", valve_entities=["switch.v_bath"], hydraulic_weight=1.0
    )
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z1, z2],
        tuning=TuningConfig(
            heat_source_type="ashp_inverter",
            nominal_hp_power_w=10000.0,
            always_on_weight=0.0,
            min_safe_flow_weight=0.0,
            min_active_flow_weight=2.5,
        ),
    )
    t0 = datetime(2026, 1, 15, 6, 0, tzinfo=timezone.utc)
    obs = CoupledThermalObserver(cfg, {"living": 20.5, "bath": 20.5})
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 20.5, "bath": 20.5},
        zone_humidities={"living": 45.0, "bath": 45.0},
        valve_open={"living": False, "bath": True},
        compressor_on=True,
        hp_status="defrost",
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        hp_defrost_on=True,
        outdoor_temp=0.0,
    )
    fcast = [ForecastStep(timestamp_utc=t0 + timedelta(hours=k), outdoor_temp=0.0) for k in range(12)]
    dec = HydronicMPCOptimizer().decide(
        cfg, obs, tel, fcast, {"living": False, "bath": True}, {"living": 0.0, "bath": 0.0}, t0.timestamp()
    )
    assert dec.reason == "defrost_hold"
    assert dec.recommended_valves["bath"] is True
    assert dec.recommended_valves["living"] is True
    assert dec.open_controlled_weight >= 2.5
    assert dec.min_safe_flow_active is True


def test_regime_a_slew_rate_and_defrost_physical_floor():
    from engine.mpc.rollout import _score_candidate_terminal

    z1 = ZoneConfig(id="a", name="A", temp_entity="sensor.a", valve_entities=["switch.a"], hydraulic_weight=3.0, u_out_wk=120.0)
    z2 = ZoneConfig(id="b", name="B", temp_entity="sensor.b", valve_entities=["switch.b"], hydraulic_weight=3.0, u_out_wk=120.0)
    z3 = ZoneConfig(id="c", name="C", temp_entity="sensor.c", valve_entities=["switch.c"], hydraulic_weight=1.0, u_out_wk=40.0)
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z1, z2, z3],
        tuning=TuningConfig(
            heat_source_type="ashp_inverter",
            nominal_hp_power_w=10000.0,
            min_hp_power_w=2500.0,
            always_on_weight=0.0,
            min_active_flow_weight=2.5,
            min_flow_penalty=1.0,
            switch_penalty=0.02,
        ),
    )
    t0 = datetime(2026, 1, 15, 8, 0, tzinfo=timezone.utc)
    obs = CoupledThermalObserver(cfg, {"a": 21.0, "b": 21.0, "c": 21.0})
    hours = [8.0 + 0.5 * k for k in range(16)]

    # Active heating in Regime A (cold, -1C -> in defrost band):
    # cur_vec = [True, False, False] (open_w = 3.0)
    # Compare closing A and opening C ([False, False, True], open_w=1.0 < 2.5 defrost floor)
    # vs swapping A->B ([False, True, False], open_w=3.0 -> dW = 0)
    tel_on = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"a": 21.0, "b": 21.0, "c": 21.0},
        zone_humidities={"a": 45.0, "b": 45.0, "c": 45.0},
        valve_open={"a": True, "b": False, "c": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=35.0,
        flow_out_temp=30.0,
        outdoor_temp=-1.0,
    )
    ctx_on = build_heating_context(
        cfg, obs, tel_on, [-1.0] * 16, [[0.0, 0.0, 0.0]] * 16, [[0.0, 0.0, 0.0]] * 16, 0.0, hours, [0.0] * 16,
        False, {"a": True, "b": False, "c": False}, {"a": 0.0, "b": 0.0, "c": 0.0}, t0.timestamp(),
    )
    b_on = build_comfort_bounds(ctx_on)
    assert ctx_on.modulation_regime == "modulating"
    assert ctx_on.in_defrost_band is True
    # Equal-weight swap [False, True, False] (dW=0) beats big weight drop [False, False, True]
    # even when ignoring defrost band by looking at slew cost directly
    c_swap = _score_candidate_terminal(ctx_on, b_on, [False, True, False], [21.0, 21.0, 21.0], True)
    c_drop = _score_candidate_terminal(ctx_on, b_on, [False, False, True], [21.0, 21.0, 21.0], True)
    assert c_swap < c_drop - 0.50

    # Cold start (is_heating_now=False, cur_vec=[False, False, False]): slew-rate penalty must NOT apply
    tel_off = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"a": 21.0, "b": 21.0, "c": 21.0},
        zone_humidities={"a": 45.0, "b": 45.0, "c": 45.0},
        valve_open={"a": False, "b": False, "c": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        outdoor_temp=-10.0,
    )
    ctx_off = build_heating_context(
        cfg, obs, tel_off, [-10.0] * 16, [[0.0, 0.0, 0.0]] * 16, [[0.0, 0.0, 0.0]] * 16, 200.0, hours, [0.0] * 16,
        False, {"a": False, "b": False, "c": False}, {"a": 0.0, "b": 0.0, "c": 0.0}, t0.timestamp(),
    )
    b_off = build_comfort_bounds(ctx_off)
    # Only switch_penalty differs between opening 1 zone vs 2 zones on cold start
    c_one = _score_candidate_terminal(ctx_off, b_off, [True, False, False], [21.0, 21.0, 21.0], True)
    c_two = _score_candidate_terminal(ctx_off, b_off, [True, True, False], [21.0, 21.0, 21.0], True)
    assert abs((c_two - c_one) - cfg.tuning.switch_penalty) < 1e-6


def test_direct_target_water_temp_control_and_ashp_frost_boost_cap():
    from engine.mpc.hp_control import compute_hp_offset_control

    z = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=4.0,
        target_heat_c=21.0,
    )
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z],
        tuning=TuningConfig(
            heat_source_type="ashp_inverter",
            nominal_hp_power_w=10000.0,
            always_on_weight=0.0,
            hp_min_water_temp_c=24.0,
            hp_max_water_temp_c=38.0,
            hp_boost_offset_k=2.0,
            hp_suppress_offset_k=-2.0,
            hp_write_cooldown_hours=1.0,
            hp_max_writes_per_day=12,
        ),
    )
    t0 = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
    now_ts = t0.timestamp()

    # 1) Direct target tracking takes precedence over offset mode and clamps to [24, 38]
    tel_direct = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 20.8},
        zone_humidities={"living": 45.0},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=4000.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        hp_offset_k=0.0,
        hp_target_write_temp_c=30.0,
    )
    res_track = compute_hp_offset_control(
        cfg, tel_direct, [21.0], [20.7], [21.3], now_ts, [],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[20.8], required_water_temp_c=33.0, demand_open_w=4.0,
        is_heating_now=True,
    )
    assert res_track.recommended_offset_k is None
    assert res_track.recommended_target_temp_c == 33.0
    assert res_track.reason == "direct_target_tracking"

    # Clamping high
    res_clamp = compute_hp_offset_control(
        cfg, tel_direct, [21.0], [20.7], [21.3], now_ts, [],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[20.8], required_water_temp_c=45.0, demand_open_w=4.0,
        is_heating_now=True,
    )
    assert res_clamp.recommended_target_temp_c == 38.0

    # Cooldown blocks write
    res_cool = compute_hp_offset_control(
        cfg, tel_direct, [21.0], [20.7], [21.3], now_ts, [now_ts - 600.0],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[20.8], required_water_temp_c=33.0, demand_open_w=4.0,
        is_heating_now=True,
    )
    assert res_cool.recommended_target_temp_c is None
    assert res_cool.reason == "write_cooldown"

    # 2) ASHP frosting-band high-load caps discretionary price_cheap_boost at +1.0 K (not +2.0 K)
    tel_frost_hi = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 20.8},
        zone_humidities={"living": 45.0},
        valve_open={"living": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=8500.0,
        hp_modulation_pct=85.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=0.5,
        hp_target_write_temp_c=30.0,
    )
    res_frost = compute_hp_offset_control(
        cfg, tel_frost_hi, [21.0], [20.7], [21.3], now_ts, [],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[20.8], required_water_temp_c=32.0, demand_open_w=4.0,
        is_heating_now=True, price_precharge_0=True, price_factor_0=0.70,
        thermal_cost_factor_0=0.70, has_price_variation=True, in_defrost_band=True,
    )
    assert res_frost.reason == "price_cheap_boost"
    assert res_frost.recommended_target_temp_c == 33.0  # 32.0 + 1.0 cap

    # 3) Unified thermal_cost_factor_0 suppresses price_cheap_boost when freezing COP makes cost >= 0.80
    res_no_boost = compute_hp_offset_control(
        cfg, tel_frost_hi, [21.0], [20.7], [21.3], now_ts, [],
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[20.8], required_water_temp_c=32.0, demand_open_w=4.0,
        is_heating_now=True, price_precharge_0=True, price_factor_0=0.70,
        thermal_cost_factor_0=1.20, has_price_variation=True, in_defrost_band=True,
    )
    assert res_no_boost.reason == "price_peak_suppress"
    assert res_no_boost.recommended_target_temp_c is not None
    assert res_no_boost.recommended_target_temp_c < 32.0

    # 4) Daily write budget blocks non-overheat downward writes in direct target mode,
    #    but still allows genuine overheat (max_overheat > 0.3) downward override.
    exhausted_history = [now_ts - (3600.0 * (i + 1)) for i in range(12)]
    res_budget_blocked = compute_hp_offset_control(
        cfg, tel_direct, [21.0], [20.7], [21.3], now_ts, exhausted_history,
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[20.8], required_water_temp_c=28.0, demand_open_w=4.0,
        is_heating_now=True,
    )
    assert res_budget_blocked.recommended_target_temp_c is None
    assert res_budget_blocked.reason == "daily_budget_reached"

    res_overheat_allowed = compute_hp_offset_control(
        cfg, tel_direct, [21.8], [20.7], [21.3], now_ts, exhausted_history,
        all_open_valves={"living": True}, demand_open_valves={"living": True},
        cur_ops=[21.4], required_water_temp_c=28.0, demand_open_w=4.0,
        is_heating_now=True,
    )
    assert res_overheat_allowed.recommended_target_temp_c is not None
    assert res_overheat_allowed.recommended_target_temp_c < 30.0


def test_predicted_trajectory_length_and_step():
    from datetime import timedelta
    from engine.models import ForecastStep, TuningConfig
    from engine.optimizer import HydronicMPCOptimizer

    z = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        hydraulic_weight=4.0,
        target_heat_c=21.0,
        c_air_mj_k=2.0,
        c_slab_mj_k=12.0,
        g_sa_wk=260.0,
        u_out_wk=80.0,
    )
    tuning = TuningConfig(horizon_hours=4, step_minutes=30)
    cfg = SystemConfig(latitude=52.0, longitude=21.0, zones=[z], tuning=tuning)
    obs = CoupledThermalObserver(cfg, {"living": 20.5})
    t0 = datetime(2026, 2, 10, 8, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        outdoor_temp=2.0,
        zone_temps={"living": 20.5},
        zone_humidities={},
        valve_open={"living": True},
        hp_heat_output_w=4000.0,
        flow_in_temp=32.0,
        flow_out_temp=28.0,
        compressor_on=True,
        hp_status="heating",
    )
    fc = [
        ForecastStep(timestamp_utc=t0 + timedelta(minutes=30 * i), outdoor_temp=2.0)
        for i in range(12)
    ]
    dec = HydronicMPCOptimizer().decide(
        cfg, obs, tel, fc, {"living": True}, {"living": 0.0}, t0.timestamp(), q_int_now={"living": 0.0}
    )
    expected_steps = (tuning.horizon_hours * 60) // tuning.step_minutes
    assert dec.trajectory_step_minutes == 30
    assert "living" in dec.predicted_trajectory_c
    assert len(dec.predicted_trajectory_c["living"]) == expected_steps + 1


def test_compute_pv_surplus_dhw_battery_and_live_elec_power():
    """DHW must not add back HP draw; zero-export battery must cap at pv - baseload."""
    from datetime import datetime, timezone
    from engine.mpc.horizon import compute_pv_surplus_now
    from engine.models import TelemetrySnapshot, TuningConfig

    t0 = datetime(2026, 12, 19, 11, 40, tzinfo=timezone.utc)
    tuning = TuningConfig(
        heat_source_type="gshp_fixed",
        pv_baseload_w=500.0,
        pv_hp_elec_power_w=2000.0,
    )

    def _tel(**kw):
        base = dict(
            timestamp_utc=t0,
            outdoor_temp=5.0,
            zone_temps={"living": 21.0},
            zone_humidities={},
            valve_open={"living": True},
            hp_heat_output_w=0.0,
            flow_in_temp=30.0,
            flow_out_temp=26.0,
            compressor_on=False,
            hp_status="no_request",
        )
        base.update(kw)
        return TelemetrySnapshot(**base)

    # 1) DHW active with grid import (-380 W): must report 0 W surplus (not +1510 W).
    tel_dhw = _tel(
        compressor_on=True,
        hp_status="hot_water",
        grid_export_w=-380.0,
        pv_power_w=1510.0,
    )
    assert compute_pv_surplus_now(tel_dhw, tuning) == 0.0

    # 2) Zero-export battery with heating ON: cap at pv_power_w - pv_baseload_w (800 - 500 = 300 W).
    tel_zero_exp = _tel(
        compressor_on=True,
        hp_status="heating",
        grid_export_w=0.0,
        pv_power_w=800.0,
    )
    assert compute_pv_surplus_now(tel_zero_exp, tuning) == 300.0

    # 3) Real export exceeding pv_power_w - pv_baseload_w is preserved verbatim.
    tel_real_exp = _tel(
        compressor_on=False,
        hp_status="no_request",
        grid_export_w=2000.0,
        pv_power_w=2200.0,
    )
    assert compute_pv_surplus_now(tel_real_exp, tuning) == 2000.0

    # 4) Live hp_elec_power_w is preferred over static pv_hp_elec_power_w during heating.
    tel_live_elec = _tel(
        compressor_on=True,
        hp_status="heating",
        grid_export_w=100.0,
        pv_power_w=3000.0,
        hp_elec_power_w=1200.0,
    )
    assert compute_pv_surplus_now(tel_live_elec, tuning) == 1300.0






