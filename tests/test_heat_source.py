"""Unit tests for HeatSourceProfile registry, detection, and engine gating."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "custom_components" / "hydronic_mpc"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from engine.heat_source import (  # noqa: E402
    FLOW_HEAT_MIN_DELTA_K,
    FLOW_HEAT_MIN_SUPPLY_C,
    HEAT_SOURCE_PROFILES,
    effective_min_power_w,
    estimate_cop,
    estimate_live_heat_output_w,
    get_heat_source_profile,
    is_defrost_active,
    is_dhw_active,
    is_heating_active,
    is_in_defrost_band,
    normalize_heat_source_type,
)
from engine.models import (  # noqa: E402
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from engine.mpc.hp_control import compute_hp_offset_control  # noqa: E402
from engine.observer import CoupledThermalObserver  # noqa: E402
from engine.optimizer import HydronicMPCOptimizer  # noqa: E402


def _make_zone() -> ZoneConfig:
    return ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.living_temp",
        valve_entities=["switch.living_valve"],
        target_heat_c=21.5,
        pv_precharge_max_c=0.5,
    )


def _make_telemetry(**overrides) -> TelemetrySnapshot:
    defaults = dict(
        timestamp_utc=datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc),
        zone_temps={"living": 21.0},
        zone_humidities={},
        valve_open={"living": True},
        compressor_on=False,
        hp_status="",
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        outdoor_temp=2.0,
    )
    defaults.update(overrides)
    return TelemetrySnapshot(**defaults)


def test_heat_source_registry_completeness_and_invariants():
    expected = {
        "gshp_fixed",
        "gshp_inverter",
        "ashp_inverter",
        "ashp_fixed",
        "boiler",
        "district_shared",
    }
    assert set(HEAT_SOURCE_PROFILES.keys()) == expected

    # GSHP vs ASHP brine/air flags
    assert HEAT_SOURCE_PROFILES["gshp_fixed"].supports_brine_sensor is True
    assert HEAT_SOURCE_PROFILES["gshp_inverter"].supports_brine_sensor is True
    assert HEAT_SOURCE_PROFILES["ashp_inverter"].supports_brine_sensor is False
    assert HEAT_SOURCE_PROFILES["ashp_fixed"].supports_brine_sensor is False

    # Fixed-speed HPs support cycle trim; inverters/boiler/shared do not
    assert HEAT_SOURCE_PROFILES["gshp_fixed"].supports_cycle_trim is True
    assert HEAT_SOURCE_PROFILES["ashp_fixed"].supports_cycle_trim is True
    assert HEAT_SOURCE_PROFILES["gshp_inverter"].supports_cycle_trim is False
    assert HEAT_SOURCE_PROFILES["ashp_inverter"].supports_cycle_trim is False
    assert HEAT_SOURCE_PROFILES["boiler"].supports_cycle_trim is False
    assert HEAT_SOURCE_PROFILES["district_shared"].supports_cycle_trim is False

    # District/shared disables curve control, DHW, cooling, PV boost
    shared = HEAT_SOURCE_PROFILES["district_shared"]
    assert shared.supports_curve_control is False
    assert shared.supports_dhw_status is False
    assert shared.supports_cooling is False
    assert shared.supports_pv_boost is False
    assert shared.default_min_safe_flow_mode == "when_active"

    # Every profile has valid 5-bin duty priors and binary modulation prior
    for profile in HEAT_SOURCE_PROFILES.values():
        assert len(profile.duty_bin_priors) == 5
        assert all(0.20 <= p <= 0.95 for p in profile.duty_bin_priors)
        assert 0.0 < profile.binary_modulation_prior <= 1.0


def test_legacy_heat_source_migration_and_tuning_config():
    assert normalize_heat_source_type(None, None) == "gshp_fixed"
    assert normalize_heat_source_type(None, "fixed_speed") == "gshp_fixed"
    assert normalize_heat_source_type(None, "inverter") == "gshp_inverter"
    assert normalize_heat_source_type("unknown_source", "inverter") == "gshp_inverter"
    assert normalize_heat_source_type("boiler", "fixed_speed") == "boiler"

    t_legacy_inv = TuningConfig.from_dict({"hp_modulation_type": "inverter"})
    assert t_legacy_inv.heat_source_type == "gshp_inverter"
    assert t_legacy_inv.hp_modulation_type == "inverter"

    t_direct_inv = TuningConfig(hp_modulation_type="inverter")
    assert t_direct_inv.heat_source_type == "gshp_inverter"
    assert t_direct_inv.hp_modulation_type == "inverter"

    t_boiler = TuningConfig.from_dict({"heat_source_type": "boiler", "hp_modulation_type": "fixed_speed"})
    assert t_boiler.heat_source_type == "boiler"
    assert t_boiler.hp_modulation_type == "inverter"


def test_is_heating_active_and_dhw_matrix():
    # HP requires compressor_on AND hp_status == "heating"
    hp = get_heat_source_profile("gshp_fixed")
    assert is_heating_active(hp, active_on=True, hp_status="heating") is True
    assert is_heating_active(hp, active_on=True, hp_status="hot_water") is False
    assert is_heating_active(hp, active_on=True, hp_status="cooling") is False
    assert is_heating_active(hp, active_on=False, hp_status="heating") is False
    assert is_dhw_active(hp, active_on=True, hp_status="hot_water") is True

    # Boiler with burner entity only (no status sensor)
    boiler = get_heat_source_profile("boiler")
    assert is_heating_active(
        boiler, active_on=True, hp_status="", has_active_entity=True, has_status_entity=False
    ) is True
    assert is_heating_active(
        boiler, active_on=False, hp_status="", has_active_entity=True, has_status_entity=False
    ) is False

    # Boiler with burner + status suppresses DHW and idle
    assert is_heating_active(
        boiler, active_on=True, hp_status="dhw", has_active_entity=True, has_status_entity=True
    ) is False
    assert is_heating_active(
        boiler, active_on=True, hp_status="standby", has_active_entity=True, has_status_entity=True
    ) is False

    # Boiler without burner entity uses flow/return delta T fallback
    assert is_heating_active(
        boiler,
        active_on=False,
        hp_status="",
        has_active_entity=False,
        has_status_entity=False,
        flow_in_temp=FLOW_HEAT_MIN_SUPPLY_C,
        flow_out_temp=FLOW_HEAT_MIN_SUPPLY_C - FLOW_HEAT_MIN_DELTA_K,
    ) is True
    assert is_heating_active(
        boiler,
        active_on=False,
        hp_status="",
        has_active_entity=False,
        has_status_entity=False,
        flow_in_temp=FLOW_HEAT_MIN_SUPPLY_C,
        flow_out_temp=FLOW_HEAT_MIN_SUPPLY_C - (FLOW_HEAT_MIN_DELTA_K - 0.3),
    ) is False
    assert is_heating_active(
        boiler,
        active_on=False,
        hp_status="",
        has_active_entity=False,
        has_status_entity=False,
        flow_in_temp=22.0,
        flow_out_temp=19.0,
    ) is False

    # District/shared supports switch active entity OR flow/return fallback, never DHW
    shared = get_heat_source_profile("district_shared")
    assert is_dhw_active(shared, active_on=True, hp_status="hot_water") is False
    assert is_heating_active(
        shared, active_on=True, hp_status="", has_active_entity=True, has_status_entity=False
    ) is True
    assert is_heating_active(
        shared,
        active_on=False,
        hp_status="",
        has_active_entity=False,
        has_status_entity=False,
        flow_in_temp=32.0,
        flow_out_temp=29.0,
    ) is True


def test_hp_control_gating_for_district_shared_and_boiler():
    cfg_shared = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[_make_zone()],
        tuning=TuningConfig(heat_source_type="district_shared"),
    )
    tel = _make_telemetry(hp_offset_k=0.0)
    res = compute_hp_offset_control(
        cfg_shared,
        tel,
        [21.0],
        [21.3],
        [21.7],
        tel.timestamp_utc.timestamp(),
        [],
        pv_cov_0=1.0,
        all_open_valves={"living": True},
        demand_open_valves={"living": True},
        cur_ops=[21.0],
    )
    assert res.reason == "unsupported_heat_source"
    assert res.recommended_offset_k is None
    assert res.cycle_trim_active is False


def test_observer_pauses_adaptation_during_flow_delta_heating():
    cfg = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=[_make_zone()],
        tuning=TuningConfig(heat_source_type="district_shared", nominal_hp_power_w=8000.0),
    )
    obs = CoupledThermalObserver(cfg, {"living": 21.0})
    tel = _make_telemetry(
        has_active_entity=False,
        has_status_entity=False,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=0.0,
    )
    obs.predict_and_update(300.0, tel, {"living": 0.0}, {"living": 0.0})
    assert obs.u_out_adapt_status["living"] == "compressor_active"
    assert obs.solar_adapt_status["living"] == "compressor_active"


def test_optimizer_auto_season_mode_off_for_non_cooling_sources():
    opt = HydronicMPCOptimizer()
    warm_tel = _make_telemetry(outdoor_temp=24.0, cooling_active=False, hp_status="")
    assert opt.resolve_season_mode("auto", warm_tel, supports_cooling=True) == "cooling"
    assert opt.resolve_season_mode("auto", warm_tel, supports_cooling=False) == "off"


def test_estimate_cop_ashp_vs_gshp_vs_boiler():
    ashp = get_heat_source_profile("ashp_inverter")
    gshp = get_heat_source_profile("gshp_fixed")
    boiler = get_heat_source_profile("boiler")

    assert estimate_cop(boiler, -5.0, 40.0) == 1.0
    cop_gshp_cold = estimate_cop(gshp, -10.0, 35.0, brine_in_temp=0.0)
    cop_gshp_warm = estimate_cop(gshp, 12.0, 35.0, brine_in_temp=0.0)
    assert abs(cop_gshp_cold - cop_gshp_warm) < 1e-6

    cop_ashp_cold = estimate_cop(ashp, -8.0, 35.0)
    cop_ashp_warm = estimate_cop(ashp, 12.0, 35.0)
    assert cop_ashp_warm > cop_ashp_cold * 1.25


def test_defrost_detection_and_4tier_live_heat_output_cascade():
    ashp = get_heat_source_profile("ashp_inverter")
    gshp = get_heat_source_profile("gshp_fixed")

    assert is_defrost_active(ashp, defrost_on=True, hp_status="heating") is True
    assert is_defrost_active(ashp, defrost_on=False, hp_status="Defrosting") is True
    assert is_defrost_active(gshp, defrost_on=True, hp_status="defrost") is False

    assert is_heating_active(ashp, active_on=True, hp_status="heating", defrost_active=True) is False
    assert is_heating_active(ashp, active_on=True, hp_status="defrost") is False

    # Tier 1: direct hp_heat_output_w
    w1, t1 = estimate_live_heat_output_w(
        ashp, hp_heat_output_w=6200.0, hp_flow_rate_l_min=20.0, flow_in_temp=35.0, flow_out_temp=30.0
    )
    assert (w1, t1) == (6200.0, "heat_output")

    # Tier 2: flow_rate + delta_T (4186 * 18/60 * 4 = 5023.2 W)
    w2, t2 = estimate_live_heat_output_w(
        ashp, hp_flow_rate_l_min=18.0, flow_in_temp=34.0, flow_out_temp=30.0, hp_elec_power_w=1500.0
    )
    assert t2 == "flow_delta_rate"
    assert abs(w2 - 5023.2) < 1e-3

    # Tier 3: elec_power * COP
    w3, t3 = estimate_live_heat_output_w(
        ashp, hp_elec_power_w=2000.0, outdoor_temp=7.0, flow_in_temp=35.0
    )
    assert t3 == "elec_cop"
    assert 4000.0 < w3 < 12000.0

    # Tier 4: modulation_pct * nominal
    w4, t4 = estimate_live_heat_output_w(
        ashp, hp_modulation_pct=40.0, nominal_hp_power_w=10000.0
    )
    assert (w4, t4) == (4000.0, "modulation")

    # Tier 5: none
    assert estimate_live_heat_output_w(ashp) == (None, "none")


def test_effective_min_power_w_ashp_vs_gshp_and_boiler():
    ashp_inv = get_heat_source_profile("ashp_inverter")
    gshp_inv = get_heat_source_profile("gshp_inverter")
    boiler = get_heat_source_profile("boiler")

    assert effective_min_power_w(ashp_inv, 0.0, 10.0) == 0.0
    assert effective_min_power_w(gshp_inv, 2500.0, -5.0) == 2500.0
    assert effective_min_power_w(gshp_inv, 2500.0, 12.0) == 2500.0
    assert effective_min_power_w(boiler, 2000.0, -5.0) == 2000.0

    p_min_cold = effective_min_power_w(ashp_inv, 2500.0, -5.0, 35.0)
    p_min_rated = effective_min_power_w(ashp_inv, 2500.0, 7.0, 35.0)
    p_min_mild = effective_min_power_w(ashp_inv, 2500.0, 12.0, 30.0)
    assert abs(p_min_rated - 2500.0) < 1e-6
    assert p_min_cold < p_min_rated < p_min_mild
    assert 0.65 * 2500.0 <= p_min_cold
    assert p_min_mild <= 1.40 * 2500.0


def test_estimate_cop_part_load_and_ashp_frosting_penalty():
    ashp_inv = get_heat_source_profile("ashp_inverter")
    gshp_inv = get_heat_source_profile("gshp_inverter")
    gshp_fixed = get_heat_source_profile("gshp_fixed")

    # load_frac=None remains unchanged
    base_ashp = estimate_cop(ashp_inv, 0.5, 35.0)
    assert estimate_cop(ashp_inv, 0.5, 35.0, load_frac=None) == base_ashp
    assert estimate_cop(ashp_inv, 0.5, 35.0, load_frac=0.45) == base_ashp

    # Modulating high-load COP drop-off above 65%
    cop_mid = estimate_cop(gshp_inv, 0.0, 35.0, brine_in_temp=0.0, load_frac=0.45)
    cop_high = estimate_cop(gshp_inv, 0.0, 35.0, brine_in_temp=0.0, load_frac=1.0)
    assert cop_high < cop_mid

    # Fixed-speed ignores load_frac
    assert estimate_cop(gshp_fixed, 0.0, 35.0, brine_in_temp=0.0, load_frac=1.0) == estimate_cop(
        gshp_fixed, 0.0, 35.0, brine_in_temp=0.0
    )

    # ASHP frosting band (-5..+6C) penalizes high speed much more than moderate speed
    cop_frost_mid = estimate_cop(ashp_inv, 0.5, 35.0, load_frac=0.50)
    cop_frost_high = estimate_cop(ashp_inv, 0.5, 35.0, load_frac=0.95)
    cop_warm_mid = estimate_cop(ashp_inv, 10.0, 35.0, load_frac=0.50)
    cop_warm_high = estimate_cop(ashp_inv, 10.0, 35.0, load_frac=0.95)
    frost_drop_ratio = (cop_frost_mid - cop_frost_high) / cop_frost_mid
    warm_drop_ratio = (cop_warm_mid - cop_warm_high) / cop_warm_mid
    assert frost_drop_ratio > warm_drop_ratio + 0.08


def test_is_in_defrost_band():
    ashp_inv = get_heat_source_profile("ashp_inverter")
    ashp_fixed = get_heat_source_profile("ashp_fixed")
    gshp_inv = get_heat_source_profile("gshp_inverter")
    boiler = get_heat_source_profile("boiler")

    assert is_in_defrost_band(ashp_inv, -6.0) is True
    assert is_in_defrost_band(ashp_inv, 0.5) is True
    assert is_in_defrost_band(ashp_inv, 6.0) is True
    assert is_in_defrost_band(ashp_inv, -6.1) is False
    assert is_in_defrost_band(ashp_inv, 6.1) is False
    assert is_in_defrost_band(ashp_fixed, 0.0) is True
    assert is_in_defrost_band(gshp_inv, 0.0) is False
    assert is_in_defrost_band(boiler, 0.0) is False
