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
    get_heat_source_profile,
    is_dhw_active,
    is_heating_active,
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
