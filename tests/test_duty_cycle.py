"""Tests for online outdoor-temperature-dependent heating delivery learning."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "custom_components" / "hydronic_mpc"
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import pytest

from engine.duty_cycle import (
    DT_REF_DEFAULT_K,
    DUTY_BIN_CENTERS_C,
    DUTY_MAX,
    DUTY_MIN,
    MAX_BIN_WEIGHT_HOURS,
    PRIOR_WEIGHT_HOURS,
    DutyCycleLearner,
)
from engine.heat_source import get_heat_source_profile


def test_four_tier_observation_hierarchy():
    fixed = get_heat_source_profile("gshp_fixed")
    inv = get_heat_source_profile("ashp_inverter")
    learner = DutyCycleLearner(inv.source_type)

    # Tier 1: heat_output_w
    val, tier = learner.observe_instantaneous_delivery(
        inv,
        10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        hp_heat_output_w=7500.0,
        flow_in_temp=35.0,
        flow_out_temp=30.0,
        has_active_entity=True,
        has_status_entity=True,
    )
    assert tier == "heat_output"
    assert val == pytest.approx(0.75)

    # Tier 1 during DHW or off -> 0.0
    val_dhw, tier_dhw = learner.observe_instantaneous_delivery(
        inv,
        10000.0,
        is_heating_now=False,
        is_dhw_now=True,
        hp_heat_output_w=9000.0,
        flow_in_temp=50.0,
        flow_out_temp=44.0,
        has_active_entity=True,
        has_status_entity=True,
    )
    assert tier_dhw == "heat_output"
    assert val_dhw == 0.0

    # Tier 2: flow_delta (fixed-speed -> 1.0 when heating)
    val_f, tier_f = learner.observe_instantaneous_delivery(
        fixed,
        10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        hp_heat_output_w=None,
        flow_in_temp=34.0,
        flow_out_temp=29.0,
        has_active_entity=True,
        has_status_entity=True,
    )
    assert tier_f == "flow_delta"
    assert val_f == 1.0

    # Tier 2: flow_delta (modulating -> asymmetric dt_ref_k calibration)
    assert learner.dt_ref_k == pytest.approx(DT_REF_DEFAULT_K)
    val_m, tier_m = learner.observe_instantaneous_delivery(
        inv,
        10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        hp_heat_output_w=None,
        flow_in_temp=38.0,
        flow_out_temp=30.0,  # dT = 8.0 > 5.0 -> dt_ref_k rises by 0.25*(8-5)=0.75 -> 5.75
        has_active_entity=True,
        has_status_entity=True,
    )
    assert tier_m == "flow_delta"
    assert learner.dt_ref_k == pytest.approx(5.75)
    assert val_m == 1.0  # 8.0 / 5.75 clamped to 1.0

    # Lower dT decays dt_ref_k very slowly
    val_m2, _ = learner.observe_instantaneous_delivery(
        inv,
        10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        hp_heat_output_w=None,
        flow_in_temp=33.0,
        flow_out_temp=30.0,  # dT = 3.0
        has_active_entity=True,
        has_status_entity=True,
    )
    assert learner.dt_ref_k == pytest.approx(5.75 - 0.002 * (5.75 - 3.0))
    assert val_m2 == pytest.approx(3.0 / learner.dt_ref_k)

    # Tier 3: binary only
    val_b, tier_b = learner.observe_instantaneous_delivery(
        inv,
        10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        has_active_entity=True,
        has_status_entity=False,
    )
    assert tier_b == "binary"
    assert val_b == pytest.approx(inv.binary_modulation_prior)

    # Tier 4: no telemetry -> prior
    val_p, tier_p = learner.observe_instantaneous_delivery(
        inv,
        10000.0,
        is_heating_now=False,
        is_dhw_now=False,
        hp_heat_output_w=None,
        flow_in_temp=None,
        flow_out_temp=None,
        has_active_entity=False,
        has_status_entity=False,
    )
    assert tier_p == "prior"
    assert val_p is None


def test_demand_window_gating_and_dhw_off_inclusion():
    inv = get_heat_source_profile("gshp_inverter")
    learner = DutyCycleLearner(inv.source_type)

    common = dict(
        t_out_c=2.0,
        dt_s=300.0,
        profile=inv,
        nominal_hp_power_w=10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        cooling_active=False,
        open_ctrl_weight=6.0,
        total_ctrl_heat_weight=10.0,
        mean_op_deficit_c=0.10,  # steady-state idling
        in_setback_ramp=False,
        hp_heat_output_w=3000.0,
        flow_in_temp=None,
        flow_out_temp=None,
        has_active_entity=True,
        has_status_entity=True,
    )

    # Steady-state inverter idling (deficit < 0.35 and not in ramp) -> skipped
    assert learner.update(**common) is False
    assert learner.total_hours == 0.0

    # Cooling active -> skipped even with deficit
    assert learner.update(**{**common, "cooling_active": True, "mean_op_deficit_c": 1.0}) is False

    # Less than 50% hydraulic weight open -> skipped
    assert learner.update(**{**common, "open_ctrl_weight": 4.0, "mean_op_deficit_c": 1.0}) is False

    # Genuine demand via setback ramp -> accepted
    assert learner.update(**{**common, "in_setback_ramp": True, "hp_heat_output_w": 8500.0}) is True
    assert learner.total_hours == pytest.approx(300.0 / 3600.0)

    # DHW during demand window -> accepted as 0.0 (reduces effective duty)
    assert learner.update(**{**common, "in_setback_ramp": True, "is_heating_now": False, "is_dhw_now": True, "hp_heat_output_w": 8500.0}) is True
    assert learner.total_hours == pytest.approx(600.0 / 3600.0)
    assert learner.bin_means[2] == pytest.approx(0.425)


def test_ashp_non_monotonic_defrost_dip_shrinkage_and_cap():
    ashp = get_heat_source_profile("ashp_inverter")
    learner = DutyCycleLearner(ashp.source_type)

    # Feed 24h at -10C (0.72), 24h at +2C (0.52 defrost dip), 24h at +7C (0.85)
    for t_out, q_w in [(-10.0, 7200.0), (2.0, 5200.0), (7.0, 8500.0)]:
        for _ in range(288):  # 288 * 5 min = 24h
            assert learner.update(
                t_out_c=t_out,
                dt_s=300.0,
                profile=ashp,
                nominal_hp_power_w=10000.0,
                is_heating_now=True,
                is_dhw_now=False,
                cooling_active=False,
                open_ctrl_weight=10.0,
                total_ctrl_heat_weight=10.0,
                mean_op_deficit_c=0.8,
                in_setback_ramp=True,
                hp_heat_output_w=q_w,
                flow_in_temp=None,
                flow_out_temp=None,
                has_active_entity=True,
                has_status_entity=True,
            )

    d_neg10 = learner.effective_duty(-10.0, ashp)
    d_pos2 = learner.effective_duty(2.0, ashp)
    d_pos7 = learner.effective_duty(7.0, ashp)

    # Defrost dip around +2C is preserved (lower than both -10C and +7C)
    assert d_pos2 < d_neg10
    assert d_pos2 < d_pos7

    # Exact shrinkage formula check on bin 2 (+2C): prior 0.68 with 8h, obs 0.52 with 24h
    expected_pos2 = (0.68 * PRIOR_WEIGHT_HOURS + 0.52 * 24.0) / (PRIOR_WEIGHT_HOURS + 24.0)
    assert d_pos2 == pytest.approx(expected_pos2, abs=1e-4)

    # Linear interpolation between +2C and +7C
    d_mid = learner.effective_duty(4.5, ashp)
    assert d_mid == pytest.approx(0.5 * (d_pos2 + d_pos7), abs=1e-4)

    # Memory cap at MAX_BIN_WEIGHT_HOURS
    for _ in range(1000):
        learner.update(
            t_out_c=2.0,
            dt_s=300.0,
            profile=ashp,
            nominal_hp_power_w=10000.0,
            is_heating_now=True,
            is_dhw_now=False,
            cooling_active=False,
            open_ctrl_weight=10.0,
            total_ctrl_heat_weight=10.0,
            mean_op_deficit_c=0.8,
            in_setback_ramp=True,
            hp_heat_output_w=1000.0,  # 0.10 -> clamped on output
            flow_in_temp=None,
            flow_out_temp=None,
            has_active_entity=True,
            has_status_entity=True,
        )
    assert learner.bin_hours[2] <= MAX_BIN_WEIGHT_HOURS + 1e-9
    assert DUTY_MIN <= learner.effective_duty(2.0, ashp) <= DUTY_MAX


def test_serialization_and_auto_reset_on_source_type_change():
    gshp = get_heat_source_profile("gshp_fixed")
    learner = DutyCycleLearner(gshp.source_type)
    learner.bin_means[2] = 0.70
    learner.bin_hours[2] = 16.0
    learner.total_hours = 16.0
    learner.dt_ref_k = 6.5
    learner.last_tier = "heat_output"

    payload = learner.to_dict()
    restored = DutyCycleLearner.from_dict(payload, "gshp_fixed")
    assert restored.bin_means[2] == pytest.approx(0.70)
    assert restored.bin_hours[2] == pytest.approx(16.0)
    assert restored.dt_ref_k == pytest.approx(6.5)
    assert restored.last_tier == "heat_output"

    # Changing heat_source_type auto-resets cleanly
    reset_on_change = DutyCycleLearner.from_dict(payload, "ashp_inverter")
    assert reset_on_change.source_type == "ashp_inverter"
    assert reset_on_change.total_hours == 0.0
    assert reset_on_change.bin_hours == [0.0] * len(DUTY_BIN_CENTERS_C)
    assert reset_on_change.dt_ref_k == pytest.approx(DT_REF_DEFAULT_K)

    # Summary structure
    summary = restored.summary(2.0, gshp, cycle_trim_active_or_offset=False)
    assert summary["observation_tier"] == "heat_output"
    assert "2C" in summary["bins"]
    assert summary["bins"]["2C"]["hours"] == 16.0


def test_duty_cycle_accepts_cascade_live_heat_output():
    ashp = get_heat_source_profile("ashp_inverter")
    learner = DutyCycleLearner(ashp.source_type)
    updated = learner.update(
        t_out_c=2.0,
        dt_s=300.0,
        profile=ashp,
        nominal_hp_power_w=10000.0,
        is_heating_now=True,
        is_dhw_now=False,
        cooling_active=False,
        open_ctrl_weight=8.0,
        total_ctrl_heat_weight=10.0,
        mean_op_deficit_c=0.8,
        in_setback_ramp=True,
        hp_heat_output_w=None,
        flow_in_temp=34.0,
        flow_out_temp=30.0,
        has_active_entity=True,
        has_status_entity=True,
        live_heat_output_w=6000.0,
    )
    assert updated is True
    assert learner.last_tier == "heat_output"
    assert learner.bin_means[2] == pytest.approx(0.60)
