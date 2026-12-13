"""Tests for operative temperature and passive cooling dew-point protection."""
from __future__ import annotations

from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.comfort import (  # noqa: E402
    RADIANT_GAIN_MAX_OFFSET_C,
    dew_point_c,
    envelope_radiant_offset_c,
    is_dew_point_safe,
    operative_temperature,
    prepare_operative_temp_coeffs,
    radiant_gain_offset_c,
    zone_window_u_pair,
    zone_window_u_wk,
)
from engine.models import WindowConfig  # noqa: E402


def test_operative_temperature_slab_and_humidity():
    op_cold_slab = operative_temperature(20.5, 20.0, alpha=0.72, rh_pct=45.0)
    op_warm_slab = operative_temperature(20.5, 25.0, alpha=0.72, rh_pct=45.0)
    assert op_warm_slab > op_cold_slab + 1.2

    op_humid = operative_temperature(20.5, 22.0, alpha=0.72, rh_pct=70.0)
    op_dry = operative_temperature(20.5, 22.0, alpha=0.72, rh_pct=35.0)
    assert op_humid > op_dry


def test_dew_point_and_condensation_interlock():
    dp = dew_point_c(24.0, 60.0)
    assert 15.5 < dp < 16.2

    # Flow temperature within margin (16.5 <= 15.8 + 1.5 = 17.3) -> UNSAFE
    safe_bad, _ = is_dew_point_safe(24.0, 60.0, 16.5, margin_c=1.5)
    assert not safe_bad

    # Flow temperature safely above dew point + margin -> SAFE
    safe_ok, _ = is_dew_point_safe(24.0, 60.0, 18.5, margin_c=1.5)
    assert safe_ok


def test_envelope_radiant_offset_and_window_shutters():
    # Freezing winter weather with glazed Living Room geometry gives meaningful negative shift (~-0.21 °C with 0.75 factor)
    shift_cold = envelope_radiant_offset_c(
        t_air=22.14,
        t_out_win=-6.4,
        t_out_wall=-6.4,
        u_out_eff_wk=40.0,
        c_slab_mj_k=35.0,
        window_eff_u_wk=15.0,
        coeff=1.0,
    )
    assert -0.25 <= shift_cold <= -0.18

    # Closing shutters genuinely reduces radiant chill even when t_out_win == t_out_wall
    # (does not leak removed window conductance back into u_wall)
    shift_shuttered = envelope_radiant_offset_c(
        t_air=22.14,
        t_out_win=-6.4,
        t_out_wall=-6.4,
        u_out_eff_wk=40.0,
        c_slab_mj_k=35.0,
        window_eff_u_wk=15.0 * 0.70,
        coeff=1.0,
        window_base_u_wk=15.0,
    )
    assert shift_shuttered > shift_cold + 0.02
    assert -0.20 <= shift_shuttered <= -0.15

    # NaN and non-finite inputs on ANY parameter must safely return 0.0 (never NaN)
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert envelope_radiant_offset_c(bad, -5.0, -5.0, 40.0, 35.0) == 0.0
        assert envelope_radiant_offset_c(22.0, bad, -5.0, 40.0, 35.0) == 0.0
        assert envelope_radiant_offset_c(22.0, -5.0, bad, 40.0, 35.0) == 0.0
        assert envelope_radiant_offset_c(22.0, -5.0, -5.0, bad, 35.0) == 0.0
        assert envelope_radiant_offset_c(22.0, -5.0, -5.0, 40.0, bad) == 0.0
        assert envelope_radiant_offset_c(22.0, -5.0, -5.0, 40.0, 35.0, window_eff_u_wk=bad) == 0.0
        assert envelope_radiant_offset_c(22.0, -5.0, -5.0, 40.0, 35.0, coeff=bad) == 0.0
        assert (
            envelope_radiant_offset_c(
                22.0, -5.0, -5.0, 40.0, 35.0, window_eff_u_wk=10.0, window_base_u_wk=bad
            )
            == 0.0
        )

    # Hot summer outdoor temperature gives small positive radiant shift
    shift_hot = envelope_radiant_offset_c(
        t_air=23.0,
        t_out_win=32.0,
        t_out_wall=30.0,
        u_out_eff_wk=35.0,
        c_slab_mj_k=35.0,
        window_eff_u_wk=12.0,
        coeff=1.0,
    )
    assert 0.0 < shift_hot <= 0.5

    # Disabled when coeff=0.0, and clamped within [-1.0, 0.5] for extreme deltas
    assert envelope_radiant_offset_c(22.0, -20.0, -20.0, 40.0, 35.0, coeff=0.0) == 0.0
    assert envelope_radiant_offset_c(25.0, -80.0, -80.0, 200.0, 6.0, coeff=2.0) == -1.0
    assert envelope_radiant_offset_c(18.0, 80.0, 80.0, 200.0, 6.0, coeff=2.0) == 0.5

    # Window U estimation sums only matching zone and attenuates 30% when shutter closed
    wins = [
        WindowConfig("w1", "living", "Living S", 220, 300, 180.0, shutter_entity="cover.sh_1"),
        WindowConfig("w2", "living", "Living W", 200, 200, 270.0),
        WindowConfig("w3", "office", "Office N", 150, 150, 0.0),
    ]
    u_open = zone_window_u_wk(wins, "living", shutter_closures={"cover.sh_1": 0.0})
    u_closed = zone_window_u_wk(wins, "living", shutter_closures={"cover.sh_1": 1.0})
    u_base_pair, u_eff_pair = zone_window_u_pair(wins, "living", shutter_closures={"cover.sh_1": 1.0})
    assert abs(u_open - (6.6 + 4.0)) < 1e-6
    assert abs(u_closed - (6.6 * 0.70 + 4.0)) < 1e-6
    assert abs(u_base_pair - u_open) < 1e-6
    assert abs(u_eff_pair - u_closed) < 1e-6
    assert zone_window_u_pair(wins, "living", shutter_closures={"cover.sh_1": float("nan")}) == (
        u_open,
        u_open,
    )

    # operative_temperature keeps backward compatibility and adds env_offset_c when supplied
    op_base = operative_temperature(22.0, 23.0, alpha=0.72, rh_pct=45.0)
    op_shifted = operative_temperature(22.0, 23.0, alpha=0.72, rh_pct=45.0, env_offset_c=-0.3)
    assert abs(op_shifted - (op_base - 0.3)) < 1e-6


def test_radiant_gain_offset_and_operative_temp():
    assert radiant_gain_offset_c(0.0, 12.6) == 0.0
    assert radiant_gain_offset_c(-500.0, 12.6) == 0.0
    assert radiant_gain_offset_c(2000.0, 12.6, coeff=0.0) == 0.0

    off_2kw = radiant_gain_offset_c(2000.0, 12.6, coeff=1.0)
    assert 0.0 < off_2kw <= RADIANT_GAIN_MAX_OFFSET_C
    # Clamped at RADIANT_GAIN_MAX_OFFSET_C for huge sources
    assert radiant_gain_offset_c(50000.0, 6.0, coeff=1.0) == RADIANT_GAIN_MAX_OFFSET_C

    op_no_rad = operative_temperature(21.0, 22.0, alpha=0.72, rh_pct=45.0)
    op_with_rad = operative_temperature(
        21.0, 22.0, alpha=0.72, rh_pct=45.0, rad_offset_c=off_2kw
    )
    assert abs((op_with_rad - op_no_rad) - off_2kw) < 1e-6

    coeffs = prepare_operative_temp_coeffs(
        alpha=0.72,
        rh_pct=45.0,
        rh_coeff=0.01,
        u_out_eff_wk=15.0,
        c_slab_mj_k=12.6,
        coeff=1.0,
    )
    t_op_0 = coeffs.compute(21.0, 22.0, 5.0, 5.0, q_rad_w=0.0)
    t_op_rad = coeffs.compute(21.0, 22.0, 5.0, 5.0, q_rad_w=2000.0)
    assert abs((t_op_rad - t_op_0) - off_2kw) < 1e-6
