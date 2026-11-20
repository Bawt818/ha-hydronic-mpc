"""Tests for operative temperature and passive cooling dew-point protection."""
from __future__ import annotations

from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.comfort import dew_point_c, is_dew_point_safe, operative_temperature  # noqa: E402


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
