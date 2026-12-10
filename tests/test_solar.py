"""Tests for pure-Python solar position, POA, and shutter rules."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.models import SystemConfig, WindowConfig, ZoneConfig  # noqa: E402
from engine.solar import (  # noqa: E402
    clear_sky_irradiance,
    cloud_transmittance,
    compute_zone_solar_watts,
    decompose_cloudy_irradiance,
    estimate_pv_watts,
    poa_irradiance,
    solar_position,
)


def _sample_config() -> SystemConfig:
    z = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v1"],
    )
    w_south_vert = WindowConfig(
        id="w_s",
        zone_id="living",
        name="South Vert",
        height_cm=200,
        width_cm=150,
        azimuth_deg=180,
        tilt_deg=90,
        shutter_entity="cover.living_s",
        shutter_attenuation=0.88,
        daytime_expected_closure=0.0,
    )
    return SystemConfig(latitude=52.23, longitude=21.01, zones=[z], windows=[w_south_vert])


def test_solar_position_poland_midday_and_midnight():
    noon_utc = datetime(2026, 6, 21, 10, 30, tzinfo=timezone.utc)
    el_noon, az_noon = solar_position(noon_utc, 52.23, 21.01)
    assert el_noon > 55.0
    assert 140.0 < az_noon < 220.0

    mid_utc = datetime(2026, 6, 21, 22, 30, tzinfo=timezone.utc)
    el_mid, _ = solar_position(mid_utc, 52.23, 21.01)
    assert el_mid < 0.0
    assert clear_sky_irradiance(el_mid) == (0.0, 0.0, 0.0)


def test_poa_roof_vs_vertical_summer_midday():
    dni, dhi, ghi = clear_sky_irradiance(55.0)
    # At high summer sun (55 deg), 35-deg roof catches near-perpendicular sun vs 90-deg vertical
    i_roof = poa_irradiance(55.0, 180.0, 35.0, 180.0, dni, dhi, ghi)
    i_vert = poa_irradiance(55.0, 180.0, 90.0, 180.0, dni, dhi, ghi)
    assert i_roof > i_vert * 1.4


def test_shutter_attenuation_and_night_to_day_forecast():
    cfg = _sample_config()
    day_dt = datetime(2026, 4, 15, 10, 30, tzinfo=timezone.utc)

    q_open, _ = compute_zone_solar_watts(
        cfg, day_dt, 0.0, "sunny", {"cover.living_s": 0.0}, False, 40.0
    )
    q_closed, _ = compute_zone_solar_watts(
        cfg, day_dt, 0.0, "sunny", {"cover.living_s": 1.0}, False, 40.0
    )
    assert q_open["living"] > 400.0
    # 88% attenuation -> closed is ~12% of open
    assert abs(q_closed["living"] / q_open["living"] - 0.12) < 1e-6

    # Nighttime-to-daytime forecast rule: at 4 AM (el <= 0), closed shutter must NOT hide 11 AM sun
    q_fc_day, _ = compute_zone_solar_watts(
        cfg, day_dt, 0.0, "sunny", {"cover.living_s": 1.0}, True, -15.0
    )
    assert abs(q_fc_day["living"] - q_open["living"]) < 1e-6
    assert cloud_transmittance(100.0, None) < cloud_transmittance(0.0, None)


def test_overhang_passes_winter_sun_blocks_high_summer_sun():
    dni_w, dhi_w, ghi_w = clear_sky_irradiance(20.0)
    i_no_oh_w = poa_irradiance(20.0, 205.0, 90.0, 205.0, dni_w, dhi_w, ghi_w, overhang_cutoff_deg=90.0)
    i_oh_w = poa_irradiance(20.0, 205.0, 90.0, 205.0, dni_w, dhi_w, ghi_w, overhang_cutoff_deg=45.0)
    assert abs(i_oh_w - i_no_oh_w) < 1e-6

    dni_s, dhi_s, ghi_s = clear_sky_irradiance(60.0)
    i_no_oh_s = poa_irradiance(60.0, 205.0, 90.0, 205.0, dni_s, dhi_s, ghi_s, overhang_cutoff_deg=90.0)
    i_oh_s = poa_irradiance(60.0, 205.0, 90.0, 205.0, dni_s, dhi_s, ghi_s, overhang_cutoff_deg=45.0)
    assert i_oh_s < i_no_oh_s * 0.45
    assert i_oh_s > dhi_s * 0.45


def test_side_wall_azimuth_shading_blocks_morning_passes_afternoon():
    dni, dhi, ghi = clear_sky_irradiance(25.0)
    # 165 deg (east-of-south morning sun) is behind wall at az_min_deg=215 -> beam blocked
    i_unshaded_morn = poa_irradiance(25.0, 165.0, 90.0, 205.0, dni, dhi, ghi)
    i_shaded_morn = poa_irradiance(25.0, 165.0, 90.0, 205.0, dni, dhi, ghi, az_min_deg=215.0)
    assert i_shaded_morn < i_unshaded_morn * 0.35

    # 235 deg (west-of-south afternoon sun) clears wall -> full direct beam passes
    i_unshaded_aft = poa_irradiance(25.0, 235.0, 90.0, 205.0, dni, dhi, ghi)
    i_shaded_aft = poa_irradiance(25.0, 235.0, 90.0, 205.0, dni, dhi, ghi, az_min_deg=215.0)
    assert abs(i_shaded_aft - i_unshaded_aft) < 1e-6


def test_estimate_pv_watts_day_night_and_clouds():
    noon_utc = datetime(2026, 11, 21, 10, 30, tzinfo=timezone.utc)
    night_utc = datetime(2026, 11, 21, 22, 0, tzinfo=timezone.utc)
    assert estimate_pv_watts(noon_utc, 51.82, 19.57, 0.0, "sunny", 0.0) == 0.0
    assert estimate_pv_watts(night_utc, 51.82, 19.57, 0.0, "clear-night", 19.2) == 0.0
    clear_w = estimate_pv_watts(noon_utc, 51.82, 19.57, 0.0, "sunny", 19.2)
    cloudy_w = estimate_pv_watts(noon_utc, 51.82, 19.57, 100.0, "cloudy", 19.2)
    assert clear_w > 4000.0
    assert 0.0 < cloudy_w < clear_w * 0.45


def test_fallback_solar_area_windowless_and_superseded_by_window():
    day_dt = datetime(2026, 4, 15, 10, 30, tzinfo=timezone.utc)
    z_fallback = ZoneConfig(
        id="office",
        name="Office",
        temp_entity="sensor.t_off",
        valve_entities=["switch.v_off"],
        fallback_solar_area_m2=1.2,
    )
    z_zero = ZoneConfig(
        id="hall",
        name="Hall",
        temp_entity="sensor.t_hall",
        valve_entities=["switch.v_hall"],
        fallback_solar_area_m2=0.0,
    )
    cfg = SystemConfig(latitude=52.23, longitude=21.01, zones=[z_fallback, z_zero], windows=[])
    q_sol, ghi_eff = compute_zone_solar_watts(
        cfg, day_dt, 0.0, "sunny", {}, False, 40.0, solar_multipliers={"office": 1.25}
    )
    assert ghi_eff > 200.0
    assert abs(q_sol["office"] - 1.2 * ghi_eff * 1.25) < 1e-6
    assert q_sol["hall"] == 0.0

    # Adding an explicit WindowConfig supersedes fallback_solar_area_m2
    win = WindowConfig(
        id="w_off",
        zone_id="office",
        name="North Window",
        height_cm=100,
        width_cm=100,
        azimuth_deg=0.0,
        tilt_deg=90.0,
        shgc=0.5,
    )
    cfg_win = SystemConfig(latitude=52.23, longitude=21.01, zones=[z_fallback], windows=[win])
    q_sol_win, _ = compute_zone_solar_watts(cfg_win, day_dt, 0.0, "sunny", {}, False, 40.0)
    # North vertical window receives only diffuse + ground reflection (much less than 1.2 * GHI)
    assert 0.0 < q_sol_win["office"] < 0.4 * (1.2 * ghi_eff)


def test_decompose_cloudy_irradiance_overcast_eliminates_phantom_beam():
    dec_noon = datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc)
    el_deg, az_deg = solar_position(dec_noon, 52.23, 21.01)
    assert 10.0 < el_deg < 20.0
    dni_clr, dhi_clr, ghi_clr = clear_sky_irradiance(el_deg)

    # 100% overcast cloud cover: zero direct beam, vertical south window POA < GHI
    dni_100, dhi_100, ghi_100, _ = decompose_cloudy_irradiance(el_deg, 100.0, "cloudy")
    assert dni_100 == 0.0
    assert abs(dhi_100 - ghi_100) < 1e-9
    poa_100 = poa_irradiance(el_deg, az_deg, 90.0, 180.0, dni_100, dhi_100, ghi_100)
    assert poa_100 < ghi_100
    assert abs(poa_100 / ghi_100 - 0.6) < 1e-6

    # "cloudy" condition without cloud_coverage_pct: near-zero direct beam, POA < GHI
    dni_cond, dhi_cond, ghi_cond, _ = decompose_cloudy_irradiance(el_deg, None, "cloudy")
    assert dni_cond < 10.0
    poa_cond = poa_irradiance(el_deg, az_deg, 90.0, 180.0, dni_cond, dhi_cond, ghi_cond)
    assert poa_cond < ghi_cond

    # 50% partly cloudy: partial beam, elevated diffuse, horizontal energy balance holds
    dni_50, dhi_50, ghi_50, _ = decompose_cloudy_irradiance(el_deg, 50.0, "partlycloudy")
    assert 0.0 < dni_50 < dni_clr
    assert dhi_50 > dhi_clr * 0.5
    sin_el = __import__("math").sin(__import__("math").radians(el_deg))
    assert abs(dni_50 * sin_el + dhi_50 - ghi_50) < 1e-6

    # 0% sunny: exact match with clear-sky irradiance
    dni_0, dhi_0, ghi_0, trans_0 = decompose_cloudy_irradiance(el_deg, 0.0, "sunny")
    assert (dni_0, dhi_0, ghi_0, trans_0) == (dni_clr, dhi_clr, ghi_clr, 1.0)



