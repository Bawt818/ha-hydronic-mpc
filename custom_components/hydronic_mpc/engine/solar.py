"""Pure-Python solar geometry, cloud transmittance, and window solar gain model."""
from __future__ import annotations

from datetime import datetime, timezone
import math

from .models import SystemConfig

_DEG2RAD = math.pi / 180.0
_RAD2DEG = 180.0 / math.pi

_CONDITION_TRANSMITTANCE = {
    "sunny": 1.0,
    "clear-night": 1.0,
    "partlycloudy": 0.68,
    "windy": 0.85,
    "windy-variant": 0.65,
    "cloudy": 0.32,
    "exceptional": 0.55,
    "fog": 0.22,
    "hail": 0.20,
    "lightning": 0.20,
    "lightning-rainy": 0.18,
    "pouring": 0.18,
    "rainy": 0.18,
    "snowy": 0.22,
    "snowy-rainy": 0.18,
}


def solar_position(dt_utc: datetime, lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """Compute (elevation_deg, azimuth_deg) using Spencer/NOAA equations.

    Azimuth convention: 0=North, 90=East, 180=South, 270=West.
    """
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    doy = dt_utc.timetuple().tm_yday
    hour_utc = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0

    # Fractional year (radians)
    gamma = (2.0 * math.pi / 365.0) * (doy - 1.0 + (hour_utc - 12.0) / 24.0)

    # Equation of time (minutes)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )

    # Solar declination (radians)
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )

    true_solar_time_min = (hour_utc * 60.0 + eqtime + 4.0 * lon_deg) % 1440.0
    hour_angle_deg = true_solar_time_min / 4.0 - 180.0
    ha = hour_angle_deg * _DEG2RAD
    lat = lat_deg * _DEG2RAD

    cos_zenith = max(
        -1.0, min(1.0, math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha))
    )
    zenith = math.acos(cos_zenith)
    elevation_deg = 90.0 - zenith * _RAD2DEG

    sin_zen = math.sin(zenith)
    if abs(sin_zen) < 1e-9:
        azimuth_deg = 180.0
    else:
        cos_az = max(
            -1.0,
            min(
                1.0,
                (math.sin(lat) * cos_zenith - math.sin(decl)) / (math.cos(lat) * sin_zen),
            ),
        )
        # NOAA formula gives azimuth clockwise from South or North depending on sign
        # Use standard spherical trig relative to North:
        az_from_south = math.acos(cos_az) * _RAD2DEG
        if hour_angle_deg > 0.0:
            azimuth_deg = (az_from_south + 180.0) % 360.0
        else:
            azimuth_deg = (540.0 - az_from_south) % 360.0

    return elevation_deg, azimuth_deg


def clear_sky_irradiance(elevation_deg: float) -> tuple[float, float, float]:
    """Return clear-sky (dni, dhi, ghi) in W/m^2 using Kasten-Young air mass."""
    if elevation_deg <= 0.0:
        return 0.0, 0.0, 0.0

    sin_el = math.sin(elevation_deg * _DEG2RAD)
    am = 1.0 / (sin_el + 0.50572 * ((elevation_deg + 6.07995) ** -1.6364))
    dni = 1361.0 * (0.7 ** (am ** 0.678))
    ghi = dni * sin_el * 1.12
    dhi = 0.12 * ghi
    return dni, dhi, ghi


def decompose_cloudy_irradiance(
    elevation_deg: float,
    cloud_coverage_pct: float | None,
    condition: str | None,
) -> tuple[float, float, float, float]:
    """Decompose clear-sky irradiance into energy-conserving (dni, dhi, ghi_eff, trans).

    Under overcast skies direct beam (DNI) collapses toward zero so vertical
    windows receive diffuse + ground-reflected irradiance rather than phantom beam.
    """
    if elevation_deg <= 0.0:
        return 0.0, 0.0, 0.0, 0.0

    dni_clr, dhi_clr, ghi_clr = clear_sky_irradiance(elevation_deg)
    trans = cloud_transmittance(cloud_coverage_pct, condition)
    if ghi_clr <= 0.0:
        return 0.0, 0.0, 0.0, trans

    df_clr = dhi_clr / ghi_clr
    kt_rel = max(0.0, min(1.0, (trans - 0.30) / 0.70))
    beam_clarity = kt_rel ** 1.4
    if cloud_coverage_pct is not None:
        c = max(0.0, min(1.0, cloud_coverage_pct / 100.0))
        beam_clarity = min(beam_clarity, max(0.0, 1.0 - 0.85 * (c ** 1.5)))

    if beam_clarity >= 0.9999 and trans >= 0.9999:
        return dni_clr, dhi_clr, ghi_clr, 1.0

    ghi_eff = ghi_clr * trans
    df = min(1.0, max(df_clr, 1.0 - (1.0 - df_clr) * beam_clarity))
    dhi = ghi_eff * df
    sin_el = math.sin(elevation_deg * _DEG2RAD)
    dni = min(dni_clr, max(0.0, ghi_eff - dhi) / max(sin_el, 1e-4))
    return dni, dhi, ghi_eff, trans


def cloud_transmittance(cloud_coverage_pct: float | None, condition: str | None) -> float:
    """Compute cloud transmittance multiplier in [0.18, 1.0]."""
    if cloud_coverage_pct is not None:
        c = max(0.0, min(1.0, cloud_coverage_pct / 100.0))
        return max(0.18, 1.0 - 0.75 * (c ** 3.4))
    if condition:
        return _CONDITION_TRANSMITTANCE.get(condition.lower(), 0.55)
    return 0.55


def overhang_beam_factor(elevation_deg: float, overhang_cutoff_deg: float) -> float:
    """Compute direct beam transmission through an overhead overhang/extrusion.

    Passes 100% below (cutoff - 15°), ramps linearly, and leaves 15% above (cutoff + 15°).
    """
    if overhang_cutoff_deg >= 89.0 or elevation_deg <= overhang_cutoff_deg - 15.0:
        return 1.0
    if elevation_deg >= overhang_cutoff_deg + 15.0:
        return 0.15
    return 1.0 - 0.85 * ((elevation_deg - (overhang_cutoff_deg - 15.0)) / 30.0)


def side_shading_beam_factor(
    azimuth_deg: float, az_min_deg: float = 0.0, az_max_deg: float = 360.0
) -> float:
    """Compute direct beam transmission between horizontal side obstructions (e.g. L-shaped wing).

    Uses a 10°-wide linear penumbra ramp (±5° around az_min_deg / az_max_deg).
    """
    if az_min_deg <= 0.0 and az_max_deg >= 360.0:
        return 1.0
    f_min = (
        1.0
        if az_min_deg <= 0.0
        else max(0.0, min(1.0, (azimuth_deg - (az_min_deg - 5.0)) / 10.0))
    )
    f_max = (
        1.0
        if az_max_deg >= 360.0
        else max(0.0, min(1.0, ((az_max_deg + 5.0) - azimuth_deg) / 10.0))
    )
    return f_min * f_max


def poa_irradiance(
    elevation_deg: float,
    azimuth_deg: float,
    tilt_deg: float,
    win_azimuth_deg: float,
    dni: float,
    dhi: float,
    ghi: float,
    overhang_cutoff_deg: float = 90.0,
    az_min_deg: float = 0.0,
    az_max_deg: float = 360.0,
) -> float:
    """Compute Plane-Of-Array irradiance (W/m^2) on a tilted/vertical window."""
    if elevation_deg <= 0.0:
        return 0.0
    el = elevation_deg * _DEG2RAD
    tilt = tilt_deg * _DEG2RAD
    d_az = (azimuth_deg - win_azimuth_deg) * _DEG2RAD

    cos_inc = math.sin(el) * math.cos(tilt) + math.cos(el) * math.sin(tilt) * math.cos(d_az)
    beam = (
        dni
        * max(0.0, cos_inc)
        * overhang_beam_factor(elevation_deg, overhang_cutoff_deg)
        * side_shading_beam_factor(azimuth_deg, az_min_deg, az_max_deg)
    )
    diffuse = dhi * 0.5 * (1.0 + math.cos(tilt))
    ground = 0.2 * ghi * 0.5 * (1.0 - math.cos(tilt))
    return max(0.0, beam + diffuse + ground)


def compute_zone_solar_watts(
    config: SystemConfig,
    dt_utc: datetime,
    cloud_coverage_pct: float | None,
    condition: str | None,
    shutter_closures: dict[str, float],
    is_future_forecast: bool,
    current_sun_elevation_deg: float,
    solar_multipliers: dict[str, float] | None = None,
) -> tuple[dict[str, float], float]:
    """Compute per-zone solar heat gain (W) and effective horizontal GHI (W/m^2)."""
    el_deg, az_deg = solar_position(dt_utc, config.latitude, config.longitude)
    dni, dhi, ghi_eff, _ = decompose_cloudy_irradiance(el_deg, cloud_coverage_pct, condition)

    out: dict[str, float] = {z.id: 0.0 for z in config.zones}
    if el_deg <= 0.0 or ghi_eff <= 0.0:
        return out, 0.0

    night_to_day = is_future_forecast and current_sun_elevation_deg <= 0.0 and el_deg > 5.0
    windowed_zones = {win.zone_id for win in config.windows}
    for win in config.windows:
        if win.zone_id not in out:
            continue
        if night_to_day:
            closure = max(0.0, min(1.0, win.daytime_expected_closure))
        elif win.shutter_entity:
            closure = max(0.0, min(1.0, shutter_closures.get(win.shutter_entity, 0.0)))
        else:
            closure = 0.0

        i_poa = poa_irradiance(
            el_deg,
            az_deg,
            win.tilt_deg,
            win.azimuth_deg,
            dni,
            dhi,
            ghi_eff,
            overhang_cutoff_deg=win.overhang_cutoff_deg,
            az_min_deg=win.azimuth_min_deg,
            az_max_deg=win.azimuth_max_deg,
        )
        q_win = (
            win.area_m2
            * win.shgc
            * win.shading_factor
            * (1.0 - win.shutter_attenuation * closure)
            * i_poa
        )
        out[win.zone_id] += q_win

    for z in config.zones:
        if z.id not in windowed_zones and z.fallback_solar_area_m2 > 0.0:
            out[z.id] = z.fallback_solar_area_m2 * ghi_eff

    if solar_multipliers:
        for zid in out:
            out[zid] *= max(0.2, min(2.0, solar_multipliers.get(zid, 1.0)))

    return out, ghi_eff


def estimate_pv_watts(
    dt_utc: datetime,
    lat_deg: float,
    lon_deg: float,
    cloud_coverage_pct: float | None,
    condition: str | None,
    installed_kwp: float,
) -> float:
    """Estimate composite PV array output (W) over a 33-deg E/S/W roof from sky conditions."""
    if installed_kwp <= 0.0:
        return 0.0
    el_deg, az_deg = solar_position(dt_utc, lat_deg, lon_deg)
    if el_deg <= 0.0:
        return 0.0

    dni, dhi, ghi_eff, _ = decompose_cloudy_irradiance(el_deg, cloud_coverage_pct, condition)
    if ghi_eff <= 0.0:
        return 0.0

    poa_e = poa_irradiance(el_deg, az_deg, 33.0, 90.0, dni, dhi, ghi_eff)
    poa_s = poa_irradiance(el_deg, az_deg, 33.0, 180.0, dni, dhi, ghi_eff)
    poa_w = poa_irradiance(el_deg, az_deg, 33.0, 270.0, dni, dhi, ghi_eff)
    poa_comp = 0.25 * poa_e + 0.50 * poa_s + 0.25 * poa_w

    est_w = poa_comp * installed_kwp * 0.78
    return max(0.0, min(installed_kwp * 950.0, est_w))
