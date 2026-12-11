"""Pure-Python thermal physics, EKF observer, comfort, solar, and MPC engine."""
from __future__ import annotations

from .comfort import (
    dew_point_c,
    envelope_radiant_offset_c,
    is_dew_point_safe,
    operative_temperature,
    zone_window_u_pair,
    zone_window_u_wk,
)
from .gain_persistence import GainPersistenceProfile
from .models import (
    ControlDecision,
    CouplingConfig,
    ForecastStep,
    GainConfig,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    WindowConfig,
    ZoneConfig,
    ZoneEstimate,
)
from .observer import CoupledThermalObserver
from .optimizer import HydronicMPCOptimizer
from .solar import (
    clear_sky_irradiance,
    cloud_transmittance,
    compute_zone_solar_watts,
    poa_irradiance,
    solar_position,
)
from .thermal import compute_ufh_power_w, step_thermal_model

__all__ = [
    "ControlDecision",
    "CoupledThermalObserver",
    "CouplingConfig",
    "ForecastStep",
    "GainConfig",
    "GainPersistenceProfile",
    "HydronicMPCOptimizer",
    "SystemConfig",
    "TelemetrySnapshot",
    "TuningConfig",
    "WindowConfig",
    "ZoneConfig",
    "ZoneEstimate",
    "clear_sky_irradiance",
    "cloud_transmittance",
    "compute_ufh_power_w",
    "compute_zone_solar_watts",
    "dew_point_c",
    "envelope_radiant_offset_c",
    "is_dew_point_safe",
    "operative_temperature",
    "poa_irradiance",
    "solar_position",
    "step_thermal_model",
    "zone_window_u_pair",
    "zone_window_u_wk",
]
