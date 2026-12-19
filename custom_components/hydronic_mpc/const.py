"""Constants and default tuning parameters for Hydronic Coupled MPC."""
from __future__ import annotations

DOMAIN = "hydronic_mpc"
PLATFORMS = ["climate", "number", "sensor", "binary_sensor", "switch", "select"]
STORAGE_VERSION = 1
STORAGE_KEY_PREFIX = f"{DOMAIN}_state"
EPISODES_STORAGE_KEY_PREFIX = f"{DOMAIN}_episodes"
SERVICE_HARVEST_GOLDEN_EPISODES = "harvest_golden_episodes"
UPDATE_INTERVAL_MINUTES = 5

# Read-only drift detection thresholds
DRIFT_MAE_4H_THRESHOLD_C = 0.50
DRIFT_U_OUT_SCALE_LOW = 0.55
DRIFT_U_OUT_SCALE_HIGH = 1.85
DRIFT_CONSECUTIVE_DAYS = 3

# Hub / Heat Pump configuration keys
CONF_HUB_NAME = "hub_name"
CONF_HEAT_SOURCE_TYPE = "heat_source_type"
CONF_COMPRESSOR_ENTITY = "compressor_entity"
CONF_HP_STATUS_ENTITY = "hp_status_entity"
CONF_HP_DEFROST_ENTITY = "hp_defrost_entity"
CONF_HP_HEAT_OUTPUT_ENTITY = "hp_heat_output_entity"
CONF_HP_ELEC_POWER_ENTITY = "hp_elec_power_entity"
CONF_HP_FLOW_RATE_ENTITY = "hp_flow_rate_entity"
CONF_HP_MODULATION_ENTITY = "hp_modulation_entity"
CONF_FLOW_IN_ENTITY = "flow_in_entity"
CONF_FLOW_OUT_ENTITY = "flow_out_entity"
CONF_OUTDOOR_TEMP_ENTITY = "outdoor_temp_entity"
CONF_AMBIENT_TEMP_ENTITY = "ambient_temp_entity"
CONF_AMBIENT_TEMP_C = "ambient_temp_c"
CONF_HP_OFFSET_ENTITY = "hp_offset_entity"
CONF_HP_TARGET_WRITE_ENTITY = "hp_target_write_entity"
CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY = "luxtronik_correction_entity"
CONF_COOLING_ACTIVE_ENTITY = "cooling_active_entity"
CONF_WEATHER_ENTITY = "weather_entity"
CONF_CLOUD_COVERAGE_ENTITY = "cloud_coverage_entity"
CONF_SOLAR_IRRADIANCE_ENTITY = "solar_irradiance_entity"
CONF_PV_POWER_ENTITY = "pv_power_entity"
CONF_GRID_EXPORT_ENTITY = "grid_export_entity"
CONF_PV_FORECAST_ENTITIES = "pv_forecast_entities"
CONF_BRINE_IN_ENTITY = "brine_in_entity"
CONF_HP_TARGET_TEMP_ENTITY = "hp_target_temp_entity"
CONF_SCHEDULE_ENTITY = "schedule_entity"
CONF_PRICE_ENTITY = "price_entity"
CONF_MIN_HP_POWER_W = "min_hp_power_w"
CONF_DEW_POINT_MARGIN_C = "dew_point_margin_c"
CONF_HUB = "hub"

PRESET_COMFORT = "comfort"
PRESET_ECO = "eco"
PRESET_MODES = [PRESET_COMFORT, PRESET_ECO]

# Topology collections stored in entry.data / entry.options
CONF_ZONES = "zones"
CONF_UNCONTROLLED_ZONES = "uncontrolled_zones"
CONF_WINDOWS = "windows"
CONF_GAINS = "gains"
CONF_COUPLINGS = "couplings"
CONF_TUNING = "tuning"
CONF_HISTORY_START = "history_start"
PASS_THROUGH_SOURCE_AOZ = "__aoz__"
PASS_THROUGH_SOURCE_ANY = "__any__"

# Defaults
DEFAULT_HUB_NAME = "Hydronic Coupled MPC"
DEFAULT_AMBIENT_TEMP_C = 21.0
DEFAULT_AMBIENT_COUPLING_WK = 0.0
DEFAULT_ALWAYS_ON_WEIGHT = 6.0
DEFAULT_NOMINAL_HP_POWER_W = 10500.0
DEFAULT_OPERATIVE_ALPHA = 0.72
DEFAULT_MIN_ACTIVE_FLOW = 2.5
DEFAULT_MIN_SAFE_FLOW = 0.0
MIN_SAFE_FLOW_ALWAYS = "always"
MIN_SAFE_FLOW_WHEN_ACTIVE = "when_active"
MIN_SAFE_FLOW_MODES = [MIN_SAFE_FLOW_ALWAYS, MIN_SAFE_FLOW_WHEN_ACTIVE]
DEFAULT_MIN_DWELL_MINUTES = 25
DEFAULT_DEW_POINT_MARGIN_C = 1.5
DEFAULT_HP_MAX_WRITES_PER_DAY = 6
DEFAULT_HP_WRITE_COOLDOWN_HOURS = 3.0
DEFAULT_HP_MIN_WATER_TEMP_C = 22.0
DEFAULT_HP_MAX_WATER_TEMP_C = 40.0
DEFAULT_PRICE_WEIGHT = 0.08
DEFAULT_PRICE_PRECHARGE_MAX_C = 0.4
PRICE_BINARY_MODES = ["off_peak_is_on", "peak_is_on"]
DEFAULT_SENSOR_UNAVAILABLE_TIMEOUT_MINUTES = 60
DEFAULT_FALLBACK_HYSTERESIS_C = 0.3

# Heat source types
HEAT_SOURCE_GSHP_FIXED = "gshp_fixed"
HEAT_SOURCE_GSHP_INVERTER = "gshp_inverter"
HEAT_SOURCE_ASHP_INVERTER = "ashp_inverter"
HEAT_SOURCE_ASHP_FIXED = "ashp_fixed"
HEAT_SOURCE_BOILER = "boiler"
HEAT_SOURCE_DISTRICT_SHARED = "district_shared"
HEAT_SOURCE_TYPES = [
    HEAT_SOURCE_GSHP_FIXED,
    HEAT_SOURCE_GSHP_INVERTER,
    HEAT_SOURCE_ASHP_INVERTER,
    HEAT_SOURCE_ASHP_FIXED,
    HEAT_SOURCE_BOILER,
    HEAT_SOURCE_DISTRICT_SHARED,
]
DEFAULT_HEAT_SOURCE_TYPE = HEAT_SOURCE_GSHP_FIXED

# Heat pump modulation & water target reference
HP_MODULATION_FIXED = "fixed_speed"
HP_MODULATION_INVERTER = "inverter"
HP_MODULATION_MODES = [HP_MODULATION_FIXED, HP_MODULATION_INVERTER]
HP_TARGET_REF_RETURN = "return"
HP_TARGET_REF_FLOW = "flow"
HP_TARGET_REF_MODES = [HP_TARGET_REF_RETURN, HP_TARGET_REF_FLOW]

# Season modes
SEASON_AUTO = "auto"
SEASON_HEATING = "heating"
SEASON_COOLING = "cooling"
SEASON_OFF = "off"
SEASON_MODES = [SEASON_AUTO, SEASON_HEATING, SEASON_COOLING, SEASON_OFF]

# Floor finishes & thermal parameter estimation
FLOOR_TYPES = ["tile", "mixed", "hardwood", "carpet"]

SHUTTER_TYPE_PRESETS: dict[str, float] = {
    "interior_blinds": 0.55,
    "exterior_blinds": 0.75,
    "blackout_shutters": 0.90,
}

ENVELOPE_EXPOSURE_PRESETS: dict[str, float] = {
    "interior": 0.75,
    "normal": 1.0,
    "exposed": 1.3,
    "poorly_insulated": 1.6,
}


def shutter_preset_from_attenuation(val: float) -> str:
    """Return the nearest shutter preset key for a stored attenuation factor."""
    return min(SHUTTER_TYPE_PRESETS, key=lambda k: abs(SHUTTER_TYPE_PRESETS[k] - float(val)))


def envelope_preset_from_factor(val: float) -> str:
    """Return the nearest envelope exposure preset key for a stored loss multiplier."""
    return min(ENVELOPE_EXPOSURE_PRESETS, key=lambda k: abs(ENVELOPE_EXPOSURE_PRESETS[k] - float(val)))
FLOOR_G_SA_PER_M2: dict[str, float] = {
    "tile": 10.5,
    "mixed": 9.0,
    "hardwood": 8.0,
    "carpet": 5.5,
}
FLOOR_BASE_OPERATIVE_ALPHA: dict[str, float] = {
    "tile": 0.70,
    "mixed": 0.72,
    "hardwood": 0.74,
    "carpet": 0.80,
}
LEGACY_PRESET_AREA_M2: dict[str, float] = {
    "small": 14.0,
    "medium": 25.0,
    "large": 75.0,
}

SLAB_TYPES: tuple[str, ...] = (
    "standard_screed",
    "heavy_screed",
    "thin_screed",
    "dry_timber",
)
SLAB_C_MJ_K_PER_M2: dict[str, float] = {
    "standard_screed": 0.42,
    "heavy_screed": 0.60,
    "thin_screed": 0.25,
    "dry_timber": 0.12,
}
ENVELOPE_MASS_TYPES: tuple[str, ...] = (
    "standard",
    "heavy_masonry",
    "lightweight_attic",
)
ENVELOPE_C_AIR_MJ_K_PER_M2: dict[str, float] = {
    "standard": 0.14,
    "heavy_masonry": 0.22,
    "lightweight_attic": 0.08,
}


def compute_zone_thermal_params(
    floor_area_m2: float,
    floor_type: str = "hardwood",
    covered_floor_pct: float = 0.0,
    envelope_loss_factor: float = 1.0,
    slab_type: str = "standard_screed",
    envelope_mass: str = "standard",
) -> dict[str, float]:
    """Estimate coupled 2-node thermal parameters from room area, finish, slab, and envelope."""
    area = max(3.0, min(300.0, float(floor_area_m2)))
    cov = max(0.0, min(90.0, float(covered_floor_pct)))
    env = max(0.5, min(2.5, float(envelope_loss_factor)))
    g_per_m2 = FLOOR_G_SA_PER_M2.get(floor_type, FLOOR_G_SA_PER_M2["hardwood"])
    base_alpha = FLOOR_BASE_OPERATIVE_ALPHA.get(floor_type, DEFAULT_OPERATIVE_ALPHA)
    op_alpha = round(min(0.85, max(0.65, base_alpha + 0.08 * (cov / 100.0))), 2)
    c_slab_per_m2 = SLAB_C_MJ_K_PER_M2.get(slab_type, SLAB_C_MJ_K_PER_M2["standard_screed"])
    c_air_per_m2 = ENVELOPE_C_AIR_MJ_K_PER_M2.get(
        envelope_mass, ENVELOPE_C_AIR_MJ_K_PER_M2["standard"]
    )
    min_c_slab = 2.0 if slab_type in ("standard_screed", "heavy_screed") else 1.0
    min_c_air = 1.0 if envelope_mass in ("standard", "heavy_masonry") else 0.5
    return {
        "c_slab_mj_k": round(max(min_c_slab, area * c_slab_per_m2), 2),
        "c_air_mj_k": round(max(min_c_air, area * c_air_per_m2), 2),
        "g_sa_wk": round(max(30.0, area * g_per_m2 * (1.0 - 0.5 * cov / 100.0)), 1),
        "u_out_wk": round(max(4.0, (4.0 + 0.32 * area) * env), 1),
        "operative_alpha": op_alpha,
    }


# Thermal mass presets kept for backward compatibility
THERMAL_MASS_PRESETS: dict[str, dict[str, float]] = {
    "small": {
        "c_slab_mj_k": 8.0,
        "c_air_mj_k": 3.0,
        "g_sa_wk": 160.0,
        "u_out_wk": 9.0,
    },
    "medium": {
        "c_slab_mj_k": 15.0,
        "c_air_mj_k": 5.0,
        "g_sa_wk": 260.0,
        "u_out_wk": 14.0,
    },
    "large": {
        "c_slab_mj_k": 30.0,
        "c_air_mj_k": 9.0,
        "g_sa_wk": 550.0,
        "u_out_wk": 28.0,
    },
}
