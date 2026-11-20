"""Constants and default tuning parameters for Hydronic Coupled MPC."""
from __future__ import annotations

DOMAIN = "hydronic_mpc"
PLATFORMS = ["climate", "sensor", "binary_sensor", "switch", "select"]
STORAGE_VERSION = 1
STORAGE_KEY_PREFIX = f"{DOMAIN}_state"
UPDATE_INTERVAL_MINUTES = 5

# Hub / Luxtronik configuration keys
CONF_HUB_NAME = "hub_name"
CONF_COMPRESSOR_ENTITY = "compressor_entity"
CONF_HP_STATUS_ENTITY = "hp_status_entity"
CONF_HP_HEAT_OUTPUT_ENTITY = "hp_heat_output_entity"
CONF_FLOW_IN_ENTITY = "flow_in_entity"
CONF_FLOW_OUT_ENTITY = "flow_out_entity"
CONF_OUTDOOR_TEMP_ENTITY = "outdoor_temp_entity"
CONF_LUXTRONIK_CORRECTION_ENTITY = "luxtronik_correction_entity"
CONF_COOLING_ACTIVE_ENTITY = "cooling_active_entity"
CONF_WEATHER_ENTITY = "weather_entity"

# Topology collections stored in entry.data / entry.options
CONF_ZONES = "zones"
CONF_WINDOWS = "windows"
CONF_GAINS = "gains"
CONF_COUPLINGS = "couplings"
CONF_TUNING = "tuning"

# Defaults
DEFAULT_HUB_NAME = "Hydronic Coupled MPC"
DEFAULT_ALWAYS_ON_WEIGHT = 6.0
DEFAULT_NOMINAL_HP_POWER_W = 10500.0
DEFAULT_OPERATIVE_ALPHA = 0.72
DEFAULT_MIN_ACTIVE_FLOW = 4.5
DEFAULT_MIN_DWELL_MINUTES = 25
DEFAULT_DEW_POINT_MARGIN_C = 1.5
DEFAULT_MAX_LUXTRONIK_WRITES_PER_DAY = 4
DEFAULT_LUXTRONIK_MIN_WRITE_INTERVAL_HOURS = 4.0

# Season modes
SEASON_AUTO = "auto"
SEASON_HEATING = "heating"
SEASON_COOLING = "cooling"
SEASON_OFF = "off"
SEASON_MODES = [SEASON_AUTO, SEASON_HEATING, SEASON_COOLING, SEASON_OFF]

# Thermal mass presets for ConfigFlow zone creation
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
