"""Heat source capability profiles and centralized heating/DHW detection."""
from __future__ import annotations

from dataclasses import dataclass

HEAT_SOURCE_GSHP_FIXED = "gshp_fixed"
HEAT_SOURCE_GSHP_INVERTER = "gshp_inverter"
HEAT_SOURCE_ASHP_INVERTER = "ashp_inverter"
HEAT_SOURCE_ASHP_FIXED = "ashp_fixed"
HEAT_SOURCE_BOILER = "boiler"
HEAT_SOURCE_DISTRICT_SHARED = "district_shared"
DEFAULT_HEAT_SOURCE_TYPE = HEAT_SOURCE_GSHP_FIXED

HP_MODULATION_FIXED = "fixed_speed"
HP_MODULATION_INVERTER = "inverter"
HP_TARGET_REF_RETURN = "return"
HP_TARGET_REF_FLOW = "flow"
MIN_SAFE_FLOW_ALWAYS = "always"
MIN_SAFE_FLOW_WHEN_ACTIVE = "when_active"

FLOW_HEAT_MIN_SUPPLY_C = 25.0
FLOW_HEAT_MIN_DELTA_K = 1.5

DHW_STATUSES = frozenset({"hot_water", "domestic_water", "dhw", "domestic_hot_water", "water_heating"})
IDLE_STATUSES = frozenset({"off", "idle", "standby", "no_request", "disabled", "none"})


@dataclass(frozen=True)
class HeatSourceProfile:
    """Capability profile and initial defaults for a supported heat source."""

    source_type: str
    family: str  # "hp", "boiler", "shared"
    modulation_type: str  # "fixed_speed" or "inverter"
    is_heat_pump: bool
    is_ground_source: bool
    is_air_source: bool
    requires_active_entity: bool
    requires_status_entity: bool
    allows_flow_delta_detection: bool
    active_entity_domains: tuple[str, ...]
    supports_brine_sensor: bool
    supports_cooling: bool
    supports_dhw_status: bool
    supports_curve_control: bool
    supports_cycle_trim: bool
    supports_pv_boost: bool
    default_target_temp_ref: str
    default_min_safe_flow_mode: str
    default_post_dhw_bonus_enabled: bool
    duty_bin_priors: tuple[float, float, float, float, float]
    binary_modulation_prior: float

    @property
    def is_modulating(self) -> bool:
        """Return True if the heat source modulates output (inverter/boiler/shared)."""
        return self.modulation_type == HP_MODULATION_INVERTER


HEAT_SOURCE_PROFILES: dict[str, HeatSourceProfile] = {
    HEAT_SOURCE_GSHP_FIXED: HeatSourceProfile(
        source_type=HEAT_SOURCE_GSHP_FIXED,
        family="hp",
        modulation_type=HP_MODULATION_FIXED,
        is_heat_pump=True,
        is_ground_source=True,
        is_air_source=False,
        requires_active_entity=True,
        requires_status_entity=True,
        allows_flow_delta_detection=False,
        active_entity_domains=("binary_sensor",),
        supports_brine_sensor=True,
        supports_cooling=True,
        supports_dhw_status=True,
        supports_curve_control=True,
        supports_cycle_trim=True,
        supports_pv_boost=True,
        default_target_temp_ref=HP_TARGET_REF_RETURN,
        default_min_safe_flow_mode=MIN_SAFE_FLOW_ALWAYS,
        default_post_dhw_bonus_enabled=True,
        duty_bin_priors=(0.55, 0.55, 0.55, 0.55, 0.55),
        binary_modulation_prior=1.0,
    ),
    HEAT_SOURCE_GSHP_INVERTER: HeatSourceProfile(
        source_type=HEAT_SOURCE_GSHP_INVERTER,
        family="hp",
        modulation_type=HP_MODULATION_INVERTER,
        is_heat_pump=True,
        is_ground_source=True,
        is_air_source=False,
        requires_active_entity=True,
        requires_status_entity=True,
        allows_flow_delta_detection=False,
        active_entity_domains=("binary_sensor",),
        supports_brine_sensor=True,
        supports_cooling=True,
        supports_dhw_status=True,
        supports_curve_control=True,
        supports_cycle_trim=False,
        supports_pv_boost=True,
        default_target_temp_ref=HP_TARGET_REF_FLOW,
        default_min_safe_flow_mode=MIN_SAFE_FLOW_ALWAYS,
        default_post_dhw_bonus_enabled=True,
        duty_bin_priors=(0.82, 0.82, 0.82, 0.80, 0.78),
        binary_modulation_prior=0.85,
    ),
    HEAT_SOURCE_ASHP_INVERTER: HeatSourceProfile(
        source_type=HEAT_SOURCE_ASHP_INVERTER,
        family="hp",
        modulation_type=HP_MODULATION_INVERTER,
        is_heat_pump=True,
        is_ground_source=False,
        is_air_source=True,
        requires_active_entity=True,
        requires_status_entity=True,
        allows_flow_delta_detection=False,
        active_entity_domains=("binary_sensor",),
        supports_brine_sensor=False,
        supports_cooling=True,
        supports_dhw_status=True,
        supports_curve_control=True,
        supports_cycle_trim=False,
        supports_pv_boost=True,
        default_target_temp_ref=HP_TARGET_REF_FLOW,
        default_min_safe_flow_mode=MIN_SAFE_FLOW_ALWAYS,
        default_post_dhw_bonus_enabled=True,
        duty_bin_priors=(0.62, 0.65, 0.68, 0.78, 0.82),
        binary_modulation_prior=0.80,
    ),
    HEAT_SOURCE_ASHP_FIXED: HeatSourceProfile(
        source_type=HEAT_SOURCE_ASHP_FIXED,
        family="hp",
        modulation_type=HP_MODULATION_FIXED,
        is_heat_pump=True,
        is_ground_source=False,
        is_air_source=True,
        requires_active_entity=True,
        requires_status_entity=True,
        allows_flow_delta_detection=False,
        active_entity_domains=("binary_sensor",),
        supports_brine_sensor=False,
        supports_cooling=True,
        supports_dhw_status=True,
        supports_curve_control=True,
        supports_cycle_trim=True,
        supports_pv_boost=True,
        default_target_temp_ref=HP_TARGET_REF_FLOW,
        default_min_safe_flow_mode=MIN_SAFE_FLOW_ALWAYS,
        default_post_dhw_bonus_enabled=True,
        duty_bin_priors=(0.42, 0.44, 0.46, 0.52, 0.55),
        binary_modulation_prior=1.0,
    ),
    HEAT_SOURCE_BOILER: HeatSourceProfile(
        source_type=HEAT_SOURCE_BOILER,
        family="boiler",
        modulation_type=HP_MODULATION_INVERTER,
        is_heat_pump=False,
        is_ground_source=False,
        is_air_source=False,
        requires_active_entity=False,
        requires_status_entity=False,
        allows_flow_delta_detection=True,
        active_entity_domains=("binary_sensor", "switch"),
        supports_brine_sensor=False,
        supports_cooling=False,
        supports_dhw_status=True,
        supports_curve_control=True,
        supports_cycle_trim=False,
        supports_pv_boost=False,
        default_target_temp_ref=HP_TARGET_REF_FLOW,
        default_min_safe_flow_mode=MIN_SAFE_FLOW_WHEN_ACTIVE,
        default_post_dhw_bonus_enabled=False,
        duty_bin_priors=(0.75, 0.75, 0.75, 0.75, 0.75),
        binary_modulation_prior=0.80,
    ),
    HEAT_SOURCE_DISTRICT_SHARED: HeatSourceProfile(
        source_type=HEAT_SOURCE_DISTRICT_SHARED,
        family="shared",
        modulation_type=HP_MODULATION_INVERTER,
        is_heat_pump=False,
        is_ground_source=False,
        is_air_source=False,
        requires_active_entity=False,
        requires_status_entity=False,
        allows_flow_delta_detection=True,
        active_entity_domains=("binary_sensor", "switch"),
        supports_brine_sensor=False,
        supports_cooling=False,
        supports_dhw_status=False,
        supports_curve_control=False,
        supports_cycle_trim=False,
        supports_pv_boost=False,
        default_target_temp_ref=HP_TARGET_REF_FLOW,
        default_min_safe_flow_mode=MIN_SAFE_FLOW_WHEN_ACTIVE,
        default_post_dhw_bonus_enabled=False,
        duty_bin_priors=(0.85, 0.85, 0.85, 0.85, 0.85),
        binary_modulation_prior=0.85,
    ),
}


def normalize_heat_source_type(
    raw: str | None,
    legacy_modulation: str | None = None,
) -> str:
    """Resolve a valid heat_source_type, migrating legacy modulation configs."""
    if isinstance(raw, str) and raw in HEAT_SOURCE_PROFILES:
        return raw
    if legacy_modulation == HP_MODULATION_INVERTER:
        return HEAT_SOURCE_GSHP_INVERTER
    return DEFAULT_HEAT_SOURCE_TYPE


def get_heat_source_profile(
    heat_source_type: str | None,
    legacy_modulation: str | None = None,
) -> HeatSourceProfile:
    """Return the HeatSourceProfile for a configured or legacy heat source."""
    key = normalize_heat_source_type(heat_source_type, legacy_modulation)
    return HEAT_SOURCE_PROFILES[key]


def is_dhw_active(
    profile: HeatSourceProfile,
    *,
    active_on: bool,
    hp_status: str,
) -> bool:
    """Return True if the heat source is currently serving domestic hot water."""
    if not profile.supports_dhw_status:
        return False
    status = (hp_status or "").strip().lower()
    return bool(active_on) and status in DHW_STATUSES


def is_heating_active(
    profile: HeatSourceProfile,
    *,
    active_on: bool,
    hp_status: str,
    has_active_entity: bool = True,
    has_status_entity: bool = True,
    cooling_active: bool = False,
    flow_in_temp: float | None = None,
    flow_out_temp: float | None = None,
) -> bool:
    """Return True if the heat source is actively delivering space heating."""
    if cooling_active:
        return False

    status = (hp_status or "").strip().lower()
    if profile.supports_dhw_status and status in DHW_STATUSES:
        return False

    if profile.requires_status_entity:
        return bool(active_on) and status == "heating"

    if has_status_entity and status:
        if status in IDLE_STATUSES or status == "cooling":
            return False

    if has_active_entity:
        return bool(active_on)

    if (
        profile.allows_flow_delta_detection
        and flow_in_temp is not None
        and flow_out_temp is not None
    ):
        return (
            flow_in_temp >= FLOW_HEAT_MIN_SUPPLY_C
            and (flow_in_temp - flow_out_temp) >= FLOW_HEAT_MIN_DELTA_K
        )

    return False
