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
DEFROST_STATUSES = frozenset({"defrost", "defrosting", "abtauen", "abtau", "frost_protection"})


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
    supports_defrost: bool = False
    cooling_mode: str = "passive"  # "active" | "passive" | "none"
    default_min_power_ratio: float = 1.0
    default_dew_point_margin_c: float = 1.5
    carnot_eta: float = 0.0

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
        active_entity_domains=("binary_sensor", "sensor"),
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
        supports_defrost=False,
        cooling_mode="passive",
        default_min_power_ratio=1.0,
        default_dew_point_margin_c=1.5,
        carnot_eta=0.48,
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
        active_entity_domains=("binary_sensor", "sensor"),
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
        supports_defrost=False,
        cooling_mode="passive",
        default_min_power_ratio=0.25,
        default_dew_point_margin_c=1.5,
        carnot_eta=0.48,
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
        active_entity_domains=("binary_sensor", "sensor"),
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
        supports_defrost=True,
        cooling_mode="active",
        default_min_power_ratio=0.25,
        default_dew_point_margin_c=2.0,
        carnot_eta=0.45,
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
        active_entity_domains=("binary_sensor", "sensor"),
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
        supports_defrost=True,
        cooling_mode="active",
        default_min_power_ratio=1.0,
        default_dew_point_margin_c=2.0,
        carnot_eta=0.45,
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
        supports_defrost=False,
        cooling_mode="none",
        default_min_power_ratio=0.20,
        default_dew_point_margin_c=1.5,
        carnot_eta=0.0,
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
        supports_defrost=False,
        cooling_mode="none",
        default_min_power_ratio=0.0,
        default_dew_point_margin_c=1.5,
        carnot_eta=0.0,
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


def is_defrost_active(
    profile: HeatSourceProfile,
    *,
    defrost_on: bool = False,
    hp_status: str = "",
) -> bool:
    """Return True if an air-source heat pump is currently in a defrost cycle."""
    if not profile.supports_defrost:
        return False
    if defrost_on:
        return True
    status = (hp_status or "").strip().lower()
    return status in DEFROST_STATUSES or "defrost" in status


def is_in_defrost_band(
    profile: HeatSourceProfile,
    t_out_c: float,
) -> bool:
    """Return True when ambient temperature is in the ASHP defrost risk band (-6..+6 °C)."""
    return bool(profile.supports_defrost and -6.0 <= float(t_out_c) <= 6.0)


def estimate_cop(
    profile: HeatSourceProfile,
    t_out_c: float,
    t_flow_c: float = 35.0,
    brine_in_temp: float | None = None,
    load_frac: float | None = None,
) -> float:
    """Estimate instantaneous heating COP from Carnot efficiency and source temperature.

    When ``load_frac`` is provided for modulating heat pumps, applies a gentle
    high-load COP drop-off above 65% output plus a convex ASHP high-speed frosting
    penalty in the -5..+6 °C ambient band above 60% output.
    """
    if not profile.is_heat_pump or profile.carnot_eta <= 0.0:
        return 1.0
    t_src = (
        (float(brine_in_temp) if brine_in_temp is not None else 0.0)
        if profile.is_ground_source
        else float(t_out_c)
    )
    dt = max(12.0, float(t_flow_c) - t_src)
    cop = profile.carnot_eta * (float(t_flow_c) + 273.15) / dt
    if profile.is_air_source and -6.0 < t_out_c < 5.0:
        frost_pen = 0.07 * max(0.0, 1.0 - abs(t_out_c - 0.5) / 5.5)
        cop *= 1.0 - frost_pen
    if load_frac is not None and profile.is_modulating:
        lf = max(0.0, min(1.0, float(load_frac)))
        if lf > 0.65:
            high_excess = (lf - 0.65) / 0.35
            cop *= 1.0 - 0.10 * (high_excess * high_excess)
        if profile.is_air_source and -5.0 < t_out_c < 6.0 and lf > 0.60:
            band_w = max(0.0, 1.0 - abs(float(t_out_c) - 0.5) / 5.5)
            frost_excess = (lf - 0.60) / 0.40
            cop *= 1.0 - 0.14 * band_w * (frost_excess * frost_excess)
    return max(1.8, min(6.0, cop))


def effective_min_power_w(
    profile: HeatSourceProfile,
    nominal_min_w: float,
    t_out_c: float,
    t_flow_c: float = 35.0,
) -> float:
    """Return temperature-adjusted minimum thermal modulation output (W).

    For air-source inverter heat pumps, minimum compressor frequency delivers more
    thermal power in mild weather as COP rises and less in freezing weather.
    Ground-source and non-HP sources stay flat at ``nominal_min_w``.
    """
    if nominal_min_w <= 0.0:
        return 0.0
    if not profile.is_modulating or not profile.is_air_source:
        return float(nominal_min_w)
    cop_now = estimate_cop(profile, t_out_c, t_flow_c)
    cop_rated = estimate_cop(profile, 7.0, 35.0)
    ratio = max(0.65, min(1.40, cop_now / max(1.0, cop_rated)))
    return float(nominal_min_w) * ratio


def estimate_live_heat_output_w(
    profile: HeatSourceProfile,
    *,
    hp_heat_output_w: float | None = None,
    flow_in_temp: float | None = None,
    flow_out_temp: float | None = None,
    hp_flow_rate_l_min: float | None = None,
    hp_elec_power_w: float | None = None,
    hp_modulation_pct: float | None = None,
    outdoor_temp: float = 5.0,
    brine_in_temp: float | None = None,
    nominal_hp_power_w: float = 10500.0,
) -> tuple[float | None, str]:
    """Resolve live thermal output (W) via a strict 4-tier telemetry cascade."""
    if hp_heat_output_w is not None and hp_heat_output_w > 100.0:
        return (float(hp_heat_output_w), "heat_output")
    if (
        hp_flow_rate_l_min is not None
        and hp_flow_rate_l_min > 0.5
        and flow_in_temp is not None
        and flow_out_temp is not None
        and (flow_in_temp - flow_out_temp) > 0.2
    ):
        q_w = 4186.0 * (float(hp_flow_rate_l_min) / 60.0) * (float(flow_in_temp) - float(flow_out_temp))
        return (q_w, "flow_delta_rate")
    if hp_elec_power_w is not None and hp_elec_power_w > 100.0:
        t_flow = float(flow_in_temp) if (flow_in_temp is not None and flow_in_temp > 20.0) else 35.0
        cop = estimate_cop(profile, outdoor_temp, t_flow, brine_in_temp)
        return (float(hp_elec_power_w) * cop, "elec_cop")
    if hp_modulation_pct is not None and hp_modulation_pct > 0.0:
        frac = min(100.0, float(hp_modulation_pct)) / 100.0
        return (frac * float(nominal_hp_power_w), "modulation")
    return (None, "none")


def is_heating_active(
    profile: HeatSourceProfile,
    *,
    active_on: bool,
    hp_status: str,
    has_active_entity: bool = True,
    has_status_entity: bool = True,
    cooling_active: bool = False,
    defrost_active: bool = False,
    flow_in_temp: float | None = None,
    flow_out_temp: float | None = None,
) -> bool:
    """Return True if the heat source is actively delivering space heating."""
    if cooling_active:
        return False
    if is_defrost_active(profile, defrost_on=defrost_active, hp_status=hp_status):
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
