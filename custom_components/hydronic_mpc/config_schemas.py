"""Form schemas, selector helpers, and payload builders for Hydronic Coupled MPC config flows."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import voluptuous as vol

from homeassistant.data_entry_flow import section
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
)

from .const import (
    CONF_AMBIENT_TEMP_C,
    CONF_AMBIENT_TEMP_ENTITY,
    CONF_BRINE_IN_ENTITY,
    CONF_CLOUD_COVERAGE_ENTITY,
    CONF_COMPRESSOR_ENTITY,
    CONF_COOLING_ACTIVE_ENTITY,
    CONF_FLOW_IN_ENTITY,
    CONF_FLOW_OUT_ENTITY,
    CONF_GRID_EXPORT_ENTITY,
    CONF_HEAT_SOURCE_TYPE,
    CONF_HISTORY_START,
    CONF_HP_DEFROST_ENTITY,
    CONF_HP_ELEC_POWER_ENTITY,
    CONF_HP_FLOW_RATE_ENTITY,
    CONF_HP_HEAT_OUTPUT_ENTITY,
    CONF_HP_MODULATION_ENTITY,
    CONF_HP_OFFSET_ENTITY,
    CONF_HP_TARGET_WRITE_ENTITY,
    CONF_HP_STATUS_ENTITY,
    CONF_HP_TARGET_TEMP_ENTITY,
    CONF_HUB_NAME,
    CONF_MIN_HP_POWER_W,
    CONF_OUTDOOR_TEMP_ENTITY,
    CONF_PRICE_ENTITY,
    CONF_PV_FORECAST_ENTITIES,
    CONF_PV_POWER_ENTITY,
    CONF_SCHEDULE_ENTITY,
    CONF_SOLAR_IRRADIANCE_ENTITY,
    CONF_UNCONTROLLED_ZONES,
    CONF_WEATHER_ENTITY,
    CONF_ZONES,
    DEFAULT_ALWAYS_ON_WEIGHT,
    DEFAULT_AMBIENT_COUPLING_WK,
    DEFAULT_AMBIENT_TEMP_C,
    DEFAULT_HEAT_SOURCE_TYPE,
    DEFAULT_HUB_NAME,
    DEFAULT_MIN_SAFE_FLOW,
    DEFAULT_NOMINAL_HP_POWER_W,
    ENVELOPE_EXPOSURE_PRESETS,
    ENVELOPE_MASS_TYPES,
    FLOOR_TYPES,
    HEAT_SOURCE_TYPES,
    HP_TARGET_REF_MODES,
    PRICE_BINARY_MODES,
    HP_TARGET_REF_RETURN,
    LEGACY_PRESET_AREA_M2,
    MIN_SAFE_FLOW_MODES,
    PASS_THROUGH_SOURCE_AOZ,
    SHUTTER_TYPE_PRESETS,
    SLAB_TYPES,
    compute_zone_thermal_params,
    envelope_preset_from_factor,
    shutter_preset_from_attenuation,
)
from .engine.heat_source import HeatSourceProfile, get_heat_source_profile

GLAZING_PRESETS: dict[str, float] = {
    "double": 0.60,
    "triple": 0.50,
    "solar_control": 0.35,
}

# Declarative hub entity layout: (config_key, entity_domain)
_HUB_TOP_REQUIRED_ENTITIES: tuple[tuple[str, str], ...] = (
    (CONF_COMPRESSOR_ENTITY, "binary_sensor"),
    (CONF_HP_STATUS_ENTITY, "sensor"),
    (CONF_OUTDOOR_TEMP_ENTITY, "sensor"),
)

_HUB_TOP_OPTIONAL_ENTITIES: tuple[tuple[str, str], ...] = (
    (CONF_WEATHER_ENTITY, "weather"),
    (CONF_FLOW_IN_ENTITY, "sensor"),
    (CONF_FLOW_OUT_ENTITY, "sensor"),
)

_HUB_SECTION_ENTITIES: tuple[tuple[str, tuple[tuple[str, str | list[str]], ...]], ...] = (
    (
        "optional_hp_sensors",
        (
            (CONF_HP_HEAT_OUTPUT_ENTITY, "sensor"),
            (CONF_HP_DEFROST_ENTITY, "binary_sensor"),
            (CONF_HP_ELEC_POWER_ENTITY, "sensor"),
            (CONF_HP_FLOW_RATE_ENTITY, "sensor"),
            (CONF_HP_MODULATION_ENTITY, "sensor"),
            (CONF_BRINE_IN_ENTITY, "sensor"),
            (CONF_HP_TARGET_TEMP_ENTITY, "sensor"),
            (CONF_COOLING_ACTIVE_ENTITY, ["binary_sensor", "sensor", "switch", "climate"]),
        ),
    ),
    (
        "weather_overrides",
        (
            (CONF_CLOUD_COVERAGE_ENTITY, "sensor"),
            (CONF_SOLAR_IRRADIANCE_ENTITY, "sensor"),
        ),
    ),
    (
        "hp_curve_control",
        (
            (CONF_HP_OFFSET_ENTITY, "number"),
            (CONF_HP_TARGET_WRITE_ENTITY, "number"),
        ),
    ),
)

HUB_ENTITY_SECTION_KEYS: tuple[str, ...] = tuple(sec for sec, _ in _HUB_SECTION_ENTITIES)
HUB_INITIAL_SECTION_KEYS: tuple[str, ...] = ("min_flow_safety", *HUB_ENTITY_SECTION_KEYS)
HUB_OPTIONAL_ENTITY_KEYS: tuple[str, ...] = (
    *(k for k, _ in _HUB_TOP_OPTIONAL_ENTITIES),
    *(k for _, items in _HUB_SECTION_ENTITIES for k, _ in items),
)

# Declarative numeric field specs: (key, min, max, step)
_PV_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("pv_installed_kwp", 0.0, 50.0, 0.5),
    ("pv_hp_elec_power_w", 500, 6000, 100),
    ("pv_baseload_w", 0, 3000, 50),
    ("pv_self_consumption_bonus", 0.0, 1.0, 0.02),
)

_PRICE_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("price_weight", 0.0, 0.5, 0.01),
    ("price_precharge_max_c", 0.0, 1.5, 0.05),
)

SCHEDULE_PV_TUNING_KEYS: tuple[str, ...] = (
    "morning_end_hour",
    "solar_morning_forgiveness_c",
    *(k for k, *_ in _PV_NUMERIC_SPECS),
    *(k for k, *_ in _PRICE_NUMERIC_SPECS),
    "price_binary_mode",
)

_HP_CURVE_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("hp_max_writes_per_day", 0, 48, 1),
    ("hp_write_cooldown_hours", 0.0, 12.0, 0.5),
    ("hp_suppress_offset_k", -5.0, 0.0, 0.5),
    ("hp_boost_offset_k", 0.0, 5.0, 0.5),
    ("hp_water_temp_margin_k", -3.0, 3.0, 0.1),
    ("hp_min_water_temp_c", 18.0, 35.0, 0.5),
    ("hp_max_water_temp_c", 25.0, 55.0, 0.5),
)

_CYCLE_TRIM_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("cycle_fatigue_half_life_minutes", 15, 180, 5),
    ("cycle_soft_trim_minutes", 20, 150, 5),
    ("cycle_soft_trim_offset_k", -4.0, -0.5, 0.5),
    ("cycle_hard_trim_minutes", 30, 180, 5),
    ("cycle_hard_trim_offset_k", -5.0, -0.5, 0.5),
    ("cycle_trim_hold_minutes", 15, 180, 5),
)

_POST_DHW_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("post_dhw_delay_minutes", 0, 30, 1),
    ("post_dhw_window_end_minutes", 15, 90, 5),
    ("post_dhw_bonus", 0.0, 0.25, 0.01),
)

_FALLBACK_SAFETY_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("sensor_unavailable_timeout_minutes", 5, 360, 5),
    ("fallback_hysteresis_c", 0.1, 2.0, 0.05),
)

_VALVE_EXERCISE_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("valve_exercise_interval_days", 1, 30, 1),
    ("valve_exercise_duration_minutes", 5, 30, 5),
)

_EXPERT_WEIGHT_NUMERIC_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("cold_keep_open_bonus", 0.0, 2.0, 0.02),
    ("min_flow_penalty", 0.0, 2.0, 0.01),
    ("switch_penalty", 0.0, 0.5, 0.005),
    ("mid_cycle_close_penalty", 0.0, 1.0, 0.05),
    ("mid_cycle_open_penalty", 0.0, 1.0, 0.05),
    ("envelope_radiant_coeff", 0.0, 2.0, 0.1),
)

TUNING_SECTION_KEYS: tuple[str, ...] = (
    "hp_curve_control",
    "cycle_trim",
    "post_dhw",
    "cooling_safety",
    "fallback_safety",
    "valve_exercise",
    "expert_weights",
)


# ---------------- GENERIC HELPERS ----------------


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    return slug or "item"


def unique_id(base_name: str, existing_ids: set[str]) -> str:
    base = slugify(base_name)
    cand = base
    idx = 2
    while cand in existing_ids:
        cand = f"{base}_{idx}"
        idx += 1
    return cand


def opt_entity_key(key: str, value: str | None) -> vol.Optional:
    if value:
        return vol.Optional(key, description={"suggested_value": value})
    return vol.Optional(key)


def req_entity_key(key: str, value: str | None) -> vol.Required:
    if value:
        return vol.Required(key, description={"suggested_value": value})
    return vol.Required(key)


def flatten_sections(data: dict[str, Any], section_keys: tuple[str, ...]) -> dict[str, Any]:
    """Flatten nested collapsible section dicts into a single top-level dict."""
    flat: dict[str, Any] = {}
    for k, v in data.items():
        if k in section_keys and isinstance(v, dict):
            flat.update(v)
        elif k not in section_keys:
            flat[k] = v
    return flat


def num_selector(min_val: float, max_val: float, step: float = 1.0) -> NumberSelector:
    return NumberSelector(
        NumberSelectorConfig(min=min_val, max=max_val, step=step, mode=NumberSelectorMode.BOX)
    )


def select_selector(
    options: list[Any], *, translation_key: str | None = None
) -> SelectSelector:
    kwargs: dict[str, Any] = {"options": options, "mode": SelectSelectorMode.DROPDOWN}
    if translation_key is not None:
        kwargs["translation_key"] = translation_key
    return SelectSelector(SelectSelectorConfig(**kwargs))


def entity_selector(domain: str | list[str], *, multiple: bool = False) -> EntitySelector:
    kwargs: dict[str, Any] = {"domain": domain}
    if multiple:
        kwargs["multiple"] = True
    return EntitySelector(EntitySelectorConfig(**kwargs))


def collapsed_section(fields: dict[Any, Any]) -> Any:
    return section(vol.Schema(fields), {"collapsed": True})


def _num_fields(
    values: dict[str, Any], specs: tuple[tuple[str, float, float, float], ...]
) -> dict[Any, Any]:
    return {
        vol.Required(key, default=values[key]): num_selector(lo, hi, step)
        for key, lo, hi, step in specs
    }


def target_picker_schema(options: list[dict[str, str]]) -> vol.Schema:
    return vol.Schema({vol.Required("target_id"): select_selector(options)})


def named_item_options(items: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"value": item["id"], "label": item["name"]} for item in items]


def glazing_preset_from_shgc(shgc: float) -> str:
    for preset, val in GLAZING_PRESETS.items():
        if abs(float(shgc) - val) < 1e-3:
            return preset
    return "custom"


# ---------------- HUB ----------------


def _hub_section_entities(profile: HeatSourceProfile) -> tuple[tuple[str, tuple[tuple[str, str | list[str]], ...]], ...]:
    """Return collapsible hub sensor sections tailored to the heat source profile."""
    opt_sensors: list[tuple[str, str | list[str]]] = [
        (CONF_HP_HEAT_OUTPUT_ENTITY, "sensor"),
    ]
    if profile.supports_defrost:
        opt_sensors.append((CONF_HP_DEFROST_ENTITY, "binary_sensor"))
    if profile.is_heat_pump:
        opt_sensors.append((CONF_HP_ELEC_POWER_ENTITY, "sensor"))
    if profile.is_heat_pump or profile.family == "boiler":
        opt_sensors.append((CONF_HP_FLOW_RATE_ENTITY, "sensor"))
    if profile.is_modulating:
        opt_sensors.append((CONF_HP_MODULATION_ENTITY, "sensor"))
    if profile.supports_brine_sensor:
        opt_sensors.append((CONF_BRINE_IN_ENTITY, "sensor"))
    if profile.supports_curve_control:
        opt_sensors.append((CONF_HP_TARGET_TEMP_ENTITY, "sensor"))
    if profile.supports_cooling:
        opt_sensors.append(
            (CONF_COOLING_ACTIVE_ENTITY, ["binary_sensor", "sensor", "switch", "climate"])
        )

    sections: list[tuple[str, tuple[tuple[str, str | list[str]], ...]]] = [
        ("optional_hp_sensors", tuple(opt_sensors)),
        (
            "weather_overrides",
            (
                (CONF_CLOUD_COVERAGE_ENTITY, "sensor"),
                (CONF_SOLAR_IRRADIANCE_ENTITY, "sensor"),
            ),
        ),
    ]
    if profile.supports_curve_control:
        sections.append(
            (
                "hp_curve_control",
                (
                    (CONF_HP_OFFSET_ENTITY, "number"),
                    (CONF_HP_TARGET_WRITE_ENTITY, "number"),
                ),
            )
        )
    return tuple(sections)


def visible_optional_hub_keys(profile: HeatSourceProfile) -> tuple[str, ...]:
    """Return all optional entity keys rendered on the tailored hub form."""
    keys: list[str] = [CONF_AMBIENT_TEMP_ENTITY]
    keys.extend(k for k, _ in _HUB_TOP_OPTIONAL_ENTITIES)
    if not profile.requires_active_entity:
        keys.append(CONF_COMPRESSOR_ENTITY)
    if not profile.requires_status_entity and profile.family != "shared":
        keys.append(CONF_HP_STATUS_ENTITY)
    for _, items in _hub_section_entities(profile):
        keys.extend(k for k, _ in items)
    return tuple(keys)


def heat_source_select_schema(default: str = DEFAULT_HEAT_SOURCE_TYPE) -> vol.Schema:
    """Build Step 1 schema for selecting the primary heat source type."""
    return vol.Schema(
        {
            vol.Required(CONF_HEAT_SOURCE_TYPE, default=default): select_selector(
                HEAT_SOURCE_TYPES, translation_key="heat_source_type"
            )
        }
    )


def hub_entity_sections(
    cur: dict[str, Any],
    *,
    profile: HeatSourceProfile | None = None,
) -> dict[Any, Any]:
    """Build the shared collapsible sections for hub hardware, weather, and curve control."""
    prof = profile or get_heat_source_profile(cur.get(CONF_HEAT_SOURCE_TYPE))
    return {
        vol.Required(sec_key): collapsed_section(
            {
                opt_entity_key(k, cur.get(k)): entity_selector(domain)
                for k, domain in items
            }
        )
        for sec_key, items in _hub_section_entities(prof)
    }


def hub_form_schema(
    cur: dict[str, Any] | None = None,
    *,
    heat_source_type: str | None = None,
    include_initial_sizing: bool = False,
    include_heat_source_selector: bool = False,
) -> vol.Schema:
    """Build the Hub form schema tailored to the selected heat source profile."""
    c = cur or {}
    profile = get_heat_source_profile(heat_source_type or c.get(CONF_HEAT_SOURCE_TYPE))
    fields: dict[Any, Any] = {}
    if include_heat_source_selector:
        fields[
            vol.Required(CONF_HEAT_SOURCE_TYPE, default=profile.source_type)
        ] = select_selector(HEAT_SOURCE_TYPES, translation_key="heat_source_type")
    fields[vol.Required(CONF_HUB_NAME, default=c.get(CONF_HUB_NAME, DEFAULT_HUB_NAME))] = (
        TextSelector()
    )

    active_domains: str | list[str] = (
        profile.active_entity_domains[0]
        if len(profile.active_entity_domains) == 1
        else list(profile.active_entity_domains)
    )
    if profile.requires_active_entity:
        fields[req_entity_key(CONF_COMPRESSOR_ENTITY, c.get(CONF_COMPRESSOR_ENTITY))] = (
            entity_selector(active_domains)
        )
    else:
        fields[opt_entity_key(CONF_COMPRESSOR_ENTITY, c.get(CONF_COMPRESSOR_ENTITY))] = (
            entity_selector(active_domains)
        )

    if profile.requires_status_entity:
        fields[req_entity_key(CONF_HP_STATUS_ENTITY, c.get(CONF_HP_STATUS_ENTITY))] = (
            entity_selector("sensor")
        )
    elif profile.family == "boiler":
        fields[opt_entity_key(CONF_HP_STATUS_ENTITY, c.get(CONF_HP_STATUS_ENTITY))] = (
            entity_selector("sensor")
        )

    fields[req_entity_key(CONF_OUTDOOR_TEMP_ENTITY, c.get(CONF_OUTDOOR_TEMP_ENTITY))] = (
        entity_selector("sensor")
    )
    fields[opt_entity_key(CONF_AMBIENT_TEMP_ENTITY, c.get(CONF_AMBIENT_TEMP_ENTITY))] = (
        entity_selector("sensor")
    )
    fields[
        vol.Required(
            CONF_AMBIENT_TEMP_C,
            default=float(c.get(CONF_AMBIENT_TEMP_C, DEFAULT_AMBIENT_TEMP_C)),
        )
    ] = num_selector(10.0, 28.0, 0.5)
    for k, domain in _HUB_TOP_OPTIONAL_ENTITIES:
        fields[opt_entity_key(k, c.get(k))] = entity_selector(domain)

    if include_initial_sizing:
        fields[vol.Required("always_on_weight", default=DEFAULT_ALWAYS_ON_WEIGHT)] = num_selector(
            0.0, 30.0, 0.5
        )
        fields[vol.Required("nominal_hp_power_w", default=DEFAULT_NOMINAL_HP_POWER_W)] = (
            num_selector(2000.0, 30000.0, 100.0)
        )
        fields[vol.Required("min_flow_safety")] = collapsed_section(
            {
                vol.Required("min_safe_flow_weight", default=DEFAULT_MIN_SAFE_FLOW): num_selector(
                    0.0, 30.0, 0.5
                ),
                vol.Required(
                    "min_safe_flow_mode", default=profile.default_min_safe_flow_mode
                ): select_selector(MIN_SAFE_FLOW_MODES, translation_key="min_safe_flow_mode"),
            }
        )
    fields.update(hub_entity_sections(c, profile=profile))
    return vol.Schema(fields)


def validate_hub_input(cleaned: dict[str, Any], profile: HeatSourceProfile) -> str | None:
    """Validate heat-source-specific required telemetry combinations."""
    if profile.allows_flow_delta_detection:
        has_active = bool(cleaned.get(CONF_COMPRESSOR_ENTITY))
        has_flow_pair = bool(cleaned.get(CONF_FLOW_IN_ENTITY)) and bool(
            cleaned.get(CONF_FLOW_OUT_ENTITY)
        )
        if not (has_active or has_flow_pair):
            return "missing_heating_telemetry"
    return None


# ---------------- ZONES ----------------


def zone_form_schema(
    defaults: dict[str, Any] | None = None,
    *,
    show_add_another: bool = False,
) -> vol.Schema:
    d = defaults or {}
    default_area = float(
        d.get(
            "floor_area_m2",
            LEGACY_PRESET_AREA_M2.get(d.get("thermal_mass") or "medium", 25.0),
        )
    )
    fields: dict[Any, Any] = {
        vol.Required("name", default=d.get("name", "")): TextSelector(),
        req_entity_key("temp_entity", d.get("temp_entity")): entity_selector("sensor"),
        vol.Required("valve_entities", default=d.get("valve_entities", [])): entity_selector(
            "switch", multiple=True
        ),
        vol.Required("floor_area_m2", default=default_area): num_selector(3, 300, 1),
        vol.Required("floor_type", default=d.get("floor_type", "hardwood")): select_selector(
            FLOOR_TYPES, translation_key="floor_type"
        ),
        vol.Required("thermal_hydraulic"): collapsed_section(
            {
                (
                    vol.Required("hydraulic_weight", default=float(d.get("hydraulic_weight", 2.0)))
                    if defaults is not None
                    else vol.Optional("hydraulic_weight")
                ): num_selector(0.1, 20.0, 0.1),
                vol.Required("normally_closed", default=d.get("normally_closed", True)): BooleanSelector(),
                vol.Required(
                    "covered_floor_pct", default=float(d.get("covered_floor_pct", 0.0))
                ): num_selector(0, 90, 1),
                vol.Required(
                    "envelope_exposure",
                    default=envelope_preset_from_factor(float(d.get("envelope_loss_factor", 1.0))),
                ): select_selector(
                    list(ENVELOPE_EXPOSURE_PRESETS), translation_key="envelope_exposure"
                ),
                vol.Required(
                    "slab_type",
                    default=d.get("slab_type", "standard_screed"),
                ): select_selector(list(SLAB_TYPES), translation_key="slab_type"),
                vol.Required(
                    "envelope_mass",
                    default=d.get("envelope_mass", "standard"),
                ): select_selector(list(ENVELOPE_MASS_TYPES), translation_key="envelope_mass"),
                vol.Required(
                    "ambient_coupling_wk",
                    default=float(d.get("ambient_coupling_wk", DEFAULT_AMBIENT_COUPLING_WK)),
                ): num_selector(0.0, 200.0, 1.0),
                vol.Optional(
                    CONF_HISTORY_START,
                    default=str(d.get(CONF_HISTORY_START) or ""),
                ): TextSelector(),
            }
        ),
        vol.Required("schedule_cooling_pv"): collapsed_section(
            {
                opt_entity_key("humidity_entity", d.get("humidity_entity")): entity_selector(
                    "sensor"
                ),
                opt_entity_key(
                    CONF_SCHEDULE_ENTITY, d.get(CONF_SCHEDULE_ENTITY)
                ): entity_selector("schedule"),
                vol.Required(
                    "cooling_priority_offset_c",
                    default=float(d.get("cooling_priority_offset_c", 0.0)),
                ): num_selector(-2.0, 2.0, 0.1),
                vol.Required(
                    "pv_precharge_max_c", default=float(d.get("pv_precharge_max_c", 0.35))
                ): num_selector(0.0, 1.5, 0.05),
                vol.Required(
                    "adaptive_cold_setback",
                    default=bool(d.get("adaptive_cold_setback", True)),
                ): BooleanSelector(),
            }
        ),
    }
    if show_add_another:
        fields[vol.Required("add_another", default=False)] = BooleanSelector()
    return vol.Schema(fields)


def zone_payload_from_input(
    zone_id: str,
    user_input: dict[str, Any],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    flat = flatten_sections(user_input, ("thermal_hydraulic", "schedule_cooling_pv"))
    floor_area = float(flat["floor_area_m2"])
    floor_type = str(flat.get("floor_type", "hardwood"))
    covered_pct = float(flat.get("covered_floor_pct", 0.0))
    env_preset = flat.get("envelope_exposure")
    if env_preset in ENVELOPE_EXPOSURE_PRESETS:
        env_factor = ENVELOPE_EXPOSURE_PRESETS[env_preset]
    else:
        env_factor = float(flat.get("envelope_loss_factor", 1.0))

    base = dict(existing or {})
    slab_type = str(flat.get("slab_type", base.get("slab_type", "standard_screed")))
    envelope_mass = str(flat.get("envelope_mass", base.get("envelope_mass", "standard")))
    fresh = compute_zone_thermal_params(
        floor_area,
        floor_type,
        covered_pct,
        envelope_loss_factor=env_factor,
        slab_type=slab_type,
        envelope_mass=envelope_mass,
    )
    has_existing_thermal = bool(
        existing
        and existing.get("floor_area_m2") is not None
        and all(
            k in existing
            for k in ("c_slab_mj_k", "c_air_mj_k", "g_sa_wk", "u_out_wk", "operative_alpha")
        )
    )
    if has_existing_thermal:
        assert existing is not None
        area_changed = abs(float(existing["floor_area_m2"]) - floor_area) >= 1e-6
        floor_changed = (
            area_changed
            or existing.get("floor_type") != floor_type
            or abs(float(existing.get("covered_floor_pct", 0.0)) - covered_pct) >= 1e-6
        )
        env_changed = area_changed or (
            abs(float(existing.get("envelope_loss_factor", 1.0)) - env_factor) >= 1e-6
        )
        slab_changed = area_changed or (
            existing.get("slab_type", "standard_screed") != slab_type
        )
        mass_changed = area_changed or (
            existing.get("envelope_mass", "standard") != envelope_mass
        )
        thermal = {
            "c_slab_mj_k": (
                fresh["c_slab_mj_k"] if slab_changed else float(existing["c_slab_mj_k"])
            ),
            "c_air_mj_k": (
                fresh["c_air_mj_k"] if mass_changed else float(existing["c_air_mj_k"])
            ),
            "g_sa_wk": fresh["g_sa_wk"] if floor_changed else float(existing["g_sa_wk"]),
            "u_out_wk": fresh["u_out_wk"] if env_changed else float(existing["u_out_wk"]),
            "operative_alpha": (
                fresh["operative_alpha"]
                if floor_changed
                else float(existing["operative_alpha"])
            ),
        }
    else:
        thermal = fresh

    raw_hw = flat.get("hydraulic_weight")
    if raw_hw is None or raw_hw == "":
        hw = (
            float(base["hydraulic_weight"])
            if (existing and "hydraulic_weight" in base)
            else round(max(0.5, floor_area / 10.0), 1)
        )
    else:
        hw = float(raw_hw)

    raw_hs = str(flat.get(CONF_HISTORY_START) or "").strip()
    if raw_hs:
        try:
            datetime.fromisoformat(raw_hs.replace("Z", "+00:00"))
        except ValueError as err:
            exc_cls = getattr(vol, "Invalid", ValueError)
            raise exc_cls("invalid_history_start") from err
        history_start: str | None = raw_hs
    else:
        history_start = None

    base.update(
        {
            "id": zone_id,
            "name": flat["name"],
            "temp_entity": flat["temp_entity"],
            "humidity_entity": flat.get("humidity_entity") or None,
            "valve_entities": list(flat.get("valve_entities", [])),
            "normally_closed": bool(flat.get("normally_closed", True)),
            "hydraulic_weight": hw,
            "pass_through_weight": float(
                flat.get("pass_through_weight", base.get("pass_through_weight", 0.0))
            ),
            "pass_through_links": list(base.get("pass_through_links", [])),
            "floor_area_m2": floor_area,
            "floor_type": floor_type,
            "covered_floor_pct": covered_pct,
            "envelope_loss_factor": env_factor,
            "slab_type": slab_type,
            "envelope_mass": envelope_mass,
            "c_slab_mj_k": thermal["c_slab_mj_k"],
            "c_air_mj_k": thermal["c_air_mj_k"],
            "g_sa_wk": thermal["g_sa_wk"],
            "u_out_wk": thermal["u_out_wk"],
            "ambient_coupling_wk": round(
                max(
                    0.0,
                    float(
                        flat.get(
                            "ambient_coupling_wk",
                            base.get("ambient_coupling_wk", DEFAULT_AMBIENT_COUPLING_WK),
                        )
                    ),
                ),
                2,
            ),
            "base_gain_w": float(base.get("base_gain_w", 30.0)),
            "fallback_solar_area_m2": float(base.get("fallback_solar_area_m2", 0.0)),
            "operative_alpha": thermal["operative_alpha"],
            "target_heat_c": float(flat.get("target_heat_c", base.get("target_heat_c", 21.5))),
            "target_cool_c": float(flat.get("target_cool_c", base.get("target_cool_c", 23.5))),
            "cooling_priority_offset_c": float(flat.get("cooling_priority_offset_c", 0.0)),
            "night_setback_c": float(flat.get("night_setback_c", base.get("night_setback_c", 0.0))),
            "schedule_entity": flat.get(CONF_SCHEDULE_ENTITY) or None,
            "pv_precharge_max_c": float(flat.get("pv_precharge_max_c", 0.35)),
            "adaptive_cold_setback": bool(
                flat.get("adaptive_cold_setback", base.get("adaptive_cold_setback", True))
            ),
            CONF_HISTORY_START: history_start,
        }
    )
    base.pop("thermal_mass", None)
    return base


# ---------------- PASS-THROUGH PIPES ----------------


def pass_through_source_options(draft: dict[str, Any]) -> list[dict[str, str]]:
    opts = [{"value": PASS_THROUGH_SOURCE_AOZ, "label": "Always-Open Zones (AOZ)"}]
    for z in draft.get(CONF_ZONES, []):
        opts.append({"value": z["id"], "label": z["name"]})
    for u in draft.get(CONF_UNCONTROLLED_ZONES, []):
        opts.append({"value": u["id"], "label": f"{u['name']} (Uncontrolled)"})
    return opts


def pass_through_link_options(draft: dict[str, Any]) -> list[dict[str, str]]:
    name_map = {PASS_THROUGH_SOURCE_AOZ: "Always-Open Zones (AOZ)"}
    for z in draft.get(CONF_ZONES, []):
        name_map[z["id"]] = z["name"]
    for u in draft.get(CONF_UNCONTROLLED_ZONES, []):
        name_map[u["id"]] = f"{u['name']} (Uncontrolled)"
    opts: list[dict[str, str]] = []
    for z in draft.get(CONF_ZONES, []):
        for link in z.get("pass_through_links", []):
            src = link.get("source", "")
            w = link.get("weight", 0.0)
            if src and w > 0.0:
                opts.append(
                    {
                        "value": f"{z['id']}::{src}",
                        "label": f"{z['name']} <- {name_map.get(src, src)} ({w})",
                    }
                )
    return opts


def pass_through_add_schema(
    zones: list[dict[str, Any]],
    source_opts: list[dict[str, str]],
    *,
    zone_id: str | None = None,
    source: str | None = None,
    weight: float = 0.25,
) -> vol.Schema:
    return vol.Schema(
        {
            vol.Required("zone_id", default=zone_id or zones[0]["id"]): select_selector(
                named_item_options(zones)
            ),
            vol.Required("source", default=source or source_opts[0]["value"]): select_selector(
                source_opts
            ),
            vol.Required("weight", default=float(weight)): num_selector(0.05, 5.0, 0.05),
        }
    )


def pass_through_edit_schema(weight: float = 0.25) -> vol.Schema:
    return vol.Schema(
        {vol.Required("weight", default=float(weight)): num_selector(0.05, 5.0, 0.05)}
    )


# ---------------- UNCONTROLLED ZONES ----------------


def uncontrolled_zone_schema(defaults: dict[str, Any] | None = None) -> vol.Schema:
    d = defaults or {}
    return vol.Schema(
        {
            vol.Required("name", default=d.get("name", "")): TextSelector(),
            vol.Required(
                "state_entities", default=list(d.get("state_entities", []))
            ): entity_selector(["switch", "binary_sensor", "climate"], multiple=True),
            vol.Required(
                "hydraulic_weight", default=float(d.get("hydraulic_weight", 2.0))
            ): num_selector(0.1, 20.0, 0.1),
            vol.Required(
                "normally_closed", default=bool(d.get("normally_closed", True))
            ): BooleanSelector(),
        }
    )


def uncontrolled_zone_payload(uz_id: str, user_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": uz_id,
        "name": str(user_input["name"]),
        "state_entities": [
            str(e) for e in (user_input.get("state_entities") or []) if str(e).strip()
        ],
        "hydraulic_weight": float(user_input["hydraulic_weight"]),
        "normally_closed": bool(user_input.get("normally_closed", True)),
    }


# ---------------- WINDOWS ----------------


def window_schema(
    zones: list[dict[str, Any]],
    defaults: dict[str, Any] | None = None,
) -> vol.Schema:
    d = defaults or {}
    cur_shgc = float(d.get("shgc", 0.50))
    default_preset = str(d.get("glazing_preset") or glazing_preset_from_shgc(cur_shgc))
    return vol.Schema(
        {
            vol.Required("name", default=d.get("name", "")): TextSelector(),
            vol.Required("zone_id", default=d.get("zone_id", zones[0]["id"])): select_selector(
                named_item_options(zones)
            ),
            vol.Required("width_cm", default=float(d.get("width_cm", 100.0))): num_selector(10, 500, 1),
            vol.Required("height_cm", default=float(d.get("height_cm", 120.0))): num_selector(10, 400, 1),
            vol.Required("azimuth_deg", default=float(d.get("azimuth_deg", 180.0))): num_selector(0, 360, 1),
            vol.Required("tilt_deg", default=float(d.get("tilt_deg", 90.0))): num_selector(0, 90, 1),
            vol.Required("glazing_shading"): collapsed_section(
                {
                    vol.Required("glazing_preset", default=default_preset): select_selector(
                        ["double", "triple", "solar_control", "custom"],
                        translation_key="glazing_preset",
                    ),
                    vol.Required("shgc", default=cur_shgc): num_selector(0.1, 0.9, 0.05),
                    vol.Required(
                        "shading_factor", default=float(d.get("shading_factor", 1.0))
                    ): num_selector(0.1, 1.0, 0.05),
                    vol.Required(
                        "overhang_cutoff_deg", default=float(d.get("overhang_cutoff_deg", 90.0))
                    ): num_selector(15, 90, 1),
                    vol.Required(
                        "azimuth_min_deg", default=float(d.get("azimuth_min_deg", 0.0))
                    ): num_selector(0, 360, 1),
                    vol.Required(
                        "azimuth_max_deg", default=float(d.get("azimuth_max_deg", 360.0))
                    ): num_selector(0, 360, 1),
                }
            ),
            vol.Required("shutters"): collapsed_section(
                {
                    opt_entity_key("shutter_entity", d.get("shutter_entity")): entity_selector(
                        "cover"
                    ),
                    vol.Required(
                        "shutter_type",
                        default=shutter_preset_from_attenuation(
                            float(d.get("shutter_attenuation", 0.90))
                        ),
                    ): select_selector(list(SHUTTER_TYPE_PRESETS), translation_key="shutter_type"),
                    vol.Required(
                        "daytime_expected_closure",
                        default=float(d.get("daytime_expected_closure", 0.0)),
                    ): num_selector(0.0, 1.0, 0.05),
                }
            ),
        }
    )


def window_payload_from_input(
    wid: str,
    flat: dict[str, Any],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(flat)
    add_shgc = float(payload.get("shgc", 0.50))
    preset = str(payload.pop("glazing_preset", "custom"))
    payload.pop("add_another", None)
    if preset in GLAZING_PRESETS:
        if existing is None:
            if abs(add_shgc - 0.50) < 1e-3:
                add_shgc = GLAZING_PRESETS[preset]
        else:
            old_shgc = float(existing.get("shgc", 0.50))
            old_preset = glazing_preset_from_shgc(old_shgc)
            if preset != old_preset and abs(add_shgc - old_shgc) < 1e-3:
                add_shgc = GLAZING_PRESETS[preset]
    shutter_type = payload.pop("shutter_type", None)
    if shutter_type in SHUTTER_TYPE_PRESETS:
        payload["shutter_attenuation"] = SHUTTER_TYPE_PRESETS[shutter_type]
    else:
        payload["shutter_attenuation"] = float(payload.get("shutter_attenuation", 0.90))
    payload["id"] = wid
    payload["shgc"] = add_shgc
    payload["shutter_entity"] = payload.get("shutter_entity") or None
    return payload


# ---------------- INTERNAL GAINS ----------------


def gain_type_schema() -> vol.Schema:
    return vol.Schema(
        {
            vol.Required("gain_type", default="power_sensor"): select_selector(
                ["power_sensor", "state_step"], translation_key="gain_type"
            )
        }
    )


def gain_details_schema(
    zones: list[dict[str, Any]],
    gain_type: str,
    defaults: dict[str, Any] | None = None,
) -> vol.Schema:
    d = defaults or {}
    states = d.get("active_states", ["on", "run", "running", "preheating", "heating"])
    states_str = ", ".join(states) if isinstance(states, list) else str(states)
    zone_opts = named_item_options(zones)
    zone_opts_opt = [{"value": "", "label": "(None)"}] + zone_opts
    entity_domains: Any = (
        "sensor" if gain_type == "power_sensor" else ["sensor", "binary_sensor", "switch"]
    )
    fields: dict[Any, Any] = {
        vol.Required("name", default=d.get("name", "")): TextSelector(),
        vol.Required("zone_id", default=d.get("zone_id", zones[0]["id"])): select_selector(zone_opts),
        req_entity_key("entity_id", d.get("entity_id")): entity_selector(entity_domains),
        vol.Required("efficiency", default=float(d.get("efficiency", 1.0))): num_selector(0.05, 2.0, 0.05),
    }
    if gain_type == "state_step":
        default_fw = float(d.get("fixed_watts", 500.0)) if d else 500.0
        fields[vol.Required("fixed_watts", default=default_fw)] = num_selector(0.0, 15000.0, 50.0)
        fields[vol.Optional("active_states", default=states_str)] = TextSelector()

    fields[vol.Optional("predict_habitual", default=bool(d.get("predict_habitual", False)))] = (
        BooleanSelector()
    )
    fields[vol.Optional("is_radiant", default=bool(d.get("is_radiant", False)))] = (
        BooleanSelector()
    )

    fields[vol.Required("secondary_bleed")] = collapsed_section(
        {
            vol.Optional(
                "secondary_zone_id", default=d.get("secondary_zone_id") or ""
            ): select_selector(zone_opts_opt),
            vol.Required(
                "secondary_fraction", default=float(d.get("secondary_fraction", 0.0))
            ): num_selector(0.0, 1.0, 0.05),
        }
    )
    return vol.Schema(fields)


def gain_payload_from_input(
    gid: str,
    gain_type: str,
    user_input: dict[str, Any],
) -> dict[str, Any]:
    flat = flatten_sections(user_input, ("secondary_bleed",))
    payload: dict[str, Any] = {
        "id": gid,
        "name": flat["name"],
        "zone_id": flat["zone_id"],
        "entity_id": flat["entity_id"],
        "gain_type": gain_type,
        "efficiency": float(flat.get("efficiency", 1.0)),
        "predict_habitual": bool(flat.get("predict_habitual", False)),
        "is_radiant": bool(flat.get("is_radiant", False)),
        "secondary_zone_id": flat.get("secondary_zone_id") or None,
        "secondary_fraction": float(flat.get("secondary_fraction", 0.0)),
    }
    if gain_type == "state_step":
        payload["fixed_watts"] = float(flat.get("fixed_watts", 0.0))
        payload["active_states"] = [
            s.strip() for s in str(flat.get("active_states", "")).split(",") if s.strip()
        ]
    else:
        payload["fixed_watts"] = 0.0
        payload["active_states"] = []
    return payload


# ---------------- COUPLINGS ----------------


def coupling_schema(
    zones: list[dict[str, Any]],
    defaults: dict[str, Any] | None = None,
) -> vol.Schema:
    d = defaults or {}
    zone_opts = named_item_options(zones)
    second = zones[1]["id"] if len(zones) > 1 else zones[0]["id"]
    return vol.Schema(
        {
            vol.Required("zone_a", default=d.get("zone_a", zones[0]["id"])): select_selector(zone_opts),
            vol.Required("zone_b", default=d.get("zone_b", second)): select_selector(zone_opts),
            vol.Required(
                "conductance_wk", default=float(d.get("conductance_wk", 20.0))
            ): num_selector(0.0, 200.0, 1.0),
        }
    )


def coupling_options(
    couplings: list[dict[str, Any]], zones: list[dict[str, Any]]
) -> list[dict[str, str]]:
    name_map = {z["id"]: z["name"] for z in zones}
    return [
        {
            "value": c["id"],
            "label": (
                f"{name_map.get(c['zone_a'], c['zone_a'])} <-> "
                f"{name_map.get(c['zone_b'], c['zone_b'])} ({c['conductance_wk']} W/K)"
            ),
        }
        for c in couplings
    ]


# ---------------- SCHEDULE & PV ----------------


def schedule_pv_schema(t: dict[str, Any], cur_hub: dict[str, Any]) -> vol.Schema:
    pv_fields: dict[Any, Any] = {
        opt_entity_key(CONF_PV_POWER_ENTITY, cur_hub.get(CONF_PV_POWER_ENTITY)): entity_selector(
            "sensor"
        ),
        opt_entity_key(
            CONF_GRID_EXPORT_ENTITY, cur_hub.get(CONF_GRID_EXPORT_ENTITY)
        ): entity_selector("sensor"),
        vol.Optional(
            CONF_PV_FORECAST_ENTITIES,
            default=list(cur_hub.get(CONF_PV_FORECAST_ENTITIES) or []),
        ): entity_selector("sensor", multiple=True),
        **_num_fields(t, _PV_NUMERIC_SPECS),
    }
    price_fields: dict[Any, Any] = {
        opt_entity_key(CONF_PRICE_ENTITY, cur_hub.get(CONF_PRICE_ENTITY)): entity_selector(
            ["sensor", "binary_sensor"]
        ),
        **_num_fields(t, _PRICE_NUMERIC_SPECS),
        vol.Required(
            "price_binary_mode", default=t.get("price_binary_mode", "off_peak_is_on")
        ): SelectSelector(
            SelectSelectorConfig(
                options=list(PRICE_BINARY_MODES),
                translation_key="price_binary_mode",
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
    }
    return vol.Schema(
        {
            opt_entity_key(
                CONF_SCHEDULE_ENTITY, cur_hub.get(CONF_SCHEDULE_ENTITY)
            ): entity_selector("schedule"),
            vol.Required(
                "morning_end_hour", default=t["morning_end_hour"]
            ): num_selector(6.0, 14.0, 0.5),
            vol.Required(
                "solar_morning_forgiveness_c", default=t["solar_morning_forgiveness_c"]
            ): num_selector(0.0, 1.0, 0.05),
            vol.Required("pv_settings"): collapsed_section(pv_fields),
            vol.Required("dynamic_pricing"): collapsed_section(price_fields),
        }
    )


# ---------------- TUNING ----------------


def tuning_schema(
    t: dict[str, Any],
    *,
    has_curve_ctrl: bool,
    has_cooling: bool,
    heat_source_type: str | None = None,
) -> vol.Schema:
    profile = get_heat_source_profile(
        heat_source_type or t.get(CONF_HEAT_SOURCE_TYPE),
        t.get("hp_modulation_type"),
    )
    fields: dict[Any, Any] = {
        vol.Required("always_on_weight", default=t["always_on_weight"]): num_selector(0.0, 30.0, 0.5),
        vol.Required("nominal_hp_power_w", default=t["nominal_hp_power_w"]): num_selector(2000, 30000, 100),
    }
    if profile.is_modulating:
        min_hp_default = t.get(CONF_MIN_HP_POWER_W)
        if min_hp_default is None:
            min_hp_default = round(
                float(t["nominal_hp_power_w"]) * float(profile.default_min_power_ratio), 0
            )
        fields[vol.Optional(CONF_MIN_HP_POWER_W, default=min_hp_default)] = num_selector(
            0.0, 20000.0, 100.0
        )
    fields.update(
        {
            vol.Required("min_safe_flow_weight", default=t["min_safe_flow_weight"]): num_selector(0.0, 30.0, 0.5),
            vol.Required("min_safe_flow_mode", default=t["min_safe_flow_mode"]): select_selector(
                MIN_SAFE_FLOW_MODES, translation_key="min_safe_flow_mode"
            ),
            vol.Required("min_active_flow_weight", default=t["min_active_flow_weight"]): num_selector(0.0, 20.0, 0.5),
            vol.Required("min_dwell_minutes", default=t["min_dwell_minutes"]): num_selector(5, 120, 5),
        }
    )
    if has_curve_ctrl and profile.supports_curve_control:
        fields[vol.Required("hp_curve_control")] = collapsed_section(
            {
                vol.Required(
                    "hp_target_temp_ref",
                    default=t.get("hp_target_temp_ref", profile.default_target_temp_ref),
                ): select_selector(HP_TARGET_REF_MODES, translation_key="hp_target_temp_ref"),
                **_num_fields(t, _HP_CURVE_NUMERIC_SPECS),
            }
        )
        if profile.supports_cycle_trim:
            fields[vol.Required("cycle_trim")] = collapsed_section(
                {
                    vol.Required(
                        "cycle_trim_enabled", default=bool(t["cycle_trim_enabled"])
                    ): BooleanSelector(),
                    **_num_fields(t, _CYCLE_TRIM_NUMERIC_SPECS),
                }
            )
    if profile.supports_dhw_status:
        fields[vol.Required("post_dhw")] = collapsed_section(
            {
                vol.Required(
                    "post_dhw_bonus_enabled", default=bool(t["post_dhw_bonus_enabled"])
                ): BooleanSelector(),
                **_num_fields(t, _POST_DHW_NUMERIC_SPECS),
            }
        )
    if has_cooling and profile.supports_cooling:
        dp_default = t["dew_point_margin_c"]
        if not t.get("dew_point_margin_overridden") and abs(float(dp_default) - 1.5) < 1e-6:
            dp_default = profile.default_dew_point_margin_c
        fields[vol.Required("cooling_safety")] = collapsed_section(
            {
                vol.Required(
                    "dew_point_guard_enabled", default=bool(t["dew_point_guard_enabled"])
                ): BooleanSelector(),
                vol.Required("dew_point_margin_c", default=dp_default): num_selector(
                    0.5, 5.0, 0.1
                ),
            }
        )
    fields[vol.Required("fallback_safety")] = collapsed_section(
        _num_fields(t, _FALLBACK_SAFETY_NUMERIC_SPECS)
    )
    fields[vol.Required("valve_exercise")] = collapsed_section(
        {
            vol.Required(
                "valve_exercise_enabled", default=bool(t["valve_exercise_enabled"])
            ): BooleanSelector(),
            **_num_fields(t, _VALVE_EXERCISE_NUMERIC_SPECS),
        }
    )
    fields[vol.Required("expert_weights")] = collapsed_section(
        _num_fields(t, _EXPERT_WEIGHT_NUMERIC_SPECS)
    )
    return vol.Schema(fields)


def validate_tuning_input(t: dict[str, Any]) -> str | None:
    """Return an error translation key if tuning parameters are inconsistent, else None."""
    if float(t["post_dhw_delay_minutes"]) >= float(t["post_dhw_window_end_minutes"]):
        return "invalid_dhw_window"
    if (
        int(t["cycle_soft_trim_minutes"]) > int(t["cycle_hard_trim_minutes"])
        or float(t["cycle_hard_trim_offset_k"]) > float(t["cycle_soft_trim_offset_k"])
    ):
        return "invalid_cycle_trim"
    if float(t.get("hp_min_water_temp_c", 22.0)) >= float(t.get("hp_max_water_temp_c", 40.0)):
        return "invalid_water_temp_bounds"
    return None


# ---------------- AUTO-CALIBRATION ----------------


def calibration_settings_schema(
    *,
    has_couplings: bool,
    has_pass_through: bool,
    has_high_watt_gains: bool = False,
) -> vol.Schema:
    """Build Options Flow schema for configuring historical model calibration."""
    fields: dict[Any, Any] = {
        vol.Required("days", default=10): num_selector(3, 30, 1),
        vol.Required("fit_hydraulic_weights", default=True): BooleanSelector(),
        vol.Required("fit_thermal_mass", default=False): BooleanSelector(),
        vol.Required("fit_solar", default=True): BooleanSelector(),
    }
    if has_couplings:
        fields[vol.Required("fit_couplings", default=True)] = BooleanSelector()
    if has_pass_through:
        fields[vol.Required("fit_pass_through", default=True)] = BooleanSelector()
    if has_high_watt_gains:
        fields[vol.Required("exclude_high_watt_gains", default=True)] = BooleanSelector()
    return vol.Schema(fields)


def calibration_review_schema(*, improved: bool) -> vol.Schema:
    """Build Options Flow confirmation schema for applying calibrated parameters."""
    return vol.Schema(
        {
            vol.Required("apply_changes", default=improved): BooleanSelector(),
        }
    )


def calibration_revert_schema() -> vol.Schema:
    """Build Options Flow confirmation schema for reverting the last calibration."""
    return vol.Schema(
        {
            vol.Required("confirm_revert", default=True): BooleanSelector(),
        }
    )
