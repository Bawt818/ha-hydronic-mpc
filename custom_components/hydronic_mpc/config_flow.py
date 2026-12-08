"""UI Config Flow and Options Flow for Hydronic Coupled MPC (HA 2026 compatible)."""
from __future__ import annotations

import copy
import re
from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, OptionsFlow
from homeassistant.core import callback
from homeassistant.data_entry_flow import section
from homeassistant.helpers import device_registry as dr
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
    CONF_BRINE_IN_ENTITY,
    CONF_CLOUD_COVERAGE_ENTITY,
    CONF_COMPRESSOR_ENTITY,
    CONF_COOLING_ACTIVE_ENTITY,
    CONF_COUPLINGS,
    CONF_FLOW_IN_ENTITY,
    CONF_FLOW_OUT_ENTITY,
    CONF_GAINS,
    CONF_GRID_EXPORT_ENTITY,
    CONF_HP_HEAT_OUTPUT_ENTITY,
    CONF_HP_OFFSET_ENTITY,
    CONF_HP_STATUS_ENTITY,
    CONF_HP_TARGET_TEMP_ENTITY,
    CONF_HUB,
    CONF_HUB_NAME,
    CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY,
    CONF_OUTDOOR_TEMP_ENTITY,
    CONF_PV_FORECAST_ENTITIES,
    CONF_PV_POWER_ENTITY,
    CONF_SCHEDULE_ENTITY,
    CONF_SOLAR_IRRADIANCE_ENTITY,
    CONF_TUNING,
    CONF_UNCONTROLLED_ZONES,
    CONF_WEATHER_ENTITY,
    CONF_WINDOWS,
    CONF_ZONES,
    DEFAULT_ALWAYS_ON_WEIGHT,
    DEFAULT_HUB_NAME,
    DEFAULT_MIN_SAFE_FLOW,
    DEFAULT_NOMINAL_HP_POWER_W,
    DOMAIN,
    ENVELOPE_EXPOSURE_PRESETS,
    FLOOR_TYPES,
    SHUTTER_TYPE_PRESETS,
    envelope_preset_from_factor,
    shutter_preset_from_attenuation,
    LEGACY_PRESET_AREA_M2,
    HP_MODULATION_FIXED,
    HP_MODULATION_MODES,
    HP_TARGET_REF_MODES,
    HP_TARGET_REF_RETURN,
    MIN_SAFE_FLOW_ALWAYS,
    PASS_THROUGH_SOURCE_AOZ,
    MIN_SAFE_FLOW_MODES,
    compute_zone_thermal_params,
)
from .engine.models import TuningConfig

GLAZING_PRESETS: dict[str, float] = {
    "double": 0.60,
    "triple": 0.50,
    "solar_control": 0.35,
}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    return slug or "item"


def _unique_id(base_name: str, existing_ids: set[str]) -> str:
    base = _slugify(base_name)
    cand = base
    idx = 2
    while cand in existing_ids:
        cand = f"{base}_{idx}"
        idx += 1
    return cand


def _opt_entity_key(key: str, value: str | None) -> vol.Optional:
    if value:
        return vol.Optional(key, description={"suggested_value": value})
    return vol.Optional(key)


def _req_entity_key(key: str, value: str | None) -> vol.Required:
    if value:
        return vol.Required(key, description={"suggested_value": value})
    return vol.Required(key)


def _flatten_sections(data: dict[str, Any], section_keys: tuple[str, ...]) -> dict[str, Any]:
    """Flatten nested collapsible section dicts into a single top-level dict."""
    flat: dict[str, Any] = {}
    for k, v in data.items():
        if k in section_keys and isinstance(v, dict):
            flat.update(v)
        elif k not in section_keys:
            flat[k] = v
    return flat


def _glazing_preset_from_shgc(shgc: float) -> str:
    for preset, val in GLAZING_PRESETS.items():
        if abs(float(shgc) - val) < 1e-3:
            return preset
    return "custom"


def _hub_entity_sections(cur: dict[str, Any]) -> dict[Any, Any]:
    """Build the shared collapsible sections for hub hardware, weather, and curve control."""
    return {
        vol.Required("optional_hp_sensors"): section(
            vol.Schema(
                {
                    _opt_entity_key(
                        CONF_HP_HEAT_OUTPUT_ENTITY, cur.get(CONF_HP_HEAT_OUTPUT_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                    _opt_entity_key(
                        CONF_BRINE_IN_ENTITY, cur.get(CONF_BRINE_IN_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                    _opt_entity_key(
                        CONF_HP_TARGET_TEMP_ENTITY, cur.get(CONF_HP_TARGET_TEMP_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                    _opt_entity_key(
                        CONF_COOLING_ACTIVE_ENTITY, cur.get(CONF_COOLING_ACTIVE_ENTITY)
                    ): EntitySelector(
                        EntitySelectorConfig(domain=["binary_sensor", "sensor", "switch", "climate"])
                    ),
                }
            ),
            {"collapsed": True},
        ),
        vol.Required("weather_overrides"): section(
            vol.Schema(
                {
                    _opt_entity_key(
                        CONF_CLOUD_COVERAGE_ENTITY, cur.get(CONF_CLOUD_COVERAGE_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                    _opt_entity_key(
                        CONF_SOLAR_IRRADIANCE_ENTITY, cur.get(CONF_SOLAR_IRRADIANCE_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                }
            ),
            {"collapsed": True},
        ),
        vol.Required("hp_curve_control"): section(
            vol.Schema(
                {
                    _opt_entity_key(
                        CONF_HP_OFFSET_ENTITY, cur.get(CONF_HP_OFFSET_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="number")),
                }
            ),
            {"collapsed": True},
        ),
    }


def _zone_form_schema(
    defaults: dict[str, Any] | None = None,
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
        _req_entity_key("temp_entity", d.get("temp_entity")): EntitySelector(
            EntitySelectorConfig(domain="sensor")
        ),
        vol.Required("valve_entities", default=d.get("valve_entities", [])): EntitySelector(
            EntitySelectorConfig(domain="switch", multiple=True)
        ),
        vol.Required("floor_area_m2", default=default_area): NumberSelector(
            NumberSelectorConfig(min=3, max=300, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Required("floor_type", default=d.get("floor_type", "hardwood")): SelectSelector(
            SelectSelectorConfig(
                options=FLOOR_TYPES,
                mode=SelectSelectorMode.DROPDOWN,
                translation_key="floor_type",
            )
        ),
        vol.Required(
            "hydraulic_weight", default=float(d.get("hydraulic_weight", 2.0))
        ): NumberSelector(NumberSelectorConfig(min=0.1, max=20.0, step=0.1, mode=NumberSelectorMode.BOX)),
        vol.Required("thermal_hydraulic"): section(
            vol.Schema(
                {
                    vol.Required("normally_closed", default=d.get("normally_closed", True)): BooleanSelector(),
                    vol.Required(
                        "covered_floor_pct", default=float(d.get("covered_floor_pct", 0.0))
                    ): NumberSelector(NumberSelectorConfig(min=0, max=90, step=1, mode=NumberSelectorMode.BOX)),
                    vol.Required(
                        "envelope_exposure",
                        default=envelope_preset_from_factor(float(d.get("envelope_loss_factor", 1.0))),
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=list(ENVELOPE_EXPOSURE_PRESETS),
                            mode=SelectSelectorMode.DROPDOWN,
                            translation_key="envelope_exposure",
                        )
                    ),
                }
            ),
            {"collapsed": True},
        ),
        vol.Required("schedule_cooling_pv"): section(
            vol.Schema(
                {
                    _opt_entity_key("humidity_entity", d.get("humidity_entity")): EntitySelector(
                        EntitySelectorConfig(domain="sensor")
                    ),
                    _opt_entity_key(
                        CONF_SCHEDULE_ENTITY, d.get(CONF_SCHEDULE_ENTITY)
                    ): EntitySelector(EntitySelectorConfig(domain="schedule")),
                    vol.Required(
                        "cooling_priority_offset_c", default=float(d.get("cooling_priority_offset_c", 0.0))
                    ): NumberSelector(NumberSelectorConfig(min=-2.0, max=2.0, step=0.1, mode=NumberSelectorMode.BOX)),
                    vol.Required(
                        "pv_precharge_max_c", default=float(d.get("pv_precharge_max_c", 0.35))
                    ): NumberSelector(NumberSelectorConfig(min=0.0, max=1.5, step=0.05, mode=NumberSelectorMode.BOX)),
                    vol.Required(
                        "adaptive_cold_setback",
                        default=bool(d.get("adaptive_cold_setback", True)),
                    ): BooleanSelector(),
                }
            ),
            {"collapsed": True},
        ),
    }
    if show_add_another:
        fields[vol.Required("add_another", default=False)] = BooleanSelector()
    return vol.Schema(fields)


def _zone_payload_from_input(
    zone_id: str,
    user_input: dict[str, Any],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    flat = _flatten_sections(user_input, ("thermal_hydraulic", "schedule_cooling_pv"))
    floor_area = float(flat["floor_area_m2"])
    floor_type = str(flat.get("floor_type", "hardwood"))
    covered_pct = float(flat.get("covered_floor_pct", 0.0))
    env_preset = flat.get("envelope_exposure")
    if env_preset in ENVELOPE_EXPOSURE_PRESETS:
        env_factor = ENVELOPE_EXPOSURE_PRESETS[env_preset]
    else:
        env_factor = float(flat.get("envelope_loss_factor", 1.0))
    thermal = compute_zone_thermal_params(
        floor_area, floor_type, covered_pct, envelope_loss_factor=env_factor
    )
    base = dict(existing or {})
    base.update(
        {
            "id": zone_id,
            "name": flat["name"],
            "temp_entity": flat["temp_entity"],
            "humidity_entity": flat.get("humidity_entity") or None,
            "valve_entities": list(flat.get("valve_entities", [])),
            "normally_closed": bool(flat.get("normally_closed", True)),
            "hydraulic_weight": float(flat["hydraulic_weight"]),
            "pass_through_weight": float(flat.get("pass_through_weight", base.get("pass_through_weight", 0.0))),
            "pass_through_links": list(base.get("pass_through_links", [])),
            "floor_area_m2": floor_area,
            "floor_type": floor_type,
            "covered_floor_pct": covered_pct,
            "envelope_loss_factor": env_factor,
            "c_slab_mj_k": thermal["c_slab_mj_k"],
            "c_air_mj_k": thermal["c_air_mj_k"],
            "g_sa_wk": thermal["g_sa_wk"],
            "u_out_wk": thermal["u_out_wk"],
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
        }
    )
    base.pop("thermal_mass", None)
    return base


class HydronicMPCConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle initial setup of Hydronic Coupled MPC."""

    VERSION = 1

    def __init__(self) -> None:
        self._hub_data: dict[str, Any] = {}
        self._zones: list[dict[str, Any]] = []

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return HydronicMPCOptionsFlow()

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            self._hub_data = _flatten_sections(
                user_input,
                ("min_flow_safety", "optional_hp_sensors", "weather_overrides", "hp_curve_control"),
            )
            return await self.async_step_add_zone()

        schema_dict: dict[Any, Any] = {
            vol.Required(CONF_HUB_NAME, default=DEFAULT_HUB_NAME): TextSelector(),
            vol.Required(CONF_COMPRESSOR_ENTITY): EntitySelector(
                EntitySelectorConfig(domain="binary_sensor")
            ),
            vol.Required(CONF_HP_STATUS_ENTITY): EntitySelector(
                EntitySelectorConfig(domain="sensor")
            ),
            vol.Required(CONF_OUTDOOR_TEMP_ENTITY): EntitySelector(
                EntitySelectorConfig(domain="sensor")
            ),
            vol.Optional(CONF_WEATHER_ENTITY): EntitySelector(
                EntitySelectorConfig(domain="weather")
            ),
            vol.Optional(CONF_FLOW_IN_ENTITY): EntitySelector(
                EntitySelectorConfig(domain="sensor")
            ),
            vol.Optional(CONF_FLOW_OUT_ENTITY): EntitySelector(
                EntitySelectorConfig(domain="sensor")
            ),
            vol.Required("always_on_weight", default=DEFAULT_ALWAYS_ON_WEIGHT): NumberSelector(
                NumberSelectorConfig(min=0.0, max=30.0, step=0.5, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("nominal_hp_power_w", default=DEFAULT_NOMINAL_HP_POWER_W): NumberSelector(
                NumberSelectorConfig(min=2000.0, max=30000.0, step=100.0, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("min_flow_safety"): section(
                vol.Schema(
                    {
                        vol.Required("min_safe_flow_weight", default=DEFAULT_MIN_SAFE_FLOW): NumberSelector(
                            NumberSelectorConfig(min=0.0, max=30.0, step=0.5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required("min_safe_flow_mode", default=MIN_SAFE_FLOW_ALWAYS): SelectSelector(
                            SelectSelectorConfig(
                                options=MIN_SAFE_FLOW_MODES,
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key="min_safe_flow_mode",
                            )
                        ),
                    }
                ),
                {"collapsed": True},
            ),
        }
        schema_dict.update(_hub_entity_sections({}))
        return self.async_show_form(step_id="user", data_schema=vol.Schema(schema_dict))

    async def async_step_add_zone(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            existing_ids = {z["id"] for z in self._zones}
            zid = _unique_id(user_input["name"], existing_ids)
            self._zones.append(_zone_payload_from_input(zid, user_input))
            if user_input.get("add_another"):
                return await self.async_step_add_zone()

            data = dict(self._hub_data)
            data[CONF_ZONES] = self._zones
            data[CONF_UNCONTROLLED_ZONES] = []
            data[CONF_WINDOWS] = []
            data[CONF_GAINS] = []
            data[CONF_COUPLINGS] = []
            data[CONF_TUNING] = TuningConfig(
                always_on_weight=float(self._hub_data.get("always_on_weight", DEFAULT_ALWAYS_ON_WEIGHT)),
                nominal_hp_power_w=float(self._hub_data.get("nominal_hp_power_w", DEFAULT_NOMINAL_HP_POWER_W)),
                min_safe_flow_weight=float(
                    self._hub_data.get("min_safe_flow_weight", DEFAULT_MIN_SAFE_FLOW)
                ),
                min_safe_flow_mode=str(
                    self._hub_data.get("min_safe_flow_mode", MIN_SAFE_FLOW_ALWAYS)
                ),
            ).to_dict()
            return self.async_create_entry(
                title=self._hub_data.get(CONF_HUB_NAME, DEFAULT_HUB_NAME),
                data=data,
            )

        return self.async_show_form(
            step_id="add_zone",
            data_schema=_zone_form_schema(show_add_another=True),
        )


class HydronicMPCOptionsFlow(OptionsFlow):
    """Options flow for managing zones, windows, gains, couplings, schedule/PV, and tuning."""

    def __init__(self) -> None:
        self._draft: dict[str, Any] | None = None
        self._selected_id: str | None = None
        self._gain_type: str = "power_sensor"
        self._removed_zone_ids: list[str] = []
        self._pending_title: str | None = None

    def _opts(self) -> dict[str, Any]:
        return {
            CONF_HUB: copy.deepcopy(self.config_entry.options.get(CONF_HUB, {})),
            CONF_ZONES: copy.deepcopy(
                self.config_entry.options.get(CONF_ZONES, self.config_entry.data.get(CONF_ZONES, []))
            ),
            CONF_UNCONTROLLED_ZONES: copy.deepcopy(
                self.config_entry.options.get(
                    CONF_UNCONTROLLED_ZONES,
                    self.config_entry.data.get(CONF_UNCONTROLLED_ZONES, []),
                )
            ),
            CONF_WINDOWS: copy.deepcopy(
                self.config_entry.options.get(CONF_WINDOWS, self.config_entry.data.get(CONF_WINDOWS, []))
            ),
            CONF_GAINS: copy.deepcopy(
                self.config_entry.options.get(CONF_GAINS, self.config_entry.data.get(CONF_GAINS, []))
            ),
            CONF_COUPLINGS: copy.deepcopy(
                self.config_entry.options.get(CONF_COUPLINGS, self.config_entry.data.get(CONF_COUPLINGS, []))
            ),
            CONF_TUNING: copy.deepcopy(
                self.config_entry.options.get(CONF_TUNING, self.config_entry.data.get(CONF_TUNING, TuningConfig().to_dict()))
            ),
        }

    def _get_draft(self) -> dict[str, Any]:
        if self._draft is None:
            self._draft = self._opts()
        return self._draft

    def _merged_hub(self, draft: dict[str, Any]) -> dict[str, Any]:
        cur = dict(self.config_entry.data)
        draft_hub = draft.get(CONF_HUB)
        if isinstance(draft_hub, dict):
            cur.update(draft_hub)
        explicit_offset = (
            isinstance(draft_hub, dict) and CONF_HP_OFFSET_ENTITY in draft_hub
        ) or (CONF_HP_OFFSET_ENTITY in self.config_entry.data)
        if not explicit_offset and cur.get(CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY):
            cur[CONF_HP_OFFSET_ENTITY] = cur[CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY]
        return cur

    def _zone_options(self, zones: list[dict[str, Any]]) -> list[dict[str, str]]:
        return [{"value": z["id"], "label": z["name"]} for z in zones]

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="init",
            menu_options=[
                "manage_zones",
                "manage_windows",
                "manage_gains",
                "manage_couplings",
                "hub_settings",
                "schedule_pv",
                "tuning",
                "finish",
            ],
        )

    async def async_step_finish(self, user_input: dict[str, Any] | None = None) -> Any:
        """Apply all staged edits, clean up removed zone devices, and reload once."""
        draft = self._get_draft()
        if self._removed_zone_ids and self.hass is not None:
            dev_reg = dr.async_get(self.hass)
            for rid in self._removed_zone_ids:
                device = dev_reg.async_get_device(
                    identifiers={(DOMAIN, f"{self.config_entry.entry_id}_{rid}")}
                )
                if device is not None:
                    dev_reg.async_remove_device(device.id)
        if (
            self._pending_title
            and self.hass is not None
            and hasattr(self.hass, "config_entries")
            and hasattr(self.hass.config_entries, "async_update_entry")
        ):
            self.hass.config_entries.async_update_entry(self.config_entry, title=self._pending_title)
        return self.async_create_entry(title="", data=draft)

    # ---------------- HUB & WEATHER ----------------
    async def async_step_hub_settings(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        cur = self._merged_hub(draft)

        optional_entity_keys = (
            CONF_HP_HEAT_OUTPUT_ENTITY,
            CONF_FLOW_IN_ENTITY,
            CONF_FLOW_OUT_ENTITY,
            CONF_HP_OFFSET_ENTITY,
            CONF_BRINE_IN_ENTITY,
            CONF_HP_TARGET_TEMP_ENTITY,
            CONF_COOLING_ACTIVE_ENTITY,
            CONF_WEATHER_ENTITY,
            CONF_CLOUD_COVERAGE_ENTITY,
            CONF_SOLAR_IRRADIANCE_ENTITY,
        )
        if user_input is not None:
            cleaned = _flatten_sections(
                user_input,
                ("optional_hp_sensors", "weather_overrides", "hp_curve_control"),
            )
            for k in optional_entity_keys:
                if not cleaned.get(k):
                    cleaned[k] = None
            # Preserve PV & schedule entities configured in schedule_pv
            cleaned[CONF_PV_POWER_ENTITY] = cur.get(CONF_PV_POWER_ENTITY) or None
            cleaned[CONF_GRID_EXPORT_ENTITY] = cur.get(CONF_GRID_EXPORT_ENTITY) or None
            cleaned[CONF_PV_FORECAST_ENTITIES] = list(cur.get(CONF_PV_FORECAST_ENTITIES) or [])
            cleaned[CONF_SCHEDULE_ENTITY] = cur.get(CONF_SCHEDULE_ENTITY) or None
            draft[CONF_HUB] = cleaned
            new_title = cleaned.get(CONF_HUB_NAME)
            if new_title:
                self._pending_title = str(new_title)
            return await self.async_step_init()

        schema_dict: dict[Any, Any] = {
            vol.Required(
                CONF_HUB_NAME, default=cur.get(CONF_HUB_NAME, DEFAULT_HUB_NAME)
            ): TextSelector(),
            _req_entity_key(
                CONF_COMPRESSOR_ENTITY, cur.get(CONF_COMPRESSOR_ENTITY)
            ): EntitySelector(EntitySelectorConfig(domain="binary_sensor")),
            _req_entity_key(
                CONF_HP_STATUS_ENTITY, cur.get(CONF_HP_STATUS_ENTITY)
            ): EntitySelector(EntitySelectorConfig(domain="sensor")),
            _req_entity_key(
                CONF_OUTDOOR_TEMP_ENTITY, cur.get(CONF_OUTDOOR_TEMP_ENTITY)
            ): EntitySelector(EntitySelectorConfig(domain="sensor")),
            _opt_entity_key(
                CONF_WEATHER_ENTITY, cur.get(CONF_WEATHER_ENTITY)
            ): EntitySelector(EntitySelectorConfig(domain="weather")),
            _opt_entity_key(
                CONF_FLOW_IN_ENTITY, cur.get(CONF_FLOW_IN_ENTITY)
            ): EntitySelector(EntitySelectorConfig(domain="sensor")),
            _opt_entity_key(
                CONF_FLOW_OUT_ENTITY, cur.get(CONF_FLOW_OUT_ENTITY)
            ): EntitySelector(EntitySelectorConfig(domain="sensor")),
        }
        schema_dict.update(_hub_entity_sections(cur))
        return self.async_show_form(step_id="hub_settings", data_schema=vol.Schema(schema_dict))

    # ---------------- ZONES ----------------
    async def async_step_manage_zones(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_zones",
            menu_options=[
                "zone_add",
                "zone_edit",
                "zone_remove",
                "manage_pass_through",
                "manage_uncontrolled_zones",
                "init",
            ],
        )

    async def async_step_zone_add(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        if user_input is not None:
            zid = _unique_id(user_input["name"], {z["id"] for z in draft[CONF_ZONES]})
            draft[CONF_ZONES].append(_zone_payload_from_input(zid, user_input))
            return await self.async_step_manage_zones()
        return self.async_show_form(
            step_id="zone_add", data_schema=_zone_form_schema()
        )

    async def async_step_zone_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        zones = draft[CONF_ZONES]
        if not zones:
            return await self.async_step_manage_zones()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_zone_edit_form()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                )
            }
        )
        return self.async_show_form(step_id="zone_edit", data_schema=schema)

    async def async_step_zone_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, z in enumerate(draft[CONF_ZONES]) if z["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_zones()
        cur = draft[CONF_ZONES][idx]
        if user_input is not None:
            draft[CONF_ZONES][idx] = _zone_payload_from_input(cur["id"], user_input, existing=cur)
            return await self.async_step_manage_zones()
        return self.async_show_form(step_id="zone_edit_form", data_schema=_zone_form_schema(cur))

    async def async_step_zone_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        zones = draft[CONF_ZONES]
        if not zones:
            return await self.async_step_manage_zones()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_ZONES] = [z for z in zones if z["id"] != rid]
            draft[CONF_WINDOWS] = [w for w in draft[CONF_WINDOWS] if w["zone_id"] != rid]
            draft[CONF_GAINS] = [g for g in draft[CONF_GAINS] if g["zone_id"] != rid]
            draft[CONF_COUPLINGS] = [
                c for c in draft[CONF_COUPLINGS] if c["zone_a"] != rid and c["zone_b"] != rid
            ]
            for z in draft[CONF_ZONES]:
                z["pass_through_links"] = [
                    l for l in z.get("pass_through_links", []) if l.get("source") != rid
                ]
            if rid not in self._removed_zone_ids:
                self._removed_zone_ids.append(rid)
            return await self.async_step_manage_zones()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                )
            }
        )
        return self.async_show_form(step_id="zone_remove", data_schema=schema)

    # ---------------- PASS-THROUGH PIPES ----------------
    def _pass_through_source_options(self, draft: dict[str, Any]) -> list[dict[str, str]]:
        opts = [{"value": PASS_THROUGH_SOURCE_AOZ, "label": "Always-Open Zones (AOZ)"}]
        for z in draft.get(CONF_ZONES, []):
            opts.append({"value": z["id"], "label": z["name"]})
        for u in draft.get(CONF_UNCONTROLLED_ZONES, []):
            opts.append({"value": u["id"], "label": f"{u['name']} (Uncontrolled)"})
        return opts

    def _pass_through_link_options(self, draft: dict[str, Any]) -> list[dict[str, str]]:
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

    async def async_step_manage_pass_through(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        return self.async_show_menu(
            step_id="manage_pass_through",
            menu_options=[
                "pass_through_add",
                "pass_through_edit",
                "pass_through_remove",
                "manage_zones",
            ],
        )

    async def async_step_pass_through_add(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        zones = draft[CONF_ZONES]
        if not zones:
            return await self.async_step_manage_zones()
        source_opts = self._pass_through_source_options(draft)
        if user_input is not None:
            zid = user_input["zone_id"]
            src = user_input["source"]
            weight = float(user_input["weight"])
            if zid == src:
                schema = vol.Schema(
                    {
                        vol.Required("zone_id", default=zid): SelectSelector(
                            SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                        ),
                        vol.Required("source", default=src): SelectSelector(
                            SelectSelectorConfig(options=source_opts, mode=SelectSelectorMode.DROPDOWN)
                        ),
                        vol.Required("weight", default=weight): NumberSelector(
                            NumberSelectorConfig(min=0.05, max=5.0, step=0.05, mode=NumberSelectorMode.BOX)
                        ),
                    }
                )
                return self.async_show_form(
                    step_id="pass_through_add",
                    data_schema=schema,
                    errors={"base": "same_pass_through_zone"},
                )
            for z in zones:
                if z["id"] == zid:
                    links = [l for l in z.get("pass_through_links", []) if l.get("source") != src]
                    links.append({"source": src, "weight": weight})
                    z["pass_through_links"] = links
                    z["pass_through_weight"] = 0.0
                    break
            return await self.async_step_manage_pass_through()

        schema = vol.Schema(
            {
                vol.Required("zone_id", default=zones[0]["id"]): SelectSelector(
                    SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                ),
                vol.Required("source", default=source_opts[0]["value"]): SelectSelector(
                    SelectSelectorConfig(options=source_opts, mode=SelectSelectorMode.DROPDOWN)
                ),
                vol.Required("weight", default=0.25): NumberSelector(
                    NumberSelectorConfig(min=0.05, max=5.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
            }
        )
        return self.async_show_form(step_id="pass_through_add", data_schema=schema)

    async def async_step_pass_through_edit(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        opts = self._pass_through_link_options(draft)
        if not opts:
            return await self.async_step_manage_pass_through()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_pass_through_edit_form()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(options=opts, mode=SelectSelectorMode.DROPDOWN)
                )
            }
        )
        return self.async_show_form(step_id="pass_through_edit", data_schema=schema)

    async def async_step_pass_through_edit_form(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        if not self._selected_id or "::" not in self._selected_id:
            return await self.async_step_manage_pass_through()
        zid, src = self._selected_id.split("::", 1)
        zone = next((z for z in draft[CONF_ZONES] if z["id"] == zid), None)
        if zone is None:
            return await self.async_step_manage_pass_through()
        link = next((l for l in zone.get("pass_through_links", []) if l.get("source") == src), None)
        if link is None:
            return await self.async_step_manage_pass_through()
        if user_input is not None:
            link["weight"] = float(user_input["weight"])
            return await self.async_step_manage_pass_through()
        schema = vol.Schema(
            {
                vol.Required("weight", default=float(link.get("weight", 0.25))): NumberSelector(
                    NumberSelectorConfig(min=0.05, max=5.0, step=0.05, mode=NumberSelectorMode.BOX)
                )
            }
        )
        return self.async_show_form(step_id="pass_through_edit_form", data_schema=schema)

    async def async_step_pass_through_remove(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        opts = self._pass_through_link_options(draft)
        if not opts:
            return await self.async_step_manage_pass_through()
        if user_input is not None:
            zid, src = user_input["target_id"].split("::", 1)
            for z in draft[CONF_ZONES]:
                if z["id"] == zid:
                    z["pass_through_links"] = [
                        l for l in z.get("pass_through_links", []) if l.get("source") != src
                    ]
                    break
            return await self.async_step_manage_pass_through()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(options=opts, mode=SelectSelectorMode.DROPDOWN)
                )
            }
        )
        return self.async_show_form(step_id="pass_through_remove", data_schema=schema)

    # ---------------- UNCONTROLLED ZONES ----------------
    def _uncontrolled_zone_schema(self, d: dict[str, Any] | None = None) -> vol.Schema:
        d = d or {}
        return vol.Schema(
            {
                vol.Required("name", default=d.get("name", "")): TextSelector(),
                vol.Required(
                    "state_entities", default=list(d.get("state_entities", []))
                ): EntitySelector(
                    EntitySelectorConfig(
                        domain=["switch", "binary_sensor", "climate"],
                        multiple=True,
                    )
                ),
                vol.Required(
                    "hydraulic_weight", default=float(d.get("hydraulic_weight", 2.0))
                ): NumberSelector(
                    NumberSelectorConfig(min=0.1, max=20.0, step=0.1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "normally_closed", default=bool(d.get("normally_closed", True))
                ): BooleanSelector(),
            }
        )

    def _uncontrolled_zone_payload(
        self, uz_id: str, user_input: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "id": uz_id,
            "name": str(user_input["name"]),
            "state_entities": [str(e) for e in (user_input.get("state_entities") or []) if str(e).strip()],
            "hydraulic_weight": float(user_input["hydraulic_weight"]),
            "normally_closed": bool(user_input.get("normally_closed", True)),
        }

    async def async_step_manage_uncontrolled_zones(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        return self.async_show_menu(
            step_id="manage_uncontrolled_zones",
            menu_options=[
                "uncontrolled_zone_add",
                "uncontrolled_zone_edit",
                "uncontrolled_zone_remove",
                "manage_zones",
            ],
        )

    async def async_step_uncontrolled_zone_add(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        if user_input is not None:
            entities = [str(e) for e in (user_input.get("state_entities") or []) if str(e).strip()]
            if not entities:
                return self.async_show_form(
                    step_id="uncontrolled_zone_add",
                    data_schema=self._uncontrolled_zone_schema(user_input),
                    errors={"base": "missing_state_entities"},
                )
            existing_ids = {u["id"] for u in draft[CONF_UNCONTROLLED_ZONES]}
            uz_id = _unique_id(user_input["name"], existing_ids)
            draft[CONF_UNCONTROLLED_ZONES].append(
                self._uncontrolled_zone_payload(uz_id, user_input)
            )
            return await self.async_step_manage_uncontrolled_zones()
        return self.async_show_form(
            step_id="uncontrolled_zone_add",
            data_schema=self._uncontrolled_zone_schema(),
        )

    async def async_step_uncontrolled_zone_edit(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        uzones = draft[CONF_UNCONTROLLED_ZONES]
        if not uzones:
            return await self.async_step_manage_uncontrolled_zones()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_uncontrolled_zone_edit_form()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=self._zone_options(uzones),
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="uncontrolled_zone_edit", data_schema=schema)

    async def async_step_uncontrolled_zone_edit_form(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        idx = next(
            (i for i, u in enumerate(draft[CONF_UNCONTROLLED_ZONES]) if u["id"] == self._selected_id),
            None,
        )
        if idx is None:
            return await self.async_step_manage_uncontrolled_zones()
        cur = draft[CONF_UNCONTROLLED_ZONES][idx]
        if user_input is not None:
            entities = [str(e) for e in (user_input.get("state_entities") or []) if str(e).strip()]
            if not entities:
                return self.async_show_form(
                    step_id="uncontrolled_zone_edit_form",
                    data_schema=self._uncontrolled_zone_schema(user_input),
                    errors={"base": "missing_state_entities"},
                )
            draft[CONF_UNCONTROLLED_ZONES][idx] = self._uncontrolled_zone_payload(
                cur["id"], user_input
            )
            return await self.async_step_manage_uncontrolled_zones()
        return self.async_show_form(
            step_id="uncontrolled_zone_edit_form",
            data_schema=self._uncontrolled_zone_schema(cur),
        )

    async def async_step_uncontrolled_zone_remove(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        uzones = draft[CONF_UNCONTROLLED_ZONES]
        if not uzones:
            return await self.async_step_manage_uncontrolled_zones()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_UNCONTROLLED_ZONES] = [u for u in uzones if u["id"] != rid]
            for z in draft[CONF_ZONES]:
                z["pass_through_links"] = [
                    l for l in z.get("pass_through_links", []) if l.get("source") != rid
                ]
            return await self.async_step_manage_uncontrolled_zones()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=self._zone_options(uzones),
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="uncontrolled_zone_remove", data_schema=schema)

    # ---------------- WINDOWS ----------------
    def _window_schema(
        self,
        zones: list[dict[str, Any]],
        d: dict[str, Any] | None = None,
        show_add_another: bool = False,
    ) -> vol.Schema:
        d = d or {}
        cur_shgc = float(d.get("shgc", 0.50))
        default_preset = str(d.get("glazing_preset") or _glazing_preset_from_shgc(cur_shgc))
        fields: dict[Any, Any] = {
            vol.Required("name", default=d.get("name", "")): TextSelector(),
            vol.Required("zone_id", default=d.get("zone_id", zones[0]["id"])): SelectSelector(
                SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
            ),
            vol.Required("width_cm", default=float(d.get("width_cm", 100.0))): NumberSelector(
                NumberSelectorConfig(min=10, max=500, step=1, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("height_cm", default=float(d.get("height_cm", 120.0))): NumberSelector(
                NumberSelectorConfig(min=10, max=400, step=1, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("azimuth_deg", default=float(d.get("azimuth_deg", 180.0))): NumberSelector(
                NumberSelectorConfig(min=0, max=360, step=1, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("tilt_deg", default=float(d.get("tilt_deg", 90.0))): NumberSelector(
                NumberSelectorConfig(min=0, max=90, step=1, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("glazing_shading"): section(
                vol.Schema(
                    {
                        vol.Required("glazing_preset", default=default_preset): SelectSelector(
                            SelectSelectorConfig(
                                options=["double", "triple", "solar_control", "custom"],
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key="glazing_preset",
                            )
                        ),
                        vol.Required("shgc", default=cur_shgc): NumberSelector(
                            NumberSelectorConfig(min=0.1, max=0.9, step=0.05, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required("shading_factor", default=float(d.get("shading_factor", 1.0))): NumberSelector(
                            NumberSelectorConfig(min=0.1, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required("overhang_cutoff_deg", default=float(d.get("overhang_cutoff_deg", 90.0))): NumberSelector(
                            NumberSelectorConfig(min=15, max=90, step=1, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required("azimuth_min_deg", default=float(d.get("azimuth_min_deg", 0.0))): NumberSelector(
                            NumberSelectorConfig(min=0, max=360, step=1, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required("azimuth_max_deg", default=float(d.get("azimuth_max_deg", 360.0))): NumberSelector(
                            NumberSelectorConfig(min=0, max=360, step=1, mode=NumberSelectorMode.BOX)
                        ),
                    }
                ),
                {"collapsed": True},
            ),
            vol.Required("shutters"): section(
                vol.Schema(
                    {
                        _opt_entity_key("shutter_entity", d.get("shutter_entity")): EntitySelector(
                            EntitySelectorConfig(domain="cover")
                        ),
                        vol.Required(
                            "shutter_type",
                            default=shutter_preset_from_attenuation(float(d.get("shutter_attenuation", 0.90))),
                        ): SelectSelector(
                            SelectSelectorConfig(
                                options=list(SHUTTER_TYPE_PRESETS),
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key="shutter_type",
                            )
                        ),
                        vol.Required("daytime_expected_closure", default=float(d.get("daytime_expected_closure", 0.0))): NumberSelector(
                            NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                        ),
                    }
                ),
                {"collapsed": True},
            ),
        }
        if show_add_another:
            fields[vol.Required("add_another", default=False)] = BooleanSelector()
        return vol.Schema(fields)

    def _window_payload_from_input(
        self,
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
                old_preset = _glazing_preset_from_shgc(old_shgc)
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

    async def async_step_manage_windows(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_windows",
            menu_options=["window_add", "window_edit", "window_remove", "init"],
        )

    async def async_step_window_add(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        if not draft[CONF_ZONES]:
            return await self.async_step_init()
        if user_input is not None:
            flat = _flatten_sections(user_input, ("glazing_shading", "shutters"))
            if float(flat.get("azimuth_min_deg", 0.0)) >= float(flat.get("azimuth_max_deg", 360.0)):
                return self.async_show_form(
                    step_id="window_add",
                    data_schema=self._window_schema(draft[CONF_ZONES], flat),
                    errors={"base": "invalid_azimuth_range"},
                )
            wid = _unique_id(flat["name"], {w["id"] for w in draft[CONF_WINDOWS]})
            draft[CONF_WINDOWS].append(self._window_payload_from_input(wid, flat))
            return await self.async_step_manage_windows()
        return self.async_show_form(
            step_id="window_add",
            data_schema=self._window_schema(draft[CONF_ZONES]),
        )

    async def async_step_window_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        wins = draft[CONF_WINDOWS]
        if not wins:
            return await self.async_step_manage_windows()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_window_edit_form()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=[{"value": w["id"], "label": w["name"]} for w in wins],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="window_edit", data_schema=schema)

    async def async_step_window_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, w in enumerate(draft[CONF_WINDOWS]) if w["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_windows()
        cur = draft[CONF_WINDOWS][idx]
        if user_input is not None:
            flat = _flatten_sections(user_input, ("glazing_shading", "shutters"))
            if float(flat.get("azimuth_min_deg", 0.0)) >= float(flat.get("azimuth_max_deg", 360.0)):
                return self.async_show_form(
                    step_id="window_edit_form",
                    data_schema=self._window_schema(draft[CONF_ZONES], flat),
                    errors={"base": "invalid_azimuth_range"},
                )
            draft[CONF_WINDOWS][idx] = self._window_payload_from_input(cur["id"], flat, existing=cur)
            return await self.async_step_manage_windows()
        return self.async_show_form(
            step_id="window_edit_form", data_schema=self._window_schema(draft[CONF_ZONES], cur)
        )

    async def async_step_window_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        wins = draft[CONF_WINDOWS]
        if not wins:
            return await self.async_step_manage_windows()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_WINDOWS] = [w for w in wins if w["id"] != rid]
            return await self.async_step_manage_windows()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=[{"value": w["id"], "label": w["name"]} for w in wins],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="window_remove", data_schema=schema)

    # ---------------- INTERNAL GAINS ----------------
    def _gain_details_schema(
        self,
        zones: list[dict[str, Any]],
        gain_type: str,
        d: dict[str, Any] | None = None,
        show_add_another: bool = False,
    ) -> vol.Schema:
        d = d or {}
        states = d.get("active_states", ["on", "run", "running", "preheating", "heating"])
        states_str = ", ".join(states) if isinstance(states, list) else str(states)
        zone_opts_opt = [{"value": "", "label": "(None)"}] + self._zone_options(zones)
        entity_domains: Any = "sensor" if gain_type == "power_sensor" else ["sensor", "binary_sensor", "switch"]
        fields: dict[Any, Any] = {
            vol.Required("name", default=d.get("name", "")): TextSelector(),
            vol.Required("zone_id", default=d.get("zone_id", zones[0]["id"])): SelectSelector(
                SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
            ),
            _req_entity_key("entity_id", d.get("entity_id")): EntitySelector(
                EntitySelectorConfig(domain=entity_domains)
            ),
            vol.Required("efficiency", default=float(d.get("efficiency", 1.0))): NumberSelector(
                NumberSelectorConfig(min=0.05, max=2.0, step=0.05, mode=NumberSelectorMode.BOX)
            ),
        }
        if gain_type == "state_step":
            default_fw = float(d.get("fixed_watts", 500.0)) if d else 500.0
            fields[vol.Required("fixed_watts", default=default_fw)] = NumberSelector(
                NumberSelectorConfig(min=0.0, max=15000.0, step=50.0, mode=NumberSelectorMode.BOX)
            )
            fields[vol.Optional("active_states", default=states_str)] = TextSelector()

        fields[vol.Required("secondary_bleed")] = section(
            vol.Schema(
                {
                    vol.Optional("secondary_zone_id", default=d.get("secondary_zone_id") or ""): SelectSelector(
                        SelectSelectorConfig(options=zone_opts_opt, mode=SelectSelectorMode.DROPDOWN)
                    ),
                    vol.Required("secondary_fraction", default=float(d.get("secondary_fraction", 0.0))): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                    ),
                }
            ),
            {"collapsed": True},
        )
        if show_add_another:
            fields[vol.Required("add_another", default=False)] = BooleanSelector()
        return vol.Schema(fields)

    def _gain_payload_from_input(
        self,
        gid: str,
        gain_type: str,
        user_input: dict[str, Any],
    ) -> dict[str, Any]:
        flat = _flatten_sections(user_input, ("secondary_bleed",))
        payload = {
            "id": gid,
            "name": flat["name"],
            "zone_id": flat["zone_id"],
            "entity_id": flat["entity_id"],
            "gain_type": gain_type,
            "efficiency": float(flat.get("efficiency", 1.0)),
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

    async def async_step_manage_gains(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_gains",
            menu_options=["gain_add", "gain_edit", "gain_remove", "init"],
        )

    async def async_step_gain_add(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        if not draft[CONF_ZONES]:
            return await self.async_step_init()
        if user_input is not None:
            self._gain_type = str(user_input.get("gain_type", "power_sensor"))
            return await self.async_step_gain_add_details()
        schema = vol.Schema(
            {
                vol.Required("gain_type", default="power_sensor"): SelectSelector(
                    SelectSelectorConfig(
                        options=["power_sensor", "state_step"],
                        mode=SelectSelectorMode.DROPDOWN,
                        translation_key="gain_type",
                    )
                )
            }
        )
        return self.async_show_form(step_id="gain_add", data_schema=schema)

    async def async_step_gain_add_details(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        if not draft[CONF_ZONES]:
            return await self.async_step_init()
        if user_input is not None:
            gid = _unique_id(user_input["name"], {g["id"] for g in draft[CONF_GAINS]})
            draft[CONF_GAINS].append(self._gain_payload_from_input(gid, self._gain_type, user_input))
            return await self.async_step_manage_gains()
        return self.async_show_form(
            step_id="gain_add_details",
            data_schema=self._gain_details_schema(draft[CONF_ZONES], self._gain_type),
        )

    async def async_step_gain_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        gains = draft[CONF_GAINS]
        if not gains:
            return await self.async_step_manage_gains()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_gain_edit_form()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=[{"value": g["id"], "label": g["name"]} for g in gains],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="gain_edit", data_schema=schema)

    async def async_step_gain_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, g in enumerate(draft[CONF_GAINS]) if g["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_gains()
        cur = draft[CONF_GAINS][idx]
        g_type = str(cur.get("gain_type", "power_sensor"))
        if user_input is not None:
            draft[CONF_GAINS][idx] = self._gain_payload_from_input(cur["id"], g_type, user_input)
            return await self.async_step_manage_gains()
        return self.async_show_form(
            step_id="gain_edit_form",
            data_schema=self._gain_details_schema(draft[CONF_ZONES], g_type, cur),
        )

    async def async_step_gain_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        gains = draft[CONF_GAINS]
        if not gains:
            return await self.async_step_manage_gains()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_GAINS] = [g for g in gains if g["id"] != rid]
            return await self.async_step_manage_gains()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=[{"value": g["id"], "label": g["name"]} for g in gains],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="gain_remove", data_schema=schema)

    # ---------------- COUPLINGS ----------------
    def _coupling_schema(
        self,
        zones: list[dict[str, Any]],
        d: dict[str, Any] | None = None,
        show_add_another: bool = False,
    ) -> vol.Schema:
        d = d or {}
        second = zones[1]["id"] if len(zones) > 1 else zones[0]["id"]
        fields: dict[Any, Any] = {
            vol.Required("zone_a", default=d.get("zone_a", zones[0]["id"])): SelectSelector(
                SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
            ),
            vol.Required("zone_b", default=d.get("zone_b", second)): SelectSelector(
                SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
            ),
            vol.Required("conductance_wk", default=float(d.get("conductance_wk", 20.0))): NumberSelector(
                NumberSelectorConfig(min=0.0, max=200.0, step=1.0, mode=NumberSelectorMode.BOX)
            ),
        }
        if show_add_another:
            fields[vol.Required("add_another", default=False)] = BooleanSelector()
        return vol.Schema(fields)

    def _coupling_options(
        self, couplings: list[dict[str, Any]], zones: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        name_map = {z["id"]: z["name"] for z in zones}
        return [
            {
                "value": c["id"],
                "label": f"{name_map.get(c['zone_a'], c['zone_a'])} <-> {name_map.get(c['zone_b'], c['zone_b'])} ({c['conductance_wk']} W/K)",
            }
            for c in couplings
        ]

    async def async_step_manage_couplings(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_couplings",
            menu_options=["coupling_add", "coupling_edit", "coupling_remove", "init"],
        )

    async def async_step_coupling_add(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        if len(draft[CONF_ZONES]) < 2:
            return await self.async_step_init()
        if user_input is not None:
            if user_input["zone_a"] == user_input["zone_b"]:
                return self.async_show_form(
                    step_id="coupling_add",
                    data_schema=self._coupling_schema(draft[CONF_ZONES], user_input),
                    errors={"base": "same_coupling_zones"},
                )
            cid = _unique_id(
                f"{user_input['zone_a']}_{user_input['zone_b']}",
                {c["id"] for c in draft[CONF_COUPLINGS]},
            )
            draft[CONF_COUPLINGS].append(
                {
                    "id": cid,
                    "zone_a": user_input["zone_a"],
                    "zone_b": user_input["zone_b"],
                    "conductance_wk": float(user_input["conductance_wk"]),
                }
            )
            return await self.async_step_manage_couplings()
        return self.async_show_form(
            step_id="coupling_add",
            data_schema=self._coupling_schema(draft[CONF_ZONES]),
        )

    async def async_step_coupling_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        couplings = draft[CONF_COUPLINGS]
        if not couplings:
            return await self.async_step_manage_couplings()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_coupling_edit_form()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=self._coupling_options(couplings, draft[CONF_ZONES]),
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="coupling_edit", data_schema=schema)

    async def async_step_coupling_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, c in enumerate(draft[CONF_COUPLINGS]) if c["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_couplings()
        cur = draft[CONF_COUPLINGS][idx]
        if user_input is not None:
            if user_input["zone_a"] == user_input["zone_b"]:
                return self.async_show_form(
                    step_id="coupling_edit_form",
                    data_schema=self._coupling_schema(draft[CONF_ZONES], user_input),
                    errors={"base": "same_coupling_zones"},
                )
            draft[CONF_COUPLINGS][idx] = {
                "id": cur["id"],
                "zone_a": user_input["zone_a"],
                "zone_b": user_input["zone_b"],
                "conductance_wk": float(user_input["conductance_wk"]),
            }
            return await self.async_step_manage_couplings()
        return self.async_show_form(
            step_id="coupling_edit_form", data_schema=self._coupling_schema(draft[CONF_ZONES], cur)
        )

    async def async_step_coupling_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        couplings = draft[CONF_COUPLINGS]
        if not couplings:
            return await self.async_step_manage_couplings()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_COUPLINGS] = [c for c in couplings if c["id"] != rid]
            return await self.async_step_manage_couplings()
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=self._coupling_options(couplings, draft[CONF_ZONES]),
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="coupling_remove", data_schema=schema)

    # ---------------- SCHEDULE & PV ----------------
    def _schedule_pv_schema(
        self,
        t: dict[str, Any],
        cur_hub: dict[str, Any],
    ) -> vol.Schema:
        return vol.Schema(
            {
                _opt_entity_key(
                    CONF_SCHEDULE_ENTITY, cur_hub.get(CONF_SCHEDULE_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="schedule")),
                vol.Required(
                    "solar_morning_forgiveness_c", default=t["solar_morning_forgiveness_c"]
                ): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("pv_settings"): section(
                    vol.Schema(
                        {
                            _opt_entity_key(
                                CONF_PV_POWER_ENTITY, cur_hub.get(CONF_PV_POWER_ENTITY)
                            ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                            _opt_entity_key(
                                CONF_GRID_EXPORT_ENTITY, cur_hub.get(CONF_GRID_EXPORT_ENTITY)
                            ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                            vol.Optional(
                                CONF_PV_FORECAST_ENTITIES,
                                default=list(cur_hub.get(CONF_PV_FORECAST_ENTITIES) or []),
                            ): EntitySelector(EntitySelectorConfig(domain="sensor", multiple=True)),
                            vol.Required("pv_installed_kwp", default=t["pv_installed_kwp"]): NumberSelector(
                                NumberSelectorConfig(min=0.0, max=50.0, step=0.5, mode=NumberSelectorMode.BOX)
                            ),
                            vol.Required("pv_hp_elec_power_w", default=t["pv_hp_elec_power_w"]): NumberSelector(
                                NumberSelectorConfig(min=500, max=6000, step=100, mode=NumberSelectorMode.BOX)
                            ),
                            vol.Required("pv_baseload_w", default=t["pv_baseload_w"]): NumberSelector(
                                NumberSelectorConfig(min=0, max=3000, step=50, mode=NumberSelectorMode.BOX)
                            ),
                            vol.Required(
                                "pv_self_consumption_bonus", default=t["pv_self_consumption_bonus"]
                            ): NumberSelector(
                                NumberSelectorConfig(min=0.0, max=1.0, step=0.02, mode=NumberSelectorMode.BOX)
                            ),
                        }
                    ),
                    {"collapsed": True},
                ),
            }
        )

    async def async_step_schedule_pv(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        t = TuningConfig.from_dict(draft.get(CONF_TUNING)).to_dict()
        cur_hub = self._merged_hub(draft)

        if user_input is not None:
            flat = _flatten_sections(user_input, ("pv_settings",))
            cur_hub_next = dict(cur_hub)
            cur_hub_next[CONF_SCHEDULE_ENTITY] = flat.get(CONF_SCHEDULE_ENTITY) or None
            cur_hub_next[CONF_PV_POWER_ENTITY] = flat.get(CONF_PV_POWER_ENTITY) or None
            cur_hub_next[CONF_GRID_EXPORT_ENTITY] = flat.get(CONF_GRID_EXPORT_ENTITY) or None
            cur_hub_next[CONF_PV_FORECAST_ENTITIES] = list(flat.get(CONF_PV_FORECAST_ENTITIES) or [])

            for k in (
                "solar_morning_forgiveness_c",
                "pv_installed_kwp",
                "pv_hp_elec_power_w",
                "pv_baseload_w",
                "pv_self_consumption_bonus",
            ):
                if k in flat:
                    t[k] = flat[k]

            draft[CONF_HUB] = cur_hub_next
            draft[CONF_TUNING] = t
            return await self.async_step_init()

        return self.async_show_form(
            step_id="schedule_pv",
            data_schema=self._schedule_pv_schema(t, cur_hub),
        )

    # ---------------- TUNING ----------------
    def _tuning_schema(
        self,
        t: dict[str, Any],
        *,
        has_curve_ctrl: bool,
        has_cooling: bool,
    ) -> vol.Schema:
        fields: dict[Any, Any] = {
            vol.Required("always_on_weight", default=t["always_on_weight"]): NumberSelector(
                NumberSelectorConfig(min=0.0, max=30.0, step=0.5, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("nominal_hp_power_w", default=t["nominal_hp_power_w"]): NumberSelector(
                NumberSelectorConfig(min=2000, max=30000, step=100, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("min_safe_flow_weight", default=t["min_safe_flow_weight"]): NumberSelector(
                NumberSelectorConfig(min=0.0, max=30.0, step=0.5, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("min_safe_flow_mode", default=t["min_safe_flow_mode"]): SelectSelector(
                SelectSelectorConfig(
                    options=MIN_SAFE_FLOW_MODES,
                    mode=SelectSelectorMode.DROPDOWN,
                    translation_key="min_safe_flow_mode",
                )
            ),
            vol.Required("min_active_flow_weight", default=t["min_active_flow_weight"]): NumberSelector(
                NumberSelectorConfig(min=0.0, max=20.0, step=0.5, mode=NumberSelectorMode.BOX)
            ),
            vol.Required("min_dwell_minutes", default=t["min_dwell_minutes"]): NumberSelector(
                NumberSelectorConfig(min=5, max=120, step=5, mode=NumberSelectorMode.BOX)
            ),
        }
        if has_curve_ctrl:
            fields[vol.Required("hp_curve_control")] = section(
                vol.Schema(
                    {
                        vol.Required(
                            "hp_modulation_type",
                            default=t.get("hp_modulation_type", HP_MODULATION_FIXED),
                        ): SelectSelector(
                            SelectSelectorConfig(
                                options=HP_MODULATION_MODES,
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key="hp_modulation_type",
                            )
                        ),
                        vol.Required(
                            "hp_target_temp_ref",
                            default=t.get("hp_target_temp_ref", HP_TARGET_REF_RETURN),
                        ): SelectSelector(
                            SelectSelectorConfig(
                                options=HP_TARGET_REF_MODES,
                                mode=SelectSelectorMode.DROPDOWN,
                                translation_key="hp_target_temp_ref",
                            )
                        ),
                        vol.Required(
                            "hp_max_writes_per_day", default=t["hp_max_writes_per_day"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=0, max=48, step=1, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "hp_write_cooldown_hours", default=t["hp_write_cooldown_hours"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=0.0, max=12.0, step=0.5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "hp_suppress_offset_k", default=t["hp_suppress_offset_k"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=-5.0, max=0.0, step=0.5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "hp_boost_offset_k", default=t["hp_boost_offset_k"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=0.0, max=5.0, step=0.5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "hp_water_temp_margin_k", default=t["hp_water_temp_margin_k"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=-3.0, max=3.0, step=0.1, mode=NumberSelectorMode.BOX)
                        ),
                    }
                ),
                {"collapsed": True},
            )
            fields[vol.Required("cycle_trim")] = section(
                vol.Schema(
                    {
                        vol.Required(
                            "cycle_trim_enabled", default=bool(t["cycle_trim_enabled"])
                        ): BooleanSelector(),
                        vol.Required(
                            "cycle_fatigue_half_life_minutes",
                            default=t["cycle_fatigue_half_life_minutes"],
                        ): NumberSelector(
                            NumberSelectorConfig(min=15, max=180, step=5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "cycle_soft_trim_minutes", default=t["cycle_soft_trim_minutes"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=20, max=150, step=5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "cycle_soft_trim_offset_k", default=t["cycle_soft_trim_offset_k"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=-4.0, max=-0.5, step=0.5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "cycle_hard_trim_minutes", default=t["cycle_hard_trim_minutes"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=30, max=180, step=5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "cycle_hard_trim_offset_k", default=t["cycle_hard_trim_offset_k"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=-5.0, max=-0.5, step=0.5, mode=NumberSelectorMode.BOX)
                        ),
                        vol.Required(
                            "cycle_trim_hold_minutes", default=t["cycle_trim_hold_minutes"]
                        ): NumberSelector(
                            NumberSelectorConfig(min=15, max=180, step=5, mode=NumberSelectorMode.BOX)
                        ),
                    }
                ),
                {"collapsed": True},
            )
        fields[vol.Required("post_dhw")] = section(
            vol.Schema(
                {
                    vol.Required(
                        "post_dhw_bonus_enabled", default=bool(t["post_dhw_bonus_enabled"])
                    ): BooleanSelector(),
                    vol.Required(
                        "post_dhw_delay_minutes", default=t["post_dhw_delay_minutes"]
                    ): NumberSelector(
                        NumberSelectorConfig(min=0, max=30, step=1, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required(
                        "post_dhw_window_end_minutes", default=t["post_dhw_window_end_minutes"]
                    ): NumberSelector(
                        NumberSelectorConfig(min=15, max=90, step=5, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required(
                        "post_dhw_bonus", default=t["post_dhw_bonus"]
                    ): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=0.25, step=0.01, mode=NumberSelectorMode.BOX)
                    ),
                }
            ),
            {"collapsed": True},
        )
        if has_cooling:
            fields[vol.Required("cooling_safety")] = section(
                vol.Schema(
                    {
                        vol.Required("dew_point_guard_enabled", default=bool(t["dew_point_guard_enabled"])): BooleanSelector(),
                        vol.Required("dew_point_margin_c", default=t["dew_point_margin_c"]): NumberSelector(
                            NumberSelectorConfig(min=0.5, max=5.0, step=0.1, mode=NumberSelectorMode.BOX)
                        ),
                    }
                ),
                {"collapsed": True},
            )
        fields[vol.Required("expert_weights")] = section(
            vol.Schema(
                {
                    vol.Required("cold_keep_open_bonus", default=t["cold_keep_open_bonus"]): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=2.0, step=0.02, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required("min_flow_penalty", default=t["min_flow_penalty"]): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=2.0, step=0.01, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required("switch_penalty", default=t["switch_penalty"]): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=0.5, step=0.005, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required("mid_cycle_close_penalty", default=t["mid_cycle_close_penalty"]): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required("mid_cycle_open_penalty", default=t["mid_cycle_open_penalty"]): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                    ),
                    vol.Required("envelope_radiant_coeff", default=t["envelope_radiant_coeff"]): NumberSelector(
                        NumberSelectorConfig(min=0.0, max=2.0, step=0.1, mode=NumberSelectorMode.BOX)
                    ),
                }
            ),
            {"collapsed": True},
        )
        return vol.Schema(fields)

    async def async_step_tuning(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        t = TuningConfig.from_dict(draft.get(CONF_TUNING)).to_dict()
        merged_hub = self._merged_hub(draft)
        has_curve_ctrl = bool(merged_hub.get(CONF_HP_OFFSET_ENTITY))
        has_cooling = bool(merged_hub.get(CONF_COOLING_ACTIVE_ENTITY)) or any(
            z.get("humidity_entity") for z in draft[CONF_ZONES]
        )

        if user_input is not None:
            flat = _flatten_sections(
                user_input,
                ("hp_curve_control", "cycle_trim", "post_dhw", "cooling_safety", "expert_weights"),
            )
            t.update(flat)
            if float(t["post_dhw_delay_minutes"]) >= float(t["post_dhw_window_end_minutes"]):
                return self.async_show_form(
                    step_id="tuning",
                    data_schema=self._tuning_schema(
                        t,
                        has_curve_ctrl=has_curve_ctrl,
                        has_cooling=has_cooling,
                    ),
                    errors={"base": "invalid_dhw_window"},
                )
            if (
                int(t["cycle_soft_trim_minutes"]) > int(t["cycle_hard_trim_minutes"])
                or float(t["cycle_hard_trim_offset_k"]) > float(t["cycle_soft_trim_offset_k"])
            ):
                return self.async_show_form(
                    step_id="tuning",
                    data_schema=self._tuning_schema(
                        t,
                        has_curve_ctrl=has_curve_ctrl,
                        has_cooling=has_cooling,
                    ),
                    errors={"base": "invalid_cycle_trim"},
                )
            draft[CONF_TUNING] = t
            return await self.async_step_init()

        return self.async_show_form(
            step_id="tuning",
            data_schema=self._tuning_schema(
                t,
                has_curve_ctrl=has_curve_ctrl,
                has_cooling=has_cooling,
            ),
        )
