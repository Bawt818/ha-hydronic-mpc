"""UI Config Flow and Options Flow for Hydronic Coupled MPC (HA 2026 compatible)."""
from __future__ import annotations

import copy
import re
from typing import Any

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, OptionsFlow
from homeassistant.core import callback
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
    CONF_HP_STATUS_ENTITY,
    CONF_HP_TARGET_TEMP_ENTITY,
    CONF_HUB,
    CONF_HUB_NAME,
    CONF_LUXTRONIK_CORRECTION_ENTITY,
    CONF_OUTDOOR_TEMP_ENTITY,
    CONF_PV_FORECAST_ENTITIES,
    CONF_PV_POWER_ENTITY,
    CONF_SOLAR_IRRADIANCE_ENTITY,
    CONF_TUNING,
    CONF_WEATHER_ENTITY,
    CONF_WINDOWS,
    CONF_ZONES,
    DEFAULT_ALWAYS_ON_WEIGHT,
    DEFAULT_HUB_NAME,
    DEFAULT_NOMINAL_HP_POWER_W,
    DOMAIN,
    FLOOR_TYPES,
    LEGACY_PRESET_AREA_M2,
    compute_zone_thermal_params,
)
from .engine.models import TuningConfig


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


def _zone_form_schema(defaults: dict[str, Any] | None = None, show_add_another: bool = False) -> vol.Schema:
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
        _opt_entity_key("humidity_entity", d.get("humidity_entity")): EntitySelector(
            EntitySelectorConfig(domain="sensor")
        ),
        vol.Required("valve_entities", default=d.get("valve_entities", [])): EntitySelector(
            EntitySelectorConfig(domain="switch", multiple=True)
        ),
        vol.Required("normally_closed", default=d.get("normally_closed", True)): BooleanSelector(),
        vol.Required(
            "hydraulic_weight", default=float(d.get("hydraulic_weight", 2.0))
        ): NumberSelector(NumberSelectorConfig(min=0.1, max=20.0, step=0.1, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "pass_through_weight", default=float(d.get("pass_through_weight", 0.0))
        ): NumberSelector(NumberSelectorConfig(min=0.0, max=5.0, step=0.05, mode=NumberSelectorMode.BOX)),
        vol.Required("floor_area_m2", default=default_area): NumberSelector(
            NumberSelectorConfig(min=3, max=300, step=1, mode=NumberSelectorMode.BOX)
        ),
        vol.Required("floor_type", default=d.get("floor_type", "hardwood")): SelectSelector(
            SelectSelectorConfig(
                options=FLOOR_TYPES,
                mode=SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Required(
            "covered_floor_pct", default=float(d.get("covered_floor_pct", 0.0))
        ): NumberSelector(NumberSelectorConfig(min=0, max=90, step=1, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "envelope_loss_factor", default=float(d.get("envelope_loss_factor", 1.0))
        ): NumberSelector(NumberSelectorConfig(min=0.5, max=2.5, step=0.05, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "target_heat_c", default=float(d.get("target_heat_c", 21.5))
        ): NumberSelector(NumberSelectorConfig(min=15.0, max=26.0, step=0.1, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "target_cool_c", default=float(d.get("target_cool_c", 23.5))
        ): NumberSelector(NumberSelectorConfig(min=20.0, max=28.0, step=0.1, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "cooling_priority_offset_c", default=float(d.get("cooling_priority_offset_c", 0.0))
        ): NumberSelector(NumberSelectorConfig(min=-2.0, max=2.0, step=0.1, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "night_setback_c", default=float(d.get("night_setback_c", 0.0))
        ): NumberSelector(NumberSelectorConfig(min=0.0, max=3.0, step=0.1, mode=NumberSelectorMode.BOX)),
        vol.Required(
            "pv_precharge_max_c", default=float(d.get("pv_precharge_max_c", 0.35))
        ): NumberSelector(NumberSelectorConfig(min=0.0, max=1.5, step=0.05, mode=NumberSelectorMode.BOX)),
    }
    if show_add_another:
        fields[vol.Required("add_another", default=False)] = BooleanSelector()
    return vol.Schema(fields)


def _zone_payload_from_input(zone_id: str, user_input: dict[str, Any], existing: dict[str, Any] | None = None) -> dict[str, Any]:
    floor_area = float(user_input["floor_area_m2"])
    floor_type = str(user_input.get("floor_type", "hardwood"))
    covered_pct = float(user_input.get("covered_floor_pct", 0.0))
    env_factor = float(user_input.get("envelope_loss_factor", 1.0))
    thermal = compute_zone_thermal_params(
        floor_area, floor_type, covered_pct, envelope_loss_factor=env_factor
    )
    base = dict(existing or {})
    base.update(
        {
            "id": zone_id,
            "name": user_input["name"],
            "temp_entity": user_input["temp_entity"],
            "humidity_entity": user_input.get("humidity_entity") or None,
            "valve_entities": list(user_input.get("valve_entities", [])),
            "normally_closed": bool(user_input.get("normally_closed", True)),
            "hydraulic_weight": float(user_input["hydraulic_weight"]),
            "pass_through_weight": float(user_input.get("pass_through_weight", 0.0)),
            "floor_area_m2": floor_area,
            "floor_type": floor_type,
            "covered_floor_pct": covered_pct,
            "envelope_loss_factor": env_factor,
            "c_slab_mj_k": thermal["c_slab_mj_k"],
            "c_air_mj_k": thermal["c_air_mj_k"],
            "g_sa_wk": thermal["g_sa_wk"],
            "u_out_wk": thermal["u_out_wk"],
            "operative_alpha": thermal["operative_alpha"],
            "target_heat_c": float(user_input["target_heat_c"]),
            "target_cool_c": float(user_input["target_cool_c"]),
            "cooling_priority_offset_c": float(user_input.get("cooling_priority_offset_c", 0.0)),
            "night_setback_c": float(user_input.get("night_setback_c", 0.0)),
            "pv_precharge_max_c": float(user_input.get("pv_precharge_max_c", 0.35)),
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
            self._hub_data = dict(user_input)
            return await self.async_step_add_zone()

        schema = vol.Schema(
            {
                vol.Required(CONF_HUB_NAME, default=DEFAULT_HUB_NAME): TextSelector(),
                vol.Required(CONF_COMPRESSOR_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="binary_sensor")
                ),
                vol.Required(CONF_HP_STATUS_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_HP_HEAT_OUTPUT_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_FLOW_IN_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_FLOW_OUT_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Required(CONF_OUTDOOR_TEMP_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_LUXTRONIK_CORRECTION_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="number")
                ),
                vol.Optional(CONF_BRINE_IN_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_HP_TARGET_TEMP_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Optional(CONF_COOLING_ACTIVE_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain=["binary_sensor", "sensor"])
                ),
                vol.Optional(CONF_WEATHER_ENTITY): EntitySelector(
                    EntitySelectorConfig(domain="weather")
                ),
                _opt_entity_key(CONF_CLOUD_COVERAGE_ENTITY, None): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                _opt_entity_key(CONF_SOLAR_IRRADIANCE_ENTITY, None): EntitySelector(
                    EntitySelectorConfig(domain="sensor")
                ),
                vol.Required("always_on_weight", default=DEFAULT_ALWAYS_ON_WEIGHT): NumberSelector(
                    NumberSelectorConfig(min=0.5, max=30.0, step=0.5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("nominal_hp_power_w", default=DEFAULT_NOMINAL_HP_POWER_W): NumberSelector(
                    NumberSelectorConfig(min=2000.0, max=30000.0, step=100.0, mode=NumberSelectorMode.BOX)
                ),
            }
        )
        return self.async_show_form(step_id="user", data_schema=schema)

    async def async_step_add_zone(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            existing_ids = {z["id"] for z in self._zones}
            zid = _unique_id(user_input["name"], existing_ids)
            self._zones.append(_zone_payload_from_input(zid, user_input))
            if user_input.get("add_another"):
                return await self.async_step_add_zone()

            data = dict(self._hub_data)
            data[CONF_ZONES] = self._zones
            data[CONF_WINDOWS] = []
            data[CONF_GAINS] = []
            data[CONF_COUPLINGS] = []
            data[CONF_TUNING] = TuningConfig(
                always_on_weight=float(self._hub_data.get("always_on_weight", DEFAULT_ALWAYS_ON_WEIGHT)),
                nominal_hp_power_w=float(self._hub_data.get("nominal_hp_power_w", DEFAULT_NOMINAL_HP_POWER_W)),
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
    """Options flow for managing zones, windows, gains, couplings, and tuning."""

    def _opts(self) -> dict[str, Any]:
        merged = {
            CONF_HUB: copy.deepcopy(self.config_entry.options.get(CONF_HUB, {})),
            CONF_ZONES: copy.deepcopy(
                self.config_entry.options.get(CONF_ZONES, self.config_entry.data.get(CONF_ZONES, []))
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
        return merged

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
            ],
        )

    # ---------------- HUB & WEATHER ----------------
    async def async_step_hub_settings(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        cur = dict(self.config_entry.data)
        if isinstance(opts.get(CONF_HUB), dict):
            cur.update(opts[CONF_HUB])

        optional_entity_keys = (
            CONF_HP_HEAT_OUTPUT_ENTITY,
            CONF_FLOW_IN_ENTITY,
            CONF_FLOW_OUT_ENTITY,
            CONF_LUXTRONIK_CORRECTION_ENTITY,
            CONF_BRINE_IN_ENTITY,
            CONF_HP_TARGET_TEMP_ENTITY,
            CONF_COOLING_ACTIVE_ENTITY,
            CONF_WEATHER_ENTITY,
            CONF_CLOUD_COVERAGE_ENTITY,
            CONF_SOLAR_IRRADIANCE_ENTITY,
            CONF_PV_POWER_ENTITY,
            CONF_GRID_EXPORT_ENTITY,
        )
        if user_input is not None:
            cleaned = dict(user_input)
            for k in optional_entity_keys:
                if not cleaned.get(k):
                    cleaned[k] = None
            cleaned[CONF_PV_FORECAST_ENTITIES] = list(
                cleaned.get(CONF_PV_FORECAST_ENTITIES) or []
            )
            opts[CONF_HUB] = cleaned
            return self.async_create_entry(title="", data=opts)

        schema = vol.Schema(
            {
                vol.Required(
                    CONF_HUB_NAME, default=cur.get(CONF_HUB_NAME, DEFAULT_HUB_NAME)
                ): TextSelector(),
                _req_entity_key(
                    CONF_COMPRESSOR_ENTITY, cur.get(CONF_COMPRESSOR_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="binary_sensor")),
                _req_entity_key(
                    CONF_HP_STATUS_ENTITY, cur.get(CONF_HP_STATUS_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_HP_HEAT_OUTPUT_ENTITY, cur.get(CONF_HP_HEAT_OUTPUT_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_FLOW_IN_ENTITY, cur.get(CONF_FLOW_IN_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_FLOW_OUT_ENTITY, cur.get(CONF_FLOW_OUT_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _req_entity_key(
                    CONF_OUTDOOR_TEMP_ENTITY, cur.get(CONF_OUTDOOR_TEMP_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_LUXTRONIK_CORRECTION_ENTITY, cur.get(CONF_LUXTRONIK_CORRECTION_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="number")),
                _opt_entity_key(
                    CONF_BRINE_IN_ENTITY, cur.get(CONF_BRINE_IN_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_HP_TARGET_TEMP_ENTITY, cur.get(CONF_HP_TARGET_TEMP_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_COOLING_ACTIVE_ENTITY, cur.get(CONF_COOLING_ACTIVE_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain=["binary_sensor", "sensor"])),
                _opt_entity_key(
                    CONF_WEATHER_ENTITY, cur.get(CONF_WEATHER_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="weather")),
                _opt_entity_key(
                    CONF_CLOUD_COVERAGE_ENTITY, cur.get(CONF_CLOUD_COVERAGE_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_SOLAR_IRRADIANCE_ENTITY, cur.get(CONF_SOLAR_IRRADIANCE_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_PV_POWER_ENTITY, cur.get(CONF_PV_POWER_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                _opt_entity_key(
                    CONF_GRID_EXPORT_ENTITY, cur.get(CONF_GRID_EXPORT_ENTITY)
                ): EntitySelector(EntitySelectorConfig(domain="sensor")),
                vol.Optional(
                    CONF_PV_FORECAST_ENTITIES,
                    default=list(cur.get(CONF_PV_FORECAST_ENTITIES) or []),
                ): EntitySelector(EntitySelectorConfig(domain="sensor", multiple=True)),
            }
        )
        return self.async_show_form(step_id="hub_settings", data_schema=schema)

    # ---------------- ZONES ----------------
    async def async_step_manage_zones(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_zones",
            menu_options=["zone_add", "zone_edit", "zone_remove", "init"],
        )

    async def async_step_zone_add(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            opts = self._opts()
            zid = _unique_id(user_input["name"], {z["id"] for z in opts[CONF_ZONES]})
            opts[CONF_ZONES].append(_zone_payload_from_input(zid, user_input))
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(step_id="zone_add", data_schema=_zone_form_schema())

    async def async_step_zone_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        zones = opts[CONF_ZONES]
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
        opts = self._opts()
        idx = next((i for i, z in enumerate(opts[CONF_ZONES]) if z["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_zones()
        cur = opts[CONF_ZONES][idx]
        if user_input is not None:
            opts[CONF_ZONES][idx] = _zone_payload_from_input(cur["id"], user_input, existing=cur)
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(step_id="zone_edit_form", data_schema=_zone_form_schema(cur))

    async def async_step_zone_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        zones = opts[CONF_ZONES]
        if not zones:
            return await self.async_step_manage_zones()
        if user_input is not None:
            rid = user_input["target_id"]
            opts[CONF_ZONES] = [z for z in zones if z["id"] != rid]
            opts[CONF_WINDOWS] = [w for w in opts[CONF_WINDOWS] if w["zone_id"] != rid]
            opts[CONF_GAINS] = [g for g in opts[CONF_GAINS] if g["zone_id"] != rid]
            opts[CONF_COUPLINGS] = [
                c for c in opts[CONF_COUPLINGS] if c["zone_a"] != rid and c["zone_b"] != rid
            ]
            if self.hass is not None:
                dev_reg = dr.async_get(self.hass)
                device = dev_reg.async_get_device(
                    identifiers={(DOMAIN, f"{self.config_entry.entry_id}_{rid}")}
                )
                if device is not None:
                    dev_reg.async_remove_device(device.id)
            return self.async_create_entry(title="", data=opts)
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                )
            }
        )
        return self.async_show_form(step_id="zone_remove", data_schema=schema)

    # ---------------- WINDOWS ----------------
    def _window_schema(self, zones: list[dict[str, Any]], d: dict[str, Any] | None = None) -> vol.Schema:
        d = d or {}
        return vol.Schema(
            {
                vol.Required("name", default=d.get("name", "")): TextSelector(),
                vol.Required("zone_id", default=d.get("zone_id", zones[0]["id"])): SelectSelector(
                    SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                ),
                vol.Required("height_cm", default=float(d.get("height_cm", 120.0))): NumberSelector(
                    NumberSelectorConfig(min=10, max=400, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("width_cm", default=float(d.get("width_cm", 100.0))): NumberSelector(
                    NumberSelectorConfig(min=10, max=500, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("azimuth_deg", default=float(d.get("azimuth_deg", 205.0))): NumberSelector(
                    NumberSelectorConfig(min=0, max=360, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("tilt_deg", default=float(d.get("tilt_deg", 90.0))): NumberSelector(
                    NumberSelectorConfig(min=0, max=90, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("shgc", default=float(d.get("shgc", 0.50))): NumberSelector(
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
                _opt_entity_key("shutter_entity", d.get("shutter_entity")): EntitySelector(
                    EntitySelectorConfig(domain="cover")
                ),
                vol.Required("shutter_attenuation", default=float(d.get("shutter_attenuation", 0.88))): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=1.0, step=0.02, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("daytime_expected_closure", default=float(d.get("daytime_expected_closure", 0.0))): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
            }
        )

    async def async_step_manage_windows(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_windows",
            menu_options=["window_add", "window_edit", "window_remove", "init"],
        )

    async def async_step_window_add(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        if not opts[CONF_ZONES]:
            return await self.async_step_init()
        if user_input is not None:
            wid = _unique_id(user_input["name"], {w["id"] for w in opts[CONF_WINDOWS]})
            payload = dict(user_input)
            payload["id"] = wid
            payload["shutter_entity"] = payload.get("shutter_entity") or None
            opts[CONF_WINDOWS].append(payload)
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(step_id="window_add", data_schema=self._window_schema(opts[CONF_ZONES]))

    async def async_step_window_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        wins = opts[CONF_WINDOWS]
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
        opts = self._opts()
        idx = next((i for i, w in enumerate(opts[CONF_WINDOWS]) if w["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_windows()
        cur = opts[CONF_WINDOWS][idx]
        if user_input is not None:
            payload = dict(user_input)
            payload["id"] = cur["id"]
            payload["shutter_entity"] = payload.get("shutter_entity") or None
            opts[CONF_WINDOWS][idx] = payload
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(
            step_id="window_edit_form", data_schema=self._window_schema(opts[CONF_ZONES], cur)
        )

    async def async_step_window_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        wins = opts[CONF_WINDOWS]
        if not wins:
            return await self.async_step_manage_windows()
        if user_input is not None:
            rid = user_input["target_id"]
            opts[CONF_WINDOWS] = [w for w in wins if w["id"] != rid]
            return self.async_create_entry(title="", data=opts)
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
    def _gain_schema(self, zones: list[dict[str, Any]], d: dict[str, Any] | None = None) -> vol.Schema:
        d = d or {}
        states = d.get("active_states", ["on", "run", "running", "preheating", "heating"])
        states_str = ", ".join(states) if isinstance(states, list) else str(states)
        zone_opts_opt = [{"value": "", "label": "(None)"}] + self._zone_options(zones)
        return vol.Schema(
            {
                vol.Required("name", default=d.get("name", "")): TextSelector(),
                vol.Required("zone_id", default=d.get("zone_id", zones[0]["id"])): SelectSelector(
                    SelectSelectorConfig(options=self._zone_options(zones), mode=SelectSelectorMode.DROPDOWN)
                ),
                _req_entity_key("entity_id", d.get("entity_id")): EntitySelector(
                    EntitySelectorConfig(domain=["sensor", "binary_sensor", "switch"])
                ),
                vol.Required("gain_type", default=d.get("gain_type", "power_sensor")): SelectSelector(
                    SelectSelectorConfig(
                        options=["power_sensor", "state_step"],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Required("efficiency", default=float(d.get("efficiency", 1.0))): NumberSelector(
                    NumberSelectorConfig(min=0.05, max=2.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("fixed_watts", default=float(d.get("fixed_watts", 0.0))): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=15000.0, step=50.0, mode=NumberSelectorMode.BOX)
                ),
                vol.Optional("active_states", default=states_str): TextSelector(),
                vol.Optional("secondary_zone_id", default=d.get("secondary_zone_id") or ""): SelectSelector(
                    SelectSelectorConfig(options=zone_opts_opt, mode=SelectSelectorMode.DROPDOWN)
                ),
                vol.Required("secondary_fraction", default=float(d.get("secondary_fraction", 0.0))): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
            }
        )

    async def async_step_manage_gains(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_gains",
            menu_options=["gain_add", "gain_edit", "gain_remove", "init"],
        )

    async def async_step_gain_add(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        if not opts[CONF_ZONES]:
            return await self.async_step_init()
        if user_input is not None:
            gid = _unique_id(user_input["name"], {g["id"] for g in opts[CONF_GAINS]})
            payload = dict(user_input)
            payload["id"] = gid
            payload["secondary_zone_id"] = payload.get("secondary_zone_id") or None
            payload["active_states"] = [
                s.strip() for s in str(payload.get("active_states", "")).split(",") if s.strip()
            ]
            opts[CONF_GAINS].append(payload)
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(step_id="gain_add", data_schema=self._gain_schema(opts[CONF_ZONES]))

    async def async_step_gain_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        gains = opts[CONF_GAINS]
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
        opts = self._opts()
        idx = next((i for i, g in enumerate(opts[CONF_GAINS]) if g["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_gains()
        cur = opts[CONF_GAINS][idx]
        if user_input is not None:
            payload = dict(user_input)
            payload["id"] = cur["id"]
            payload["secondary_zone_id"] = payload.get("secondary_zone_id") or None
            payload["active_states"] = [
                s.strip() for s in str(payload.get("active_states", "")).split(",") if s.strip()
            ]
            opts[CONF_GAINS][idx] = payload
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(
            step_id="gain_edit_form", data_schema=self._gain_schema(opts[CONF_ZONES], cur)
        )

    async def async_step_gain_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        gains = opts[CONF_GAINS]
        if not gains:
            return await self.async_step_manage_gains()
        if user_input is not None:
            rid = user_input["target_id"]
            opts[CONF_GAINS] = [g for g in gains if g["id"] != rid]
            return self.async_create_entry(title="", data=opts)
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
    def _coupling_schema(self, zones: list[dict[str, Any]], d: dict[str, Any] | None = None) -> vol.Schema:
        d = d or {}
        second = zones[1]["id"] if len(zones) > 1 else zones[0]["id"]
        return vol.Schema(
            {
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
        )

    async def async_step_manage_couplings(self, user_input: dict[str, Any] | None = None) -> Any:
        return self.async_show_menu(
            step_id="manage_couplings",
            menu_options=["coupling_add", "coupling_remove", "init"],
        )

    async def async_step_coupling_add(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        if len(opts[CONF_ZONES]) < 2:
            return await self.async_step_init()
        if user_input is not None:
            cid = _unique_id(
                f"{user_input['zone_a']}_{user_input['zone_b']}",
                {c["id"] for c in opts[CONF_COUPLINGS]},
            )
            payload = dict(user_input)
            payload["id"] = cid
            opts[CONF_COUPLINGS].append(payload)
            return self.async_create_entry(title="", data=opts)
        return self.async_show_form(
            step_id="coupling_add", data_schema=self._coupling_schema(opts[CONF_ZONES])
        )

    async def async_step_coupling_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        couplings = opts[CONF_COUPLINGS]
        if not couplings:
            return await self.async_step_manage_couplings()
        if user_input is not None:
            rid = user_input["target_id"]
            opts[CONF_COUPLINGS] = [c for c in couplings if c["id"] != rid]
            return self.async_create_entry(title="", data=opts)
        schema = vol.Schema(
            {
                vol.Required("target_id"): SelectSelector(
                    SelectSelectorConfig(
                        options=[
                            {
                                "value": c["id"],
                                "label": f"{c['zone_a']} <-> {c['zone_b']} ({c['conductance_wk']} W/K)",
                            }
                            for c in couplings
                        ],
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                )
            }
        )
        return self.async_show_form(step_id="coupling_remove", data_schema=schema)

    # ---------------- SCHEDULE & PV ----------------
    async def async_step_schedule_pv(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        t = TuningConfig.from_dict(opts.get(CONF_TUNING)).to_dict()
        if user_input is not None:
            t.update(user_input)
            opts[CONF_TUNING] = t
            return self.async_create_entry(title="", data=opts)

        schema = vol.Schema(
            {
                vol.Required("evening_start_hour", default=t["evening_start_hour"]): NumberSelector(
                    NumberSelectorConfig(min=12.0, max=23.0, step=0.25, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("night_start_hour", default=t["night_start_hour"]): NumberSelector(
                    NumberSelectorConfig(min=20.0, max=24.0, step=0.25, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("morning_end_hour", default=t["morning_end_hour"]): NumberSelector(
                    NumberSelectorConfig(min=5.0, max=12.0, step=0.25, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "solar_morning_forgiveness_c", default=t["solar_morning_forgiveness_c"]
                ): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=1.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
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
        )
        return self.async_show_form(step_id="schedule_pv", data_schema=schema)

    # ---------------- TUNING ----------------
    async def async_step_tuning(self, user_input: dict[str, Any] | None = None) -> Any:
        opts = self._opts()
        t = TuningConfig.from_dict(opts.get(CONF_TUNING)).to_dict()
        if user_input is not None:
            t.update(user_input)
            opts[CONF_TUNING] = t
            return self.async_create_entry(title="", data=opts)

        schema = vol.Schema(
            {
                vol.Required("always_on_weight", default=t["always_on_weight"]): NumberSelector(
                    NumberSelectorConfig(min=0.5, max=30.0, step=0.5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("nominal_hp_power_w", default=t["nominal_hp_power_w"]): NumberSelector(
                    NumberSelectorConfig(min=2000, max=30000, step=100, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("cold_keep_open_bonus", default=t["cold_keep_open_bonus"]): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=2.0, step=0.02, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("min_active_flow_weight", default=t["min_active_flow_weight"]): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=20.0, step=0.5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("min_flow_penalty", default=t["min_flow_penalty"]): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=2.0, step=0.05, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("min_dwell_minutes", default=t["min_dwell_minutes"]): NumberSelector(
                    NumberSelectorConfig(min=5, max=120, step=5, mode=NumberSelectorMode.BOX)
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
                vol.Required("dew_point_guard_enabled", default=bool(t["dew_point_guard_enabled"])): BooleanSelector(),
                vol.Required("dew_point_margin_c", default=t["dew_point_margin_c"]): NumberSelector(
                    NumberSelectorConfig(min=0.5, max=5.0, step=0.1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("max_luxtronik_writes_per_day", default=t["max_luxtronik_writes_per_day"]): NumberSelector(
                    NumberSelectorConfig(min=0, max=24, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required("luxtronik_cooldown_hours", default=t["luxtronik_cooldown_hours"]): NumberSelector(
                    NumberSelectorConfig(min=0.5, max=12.0, step=0.5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "luxtronik_suppress_offset_k", default=t["luxtronik_suppress_offset_k"]
                ): NumberSelector(
                    NumberSelectorConfig(min=-3.0, max=0.0, step=0.1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "luxtronik_boost_offset_k", default=t["luxtronik_boost_offset_k"]
                ): NumberSelector(
                    NumberSelectorConfig(min=0.0, max=3.0, step=0.1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "brine_cycle_trim_enabled", default=bool(t["brine_cycle_trim_enabled"])
                ): BooleanSelector(),
                vol.Required(
                    "brine_trim_min_minutes", default=t["brine_trim_min_minutes"]
                ): NumberSelector(
                    NumberSelectorConfig(min=30, max=180, step=5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "brine_trim_drop_k", default=t["brine_trim_drop_k"]
                ): NumberSelector(
                    NumberSelectorConfig(min=0.5, max=6.0, step=0.1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "brine_trim_max_offset_k", default=t["brine_trim_max_offset_k"]
                ): NumberSelector(
                    NumberSelectorConfig(min=-3.0, max=-0.5, step=0.5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    "brine_trim_hold_minutes", default=t["brine_trim_hold_minutes"]
                ): NumberSelector(
                    NumberSelectorConfig(min=15, max=180, step=5, mode=NumberSelectorMode.BOX)
                ),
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
        )
        return self.async_show_form(step_id="tuning", data_schema=schema)
