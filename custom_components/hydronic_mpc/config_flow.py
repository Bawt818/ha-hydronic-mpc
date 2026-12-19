"""UI Config Flow and Options Flow for Hydronic Coupled MPC (HA 2026 compatible)."""
from __future__ import annotations

import copy
from functools import partial
from typing import Any, Awaitable, Callable

import voluptuous as vol

from homeassistant.config_entries import ConfigEntry, ConfigFlow, OptionsFlow
from homeassistant.core import callback
from homeassistant.helpers import device_registry as dr

from .calibration import (
    async_apply_calibration,
    async_revert_calibration,
    async_run_calibration,
    build_system_config_from_dict,
    format_calibration_summary_markdown,
)
from .config_schemas import (
    HUB_ENTITY_SECTION_KEYS,
    HUB_INITIAL_SECTION_KEYS,
    SCHEDULE_PV_TUNING_KEYS,
    TUNING_SECTION_KEYS,
    calibration_revert_schema,
    calibration_review_schema,
    calibration_settings_schema,
    coupling_options,
    coupling_schema,
    flatten_sections,
    gain_details_schema,
    gain_payload_from_input,
    gain_type_schema,
    heat_source_select_schema,
    hub_form_schema,
    named_item_options,
    pass_through_add_schema,
    pass_through_edit_schema,
    pass_through_link_options,
    pass_through_source_options,
    schedule_pv_schema,
    target_picker_schema,
    tuning_schema,
    uncontrolled_zone_payload,
    uncontrolled_zone_schema,
    unique_id,
    validate_hub_input,
    validate_tuning_input,
    visible_optional_hub_keys,
    window_payload_from_input,
    window_schema,
    zone_form_schema,
    zone_payload_from_input,
)
from .const import (
    CONF_COOLING_ACTIVE_ENTITY,
    CONF_COUPLINGS,
    CONF_GAINS,
    CONF_GRID_EXPORT_ENTITY,
    CONF_HEAT_SOURCE_TYPE,
    CONF_HP_OFFSET_ENTITY,
    CONF_HP_TARGET_WRITE_ENTITY,
    CONF_HUB,
    CONF_HUB_NAME,
    CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY,
    CONF_PRICE_ENTITY,
    CONF_PV_FORECAST_ENTITIES,
    CONF_PV_POWER_ENTITY,
    CONF_SCHEDULE_ENTITY,
    CONF_TUNING,
    CONF_UNCONTROLLED_ZONES,
    CONF_WINDOWS,
    CONF_ZONES,
    DEFAULT_ALWAYS_ON_WEIGHT,
    DEFAULT_HEAT_SOURCE_TYPE,
    DEFAULT_HUB_NAME,
    DEFAULT_MIN_SAFE_FLOW,
    DEFAULT_NOMINAL_HP_POWER_W,
    DOMAIN,
)
from .engine.calibration import CalibrationOptions
from .engine.heat_source import get_heat_source_profile, normalize_heat_source_type
from .engine.models import TuningConfig

# Re-export for backwards compatibility with existing callers/tests
_zone_payload_from_input = zone_payload_from_input

_NON_HUB_DATA_KEYS: frozenset[str] = frozenset(
    {
        CONF_ZONES,
        CONF_UNCONTROLLED_ZONES,
        CONF_WINDOWS,
        CONF_GAINS,
        CONF_COUPLINGS,
        CONF_TUNING,
        "always_on_weight",
        "nominal_hp_power_w",
        "min_safe_flow_weight",
        "min_safe_flow_mode",
    }
)


def _hub_step_id_for_config(heat_source_type: str) -> str:
    family = get_heat_source_profile(heat_source_type).family
    if family == "boiler":
        return "hub_boiler"
    if family == "shared":
        return "hub_shared"
    return "hub_hp"


def _hub_step_id_for_options(heat_source_type: str) -> str:
    family = get_heat_source_profile(heat_source_type).family
    if family == "boiler":
        return "hub_settings_boiler"
    if family == "shared":
        return "hub_settings_shared"
    return "hub_settings"


class HydronicMPCConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle initial setup of Hydronic Coupled MPC."""

    VERSION = 1

    def __init__(self) -> None:
        self._heat_source_type: str = DEFAULT_HEAT_SOURCE_TYPE
        self._hub_data: dict[str, Any] = {}
        self._zones: list[dict[str, Any]] = []

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return HydronicMPCOptionsFlow()

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            self._heat_source_type = normalize_heat_source_type(
                user_input.get(CONF_HEAT_SOURCE_TYPE)
            )
            step_id = _hub_step_id_for_config(self._heat_source_type)
            if step_id == "hub_boiler":
                return await self.async_step_hub_boiler()
            if step_id == "hub_shared":
                return await self.async_step_hub_shared()
            return await self.async_step_hub_hp()

        return self.async_show_form(
            step_id="user",
            data_schema=heat_source_select_schema(self._heat_source_type),
        )

    async def _async_step_hub(
        self, step_id: str, user_input: dict[str, Any] | None = None
    ) -> Any:
        profile = get_heat_source_profile(self._heat_source_type)
        if user_input is not None:
            flat = flatten_sections(user_input, HUB_INITIAL_SECTION_KEYS)
            flat[CONF_HEAT_SOURCE_TYPE] = self._heat_source_type
            err = validate_hub_input(flat, profile)
            if err is not None:
                return self.async_show_form(
                    step_id=step_id,
                    data_schema=hub_form_schema(
                        flat,
                        heat_source_type=self._heat_source_type,
                        include_initial_sizing=True,
                    ),
                    errors={"base": err},
                )
            self._hub_data = flat
            return await self.async_step_add_zone()

        return self.async_show_form(
            step_id=step_id,
            data_schema=hub_form_schema(
                self._hub_data or None,
                heat_source_type=self._heat_source_type,
                include_initial_sizing=True,
            ),
        )

    async def async_step_hub_hp(self, user_input: dict[str, Any] | None = None) -> Any:
        return await self._async_step_hub("hub_hp", user_input)

    async def async_step_hub_boiler(self, user_input: dict[str, Any] | None = None) -> Any:
        return await self._async_step_hub("hub_boiler", user_input)

    async def async_step_hub_shared(self, user_input: dict[str, Any] | None = None) -> Any:
        return await self._async_step_hub("hub_shared", user_input)

    async def async_step_add_zone(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            existing_ids = {z["id"] for z in self._zones}
            zid = unique_id(user_input["name"], existing_ids)
            vol_invalid = getattr(vol, "Invalid", ValueError)
            try:
                zone_cfg = zone_payload_from_input(zid, user_input)
            except (vol_invalid, ValueError):
                flat = flatten_sections(user_input, ("thermal_hydraulic", "schedule_cooling_pv"))
                return self.async_show_form(
                    step_id="add_zone",
                    data_schema=zone_form_schema(flat, show_add_another=True),
                    errors={"base": "invalid_history_start"},
                )
            self._zones.append(zone_cfg)
            if user_input.get("add_another"):
                return await self.async_step_add_zone()

            profile = get_heat_source_profile(self._heat_source_type)
            data = dict(self._hub_data)
            data[CONF_HEAT_SOURCE_TYPE] = profile.source_type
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
                    self._hub_data.get("min_safe_flow_mode", profile.default_min_safe_flow_mode)
                ),
                heat_source_type=profile.source_type,
                hp_modulation_type=profile.modulation_type,
                hp_target_temp_ref=profile.default_target_temp_ref,
                post_dhw_bonus_enabled=profile.default_post_dhw_bonus_enabled,
                dew_point_margin_c=profile.default_dew_point_margin_c,
            ).to_dict()
            return self.async_create_entry(
                title=self._hub_data.get(CONF_HUB_NAME, DEFAULT_HUB_NAME),
                data=data,
            )

        return self.async_show_form(
            step_id="add_zone",
            data_schema=zone_form_schema(show_add_another=True),
        )


class HydronicMPCOptionsFlow(OptionsFlow):
    """Options flow for managing zones, windows, gains, couplings, schedule/PV, and tuning."""

    def __init__(self) -> None:
        self._draft: dict[str, Any] | None = None
        self._selected_id: str | None = None
        self._gain_type: str = "power_sensor"
        self._removed_zone_ids: list[str] = []
        self._pending_title: str | None = None
        self._calibration_result: Any = None

    def _opts(self) -> dict[str, Any]:
        opts = self.config_entry.options
        data = self.config_entry.data
        return {
            CONF_HUB: copy.deepcopy(opts.get(CONF_HUB, {})),
            CONF_ZONES: copy.deepcopy(opts.get(CONF_ZONES, data.get(CONF_ZONES, []))),
            CONF_UNCONTROLLED_ZONES: copy.deepcopy(
                opts.get(CONF_UNCONTROLLED_ZONES, data.get(CONF_UNCONTROLLED_ZONES, []))
            ),
            CONF_WINDOWS: copy.deepcopy(opts.get(CONF_WINDOWS, data.get(CONF_WINDOWS, []))),
            CONF_GAINS: copy.deepcopy(opts.get(CONF_GAINS, data.get(CONF_GAINS, []))),
            CONF_COUPLINGS: copy.deepcopy(opts.get(CONF_COUPLINGS, data.get(CONF_COUPLINGS, []))),
            CONF_TUNING: copy.deepcopy(
                opts.get(CONF_TUNING, data.get(CONF_TUNING, TuningConfig().to_dict()))
            ),
        }

    def _get_draft(self) -> dict[str, Any]:
        if self._draft is None:
            self._draft = self._opts()
        return self._draft

    def _merged_hub(self, draft: dict[str, Any]) -> dict[str, Any]:
        cur = {
            k: v
            for k, v in self.config_entry.data.items()
            if k not in _NON_HUB_DATA_KEYS
        }
        draft_hub = draft.get(CONF_HUB)
        if isinstance(draft_hub, dict):
            cur.update({k: v for k, v in draft_hub.items() if k not in _NON_HUB_DATA_KEYS})
        explicit_offset = (
            isinstance(draft_hub, dict) and CONF_HP_OFFSET_ENTITY in draft_hub
        ) or (CONF_HP_OFFSET_ENTITY in self.config_entry.data)
        if not explicit_offset and cur.get(CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY):
            cur[CONF_HP_OFFSET_ENTITY] = cur[CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY]
        return cur

    @staticmethod
    def _window_payload_from_input(
        wid: str,
        flat: dict[str, Any],
        existing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return window_payload_from_input(wid, flat, existing=existing)

    # ---------------- SHARED CRUD HELPERS ----------------

    def _find_selected_index(self, collection_key: str) -> int | None:
        items = self._get_draft()[collection_key]
        return next((i for i, item in enumerate(items) if item["id"] == self._selected_id), None)

    def _remove_by_id(self, collection_key: str, item_id: str) -> None:
        draft = self._get_draft()
        draft[collection_key] = [item for item in draft[collection_key] if item["id"] != item_id]

    @staticmethod
    def _prune_pass_through_source(draft: dict[str, Any], source_id: str) -> None:
        for z in draft[CONF_ZONES]:
            z["pass_through_links"] = [
                l for l in z.get("pass_through_links", []) if l.get("source") != source_id
            ]

    async def _step_pick_edit(
        self,
        step_id: str,
        options: list[dict[str, str]],
        next_step: Callable[[], Awaitable[Any]],
        empty_step: Callable[[], Awaitable[Any]],
        user_input: dict[str, Any] | None,
    ) -> Any:
        if not options:
            return await empty_step()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await next_step()
        return self.async_show_form(step_id=step_id, data_schema=target_picker_schema(options))

    async def _step_pick_remove(
        self,
        step_id: str,
        options: list[dict[str, str]],
        on_remove: Callable[[str], None],
        return_step: Callable[[], Awaitable[Any]],
        user_input: dict[str, Any] | None,
    ) -> Any:
        if not options:
            return await return_step()
        if user_input is not None:
            on_remove(user_input["target_id"])
            return await return_step()
        return self.async_show_form(step_id=step_id, data_schema=target_picker_schema(options))

    # ---------------- ROOT & FINISH ----------------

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
                "calibrate_model",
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

    async def _async_step_hub_settings_form(
        self, step_id: str, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        cur = self._merged_hub(draft)
        cur_source = normalize_heat_source_type(
            cur.get(CONF_HEAT_SOURCE_TYPE),
            (draft.get(CONF_TUNING) or {}).get("hp_modulation_type"),
        )

        if user_input is not None:
            cleaned = flatten_sections(user_input, HUB_ENTITY_SECTION_KEYS)
            new_source = normalize_heat_source_type(
                cleaned.get(CONF_HEAT_SOURCE_TYPE, cur_source)
            )
            if new_source != cur_source:
                merged = dict(cur)
                for k, v in cleaned.items():
                    if v is not None and v != "":
                        merged[k] = v
                merged[CONF_HEAT_SOURCE_TYPE] = new_source
                draft[CONF_HUB] = merged
                tuning_dict = dict(draft.get(CONF_TUNING) or {})
                tuning_dict["heat_source_type"] = new_source
                tuning_dict["hp_modulation_type"] = get_heat_source_profile(
                    new_source
                ).modulation_type
                draft[CONF_TUNING] = tuning_dict
                return await self._async_step_hub_settings_form(
                    _hub_step_id_for_options(new_source), None
                )

            profile = get_heat_source_profile(cur_source)
            merged = dict(cur)
            merged.update(cleaned)
            merged[CONF_HEAT_SOURCE_TYPE] = cur_source
            for k in visible_optional_hub_keys(profile):
                merged[k] = cleaned.get(k) or None
            err = validate_hub_input(merged, profile)
            if err is not None:
                return self.async_show_form(
                    step_id=step_id,
                    data_schema=hub_form_schema(
                        merged,
                        heat_source_type=cur_source,
                        include_heat_source_selector=True,
                    ),
                    errors={"base": err},
                )
            draft[CONF_HUB] = merged
            tuning_dict = dict(draft.get(CONF_TUNING) or {})
            tuning_dict["heat_source_type"] = cur_source
            tuning_dict["hp_modulation_type"] = profile.modulation_type
            draft[CONF_TUNING] = tuning_dict
            new_title = merged.get(CONF_HUB_NAME)
            if new_title:
                self._pending_title = str(new_title)
            return await self.async_step_init()

        return self.async_show_form(
            step_id=step_id,
            data_schema=hub_form_schema(
                cur,
                heat_source_type=cur_source,
                include_heat_source_selector=True,
            ),
        )

    async def async_step_hub_settings(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        cur = self._merged_hub(draft)
        cur_source = normalize_heat_source_type(
            cur.get(CONF_HEAT_SOURCE_TYPE),
            (draft.get(CONF_TUNING) or {}).get("hp_modulation_type"),
        )
        return await self._async_step_hub_settings_form(
            _hub_step_id_for_options(cur_source), user_input
        )

    async def async_step_hub_settings_boiler(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        return await self._async_step_hub_settings_form("hub_settings_boiler", user_input)

    async def async_step_hub_settings_shared(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        return await self._async_step_hub_settings_form("hub_settings_shared", user_input)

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
            zid = unique_id(user_input["name"], {z["id"] for z in draft[CONF_ZONES]})
            vol_invalid = getattr(vol, "Invalid", ValueError)
            try:
                zone_cfg = zone_payload_from_input(zid, user_input)
            except (vol_invalid, ValueError):
                flat = flatten_sections(user_input, ("thermal_hydraulic", "schedule_cooling_pv"))
                return self.async_show_form(
                    step_id="zone_add",
                    data_schema=zone_form_schema(flat),
                    errors={"base": "invalid_history_start"},
                )
            draft[CONF_ZONES].append(zone_cfg)
            return await self.async_step_manage_zones()
        return self.async_show_form(step_id="zone_add", data_schema=zone_form_schema())

    async def async_step_zone_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        return await self._step_pick_edit(
            "zone_edit",
            named_item_options(self._get_draft()[CONF_ZONES]),
            self.async_step_zone_edit_form,
            self.async_step_manage_zones,
            user_input,
        )

    async def async_step_zone_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = self._find_selected_index(CONF_ZONES)
        if idx is None:
            return await self.async_step_manage_zones()
        cur = draft[CONF_ZONES][idx]
        if user_input is not None:
            vol_invalid = getattr(vol, "Invalid", ValueError)
            try:
                draft[CONF_ZONES][idx] = zone_payload_from_input(
                    cur["id"], user_input, existing=cur
                )
            except (vol_invalid, ValueError):
                flat = flatten_sections(user_input, ("thermal_hydraulic", "schedule_cooling_pv"))
                return self.async_show_form(
                    step_id="zone_edit_form",
                    data_schema=zone_form_schema({**cur, **flat}),
                    errors={"base": "invalid_history_start"},
                )
            return await self.async_step_manage_zones()
        return self.async_show_form(step_id="zone_edit_form", data_schema=zone_form_schema(cur))

    async def async_step_zone_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()

        def _remove(rid: str) -> None:
            self._remove_by_id(CONF_ZONES, rid)
            draft[CONF_WINDOWS] = [w for w in draft[CONF_WINDOWS] if w["zone_id"] != rid]
            draft[CONF_GAINS] = [g for g in draft[CONF_GAINS] if g["zone_id"] != rid]
            draft[CONF_COUPLINGS] = [
                c for c in draft[CONF_COUPLINGS] if c["zone_a"] != rid and c["zone_b"] != rid
            ]
            self._prune_pass_through_source(draft, rid)
            if rid not in self._removed_zone_ids:
                self._removed_zone_ids.append(rid)

        return await self._step_pick_remove(
            "zone_remove",
            named_item_options(draft[CONF_ZONES]),
            _remove,
            self.async_step_manage_zones,
            user_input,
        )

    # ---------------- PASS-THROUGH PIPES ----------------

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
        source_opts = pass_through_source_options(draft)
        if user_input is not None:
            zid = user_input["zone_id"]
            src = user_input["source"]
            weight = float(user_input["weight"])
            if zid == src:
                return self.async_show_form(
                    step_id="pass_through_add",
                    data_schema=pass_through_add_schema(
                        zones, source_opts, zone_id=zid, source=src, weight=weight
                    ),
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

        return self.async_show_form(
            step_id="pass_through_add",
            data_schema=pass_through_add_schema(zones, source_opts),
        )

    async def async_step_pass_through_edit(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        return await self._step_pick_edit(
            "pass_through_edit",
            pass_through_link_options(self._get_draft()),
            self.async_step_pass_through_edit_form,
            self.async_step_manage_pass_through,
            user_input,
        )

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
        return self.async_show_form(
            step_id="pass_through_edit_form",
            data_schema=pass_through_edit_schema(float(link.get("weight", 0.25))),
        )

    async def async_step_pass_through_remove(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()

        def _remove(target_id: str) -> None:
            zid, src = target_id.split("::", 1)
            for z in draft[CONF_ZONES]:
                if z["id"] == zid:
                    z["pass_through_links"] = [
                        l for l in z.get("pass_through_links", []) if l.get("source") != src
                    ]
                    break

        return await self._step_pick_remove(
            "pass_through_remove",
            pass_through_link_options(draft),
            _remove,
            self.async_step_manage_pass_through,
            user_input,
        )

    # ---------------- UNCONTROLLED ZONES ----------------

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
            payload = uncontrolled_zone_payload("", user_input)
            if not payload["state_entities"]:
                return self.async_show_form(
                    step_id="uncontrolled_zone_add",
                    data_schema=uncontrolled_zone_schema(user_input),
                    errors={"base": "missing_state_entities"},
                )
            existing_ids = {u["id"] for u in draft[CONF_UNCONTROLLED_ZONES]}
            payload["id"] = unique_id(user_input["name"], existing_ids)
            draft[CONF_UNCONTROLLED_ZONES].append(payload)
            return await self.async_step_manage_uncontrolled_zones()
        return self.async_show_form(
            step_id="uncontrolled_zone_add",
            data_schema=uncontrolled_zone_schema(),
        )

    async def async_step_uncontrolled_zone_edit(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        return await self._step_pick_edit(
            "uncontrolled_zone_edit",
            named_item_options(self._get_draft()[CONF_UNCONTROLLED_ZONES]),
            self.async_step_uncontrolled_zone_edit_form,
            self.async_step_manage_uncontrolled_zones,
            user_input,
        )

    async def async_step_uncontrolled_zone_edit_form(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()
        idx = self._find_selected_index(CONF_UNCONTROLLED_ZONES)
        if idx is None:
            return await self.async_step_manage_uncontrolled_zones()
        cur = draft[CONF_UNCONTROLLED_ZONES][idx]
        if user_input is not None:
            payload = uncontrolled_zone_payload(cur["id"], user_input)
            if not payload["state_entities"]:
                return self.async_show_form(
                    step_id="uncontrolled_zone_edit_form",
                    data_schema=uncontrolled_zone_schema(user_input),
                    errors={"base": "missing_state_entities"},
                )
            draft[CONF_UNCONTROLLED_ZONES][idx] = payload
            return await self.async_step_manage_uncontrolled_zones()
        return self.async_show_form(
            step_id="uncontrolled_zone_edit_form",
            data_schema=uncontrolled_zone_schema(cur),
        )

    async def async_step_uncontrolled_zone_remove(
        self, user_input: dict[str, Any] | None = None
    ) -> Any:
        draft = self._get_draft()

        def _remove(rid: str) -> None:
            self._remove_by_id(CONF_UNCONTROLLED_ZONES, rid)
            self._prune_pass_through_source(draft, rid)

        return await self._step_pick_remove(
            "uncontrolled_zone_remove",
            named_item_options(draft[CONF_UNCONTROLLED_ZONES]),
            _remove,
            self.async_step_manage_uncontrolled_zones,
            user_input,
        )

    # ---------------- WINDOWS ----------------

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
            flat = flatten_sections(user_input, ("glazing_shading", "shutters"))
            if float(flat.get("azimuth_min_deg", 0.0)) >= float(flat.get("azimuth_max_deg", 360.0)):
                return self.async_show_form(
                    step_id="window_add",
                    data_schema=window_schema(draft[CONF_ZONES], flat),
                    errors={"base": "invalid_azimuth_range"},
                )
            wid = unique_id(flat["name"], {w["id"] for w in draft[CONF_WINDOWS]})
            draft[CONF_WINDOWS].append(window_payload_from_input(wid, flat))
            return await self.async_step_manage_windows()
        return self.async_show_form(
            step_id="window_add",
            data_schema=window_schema(draft[CONF_ZONES]),
        )

    async def async_step_window_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        return await self._step_pick_edit(
            "window_edit",
            named_item_options(self._get_draft()[CONF_WINDOWS]),
            self.async_step_window_edit_form,
            self.async_step_manage_windows,
            user_input,
        )

    async def async_step_window_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = self._find_selected_index(CONF_WINDOWS)
        if idx is None:
            return await self.async_step_manage_windows()
        cur = draft[CONF_WINDOWS][idx]
        if user_input is not None:
            flat = flatten_sections(user_input, ("glazing_shading", "shutters"))
            if float(flat.get("azimuth_min_deg", 0.0)) >= float(flat.get("azimuth_max_deg", 360.0)):
                return self.async_show_form(
                    step_id="window_edit_form",
                    data_schema=window_schema(draft[CONF_ZONES], flat),
                    errors={"base": "invalid_azimuth_range"},
                )
            draft[CONF_WINDOWS][idx] = window_payload_from_input(cur["id"], flat, existing=cur)
            return await self.async_step_manage_windows()
        return self.async_show_form(
            step_id="window_edit_form",
            data_schema=window_schema(draft[CONF_ZONES], cur),
        )

    async def async_step_window_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        return await self._step_pick_remove(
            "window_remove",
            named_item_options(draft[CONF_WINDOWS]),
            partial(self._remove_by_id, CONF_WINDOWS),
            self.async_step_manage_windows,
            user_input,
        )

    # ---------------- INTERNAL GAINS ----------------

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
        return self.async_show_form(step_id="gain_add", data_schema=gain_type_schema())

    async def async_step_gain_add_details(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        if not draft[CONF_ZONES]:
            return await self.async_step_init()
        if user_input is not None:
            gid = unique_id(user_input["name"], {g["id"] for g in draft[CONF_GAINS]})
            draft[CONF_GAINS].append(gain_payload_from_input(gid, self._gain_type, user_input))
            return await self.async_step_manage_gains()
        return self.async_show_form(
            step_id="gain_add_details",
            data_schema=gain_details_schema(draft[CONF_ZONES], self._gain_type),
        )

    async def async_step_gain_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        return await self._step_pick_edit(
            "gain_edit",
            named_item_options(self._get_draft()[CONF_GAINS]),
            self.async_step_gain_edit_form,
            self.async_step_manage_gains,
            user_input,
        )

    async def async_step_gain_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = self._find_selected_index(CONF_GAINS)
        if idx is None:
            return await self.async_step_manage_gains()
        cur = draft[CONF_GAINS][idx]
        g_type = str(cur.get("gain_type", "power_sensor"))
        if user_input is not None:
            draft[CONF_GAINS][idx] = gain_payload_from_input(cur["id"], g_type, user_input)
            return await self.async_step_manage_gains()
        return self.async_show_form(
            step_id="gain_edit_form",
            data_schema=gain_details_schema(draft[CONF_ZONES], g_type, cur),
        )

    async def async_step_gain_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        return await self._step_pick_remove(
            "gain_remove",
            named_item_options(draft[CONF_GAINS]),
            partial(self._remove_by_id, CONF_GAINS),
            self.async_step_manage_gains,
            user_input,
        )

    # ---------------- COUPLINGS ----------------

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
                    data_schema=coupling_schema(draft[CONF_ZONES], user_input),
                    errors={"base": "same_coupling_zones"},
                )
            cid = unique_id(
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
            data_schema=coupling_schema(draft[CONF_ZONES]),
        )

    async def async_step_coupling_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        return await self._step_pick_edit(
            "coupling_edit",
            coupling_options(draft[CONF_COUPLINGS], draft[CONF_ZONES]),
            self.async_step_coupling_edit_form,
            self.async_step_manage_couplings,
            user_input,
        )

    async def async_step_coupling_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = self._find_selected_index(CONF_COUPLINGS)
        if idx is None:
            return await self.async_step_manage_couplings()
        cur = draft[CONF_COUPLINGS][idx]
        if user_input is not None:
            if user_input["zone_a"] == user_input["zone_b"]:
                return self.async_show_form(
                    step_id="coupling_edit_form",
                    data_schema=coupling_schema(draft[CONF_ZONES], user_input),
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
            step_id="coupling_edit_form",
            data_schema=coupling_schema(draft[CONF_ZONES], cur),
        )

    async def async_step_coupling_remove(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        return await self._step_pick_remove(
            "coupling_remove",
            coupling_options(draft[CONF_COUPLINGS], draft[CONF_ZONES]),
            partial(self._remove_by_id, CONF_COUPLINGS),
            self.async_step_manage_couplings,
            user_input,
        )

    # ---------------- SCHEDULE & PV ----------------

    async def async_step_schedule_pv(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        t = TuningConfig.from_dict(draft.get(CONF_TUNING)).to_dict()
        cur_hub = self._merged_hub(draft)

        if user_input is not None:
            flat = flatten_sections(user_input, ("pv_settings", "dynamic_pricing"))
            cur_hub_next = dict(cur_hub)
            cur_hub_next[CONF_SCHEDULE_ENTITY] = flat.get(CONF_SCHEDULE_ENTITY) or None
            cur_hub_next[CONF_PV_POWER_ENTITY] = flat.get(CONF_PV_POWER_ENTITY) or None
            cur_hub_next[CONF_GRID_EXPORT_ENTITY] = flat.get(CONF_GRID_EXPORT_ENTITY) or None
            cur_hub_next[CONF_PV_FORECAST_ENTITIES] = list(flat.get(CONF_PV_FORECAST_ENTITIES) or [])
            cur_hub_next[CONF_PRICE_ENTITY] = flat.get(CONF_PRICE_ENTITY) or None

            for k in SCHEDULE_PV_TUNING_KEYS:
                if k in flat:
                    t[k] = flat[k]

            draft[CONF_HUB] = cur_hub_next
            draft[CONF_TUNING] = t
            return await self.async_step_init()

        return self.async_show_form(
            step_id="schedule_pv",
            data_schema=schedule_pv_schema(t, cur_hub),
        )

    # ---------------- TUNING ----------------

    async def async_step_tuning(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        merged_hub = self._merged_hub(draft)
        raw_tuning = dict(draft.get(CONF_TUNING) or {})
        if CONF_HEAT_SOURCE_TYPE in merged_hub and CONF_HEAT_SOURCE_TYPE not in raw_tuning:
            raw_tuning[CONF_HEAT_SOURCE_TYPE] = merged_hub[CONF_HEAT_SOURCE_TYPE]
        t = TuningConfig.from_dict(raw_tuning).to_dict()
        cur_source = t[CONF_HEAT_SOURCE_TYPE]
        has_curve_ctrl = bool(
            merged_hub.get(CONF_HP_OFFSET_ENTITY)
            or merged_hub.get(CONF_HP_TARGET_WRITE_ENTITY)
        )
        has_cooling = bool(merged_hub.get(CONF_COOLING_ACTIVE_ENTITY)) or any(
            z.get("humidity_entity") for z in draft[CONF_ZONES]
        )

        if user_input is not None:
            flat = flatten_sections(user_input, TUNING_SECTION_KEYS)
            if "dew_point_margin_c" in flat:
                profile = get_heat_source_profile(cur_source, t.get("hp_modulation_type"))
                t["dew_point_margin_overridden"] = (
                    abs(float(flat["dew_point_margin_c"]) - float(profile.default_dew_point_margin_c)) > 1e-6
                )
            t.update(flat)
            err = validate_tuning_input(t)
            if err is not None:
                return self.async_show_form(
                    step_id="tuning",
                    data_schema=tuning_schema(
                        t,
                        has_curve_ctrl=has_curve_ctrl,
                        has_cooling=has_cooling,
                        heat_source_type=cur_source,
                    ),
                    errors={"base": err},
                )
            draft[CONF_TUNING] = t
            return await self.async_step_init()

        return self.async_show_form(
            step_id="tuning",
            data_schema=tuning_schema(
                t,
                has_curve_ctrl=has_curve_ctrl,
                has_cooling=has_cooling,
                heat_source_type=cur_source,
            ),
        )

    # ---------------- AUTO-CALIBRATION ----------------

    async def async_step_calibrate_model(self, user_input: dict[str, Any] | None = None) -> Any:
        coordinator = getattr(self.config_entry, "runtime_data", None)
        if coordinator is not None and getattr(coordinator, "calibration_backup", None):
            return self.async_show_menu(
                step_id="calibrate_model",
                menu_options=["calibrate_run", "calibrate_revert", "init"],
            )
        return await self.async_step_calibrate_run()

    async def async_step_calibrate_run(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        merged_hub = self._merged_hub(draft)
        has_couplings = bool(draft.get(CONF_COUPLINGS))
        has_pass_through = any(
            bool(z.get("pass_through_links")) for z in draft.get(CONF_ZONES, [])
        )
        has_high_watt_gains = any(
            g.get("gain_type") != "power_sensor"
            and float(g.get("fixed_watts", 0.0)) * float(g.get("efficiency", 1.0)) >= 1500.0
            for g in draft.get(CONF_GAINS, [])
        )
        schema = calibration_settings_schema(
            has_couplings=has_couplings,
            has_pass_through=has_pass_through,
            has_high_watt_gains=has_high_watt_gains,
        )

        if user_input is not None:
            coordinator = getattr(self.config_entry, "runtime_data", None)
            if coordinator is None:
                return self.async_show_form(
                    step_id="calibrate_run",
                    data_schema=schema,
                    errors={"base": "calibration_failed"},
                    description_placeholders={
                        "error_details": "Integration coordinator is not currently loaded."
                    },
                )
            sys_cfg = build_system_config_from_dict(self.hass, draft, merged_hub)
            cal_opts = CalibrationOptions(
                fit_hydraulic_weights=bool(user_input.get("fit_hydraulic_weights", True)),
                fit_thermal_mass=bool(user_input.get("fit_thermal_mass", False)),
                fit_couplings=bool(user_input.get("fit_couplings", True)),
                fit_pass_through=bool(user_input.get("fit_pass_through", True)),
                fit_solar=bool(user_input.get("fit_solar", True)),
                exclude_high_watt_gains=bool(user_input.get("exclude_high_watt_gains", True)),
            )
            try:
                result = await async_run_calibration(
                    self.hass,
                    coordinator,
                    days=int(user_input.get("days", 10)),
                    options=cal_opts,
                    system_config_override=sys_cfg,
                    hub_data_override=merged_hub,
                )
            except Exception as err:
                return self.async_show_form(
                    step_id="calibrate_run",
                    data_schema=schema,
                    errors={"base": "calibration_failed"},
                    description_placeholders={"error_details": str(err)},
                )
            if not result.success:
                return self.async_show_form(
                    step_id="calibrate_run",
                    data_schema=schema,
                    errors={"base": "calibration_failed"},
                    description_placeholders={
                        "error_details": " ".join(result.diagnostics.blocking_errors)
                    },
                )
            self._calibration_result = result
            return await self.async_step_calibrate_review()

        return self.async_show_form(
            step_id="calibrate_run",
            data_schema=schema,
            description_placeholders={"error_details": ""},
        )

    async def async_step_calibrate_review(self, user_input: dict[str, Any] | None = None) -> Any:
        result = self._calibration_result
        if result is None:
            return await self.async_step_init()

        if user_input is not None:
            if user_input.get("apply_changes"):
                coordinator = getattr(self.config_entry, "runtime_data", None)
                if coordinator is None:
                    return await self.async_step_init()
                new_opts = await async_apply_calibration(
                    self.hass,
                    self.config_entry,
                    coordinator,
                    result,
                    force=True,
                    update_entry=False,
                    base_options=self._get_draft(),
                )
                self._draft = new_opts
                self._calibration_result = None
                return await self.async_step_finish()
            self._calibration_result = None
            return await self.async_step_init()

        return self.async_show_form(
            step_id="calibrate_review",
            data_schema=calibration_review_schema(improved=bool(result.improved)),
            description_placeholders={
                "summary": format_calibration_summary_markdown(result),
            },
        )

    async def async_step_calibrate_revert(self, user_input: dict[str, Any] | None = None) -> Any:
        coordinator = getattr(self.config_entry, "runtime_data", None)
        backup = getattr(coordinator, "calibration_backup", None) if coordinator else None
        if coordinator is None or not backup:
            return self.async_show_form(
                step_id="calibrate_revert",
                data_schema=calibration_revert_schema(),
                errors={"base": "calibration_no_backup"},
                description_placeholders={"backup_time": "none"},
            )
        if user_input is not None:
            if user_input.get("confirm_revert"):
                restored = await async_revert_calibration(
                    self.hass,
                    self.config_entry,
                    coordinator,
                    update_entry=False,
                    base_options=self._get_draft(),
                )
                self._draft = restored
                return await self.async_step_finish()
            return await self.async_step_init()

        return self.async_show_form(
            step_id="calibrate_revert",
            data_schema=calibration_revert_schema(),
            description_placeholders={"backup_time": str(backup.get("timestamp_utc", "unknown"))},
        )
