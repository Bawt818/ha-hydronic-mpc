"""UI Config Flow and Options Flow for Hydronic Coupled MPC (HA 2026 compatible)."""
from __future__ import annotations

import copy
from typing import Any

from homeassistant.config_entries import ConfigEntry, ConfigFlow, OptionsFlow
from homeassistant.core import callback
from homeassistant.helpers import device_registry as dr

from .config_schemas import (
    HUB_ENTITY_SECTION_KEYS,
    HUB_INITIAL_SECTION_KEYS,
    HUB_OPTIONAL_ENTITY_KEYS,
    SCHEDULE_PV_TUNING_KEYS,
    TUNING_SECTION_KEYS,
    coupling_options,
    coupling_schema,
    flatten_sections,
    gain_details_schema,
    gain_payload_from_input,
    gain_type_schema,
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
    validate_tuning_input,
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
    CONF_HP_OFFSET_ENTITY,
    CONF_HUB,
    CONF_HUB_NAME,
    CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY,
    CONF_PV_FORECAST_ENTITIES,
    CONF_PV_POWER_ENTITY,
    CONF_SCHEDULE_ENTITY,
    CONF_TUNING,
    CONF_UNCONTROLLED_ZONES,
    CONF_WINDOWS,
    CONF_ZONES,
    DEFAULT_ALWAYS_ON_WEIGHT,
    DEFAULT_HUB_NAME,
    DEFAULT_MIN_SAFE_FLOW,
    DEFAULT_NOMINAL_HP_POWER_W,
    DOMAIN,
    MIN_SAFE_FLOW_ALWAYS,
)
from .engine.models import TuningConfig

# Re-export for backwards compatibility with existing callers/tests
_zone_payload_from_input = zone_payload_from_input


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
            self._hub_data = flatten_sections(user_input, HUB_INITIAL_SECTION_KEYS)
            return await self.async_step_add_zone()

        return self.async_show_form(
            step_id="user",
            data_schema=hub_form_schema(include_initial_sizing=True),
        )

    async def async_step_add_zone(self, user_input: dict[str, Any] | None = None) -> Any:
        if user_input is not None:
            existing_ids = {z["id"] for z in self._zones}
            zid = unique_id(user_input["name"], existing_ids)
            self._zones.append(zone_payload_from_input(zid, user_input))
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
                self.config_entry.options.get(
                    CONF_TUNING,
                    self.config_entry.data.get(CONF_TUNING, TuningConfig().to_dict()),
                )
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

    @staticmethod
    def _window_payload_from_input(
        wid: str,
        flat: dict[str, Any],
        existing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return window_payload_from_input(wid, flat, existing=existing)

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

        if user_input is not None:
            cleaned = flatten_sections(user_input, HUB_ENTITY_SECTION_KEYS)
            for k in HUB_OPTIONAL_ENTITY_KEYS:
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

        return self.async_show_form(
            step_id="hub_settings",
            data_schema=hub_form_schema(cur),
        )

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
            draft[CONF_ZONES].append(zone_payload_from_input(zid, user_input))
            return await self.async_step_manage_zones()
        return self.async_show_form(step_id="zone_add", data_schema=zone_form_schema())

    async def async_step_zone_edit(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        zones = draft[CONF_ZONES]
        if not zones:
            return await self.async_step_manage_zones()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_zone_edit_form()
        return self.async_show_form(
            step_id="zone_edit",
            data_schema=target_picker_schema(named_item_options(zones)),
        )

    async def async_step_zone_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, z in enumerate(draft[CONF_ZONES]) if z["id"] == self._selected_id), None)
        if idx is None:
            return await self.async_step_manage_zones()
        cur = draft[CONF_ZONES][idx]
        if user_input is not None:
            draft[CONF_ZONES][idx] = zone_payload_from_input(cur["id"], user_input, existing=cur)
            return await self.async_step_manage_zones()
        return self.async_show_form(step_id="zone_edit_form", data_schema=zone_form_schema(cur))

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
        return self.async_show_form(
            step_id="zone_remove",
            data_schema=target_picker_schema(named_item_options(zones)),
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
        draft = self._get_draft()
        opts = pass_through_link_options(draft)
        if not opts:
            return await self.async_step_manage_pass_through()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_pass_through_edit_form()
        return self.async_show_form(
            step_id="pass_through_edit",
            data_schema=target_picker_schema(opts),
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
        opts = pass_through_link_options(draft)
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
        return self.async_show_form(
            step_id="pass_through_remove",
            data_schema=target_picker_schema(opts),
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
            entities = [str(e) for e in (user_input.get("state_entities") or []) if str(e).strip()]
            if not entities:
                return self.async_show_form(
                    step_id="uncontrolled_zone_add",
                    data_schema=uncontrolled_zone_schema(user_input),
                    errors={"base": "missing_state_entities"},
                )
            existing_ids = {u["id"] for u in draft[CONF_UNCONTROLLED_ZONES]}
            uz_id = unique_id(user_input["name"], existing_ids)
            draft[CONF_UNCONTROLLED_ZONES].append(uncontrolled_zone_payload(uz_id, user_input))
            return await self.async_step_manage_uncontrolled_zones()
        return self.async_show_form(
            step_id="uncontrolled_zone_add",
            data_schema=uncontrolled_zone_schema(),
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
        return self.async_show_form(
            step_id="uncontrolled_zone_edit",
            data_schema=target_picker_schema(named_item_options(uzones)),
        )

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
                    data_schema=uncontrolled_zone_schema(user_input),
                    errors={"base": "missing_state_entities"},
                )
            draft[CONF_UNCONTROLLED_ZONES][idx] = uncontrolled_zone_payload(cur["id"], user_input)
            return await self.async_step_manage_uncontrolled_zones()
        return self.async_show_form(
            step_id="uncontrolled_zone_edit_form",
            data_schema=uncontrolled_zone_schema(cur),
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
        return self.async_show_form(
            step_id="uncontrolled_zone_remove",
            data_schema=target_picker_schema(named_item_options(uzones)),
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
        draft = self._get_draft()
        wins = draft[CONF_WINDOWS]
        if not wins:
            return await self.async_step_manage_windows()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_window_edit_form()
        return self.async_show_form(
            step_id="window_edit",
            data_schema=target_picker_schema(named_item_options(wins)),
        )

    async def async_step_window_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, w in enumerate(draft[CONF_WINDOWS]) if w["id"] == self._selected_id), None)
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
        wins = draft[CONF_WINDOWS]
        if not wins:
            return await self.async_step_manage_windows()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_WINDOWS] = [w for w in wins if w["id"] != rid]
            return await self.async_step_manage_windows()
        return self.async_show_form(
            step_id="window_remove",
            data_schema=target_picker_schema(named_item_options(wins)),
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
        draft = self._get_draft()
        gains = draft[CONF_GAINS]
        if not gains:
            return await self.async_step_manage_gains()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_gain_edit_form()
        return self.async_show_form(
            step_id="gain_edit",
            data_schema=target_picker_schema(named_item_options(gains)),
        )

    async def async_step_gain_edit_form(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        idx = next((i for i, g in enumerate(draft[CONF_GAINS]) if g["id"] == self._selected_id), None)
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
        gains = draft[CONF_GAINS]
        if not gains:
            return await self.async_step_manage_gains()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_GAINS] = [g for g in gains if g["id"] != rid]
            return await self.async_step_manage_gains()
        return self.async_show_form(
            step_id="gain_remove",
            data_schema=target_picker_schema(named_item_options(gains)),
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
        couplings = draft[CONF_COUPLINGS]
        if not couplings:
            return await self.async_step_manage_couplings()
        if user_input is not None:
            self._selected_id = user_input["target_id"]
            return await self.async_step_coupling_edit_form()
        return self.async_show_form(
            step_id="coupling_edit",
            data_schema=target_picker_schema(coupling_options(couplings, draft[CONF_ZONES])),
        )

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
        couplings = draft[CONF_COUPLINGS]
        if not couplings:
            return await self.async_step_manage_couplings()
        if user_input is not None:
            rid = user_input["target_id"]
            draft[CONF_COUPLINGS] = [c for c in couplings if c["id"] != rid]
            return await self.async_step_manage_couplings()
        return self.async_show_form(
            step_id="coupling_remove",
            data_schema=target_picker_schema(coupling_options(couplings, draft[CONF_ZONES])),
        )

    # ---------------- SCHEDULE & PV ----------------
    async def async_step_schedule_pv(self, user_input: dict[str, Any] | None = None) -> Any:
        draft = self._get_draft()
        t = TuningConfig.from_dict(draft.get(CONF_TUNING)).to_dict()
        cur_hub = self._merged_hub(draft)

        if user_input is not None:
            flat = flatten_sections(user_input, ("pv_settings",))
            cur_hub_next = dict(cur_hub)
            cur_hub_next[CONF_SCHEDULE_ENTITY] = flat.get(CONF_SCHEDULE_ENTITY) or None
            cur_hub_next[CONF_PV_POWER_ENTITY] = flat.get(CONF_PV_POWER_ENTITY) or None
            cur_hub_next[CONF_GRID_EXPORT_ENTITY] = flat.get(CONF_GRID_EXPORT_ENTITY) or None
            cur_hub_next[CONF_PV_FORECAST_ENTITIES] = list(flat.get(CONF_PV_FORECAST_ENTITIES) or [])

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
        t = TuningConfig.from_dict(draft.get(CONF_TUNING)).to_dict()
        merged_hub = self._merged_hub(draft)
        has_curve_ctrl = bool(merged_hub.get(CONF_HP_OFFSET_ENTITY))
        has_cooling = bool(merged_hub.get(CONF_COOLING_ACTIVE_ENTITY)) or any(
            z.get("humidity_entity") for z in draft[CONF_ZONES]
        )

        if user_input is not None:
            flat = flatten_sections(user_input, TUNING_SECTION_KEYS)
            t.update(flat)
            err = validate_tuning_input(t)
            if err is not None:
                return self.async_show_form(
                    step_id="tuning",
                    data_schema=tuning_schema(
                        t,
                        has_curve_ctrl=has_curve_ctrl,
                        has_cooling=has_cooling,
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
            ),
        )
