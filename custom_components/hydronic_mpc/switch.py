"""Switches for Shadow Mode and Luxtronik curve nudge authorization."""
from __future__ import annotations

from typing import Any

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .coordinator import HydronicMPCCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up hub control switches."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    async_add_entities(
        [
            HubControlSwitch(coordinator, entry, "shadow_mode", "Shadow Mode (Log Only)"),
            HubControlSwitch(
                coordinator,
                entry,
                "luxtronik_nudge_enabled",
                "Allow Bounded Heat Pump Curve Nudge",
            ),
            HubControlSwitch(
                coordinator,
                entry,
                "night_setback_enabled",
                "Schedule & PV Optimization",
            ),
            HubControlSwitch(
                coordinator,
                entry,
                "adaptive_cold_setback_enabled",
                "Adaptive Cold-Weather Setback",
            ),
        ]
    )


class HubControlSwitch(CoordinatorEntity[HydronicMPCCoordinator], SwitchEntity):
    """Hub-level safety switches."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        attr_name: str,
        label: str,
    ) -> None:
        super().__init__(coordinator)
        self._attr_key = attr_name
        self._attr_unique_id = f"{entry.entry_id}_{attr_name}"
        self._attr_name = label
        self._attr_device_info = coordinator.hub_device_info()

    @property
    def is_on(self) -> bool:
        return bool(getattr(self.coordinator, self._attr_key))

    async def async_turn_on(self, **kwargs: Any) -> None:
        setattr(self.coordinator, self._attr_key, True)
        await self.coordinator.async_save_storage()
        await self.coordinator.async_request_refresh()

    async def async_turn_off(self, **kwargs: Any) -> None:
        setattr(self.coordinator, self._attr_key, False)
        await self.coordinator.async_save_storage()
        await self.coordinator.async_request_refresh()
