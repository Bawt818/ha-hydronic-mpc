"""Season mode selector entity for Hydronic Coupled MPC."""
from __future__ import annotations

from homeassistant.components.select import SelectEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import SEASON_MODES
from .coordinator import HydronicMPCCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up hub season selector."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    async_add_entities([SeasonModeSelect(coordinator, entry)])


class SeasonModeSelect(CoordinatorEntity[HydronicMPCCoordinator], SelectEntity):
    """Selects heating / cooling / auto / off across the hub."""

    _attr_has_entity_name = True
    _attr_name = "Season Mode"
    _attr_options = SEASON_MODES

    def __init__(self, coordinator: HydronicMPCCoordinator, entry: ConfigEntry) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_season_mode"
        self._attr_device_info = coordinator.hub_device_info()

    @property
    def current_option(self) -> str:
        return self.coordinator.season_mode

    async def async_select_option(self, option: str) -> None:
        if option in SEASON_MODES:
            self.coordinator.season_mode = option
            await self.coordinator.async_save_storage()
            await self.coordinator.async_request_refresh()
