"""Binary sensors exposing recommended valve state and dew-point lockouts."""
from __future__ import annotations

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import HydronicMPCCoordinator
from .engine.models import ZoneConfig


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up binary sensors per zone."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    entities: list[BinarySensorEntity] = []
    for z in coordinator.system_config.zones:
        entities.append(ZoneValveBinarySensor(coordinator, entry, z, "recommended_valve"))
        entities.append(ZoneValveBinarySensor(coordinator, entry, z, "dew_point_guard"))
    async_add_entities(entities)


class ZoneValveBinarySensor(CoordinatorEntity[HydronicMPCCoordinator], BinarySensorEntity):
    """Shows MPC recommended valve state or dew-point condensation lock."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        zone: ZoneConfig,
        kind: str,
    ) -> None:
        super().__init__(coordinator)
        self._zone_id = zone.id
        self._kind = kind
        self._attr_unique_id = f"{entry.entry_id}_{zone.id}_{kind}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=coordinator.hub_name,
        )
        if kind == "recommended_valve":
            self._attr_name = f"{zone.name} Recommended Valve"
            self._attr_device_class = BinarySensorDeviceClass.OPENING
        else:
            self._attr_name = f"{zone.name} Dew Point Guard Active"
            self._attr_device_class = BinarySensorDeviceClass.PROBLEM

    @property
    def is_on(self) -> bool | None:
        data = self.coordinator.data
        if not data:
            return None
        if self._kind == "recommended_valve":
            return bool(data.decision.recommended_valves.get(self._zone_id, False))
        return bool(data.decision.dew_point_locked.get(self._zone_id, False))
