"""Number entities (per-zone Comfort and Eco target temperatures) for Hydronic Coupled MPC."""
from __future__ import annotations

from homeassistant.components.number import NumberDeviceClass, NumberEntity, NumberMode
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import PRESET_COMFORT, PRESET_ECO
from .coordinator import HydronicMPCCoordinator
from .engine.models import ZoneConfig


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up per-zone Comfort and Eco target temperature number entities."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    entities: list[HydronicZoneTempNumber] = []
    include_cooling = coordinator.cooling_configured
    for z in coordinator.system_config.zones:
        entities.append(
            HydronicZoneTempNumber(
                coordinator, entry, z, mode="heat", preset=PRESET_COMFORT,
                label="Comfort", icon="mdi:sofa", min_c=15.0, max_c=26.0,
            )
        )
        entities.append(
            HydronicZoneTempNumber(
                coordinator, entry, z, mode="heat", preset=PRESET_ECO,
                label="Eco", icon="mdi:leaf", min_c=15.0, max_c=26.0,
            )
        )
        if include_cooling:
            entities.append(
                HydronicZoneTempNumber(
                    coordinator, entry, z, mode="cool", preset=PRESET_COMFORT,
                    label="Comfort Cooling", icon="mdi:snowflake", min_c=18.0, max_c=28.0,
                )
            )
            entities.append(
                HydronicZoneTempNumber(
                    coordinator, entry, z, mode="cool", preset=PRESET_ECO,
                    label="Eco Cooling", icon="mdi:snowflake-thermometer", min_c=18.0, max_c=28.0,
                )
            )
    async_add_entities(entities)


class HydronicZoneTempNumber(CoordinatorEntity[HydronicMPCCoordinator], NumberEntity):
    """Per-zone setpoint number entity for Comfort or Eco preset."""

    _attr_has_entity_name = True
    _attr_device_class = NumberDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_native_step = 0.1
    _attr_mode = NumberMode.BOX

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        zone: ZoneConfig,
        *,
        mode: str,
        preset: str,
        label: str,
        icon: str,
        min_c: float,
        max_c: float,
    ) -> None:
        super().__init__(coordinator)
        self._zone_id = zone.id
        self._mode = mode
        self._preset = preset
        self._attr_name = label
        self._attr_icon = icon
        self._attr_unique_id = f"{entry.entry_id}_{zone.id}_{preset}_{mode}_c"
        self._attr_native_min_value = min_c
        self._attr_native_max_value = max_c
        self._attr_device_info = coordinator.zone_device_info(zone)

    @property
    def native_value(self) -> float | None:
        return round(
            self.coordinator.get_zone_preset_temp(self._zone_id, self._mode, self._preset),
            1,
        )

    async def async_set_native_value(self, value: float) -> None:
        await self.coordinator.async_set_zone_preset_temp(
            self._zone_id, self._mode, self._preset, float(value)
        )
