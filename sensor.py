"""Diagnostic sensors for each zone and the central MPC hub."""
from __future__ import annotations

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import PERCENTAGE, UnitOfPower, UnitOfTemperature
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
    """Set up zone and hub diagnostic sensors."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    entities: list[SensorEntity] = []
    for z in coordinator.system_config.zones:
        entities.extend(
            [
                ZoneDiagnosticSensor(coordinator, entry, z, "slab_temp"),
                ZoneDiagnosticSensor(coordinator, entry, z, "operative_temp"),
                ZoneDiagnosticSensor(coordinator, entry, z, "solar_gain_w"),
                ZoneDiagnosticSensor(coordinator, entry, z, "ufh_power_w"),
                ZoneDiagnosticSensor(coordinator, entry, z, "internal_gain_w"),
                ZoneDiagnosticSensor(coordinator, entry, z, "disturbance_bias_w"),
                ZoneDiagnosticSensor(coordinator, entry, z, "predicted_6h_peak"),
            ]
        )
    entities.extend(
        [
            HubDiagnosticSensor(coordinator, entry, "active_flow_fraction"),
            HubDiagnosticSensor(coordinator, entry, "rolling_mae"),
            HubDiagnosticSensor(coordinator, entry, "luxtronik_writes_today"),
        ]
    )
    async_add_entities(entities)


class ZoneDiagnosticSensor(CoordinatorEntity[HydronicMPCCoordinator], SensorEntity):
    """Per-zone observer & MPC diagnostic sensor."""

    _attr_has_entity_name = True
    _attr_state_class = SensorStateClass.MEASUREMENT

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        zone: ZoneConfig,
        metric: str,
    ) -> None:
        super().__init__(coordinator)
        self._zone_id = zone.id
        self._metric = metric
        self._attr_unique_id = f"{entry.entry_id}_{zone.id}_{metric}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=coordinator.hub_name,
        )

        labels = {
            "slab_temp": f"{zone.name} Slab Temperature",
            "operative_temp": f"{zone.name} Operative Temperature",
            "solar_gain_w": f"{zone.name} Solar Gain",
            "ufh_power_w": f"{zone.name} UFH Power",
            "internal_gain_w": f"{zone.name} Internal Gain",
            "disturbance_bias_w": f"{zone.name} Disturbance Bias",
            "predicted_6h_peak": f"{zone.name} 6h Predicted Peak",
        }
        self._attr_name = labels[metric]

        if metric in ("solar_gain_w", "ufh_power_w", "internal_gain_w", "disturbance_bias_w"):
            self._attr_device_class = SensorDeviceClass.POWER
            self._attr_native_unit_of_measurement = UnitOfPower.WATT
        else:
            self._attr_device_class = SensorDeviceClass.TEMPERATURE
            self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS

    @property
    def native_value(self) -> float | None:
        data = self.coordinator.data
        if not data:
            return None
        est = data.estimates.get(self._zone_id)
        if not est:
            return None
        if self._metric == "slab_temp":
            return round(est.t_slab, 2)
        if self._metric == "operative_temp":
            return round(est.t_operative, 2)
        if self._metric == "solar_gain_w":
            return round(est.solar_gain_w, 1)
        if self._metric == "ufh_power_w":
            return round(est.ufh_power_w, 1)
        if self._metric == "internal_gain_w":
            return round(est.internal_gain_w, 1)
        if self._metric == "disturbance_bias_w":
            return round(est.d_bias_w, 1)
        if self._metric == "predicted_6h_peak":
            return round(data.decision.predicted_6h_peak_c.get(self._zone_id, est.t_air), 2)
        return None


class HubDiagnosticSensor(CoordinatorEntity[HydronicMPCCoordinator], SensorEntity):
    """System-wide hydraulic and observer diagnostic sensor."""

    _attr_has_entity_name = True
    _attr_state_class = SensorStateClass.MEASUREMENT

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        metric: str,
    ) -> None:
        super().__init__(coordinator)
        self._metric = metric
        self._attr_unique_id = f"{entry.entry_id}_hub_{metric}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=coordinator.hub_name,
        )
        if metric == "active_flow_fraction":
            self._attr_name = "Active Hydraulic Flow Fraction"
            self._attr_native_unit_of_measurement = PERCENTAGE
        elif metric == "rolling_mae":
            self._attr_name = "Observer Rolling Prediction MAE"
            self._attr_device_class = SensorDeviceClass.TEMPERATURE
            self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
        else:
            self._attr_name = "Luxtronik Writes Last 24h"

    @property
    def native_value(self) -> float | int | None:
        data = self.coordinator.data
        if not data:
            return None
        if self._metric == "active_flow_fraction":
            return round(data.decision.active_flow_fraction * 100.0, 1)
        if self._metric == "rolling_mae":
            return round(self.coordinator.observer.rolling_mae_c, 3)
        return data.luxtronik_writes_today
