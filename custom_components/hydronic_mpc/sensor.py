"""Diagnostic sensors for each zone and the central MPC hub."""
from __future__ import annotations

from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import PERCENTAGE, EntityCategory, UnitOfPower, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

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
            HubDiagnosticSensor(coordinator, entry, "weather_forecast_status"),
            HubDiagnosticSensor(coordinator, entry, "schedule_pv_status"),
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
        self._attr_device_info = coordinator.zone_device_info(zone)

        labels = {
            "slab_temp": "Slab Temperature",
            "operative_temp": "Operative Temperature",
            "solar_gain_w": "Solar Gain",
            "ufh_power_w": "UFH Power",
            "internal_gain_w": "Internal Gain",
            "disturbance_bias_w": "Disturbance Bias",
            "predicted_6h_peak": "6h Predicted Peak",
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
        self._attr_device_info = coordinator.hub_device_info()
        if metric == "active_flow_fraction":
            self._attr_name = "Active Hydraulic Flow Fraction"
            self._attr_native_unit_of_measurement = PERCENTAGE
        elif metric == "rolling_mae":
            self._attr_name = "Observer Rolling Prediction MAE"
            self._attr_device_class = SensorDeviceClass.TEMPERATURE
            self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
            self._attr_suggested_display_precision = 2
        elif metric == "weather_forecast_status":
            self._attr_name = "Weather Forecast Status"
            self._attr_state_class = None
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        elif metric == "schedule_pv_status":
            self._attr_name = "Schedule & PV Status"
            self._attr_state_class = None
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        else:
            self._attr_name = "Luxtronik Writes Last 24h"

    @property
    def native_value(self) -> float | int | str | None:
        data = self.coordinator.data
        if not data:
            return None
        if self._metric == "active_flow_fraction":
            return round(data.decision.active_flow_fraction * 100.0, 1)
        if self._metric == "rolling_mae":
            return round(self.coordinator.observer.rolling_mae_c, 3)
        if self._metric == "weather_forecast_status":
            return data.weather.status
        if self._metric == "schedule_pv_status":
            if not self.coordinator.night_setback_enabled:
                return "disabled"
            return data.decision.schedule_phase
        return data.luxtronik_writes_today

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data:
            return {}
        if self._metric == "schedule_pv_status":
            tuning = self.coordinator.system_config.tuning
            tel = data.telemetry
            return {
                "night_setback_enabled": self.coordinator.night_setback_enabled,
                "pv_power_w": round(tel.pv_power_w, 1) if tel.pv_power_w is not None else None,
                "grid_export_w": (
                    round(tel.grid_export_w, 1) if tel.grid_export_w is not None else None
                ),
                "pv_surplus_w": round(data.decision.pv_surplus_w, 1),
                "pv_forecast_peak_w": round(data.decision.pv_forecast_peak_w, 1),
                "evening_start_hour": tuning.evening_start_hour,
                "night_start_hour": tuning.night_start_hour,
                "morning_end_hour": tuning.morning_end_hour,
                "pv_installed_kwp": tuning.pv_installed_kwp,
            }
        if self._metric != "weather_forecast_status":
            return {}
        w = data.weather
        return {
            "weather_entity": w.weather_entity,
            "forecast_type": w.forecast_type,
            "forecast_steps": w.forecast_steps,
            "current_condition": w.current_condition,
            "current_cloud_pct": round(w.current_cloud_pct, 1) if w.current_cloud_pct is not None else None,
            "cloud_source": w.cloud_source,
            "forecast_has_cloud_pct": w.forecast_has_cloud_pct,
            "current_ghi_wm2": round(w.current_ghi_wm2, 1),
            "outdoor_temp_c": round(w.outdoor_temp_c, 2),
            "outdoor_temp_valid": w.outdoor_temp_valid,
            "solar_override_entity": w.solar_override_entity,
            "solar_override_wm2": (
                round(w.solar_override_wm2, 1) if w.solar_override_wm2 is not None else None
            ),
            "last_error": w.last_error,
        }
