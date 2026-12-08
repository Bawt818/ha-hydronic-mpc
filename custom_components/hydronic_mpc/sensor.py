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
                ZoneDiagnosticSensor(coordinator, entry, z, "decision_reason"),
            ]
        )
    entities.extend(
        [
            HubDiagnosticSensor(coordinator, entry, "active_flow_fraction"),
            HubDiagnosticSensor(coordinator, entry, "rolling_mae"),
            HubDiagnosticSensor(coordinator, entry, "mae_30m"),
            HubDiagnosticSensor(coordinator, entry, "mae_1h"),
            HubDiagnosticSensor(coordinator, entry, "mae_2h"),
            HubDiagnosticSensor(coordinator, entry, "mae_4h"),
            HubDiagnosticSensor(coordinator, entry, "required_water_temp"),
            HubDiagnosticSensor(coordinator, entry, "hp_writes_today"),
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
            "decision_reason": "Decision Reason",
        }
        self._attr_name = labels[metric]

        if metric == "decision_reason":
            self._attr_state_class = None
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        elif metric in ("solar_gain_w", "ufh_power_w", "internal_gain_w", "disturbance_bias_w"):
            self._attr_device_class = SensorDeviceClass.POWER
            self._attr_native_unit_of_measurement = UnitOfPower.WATT
        else:
            self._attr_device_class = SensorDeviceClass.TEMPERATURE
            self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS

    @property
    def native_value(self) -> float | str | None:
        data = self.coordinator.data
        if not data:
            return None
        if self._metric == "decision_reason":
            return data.decision.zone_reasons.get(self._zone_id, "unknown")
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
        return None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data or self._metric != "decision_reason":
            return {}
        est = data.estimates.get(self._zone_id)
        coast_peak = data.decision.coast_6h_peak_c.get(
            self._zone_id, est.t_operative if est else None
        )
        return {
            "recommended_valve": data.decision.recommended_valves.get(self._zone_id, False),
            "effective_lower_c": data.decision.effective_lower_target_c.get(self._zone_id),
            "effective_upper_c": data.decision.effective_upper_target_c.get(self._zone_id),
            "coast_6h_peak_c": round(coast_peak, 2) if coast_peak is not None else None,
            "schedule_phase": data.decision.schedule_phase,
            "schedule_source": self.coordinator.zone_schedule_sources.get(self._zone_id),
            "next_schedule_change": self.coordinator.zone_next_schedule_change.get(self._zone_id),
        }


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
        elif metric in ("mae_30m", "mae_1h", "mae_2h", "mae_4h"):
            horizon_label = metric.removeprefix("mae_")
            self._attr_name = f"Open-Loop Prediction MAE ({horizon_label})"
            self._attr_device_class = SensorDeviceClass.TEMPERATURE
            self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
            self._attr_suggested_display_precision = 2
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        elif metric == "required_water_temp":
            self._attr_name = "Required Water Temperature"
            self._attr_device_class = SensorDeviceClass.TEMPERATURE
            self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
            self._attr_suggested_display_precision = 1
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        elif metric == "weather_forecast_status":
            self._attr_name = "Weather Forecast Status"
            self._attr_state_class = None
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        elif metric == "schedule_pv_status":
            self._attr_name = "Schedule & PV Status"
            self._attr_state_class = None
            self._attr_entity_category = EntityCategory.DIAGNOSTIC
        else:
            self._attr_name = "Heat Pump Curve Writes Last 24h"

    @property
    def native_value(self) -> float | int | str | None:
        data = self.coordinator.data
        if not data:
            return None
        if self._metric == "active_flow_fraction":
            return round(data.decision.active_flow_fraction * 100.0, 1)
        if self._metric == "rolling_mae":
            return round(self.coordinator.observer.rolling_mae_c, 3)
        if self._metric in ("mae_30m", "mae_1h", "mae_2h", "mae_4h"):
            h_key = self._metric.removeprefix("mae_")
            return round(self.coordinator.observer.horizon_mae_c.get(h_key, 0.0), 3)
        if self._metric == "required_water_temp":
            req = data.decision.required_water_temp_c
            return round(req, 1) if req is not None else None
        if self._metric == "weather_forecast_status":
            return data.weather.status
        if self._metric == "schedule_pv_status":
            if not self.coordinator.night_setback_enabled:
                return "disabled"
            return data.decision.schedule_phase
        return data.hp_writes_today

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data:
            return {}
        if self._metric == "active_flow_fraction":
            cfg = self.coordinator.system_config
            tuning = cfg.tuning
            dec = data.decision
            tel = data.telemetry
            total_w = (
                max(0.0, tuning.always_on_weight)
                + sum(z.hydraulic_weight for z in cfg.zones)
                + sum(u.hydraulic_weight for u in cfg.uncontrolled_zones)
            )
            return {
                "always_on_weight": round(max(0.0, tuning.always_on_weight), 2),
                "open_controlled_weight": round(dec.open_controlled_weight, 2),
                "open_uncontrolled_weight": round(dec.open_uncontrolled_weight, 2),
                "total_hydraulic_weight": round(total_w, 2),
                "min_safe_flow_weight": round(max(0.0, tuning.min_safe_flow_weight), 2),
                "min_safe_flow_mode": tuning.min_safe_flow_mode,
                "min_safe_flow_active": dec.min_safe_flow_active,
                "uncontrolled_zones_open": {
                    u.id: bool(tel.uncontrolled_valve_open.get(u.id, False))
                    for u in cfg.uncontrolled_zones
                },
            }
        if self._metric == "rolling_mae":
            obs = self.coordinator.observer
            return {
                "mae_30m_c": round(obs.horizon_mae_c.get("30m", 0.0), 3),
                "mae_1h_c": round(obs.horizon_mae_c.get("1h", 0.0), 3),
                "mae_2h_c": round(obs.horizon_mae_c.get("2h", 0.0), 3),
                "mae_4h_c": round(obs.horizon_mae_c.get("4h", 0.0), 3),
                "u_out_scale": {k: round(v, 3) for k, v in obs.u_out_scale.items()},
                "solar_mult": {k: round(v, 3) for k, v in obs.solar_mult.items()},
            }
        if self._metric in ("mae_30m", "mae_1h", "mae_2h", "mae_4h"):
            h_key = self._metric.removeprefix("mae_")
            z_map = self.coordinator.observer.zone_horizon_mae_c.get(h_key, {})
            return {
                "horizon": h_key,
                "zone_mae_c": {k: round(v, 3) for k, v in z_map.items()},
            }
        if self._metric == "required_water_temp":
            tel = data.telemetry
            dec = data.decision
            tuning = self.coordinator.system_config.tuning
            return {
                "hp_modulation_type": tuning.hp_modulation_type,
                "hp_target_temp_ref": tuning.hp_target_temp_ref,
                "hp_control_reason": dec.hp_control_reason,
                "hp_target_temp_c": (
                    round(tel.hp_target_temp, 1) if tel.hp_target_temp is not None else None
                ),
                "hp_offset_k": tel.hp_offset_k,
                "hp_base_offset_k": dec.hp_base_offset_k,
                "hp_pulse_offset_k": dec.hp_pulse_offset_k,
                "recommended_hp_offset_k": dec.recommended_hp_offset_k,
                "cycle_fatigue_min": tel.cycle_fatigue_min,
                "cycle_trim_active": dec.cycle_trim_active,
                "cycle_trim_offset_k": dec.cycle_trim_offset_k,
                "brine_in_temp_c": (
                    round(tel.brine_in_temp, 2) if tel.brine_in_temp is not None else None
                ),
                "post_dhw_bonus_active": dec.post_dhw_bonus_active,
                "minutes_since_dhw_end": (
                    round(tel.seconds_since_dhw_end / 60.0, 1)
                    if tel.seconds_since_dhw_end is not None
                    else None
                ),
            }
        if self._metric == "schedule_pv_status":
            tuning = self.coordinator.system_config.tuning
            tel = data.telemetry
            return {
                "night_setback_enabled": self.coordinator.night_setback_enabled,
                "adaptive_cold_setback_enabled": self.coordinator.adaptive_cold_setback_enabled,
                "zone_schedule_sources": dict(self.coordinator.zone_schedule_sources),
                "zone_next_schedule_change": dict(self.coordinator.zone_next_schedule_change),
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
            "forecast_cached": w.forecast_cached,
            "forecast_age_min": (
                round(w.forecast_age_s / 60.0, 1) if w.forecast_age_s is not None else None
            ),
            "last_error": w.last_error,
        }
