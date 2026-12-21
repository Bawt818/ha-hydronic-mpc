"""Binary sensors exposing recommended valve state, dew-point lockouts, and hub thermal demand."""
from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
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
    """Set up hub and per-zone binary sensors."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    entities: list[BinarySensorEntity] = [
        HubThermalDemandBinarySensor(coordinator, entry),
        HubFallbackProblemBinarySensor(coordinator, entry),
    ]
    for z in coordinator.system_config.zones:
        entities.append(ZoneValveBinarySensor(coordinator, entry, z, "recommended_valve"))
        entities.append(ZoneValveBinarySensor(coordinator, entry, z, "dew_point_guard"))
    async_add_entities(entities)


class HubThermalDemandBinarySensor(
    CoordinatorEntity[HydronicMPCCoordinator], BinarySensorEntity
):
    """Indicates whether any controlled or uncontrolled zone currently has active thermal demand."""

    _attr_has_entity_name = True
    _attr_name = "Thermal Demand"
    _attr_device_class = BinarySensorDeviceClass.RUNNING

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
    ) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_hub_thermal_demand"
        self._attr_device_info = coordinator.hub_device_info()

    @property
    def is_on(self) -> bool | None:
        data = self.coordinator.data
        if not data:
            return None
        return bool(data.decision.thermal_demand)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data:
            return {}
        cfg = self.coordinator.system_config
        tuning = cfg.tuning
        dec = data.decision
        tel = data.telemetry
        demand_zones = [
            z.id
            for z in cfg.zones
            if dec.recommended_valves.get(z.id, False)
            and dec.zone_reasons.get(z.id) != "min_safe_flow_hold"
        ]
        safe_hold_zones = [
            z.id
            for z in cfg.zones
            if dec.recommended_valves.get(z.id, False)
            and dec.zone_reasons.get(z.id) == "min_safe_flow_hold"
        ]
        open_unctrl = [
            u.id
            for u in cfg.uncontrolled_zones
            if tel.uncontrolled_valve_open.get(u.id, False)
        ]
        return {
            "heat_source_type": tuning.heat_source_type,
            "season_mode": dec.season_mode,
            "min_safe_flow_active": dec.min_safe_flow_active,
            "min_safe_flow_weight": tuning.min_safe_flow_weight,
            "min_safe_flow_mode": tuning.min_safe_flow_mode,
            "always_on_weight": tuning.always_on_weight,
            "open_controlled_weight": round(dec.open_controlled_weight, 2),
            "open_uncontrolled_weight": round(dec.open_uncontrolled_weight, 2),
            "controlled_demand_zones": demand_zones,
            "safe_flow_hold_zones": safe_hold_zones,
            "open_uncontrolled_zones": open_unctrl,
        }


class HubFallbackProblemBinarySensor(
    CoordinatorEntity[HydronicMPCCoordinator], BinarySensorEntity
):
    """PROBLEM sensor indicating fallback hysteresis mode due to sensor loss or solver error."""

    _attr_has_entity_name = True
    _attr_name = "Fallback Mode"
    _attr_device_class = BinarySensorDeviceClass.PROBLEM

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
    ) -> None:
        super().__init__(coordinator)
        self._attr_unique_id = f"{entry.entry_id}_hub_fallback_mode"
        self._attr_device_info = coordinator.hub_device_info()

    @property
    def is_on(self) -> bool | None:
        data = self.coordinator.data
        if not data:
            return None
        return bool(data.fallback_active)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data:
            return {}
        cfg = self.coordinator.system_config
        name_map = {z.id: z.name for z in cfg.zones}
        degraded = list(data.degraded_zones)
        return {
            "fallback_reason": data.fallback_reason,
            "degraded_zones": degraded,
            "degraded_zone_names": [name_map.get(zid, zid) for zid in degraded],
            "sensor_unavailable_timeout_minutes": cfg.tuning.sensor_unavailable_timeout_minutes,
            "fallback_hysteresis_c": cfg.tuning.fallback_hysteresis_c,
            "solver_error": data.solver_error,
            "consecutive_solver_errors": data.consecutive_solver_errors,
            "last_solver_error_utc": (
                data.last_solver_error_utc.isoformat()
                if data.last_solver_error_utc is not None
                else None
            ),
            "zone_reasons": dict(data.decision.zone_reasons),
        }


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
        self._attr_device_info = coordinator.zone_device_info(zone)
        if kind == "recommended_valve":
            self._attr_name = "Recommended Valve"
            self._attr_device_class = BinarySensorDeviceClass.OPENING
        else:
            self._attr_name = "Dew Point Guard Active"
            self._attr_device_class = BinarySensorDeviceClass.PROBLEM

    @property
    def is_on(self) -> bool | None:
        data = self.coordinator.data
        if not data:
            return None
        if self._kind == "recommended_valve":
            return bool(data.decision.recommended_valves.get(self._zone_id, False))
        return bool(data.decision.dew_point_locked.get(self._zone_id, False))

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        if self._kind != "dew_point_guard_active":
            return {}
        data = self.coordinator.data
        if not data:
            return {}
        est = data.estimates.get(self._zone_id)
        if not est:
            return {}
        return {
            "dew_point_c": round(est.dew_point_c, 2) if est.dew_point_c is not None else None
        }
