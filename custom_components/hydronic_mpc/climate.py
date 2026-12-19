"""Climate entities (one per controlled UFH zone) for Hydronic Coupled MPC."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from homeassistant.components.climate import (
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_TEMPERATURE, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import PRESET_COMFORT, PRESET_ECO, PRESET_MODES
from .coordinator import HydronicMPCCoordinator
from .engine.heat_source import is_defrost_active, is_heating_active
from .engine.models import ZoneConfig


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up one climate entity per configured zone."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    async_add_entities(
        [HydronicZoneClimate(coordinator, entry, z) for z in coordinator.system_config.zones]
    )


class HydronicZoneClimate(CoordinatorEntity[HydronicMPCCoordinator], ClimateEntity):
    """Coupled MPC thermostat representing a controlled UFH zone."""

    _attr_has_entity_name = True
    _unrecorded_attributes = frozenset({"forecast"})
    _attr_native_temperature_unit = UnitOfTemperature.CELSIUS
    _attr_target_temperature_step = 0.1
    _attr_min_temp = 15.0
    _attr_max_temp = 28.0
    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.COOL, HVACMode.OFF]
    _attr_preset_modes = PRESET_MODES
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.PRESET_MODE
        | ClimateEntityFeature.TURN_ON
        | ClimateEntityFeature.TURN_OFF
    )

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        zone: ZoneConfig,
    ) -> None:
        super().__init__(coordinator)
        self._entry = entry
        self._zone_id = zone.id
        self._attr_unique_id = f"{entry.entry_id}_{zone.id}_climate"
        self._attr_name = None
        self._attr_device_info = coordinator.zone_device_info(zone)

    @property
    def hvac_mode(self) -> HVACMode:
        mode = self.coordinator.zone_hvac_modes.get(self._zone_id, "heat")
        if mode == "cool":
            return HVACMode.COOL
        if mode == "off":
            return HVACMode.OFF
        return HVACMode.HEAT

    @property
    def native_current_temperature(self) -> float | None:
        data = self.coordinator.data
        if not data:
            return None
        est = data.estimates.get(self._zone_id)
        return round(est.t_operative, 2) if est else None

    @property
    def preset_mode(self) -> str:
        return self.coordinator.zone_preset_modes.get(self._zone_id, PRESET_COMFORT)

    @property
    def native_target_temperature(self) -> float | None:
        mode = "cool" if self.hvac_mode == HVACMode.COOL else "heat"
        return self.coordinator.get_zone_preset_temp(self._zone_id, mode, self.preset_mode)

    @property
    def hvac_action(self) -> HVACAction:
        if self.hvac_mode == HVACMode.OFF:
            return HVACAction.OFF
        data = self.coordinator.data
        if not data:
            return HVACAction.IDLE
        if data.decision.zone_reasons.get(self._zone_id) == "valve_exercise":
            return HVACAction.IDLE
        valve_rec = data.decision.recommended_valves.get(self._zone_id, False)
        valve_actual = data.telemetry.valve_open.get(self._zone_id, False)
        is_open = valve_rec if not self.coordinator.shadow_mode else valve_actual
        if data.decision.season_mode == "cooling":
            return HVACAction.COOLING if is_open else HVACAction.IDLE
        profile = self.coordinator.system_config.tuning.heat_source_profile
        tel = data.telemetry
        defrost_now = is_defrost_active(
            profile, defrost_on=tel.hp_defrost_on, hp_status=tel.hp_status
        )
        heating_now = is_heating_active(
            profile,
            active_on=tel.compressor_on,
            hp_status=tel.hp_status,
            has_active_entity=tel.has_active_entity,
            has_status_entity=tel.has_status_entity,
            cooling_active=tel.cooling_active,
            defrost_active=defrost_now,
            flow_in_temp=tel.flow_in_temp,
            flow_out_temp=tel.flow_out_temp,
        )
        if is_open and heating_now:
            return HVACAction.HEATING
        return HVACAction.IDLE

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data:
            return {}
        est = data.estimates.get(self._zone_id)
        if not est:
            return {}
        traj = data.decision.predicted_trajectory_c.get(self._zone_id) or []
        step_min = max(1, int(data.decision.trajectory_step_minutes))
        forecast = [
            {
                "datetime": (data.timestamp_utc + timedelta(minutes=idx * step_min)).isoformat(),
                "temperature": round(val, 2),
            }
            for idx, val in enumerate(traj)
        ]
        return {
            "operative_temperature": round(est.t_operative, 2),
            "air_temperature": round(est.t_air, 2),
            "estimated_slab_temperature": round(est.t_slab, 2),
            "forecast": forecast,
            "envelope_radiant_offset_c": round(est.env_radiant_offset_c, 2),
            "disturbance_bias_w": round(est.d_bias_w, 1),
            "solar_gain_w": round(est.solar_gain_w, 1),
            "ufh_power_w": round(est.ufh_power_w, 1),
            "internal_gain_w": round(est.internal_gain_w, 1),
            "predicted_6h_peak_c": round(
                data.decision.predicted_6h_peak_c.get(self._zone_id, est.t_air), 2
            ),
            "coast_6h_peak_c": round(
                data.decision.coast_6h_peak_c.get(self._zone_id, est.t_operative), 2
            ),
            "decision_reason": data.decision.zone_reasons.get(self._zone_id),
            "recommended_valve": data.decision.recommended_valves.get(self._zone_id, False),
            "shadow_mode": self.coordinator.shadow_mode,
            "dew_point_c": round(est.dew_point_c, 2) if est.dew_point_c is not None else None,
            "dew_point_guard_active": data.decision.dew_point_locked.get(self._zone_id, False),
            "sensor_healthy": est.sensor_healthy,
            "schedule_phase": data.decision.schedule_phase,
            "preset_mode": self.preset_mode,
            "eco_temperature_c": round(
                self.coordinator.get_zone_preset_temp(
                    self._zone_id,
                    "cool" if self.hvac_mode == HVACMode.COOL else "heat",
                    PRESET_ECO,
                ),
                1,
            ),
            "schedule_source": self.coordinator.zone_schedule_sources.get(self._zone_id),
            "next_schedule_change": self.coordinator.zone_next_schedule_change.get(self._zone_id),
            "effective_lower_target_c": data.decision.effective_lower_target_c.get(self._zone_id),
            "effective_upper_target_c": data.decision.effective_upper_target_c.get(self._zone_id),
        }

    async def async_set_temperature(self, **kwargs: Any) -> None:
        temp = kwargs.get(ATTR_TEMPERATURE)
        if temp is not None:
            mode = "cool" if self.hvac_mode == HVACMode.COOL else "heat"
            await self.coordinator.async_set_zone_target(self._zone_id, float(temp), mode=mode)

    async def async_set_preset_mode(self, preset_mode: str) -> None:
        await self.coordinator.async_set_zone_preset(self._zone_id, preset_mode)

    async def async_set_hvac_mode(self, hvac_mode: HVACMode) -> None:
        await self.coordinator.async_set_zone_hvac_mode(self._zone_id, hvac_mode.value)
