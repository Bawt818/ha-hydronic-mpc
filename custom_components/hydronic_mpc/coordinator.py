"""DataUpdateCoordinator bridging Home Assistant telemetry and the MPC engine."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import math
from typing import Any, Callable
from zoneinfo import ZoneInfo

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator

from .const import (
    CONF_BRINE_IN_ENTITY,
    CONF_CLOUD_COVERAGE_ENTITY,
    CONF_COMPRESSOR_ENTITY,
    CONF_COOLING_ACTIVE_ENTITY,
    CONF_COUPLINGS,
    CONF_FLOW_IN_ENTITY,
    CONF_FLOW_OUT_ENTITY,
    CONF_GAINS,
    CONF_GRID_EXPORT_ENTITY,
    CONF_HP_HEAT_OUTPUT_ENTITY,
    CONF_HP_OFFSET_ENTITY,
    CONF_HP_STATUS_ENTITY,
    CONF_HP_TARGET_TEMP_ENTITY,
    CONF_HUB,
    CONF_HUB_NAME,
    CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY,
    CONF_OUTDOOR_TEMP_ENTITY,
    CONF_PV_FORECAST_ENTITIES,
    CONF_PV_POWER_ENTITY,
    CONF_SCHEDULE_ENTITY,
    CONF_SOLAR_IRRADIANCE_ENTITY,
    CONF_TUNING,
    CONF_UNCONTROLLED_ZONES,
    CONF_WEATHER_ENTITY,
    CONF_WINDOWS,
    CONF_ZONES,
    DEFAULT_ALWAYS_ON_WEIGHT,
    DEFAULT_HUB_NAME,
    DEFAULT_MIN_SAFE_FLOW,
    DEFAULT_NOMINAL_HP_POWER_W,
    DOMAIN,
    MIN_SAFE_FLOW_ALWAYS,
    PRESET_COMFORT,
    PRESET_ECO,
    PRESET_MODES,
    SEASON_AUTO,
    STORAGE_KEY_PREFIX,
    STORAGE_VERSION,
    UPDATE_INTERVAL_MINUTES,
)
from .engine.models import (
    ControlDecision,
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
    ZoneConfig,
    ZoneEstimate,
)
from .engine.mpc.horizon import DHW_STATUSES as _DHW_STATUSES
from .engine.observer import CoupledThermalObserver
from .engine.optimizer import HydronicMPCOptimizer
from .engine.schedule import (
    ZoneScheduleStep,
    build_zone_schedule_horizon,
    evaluate_ha_schedule_at,
    make_scheduler_card_evaluator,
)
from .engine.solar import compute_zone_solar_watts, solar_position

_LOGGER = logging.getLogger(__name__)
_UNAVAILABLE = {"unavailable", "unknown", "none", ""}


@dataclass
class WeatherDiagnostics:
    """Weather, cloud, and solar telemetry diagnostics exposed to HA."""

    status: str
    weather_entity: str | None
    forecast_type: str
    forecast_steps: int
    current_condition: str | None
    current_cloud_pct: float | None
    cloud_source: str
    forecast_has_cloud_pct: bool
    current_ghi_wm2: float
    outdoor_temp_c: float
    outdoor_temp_valid: bool
    solar_override_entity: str | None
    solar_override_wm2: float | None
    last_error: str | None = None


@dataclass
class CoordinatorData:
    """Latest snapshot exposed to all HA platform entities."""

    estimates: dict[str, ZoneEstimate]
    decision: ControlDecision
    telemetry: TelemetrySnapshot
    timestamp_utc: datetime
    hp_writes_today: int
    weather: WeatherDiagnostics


class HydronicMPCCoordinator(DataUpdateCoordinator[CoordinatorData]):
    """Centralized coordinator executing observer + horizon MPC every 5 minutes."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        super().__init__(
            hass,
            _LOGGER,
            name=f"{DOMAIN}_{entry.entry_id}",
            update_interval=timedelta(minutes=UPDATE_INTERVAL_MINUTES),
        )
        self.entry = entry
        self.hub_name: str = str(self._hub_val(CONF_HUB_NAME, DEFAULT_HUB_NAME) or DEFAULT_HUB_NAME)
        self.system_config: SystemConfig = self._build_system_config()

        self.observer = CoupledThermalObserver(self.system_config)
        self.optimizer = HydronicMPCOptimizer()

        self.shadow_mode: bool = True
        self.hp_curve_control_enabled: bool = False
        self.night_setback_enabled: bool = False
        self.adaptive_cold_setback_enabled: bool = True
        self.season_mode: str = SEASON_AUTO
        self.zone_targets_heat: dict[str, float] = {
            z.id: z.target_heat_c for z in self.system_config.zones
        }
        self.zone_eco_targets_heat: dict[str, float] = {
            z.id: round(
                z.eco_heat_c if z.eco_heat_c is not None else max(15.0, z.target_heat_c - z.night_setback_c),
                1,
            )
            for z in self.system_config.zones
        }
        self.zone_targets_cool: dict[str, float] = {
            z.id: z.target_cool_c for z in self.system_config.zones
        }
        self.zone_eco_targets_cool: dict[str, float] = {
            z.id: round(
                z.eco_cool_c if z.eco_cool_c is not None else min(28.0, z.target_cool_c + 1.0),
                1,
            )
            for z in self.system_config.zones
        }
        self.zone_preset_modes: dict[str, str] = {
            z.id: PRESET_COMFORT for z in self.system_config.zones
        }
        self._last_sched_mode: dict[str, str] = {}
        self.zone_schedule_sources: dict[str, str] = {}
        self.zone_next_schedule_change: dict[str, str | None] = {}
        self.zone_hvac_modes: dict[str, str] = {
            z.id: z.hvac_mode for z in self.system_config.zones
        }

        self.last_valve_change_ts: dict[str, float] = {}
        self.hp_write_history: list[float] = []
        self._last_tick_ts: float | None = None
        self._tick_count: int = 0
        self._heating_started_ts: float | None = None
        self._comp_started_ts: float | None = None
        self._was_comp_on: bool = False
        self._comp_stopped_ts: float | None = None
        self._was_dhw_active: bool = False
        self._dhw_ended_ts: float | None = None
        self._cycle_fatigue_min: float = 0.0
        self._fatigue_last_ts: float | None = None
        self._cycle_trim_active: bool = False
        self._cycle_trim_offset_k: float | None = None
        self._last_known_valves: dict[str, bool] = {}
        self._last_known_uncontrolled_valves: dict[str, bool] = {}
        self._last_comp_on: bool = False
        self._last_hp_status: str = "no_request"
        self._last_cooling_active: bool = False
        self._last_valid_outdoor_temp: float | None = None
        self._shadow_valves: dict[str, bool] | None = None
        self._shadow_last_change_ts: dict[str, float] = {}
        self._unsub_listeners: list[Callable[[], None]] = []
        self._debounce_handle: Any = None
        self.hub_device_id: str | None = None

        self._store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"{STORAGE_KEY_PREFIX}_{entry.entry_id}"
        )

    def hub_device_info(self) -> DeviceInfo:
        """Return DeviceInfo for the central Hydronic Coupled MPC hub device."""
        return DeviceInfo(
            identifiers={(DOMAIN, self.entry.entry_id)},
            name=self.hub_name,
            manufacturer="Hydronic Coupled MPC",
            model="Centralized MPC Hub",
            entry_type=DeviceEntryType.SERVICE,
        )

    def zone_device_info(self, zone: ZoneConfig) -> DeviceInfo:
        """Return child DeviceInfo for an individual zone thermostat and diagnostics."""
        info_kwargs: dict[str, Any] = {
            "identifiers": {(DOMAIN, f"{self.entry.entry_id}_{zone.id}")},
            "name": f"MPC {zone.name}",
            "manufacturer": "Hydronic Coupled MPC",
            "model": "Coupled UFH Zone Thermostat",
        }
        if self.hub_device_id:
            info_kwargs["via_device_id"] = self.hub_device_id
        return DeviceInfo(**info_kwargs)

    def _hub_val(self, key: str, default: Any = None) -> Any:
        hub_opts = self.entry.options.get(CONF_HUB, {})
        if isinstance(hub_opts, dict) and key in hub_opts and hub_opts[key] not in (None, ""):
            return hub_opts[key]
        if key in self.entry.data and self.entry.data[key] not in (None, ""):
            return self.entry.data[key]
        if key == CONF_HP_OFFSET_ENTITY:
            if (
                isinstance(hub_opts, dict)
                and CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY in hub_opts
                and hub_opts[CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY] not in (None, "")
            ):
                return hub_opts[CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY]
            legacy_data = self.entry.data.get(CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY)
            if legacy_data not in (None, ""):
                return legacy_data
        return default

    def _merged_section(self, key: str, default: Any) -> Any:
        if key in self.entry.options:
            return self.entry.options[key]
        return self.entry.data.get(key, default)

    def _build_system_config(self) -> SystemConfig:
        tuning = dict(self._merged_section(CONF_TUNING, {}))
        tuning.setdefault(
            "always_on_weight",
            self._hub_val("always_on_weight", DEFAULT_ALWAYS_ON_WEIGHT),
        )
        tuning.setdefault(
            "nominal_hp_power_w",
            self._hub_val("nominal_hp_power_w", DEFAULT_NOMINAL_HP_POWER_W),
        )
        tuning.setdefault(
            "min_safe_flow_weight",
            self._hub_val("min_safe_flow_weight", DEFAULT_MIN_SAFE_FLOW),
        )
        tuning.setdefault(
            "min_safe_flow_mode",
            self._hub_val("min_safe_flow_mode", MIN_SAFE_FLOW_ALWAYS),
        )
        raw_cfg = {
            "latitude": getattr(self.hass.config, "latitude", 52.23),
            "longitude": getattr(self.hass.config, "longitude", 21.01),
            "zones": self._merged_section(CONF_ZONES, []),
            "uncontrolled_zones": self._merged_section(CONF_UNCONTROLLED_ZONES, []),
            "windows": self._merged_section(CONF_WINDOWS, []),
            "gains": self._merged_section(CONF_GAINS, []),
            "couplings": self._merged_section(CONF_COUPLINGS, []),
            "tuning": tuning,
        }
        return SystemConfig.from_dict(raw_cfg)

    async def async_load_storage(self) -> None:
        """Restore persisted observer states, targets, and write budget."""
        stored = await self._store.async_load()
        if not stored:
            return
        if "observer" in stored:
            self.observer = CoupledThermalObserver.from_dict(
                self.system_config, stored["observer"]
            )
        self.shadow_mode = bool(stored.get("shadow_mode", True))
        self.hp_curve_control_enabled = bool(
            stored.get(
                "hp_curve_control_enabled",
                stored.get("luxtronik_nudge_enabled", False),
            )
        )
        self.night_setback_enabled = bool(stored.get("night_setback_enabled", False))
        self.adaptive_cold_setback_enabled = bool(stored.get("adaptive_cold_setback_enabled", True))
        self.season_mode = str(stored.get("season_mode", SEASON_AUTO))
        for zid, val in stored.get("zone_targets_heat", {}).items():
            if zid in self.zone_targets_heat:
                self.zone_targets_heat[zid] = float(val)
        for zid, val in stored.get("zone_eco_targets_heat", {}).items():
            if zid in self.zone_eco_targets_heat:
                self.zone_eco_targets_heat[zid] = float(val)
        for zid, val in stored.get("zone_targets_cool", {}).items():
            if zid in self.zone_targets_cool:
                self.zone_targets_cool[zid] = float(val)
        for zid, val in stored.get("zone_eco_targets_cool", {}).items():
            if zid in self.zone_eco_targets_cool:
                self.zone_eco_targets_cool[zid] = float(val)
        for zid, val in stored.get("zone_preset_modes", {}).items():
            if zid in self.zone_preset_modes and str(val) in PRESET_MODES:
                self.zone_preset_modes[zid] = str(val)
        for zid, val in stored.get("last_sched_mode", {}).items():
            if zid in self.zone_targets_heat and str(val) in PRESET_MODES:
                self._last_sched_mode[zid] = str(val)
        for zid, val in stored.get("zone_hvac_modes", {}).items():
            if zid in self.zone_hvac_modes:
                self.zone_hvac_modes[zid] = str(val)
        self.last_valve_change_ts = {
            str(k): float(v) for k, v in stored.get("last_valve_change_ts", {}).items()
        }
        now_ts = datetime.now(timezone.utc).timestamp()
        raw_writes = stored.get("hp_write_history")
        if raw_writes is None:
            raw_writes = stored.get("luxtronik_write_history", [])
        self.hp_write_history = [
            float(ts)
            for ts in raw_writes
            if (now_ts - float(ts)) < 86400.0
        ]
        self._cycle_trim_active = bool(
            stored.get("cycle_trim_active", stored.get("brine_trim_active", False))
        )
        raw_trim_off = stored.get("cycle_trim_offset_k")
        if raw_trim_off is None:
            raw_trim_off = stored.get("brine_trim_offset_k")
        self._cycle_trim_offset_k = float(raw_trim_off) if raw_trim_off is not None else None
        raw_fatigue = stored.get("cycle_fatigue_min")
        self._cycle_fatigue_min = max(0.0, float(raw_fatigue)) if raw_fatigue is not None else 0.0
        raw_fatigue_ts = stored.get("fatigue_last_ts")
        self._fatigue_last_ts = float(raw_fatigue_ts) if raw_fatigue_ts is not None else None
        raw_stop_ts = stored.get("comp_stopped_ts")
        self._comp_stopped_ts = float(raw_stop_ts) if raw_stop_ts is not None else None
        if stored.get("was_comp_on"):
            raw_comp_start = stored.get("comp_started_ts")
            if raw_comp_start is not None and 0.0 <= (now_ts - float(raw_comp_start)) < 43200.0:
                self._comp_started_ts = float(raw_comp_start)
            raw_heat_start = stored.get("heating_started_ts")
            if raw_heat_start is not None and 0.0 <= (now_ts - float(raw_heat_start)) < 43200.0:
                self._heating_started_ts = float(raw_heat_start)
            self._was_comp_on = bool(stored.get("was_comp_on", True))
        raw_dhw_ts = stored.get("dhw_ended_ts")
        self._dhw_ended_ts = float(raw_dhw_ts) if raw_dhw_ts is not None else None
        raw_out_temp = stored.get("last_valid_outdoor_temp")
        self._last_valid_outdoor_temp = float(raw_out_temp) if raw_out_temp is not None else None
        self._apply_runtime_zone_overrides()

    async def async_save_storage(self) -> None:
        """Persist observer state and runtime settings to HA storage."""
        now_ts = datetime.now(timezone.utc).timestamp()
        self.hp_write_history = [
            ts for ts in self.hp_write_history if (now_ts - ts) < 86400.0
        ]
        await self._store.async_save(
            {
                "observer": self.observer.to_dict(),
                "shadow_mode": self.shadow_mode,
                "hp_curve_control_enabled": self.hp_curve_control_enabled,
                "night_setback_enabled": self.night_setback_enabled,
                "adaptive_cold_setback_enabled": self.adaptive_cold_setback_enabled,
                "season_mode": self.season_mode,
                "zone_targets_heat": self.zone_targets_heat,
                "zone_eco_targets_heat": self.zone_eco_targets_heat,
                "zone_targets_cool": self.zone_targets_cool,
                "zone_eco_targets_cool": self.zone_eco_targets_cool,
                "zone_preset_modes": self.zone_preset_modes,
                "last_sched_mode": self._last_sched_mode,
                "zone_hvac_modes": self.zone_hvac_modes,
                "last_valve_change_ts": self.last_valve_change_ts,
                "hp_write_history": self.hp_write_history,
                "cycle_trim_active": self._cycle_trim_active,
                "cycle_trim_offset_k": self._cycle_trim_offset_k,
                "cycle_fatigue_min": self._cycle_fatigue_min,
                "fatigue_last_ts": self._fatigue_last_ts,
                "comp_stopped_ts": self._comp_stopped_ts,
                "comp_started_ts": self._comp_started_ts,
                "heating_started_ts": self._heating_started_ts,
                "was_comp_on": self._was_comp_on,
                "dhw_ended_ts": self._dhw_ended_ts,
                "last_valid_outdoor_temp": self._last_valid_outdoor_temp,
            }
        )

    @property
    def cooling_configured(self) -> bool:
        """Return True when a cooling active/mode entity is configured on the hub."""
        return bool(self._hub_val(CONF_COOLING_ACTIVE_ENTITY))

    def get_zone_preset_temp(self, zone_id: str, mode: str, preset: str) -> float:
        """Return Comfort or Eco setpoint (°C) for heating or cooling."""
        is_eco = str(preset).lower() == PRESET_ECO
        if str(mode).lower() == "cool":
            if is_eco:
                return self.zone_eco_targets_cool.get(zone_id, 24.5)
            return self.zone_targets_cool.get(zone_id, 23.5)
        if is_eco:
            return self.zone_eco_targets_heat.get(zone_id, 21.0)
        return self.zone_targets_heat.get(zone_id, 21.5)

    def _apply_runtime_zone_overrides(self) -> None:
        for z in self.system_config.zones:
            z.target_heat_c = self.zone_targets_heat.get(z.id, z.target_heat_c)
            z.target_cool_c = self.zone_targets_cool.get(z.id, z.target_cool_c)
            z.eco_heat_c = self.zone_eco_targets_heat.get(z.id, z.eco_heat_c)
            z.eco_cool_c = self.zone_eco_targets_cool.get(z.id, z.eco_cool_c)
            z.hvac_mode = self.zone_hvac_modes.get(z.id, z.hvac_mode)

    @callback
    def async_setup_listeners(self) -> None:
        """Subscribe to compressor & Heat Pump mode changes for snappy updates."""
        watch = [
            self._hub_val(CONF_COMPRESSOR_ENTITY),
            self._hub_val(CONF_HP_STATUS_ENTITY),
            self._hub_val(CONF_COOLING_ACTIVE_ENTITY),
        ]
        entities = [e for e in watch if e]
        if entities:
            self._unsub_listeners.append(
                async_track_state_change_event(
                    self.hass, entities, self._handle_important_state_change
                )
            )

    @callback
    def async_teardown_listeners(self) -> None:
        for unsub in self._unsub_listeners:
            unsub()
        self._unsub_listeners.clear()
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
            self._debounce_handle = None

    @callback
    def _handle_important_state_change(self, event: Event) -> None:
        data = getattr(event, "data", None)
        if isinstance(data, dict):
            new_state = data.get("new_state")
            if new_state is not None and str(new_state.state).lower() in _UNAVAILABLE:
                return
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
        self._debounce_handle = self.hass.loop.call_later(
            3.0, lambda: self.hass.async_create_task(self.async_request_refresh())
        )

    def _read_float(self, entity_id: str | None) -> float | None:
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None or str(state.state).lower() in _UNAVAILABLE:
            return None
        try:
            val = float(state.state)
            return val if math.isfinite(val) else None
        except (TypeError, ValueError):
            return None

    def _read_power_w(self, entity_id: str | None) -> float | None:
        val = self._read_float(entity_id)
        if val is None or not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        attrs = state.attributes if state is not None and state.attributes else {}
        unit = str(attrs.get("unit_of_measurement", "")).strip().lower()
        if unit in ("kw", "kwh"):
            return val * 1000.0
        return val

    def _read_bool(self, entity_id: str | None) -> bool:
        if not entity_id:
            return False
        state = self.hass.states.get(entity_id)
        if state is None:
            return False
        return str(state.state).lower() == "on"

    def _read_str(self, entity_id: str | None, default: str = "") -> str:
        if not entity_id:
            return default
        state = self.hass.states.get(entity_id)
        if state is None or str(state.state).lower() in _UNAVAILABLE:
            return default
        return str(state.state)

    def _read_bool_opt(self, entity_id: str | None) -> bool | None:
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None or str(state.state).lower() in _UNAVAILABLE:
            return None
        return str(state.state).lower() == "on"

    def _read_cooling_active_opt(self, entity_id: str | None) -> bool | None:
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None or str(state.state).lower() in _UNAVAILABLE:
            return None
        attrs = getattr(state, "attributes", None) or {}
        if str(attrs.get("hvac_action", "")).lower() == "cooling":
            return True
        val = str(state.state).strip().lower()
        return val in {"on", "true", "cool", "cooling", "active"}

    def _read_uncontrolled_entity_open(
        self, entity_id: str | None, normally_closed: bool = True
    ) -> bool | None:
        """Read whether an uncontrolled zone entity (switch, binary_sensor, or climate) is open."""
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None or str(state.state).lower() in _UNAVAILABLE:
            return None
        if entity_id.startswith("climate."):
            attrs = getattr(state, "attributes", None) or {}
            action = attrs.get("hvac_action")
            if action is not None and str(action).strip().lower() not in _UNAVAILABLE:
                return str(action).strip().lower() in {"heating", "preheating", "cooling"}
            return str(state.state).strip().lower() in {"heating", "preheating", "cooling", "on"}
        raw_on = str(state.state).strip().lower() == "on"
        return raw_on if normally_closed else (not raw_on)

    def _resolve_zone_climate_entity_ids(self) -> dict[str, str]:
        """Map each zone id to its HA climate entity_id for Scheduler Card auto-discovery."""
        resolved: dict[str, str] = {}
        try:
            ent_reg = er.async_get(self.hass)
        except Exception:
            ent_reg = None
        for z in self.system_config.zones:
            eid = None
            if ent_reg is not None and hasattr(ent_reg, "async_get_entity_id"):
                eid = ent_reg.async_get_entity_id(
                    "climate", DOMAIN, f"{self.entry.entry_id}_{z.id}_climate"
                )
            resolved[z.id] = eid or f"climate.hydronic_coupled_mpc_{z.id}"
        return resolved

    async def _build_zone_schedule_horizon(
        self, now_utc: datetime
    ) -> list[list[ZoneScheduleStep]] | None:
        """Build per-(step, zone) schedule lookahead from Scheduler Card & HA schedules."""
        zones = self.system_config.zones
        if not zones:
            return None

        tuning = self.system_config.tuning
        step_min = max(10, tuning.step_minutes)
        n_steps = max(2, int((tuning.horizon_hours * 60) // step_min))
        dt_s = step_min * 60.0

        tz_name = getattr(self.hass.config, "time_zone", None)
        try:
            local_tz: Any = ZoneInfo(tz_name) if tz_name else timezone.utc
        except Exception:
            local_tz = timezone.utc

        base_tz = now_utc.tzinfo or timezone.utc
        step_dts_local = [
            (
                now_utc
                if k == 0
                else datetime.fromtimestamp(now_utc.timestamp() + (k + 0.5) * dt_s, tz=base_tz)
            ).astimezone(local_tz)
            for k in range(n_steps)
        ]

        # 1. Discover enabled Scheduler Card switches targeting our zone climate entities
        climate_ids = self._resolve_zone_climate_entity_ids()
        scheduler_cards_by_zone: dict[str, list[dict[str, Any]]] = {z.id: [] for z in zones}
        scheduler_card_eids: dict[str, list[str]] = {z.id: [] for z in zones}
        states_obj = getattr(self.hass, "states", None)
        all_switches = states_obj.async_all("switch") if states_obj is not None and hasattr(states_obj, "async_all") else []
        for st in all_switches:
            eid = getattr(st, "entity_id", "")
            if not eid.startswith("switch.schedule_") or str(getattr(st, "state", "")).lower() not in ("on", "triggered"):
                continue
            attrs = getattr(st, "attributes", None) or {}
            targets = attrs.get("entities") or []
            if isinstance(targets, str):
                targets = [targets]
            target_set = {str(t) for t in targets}
            for z in zones:
                if climate_ids[z.id] in target_set:
                    scheduler_cards_by_zone[z.id].append(attrs)
                    scheduler_card_eids[z.id].append(eid)

        # 2. Fetch any linked native HA schedule.* blocks once per tick
        hub_sched_ent = self._hub_val(CONF_SCHEDULE_ENTITY) or None
        ha_sched_entities: list[str] = []
        for z in zones:
            if scheduler_cards_by_zone[z.id]:
                continue
            sched_ent = z.schedule_entity or hub_sched_ent
            if sched_ent and sched_ent not in ha_sched_entities:
                ha_sched_entities.append(sched_ent)

        ha_schedules: dict[str, dict[str, Any]] = {}
        if ha_sched_entities and hasattr(self.hass, "services") and hasattr(self.hass.services, "async_call"):
            try:
                resp = await self.hass.services.async_call(
                    "schedule",
                    "get_schedule",
                    {"entity_id": ha_sched_entities},
                    blocking=True,
                    return_response=True,
                )
                if isinstance(resp, dict):
                    ha_schedules = resp
            except Exception as err:
                _LOGGER.debug("Failed reading HA schedule helpers (%s): %s", ha_sched_entities, err)

        # If no Scheduler Card AND no HA schedule entity exists anywhere, preserve legacy 3-phase fallback when night_setback_c > 0
        any_external = any(scheduler_cards_by_zone.values()) or bool(ha_sched_entities)
        any_legacy_sb = any(z.night_setback_c > 0.0 for z in zones)
        if (
            not any_external
            and any_legacy_sb
            and all(self.zone_preset_modes.get(z.id, PRESET_COMFORT) == PRESET_COMFORT for z in zones)
        ):
            for z in zones:
                self.zone_schedule_sources[z.id] = (
                    "legacy_hours" if z.night_setback_c > 0.0 else "none (24/7 preset)"
                )
                self.zone_next_schedule_change[z.id] = None
            return None

        # 3. Build per-zone horizon column, then transpose to [step][zone]
        per_zone_steps: list[list[ZoneScheduleStep]] = []
        now_local = step_dts_local[0]
        for z in zones:
            comfort_c = self.zone_targets_heat.get(z.id, z.target_heat_c)
            eco_c = self.zone_eco_targets_heat.get(z.id, round(max(15.0, comfort_c - z.night_setback_c), 1))

            eval_fn = None
            sc_list = scheduler_cards_by_zone.get(z.id) or []
            if sc_list:
                self.zone_schedule_sources[z.id] = f"scheduler_card ({', '.join(scheduler_card_eids[z.id])})"
                eval_fn = make_scheduler_card_evaluator(sc_list, comfort_c, eco_c)
                if self.night_setback_enabled:
                    _, sched_mode0 = eval_fn(now_local)
                    if self._last_sched_mode.get(z.id) != sched_mode0:
                        self._last_sched_mode[z.id] = sched_mode0
                        self.zone_preset_modes[z.id] = sched_mode0
            else:
                sched_ent = z.schedule_entity or hub_sched_ent
                week_blocks = ha_schedules.get(sched_ent) if sched_ent else None
                if isinstance(week_blocks, dict):
                    self.zone_schedule_sources[z.id] = f"ha_schedule ({sched_ent})"
                    eval_fn = lambda dt_l, wb=week_blocks, cc=comfort_c, ec=eco_c: evaluate_ha_schedule_at(wb, dt_l, cc, ec)
                    if self.night_setback_enabled:
                        _, sched_mode0 = eval_fn(now_local)
                        if self._last_sched_mode.get(z.id) != sched_mode0:
                            self._last_sched_mode[z.id] = sched_mode0
                            self.zone_preset_modes[z.id] = sched_mode0
                elif sched_ent:
                    self.zone_schedule_sources[z.id] = f"ha_schedule_unavailable ({sched_ent})"
                else:
                    self.zone_schedule_sources[z.id] = "none (24/7 preset)"

            cur_preset = self.zone_preset_modes.get(z.id, PRESET_COMFORT)
            z_steps = build_zone_schedule_horizon(
                step_dts_local,
                eval_fn,
                comfort_c,
                eco_c,
                cur_preset,
                step_minutes=step_min,
            )
            s0 = z_steps[0]
            if s0.next_change_dt is not None and s0.next_change_mode is not None:
                hrs = max(0.0, (s0.next_change_dt - now_local).total_seconds() / 3600.0)
                suffix = ", comfort == eco" if s0.next_change_is_flat else ""
                self.zone_next_schedule_change[z.id] = (
                    f"{s0.next_change_dt.strftime('%H:%M')} (in {hrs:.1f}h -> {s0.next_change_mode}{suffix})"
                )
            else:
                self.zone_next_schedule_change[z.id] = None
            per_zone_steps.append(z_steps)

        return [[per_zone_steps[i][k] for i in range(len(zones))] for k in range(n_steps)]

    def _read_str_opt(self, entity_id: str | None) -> str | None:
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None or str(state.state).lower() in _UNAVAILABLE:
            return None
        return str(state.state)

    def _read_shutter_closures(self) -> dict[str, float]:
        closures: dict[str, float] = {}
        for win in self.system_config.windows:
            eid = win.shutter_entity
            if not eid or eid in closures:
                continue
            state = self.hass.states.get(eid)
            if state is None or str(state.state).lower() in _UNAVAILABLE:
                closures[eid] = 0.0
                continue
            pos = state.attributes.get("current_position") if state.attributes else None
            if pos is not None:
                try:
                    closures[eid] = max(0.0, min(1.0, 1.0 - float(pos) / 100.0))
                    continue
                except (TypeError, ValueError):
                    pass
            closures[eid] = 1.0 if str(state.state).lower() == "closed" else 0.0
        return closures

    def _read_internal_gains_split(self) -> tuple[dict[str, float], dict[str, float]]:
        """Return (total_watts, fast_burst_watts) per zone for observer vs. horizon decay.

        Power sensors above 600 W (e.g., oven preheat, kettle) have their excess treated
        as short bursts (15-min tau in MPC horizon) while still credited in full to EKF.
        """
        q_int: dict[str, float] = {z.id: 0.0 for z in self.system_config.zones}
        q_burst: dict[str, float] = {z.id: 0.0 for z in self.system_config.zones}
        for gain in self.system_config.gains:
            w = 0.0
            w_burst = 0.0
            if gain.gain_type == "power_sensor":
                p = self._read_float(gain.entity_id)
                if p is not None and p > 0.0:
                    w = p * gain.efficiency
                    w_burst = max(0.0, w - 600.0)
            else:
                st = self._read_str(gain.entity_id).lower()
                if st in [s.lower() for s in gain.active_states]:
                    w = gain.fixed_watts * gain.efficiency

            if w <= 0.0:
                continue
            if gain.secondary_zone_id and gain.secondary_zone_id in q_int:
                frac = max(0.0, min(1.0, gain.secondary_fraction))
                q_int[gain.secondary_zone_id] += w * frac
                q_burst[gain.secondary_zone_id] += w_burst * frac
                if gain.zone_id in q_int:
                    q_int[gain.zone_id] += w * (1.0 - frac)
                    q_burst[gain.zone_id] += w_burst * (1.0 - frac)
            elif gain.zone_id in q_int:
                q_int[gain.zone_id] += w
                q_burst[gain.zone_id] += w_burst
        return q_int, q_burst

    def _read_internal_gains(self) -> dict[str, float]:
        return self._read_internal_gains_split()[0]

    async def _fetch_weather_forecast(
        self,
        weather_entity: str | None,
        cloud_override_entity: str | None,
        fallback_temp: float,
    ) -> tuple[list[ForecastStep], float | None, str | None, dict[str, Any]]:
        cloud_override = self._read_float(cloud_override_entity)
        cur_cloud: float | None = None
        cloud_source = "default"
        if cloud_override is not None:
            cur_cloud = max(0.0, min(100.0, cloud_override))
            cloud_source = "override_entity"

        w_state = self.hass.states.get(weather_entity) if weather_entity else None
        w_unavail = w_state is None or str(w_state.state).lower() in _UNAVAILABLE
        cur_cond = None if w_unavail else str(w_state.state)

        if cur_cloud is None and w_state is not None and w_state.attributes:
            raw_cc = w_state.attributes.get("cloud_coverage")
            if raw_cc is not None:
                try:
                    cur_cloud = max(0.0, min(100.0, float(raw_cc)))
                    cloud_source = "weather_attribute"
                except (TypeError, ValueError):
                    pass

        if cur_cloud is None and cur_cond is not None:
            cloud_source = "condition_fallback"

        steps: list[ForecastStep] = []
        forecast_type = "none"
        forecast_has_cloud_pct = False
        last_error: str | None = None

        if weather_entity:
            for ftype in ("hourly", "twice_daily", "daily"):
                try:
                    resp = await self.hass.services.async_call(
                        "weather",
                        "get_forecasts",
                        {"entity_id": weather_entity, "type": ftype},
                        blocking=True,
                        return_response=True,
                    )
                    fc_list = (resp or {}).get(weather_entity, {}).get("forecast", [])
                    if fc_list:
                        parsed: list[ForecastStep] = []
                        has_cc = False
                        for item in fc_list[:24]:
                            dt_raw = item.get("datetime")
                            if not dt_raw:
                                continue
                            dt = datetime.fromisoformat(str(dt_raw).replace("Z", "+00:00"))
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                            temp = item.get("temperature", fallback_temp)
                            cc = item.get("cloud_coverage")
                            if cc is not None:
                                has_cc = True
                            parsed.append(
                                ForecastStep(
                                    timestamp_utc=dt.astimezone(timezone.utc),
                                    outdoor_temp=float(temp),
                                    cloud_coverage_pct=(
                                        max(0.0, min(100.0, float(cc)))
                                        if cc is not None
                                        else cur_cloud
                                    ),
                                    weather_condition=item.get("condition", cur_cond),
                                )
                            )
                        if parsed:
                            steps = parsed
                            forecast_type = ftype
                            forecast_has_cloud_pct = has_cc
                            last_error = None
                            break
                except Exception as err:
                    last_error = str(err)
                    _LOGGER.debug("Weather %s forecast fetch failed (%s)", ftype, err)

        if not weather_entity:
            status = "not_configured"
        elif steps:
            status = f"ok_{forecast_type}"
        elif not w_unavail:
            status = "current_only"
        else:
            status = "unavailable"

        meta = {
            "status": status,
            "weather_entity": weather_entity,
            "forecast_type": forecast_type,
            "forecast_steps": len(steps),
            "current_condition": cur_cond,
            "current_cloud_pct": cur_cloud,
            "cloud_source": cloud_source,
            "forecast_has_cloud_pct": forecast_has_cloud_pct,
            "last_error": last_error,
        }
        return steps, cur_cloud, cur_cond, meta

    def _read_outdoor_temp(self) -> tuple[float, bool]:
        """Read outdoor temperature with fallback to last valid reading or 5.0°C."""
        t_out_raw = self._read_float(self._hub_val(CONF_OUTDOOR_TEMP_ENTITY))
        if t_out_raw is not None:
            self._last_valid_outdoor_temp = t_out_raw
            return t_out_raw, True
        if self._last_valid_outdoor_temp is not None:
            return self._last_valid_outdoor_temp, False
        return 5.0, False

    def _read_controlled_valves(self) -> dict[str, bool]:
        """Read live controlled manifold valve states with last-known fallback."""
        valve_open: dict[str, bool] = {}
        for z in self.system_config.zones:
            if not z.valve_entities:
                valve_open[z.id] = False
                continue
            raw_vals = [self._read_bool_opt(eid) for eid in z.valve_entities]
            known = [v for v in raw_vals if v is not None]
            if not known:
                valve_open[z.id] = self._last_known_valves.get(z.id, False)
            else:
                raw_on = any(known)
                val = raw_on if z.normally_closed else (not raw_on)
                valve_open[z.id] = val
                self._last_known_valves[z.id] = val
        return valve_open

    def _read_uncontrolled_valves(self) -> dict[str, bool]:
        """Read live uncontrolled zone valve/climate states with last-known fallback."""
        uncontrolled_valve_open: dict[str, bool] = {}
        for uz in self.system_config.uncontrolled_zones:
            if not uz.state_entities:
                uncontrolled_valve_open[uz.id] = False
                continue
            raw_vals = [
                self._read_uncontrolled_entity_open(eid, normally_closed=uz.normally_closed)
                for eid in uz.state_entities
            ]
            known = [v for v in raw_vals if v is not None]
            if not known:
                uncontrolled_valve_open[uz.id] = self._last_known_uncontrolled_valves.get(
                    uz.id, False
                )
            else:
                val = any(known)
                uncontrolled_valve_open[uz.id] = val
                self._last_known_uncontrolled_valves[uz.id] = val
        return uncontrolled_valve_open

    def _update_hp_cycle_state(
        self,
        now_ts: float,
        comp_on: bool,
        hp_status: str,
    ) -> tuple[float | None, float | None, float | None, float]:
        """Track heating/compressor cycle ages, post-DHW window, and rolling fatigue."""
        is_heating_now = comp_on and hp_status.lower() == "heating"
        if is_heating_now:
            if self._heating_started_ts is None:
                self._heating_started_ts = now_ts
            heating_cycle_age_s: float | None = max(0.0, now_ts - self._heating_started_ts)
        else:
            self._heating_started_ts = None
            heating_cycle_age_s = None

        is_dhw_now = comp_on and hp_status.lower() in _DHW_STATUSES
        if is_dhw_now:
            self._was_dhw_active = True
            self._dhw_ended_ts = None
        else:
            if self._was_dhw_active:
                self._dhw_ended_ts = now_ts
                self._was_dhw_active = False
            if (
                is_heating_now
                and heating_cycle_age_s is not None
                and heating_cycle_age_s >= 180.0
            ):
                self._dhw_ended_ts = None
        seconds_since_dhw_end: float | None = (
            max(0.0, now_ts - self._dhw_ended_ts)
            if (not is_dhw_now and self._dhw_ended_ts is not None)
            else None
        )

        dt_min = 0.0
        if self._fatigue_last_ts is not None:
            dt_min = max(0.0, min(60.0, (now_ts - self._fatigue_last_ts) / 60.0))
        self._fatigue_last_ts = now_ts

        if comp_on:
            if self._comp_started_ts is None:
                self._comp_started_ts = now_ts
            compressor_cycle_age_s: float | None = max(0.0, now_ts - self._comp_started_ts)
            self._comp_stopped_ts = None
            self._cycle_fatigue_min = min(360.0, self._cycle_fatigue_min + dt_min)
            self._was_comp_on = True
        else:
            if self._was_comp_on or (
                self._cycle_trim_active and self._comp_stopped_ts is None
            ):
                self._comp_stopped_ts = now_ts
            self._was_comp_on = False
            self._comp_started_ts = None
            compressor_cycle_age_s = None
            half_life = max(5.0, float(self.system_config.tuning.cycle_fatigue_half_life_minutes))
            if dt_min > 0.0 and self._cycle_fatigue_min > 0.0:
                self._cycle_fatigue_min *= 0.5 ** (dt_min / half_life)
                if self._cycle_fatigue_min < 0.1:
                    self._cycle_fatigue_min = 0.0

        return (
            heating_cycle_age_s,
            compressor_cycle_age_s,
            seconds_since_dhw_end,
            round(self._cycle_fatigue_min, 2),
        )

    def _build_telemetry_snapshot(
        self,
        now_utc: datetime,
        now_ts: float,
        t_out: float,
        cur_cloud: float | None,
        cur_cond: str | None,
    ) -> tuple[TelemetrySnapshot, bool]:
        """Collect all HA sensor states into a TelemetrySnapshot and update cycle timers."""
        zone_temps = {z.id: self._read_float(z.temp_entity) for z in self.system_config.zones}
        zone_hums = {
            z.id: self._read_float(z.humidity_entity) for z in self.system_config.zones
        }
        valve_open = self._read_controlled_valves()
        uncontrolled_valve_open = self._read_uncontrolled_valves()

        comp_ent = self._hub_val(CONF_COMPRESSOR_ENTITY)
        comp_raw = self._read_bool_opt(comp_ent)
        if comp_raw is not None:
            self._last_comp_on = comp_raw
            comp_on = comp_raw
        elif comp_ent:
            comp_on = self._last_comp_on
        else:
            comp_on = False

        status_ent = self._hub_val(CONF_HP_STATUS_ENTITY)
        status_raw = self._read_str_opt(status_ent)
        if status_raw is not None:
            self._last_hp_status = status_raw
            hp_status = status_raw
        elif status_ent:
            hp_status = self._last_hp_status
        else:
            hp_status = "no_request"

        hp_heat_raw = self._read_float(self._hub_val(CONF_HP_HEAT_OUTPUT_ENTITY))
        # Handle either kW or W sensor automatically
        hp_heat_w = (
            hp_heat_raw * 1000.0
            if (hp_heat_raw is not None and 0.1 < hp_heat_raw < 50.0)
            else hp_heat_raw
        )

        brine_in_c = self._read_float(self._hub_val(CONF_BRINE_IN_ENTITY))
        hp_target_ent = self._hub_val(CONF_HP_TARGET_TEMP_ENTITY)
        hp_target_temp_c = self._read_float(hp_target_ent)
        hp_target_temp_unavail = bool(hp_target_ent) and (hp_target_temp_c is None)

        (
            heating_cycle_age_s,
            compressor_cycle_age_s,
            seconds_since_dhw_end,
            cycle_fatigue_min,
        ) = self._update_hp_cycle_state(now_ts, comp_on, hp_status)

        pv_power_w = self._read_power_w(self._hub_val(CONF_PV_POWER_ENTITY))
        grid_export_w = self._read_power_w(self._hub_val(CONF_GRID_EXPORT_ENTITY))
        pv_fc_ents = self._hub_val(CONF_PV_FORECAST_ENTITIES) or []
        if isinstance(pv_fc_ents, str):
            pv_fc_ents = [pv_fc_ents]
        pv_fc_vals = [
            v for v in (self._read_power_w(eid) for eid in pv_fc_ents) if v is not None
        ]
        pv_forecast_next_hour_w = sum(pv_fc_vals) if pv_fc_vals else None

        cool_ent = self._hub_val(CONF_COOLING_ACTIVE_ENTITY)
        cool_raw = self._read_cooling_active_opt(cool_ent)
        if cool_raw is not None:
            self._last_cooling_active = cool_raw
            cooling_active = cool_raw
        elif cool_ent:
            cooling_active = self._last_cooling_active
        else:
            cooling_active = False

        telemetry = TelemetrySnapshot(
            timestamp_utc=now_utc,
            zone_temps=zone_temps,
            zone_humidities=zone_hums,
            valve_open=valve_open,
            compressor_on=comp_on,
            hp_status=hp_status,
            hp_heat_output_w=hp_heat_w,
            flow_in_temp=self._read_float(self._hub_val(CONF_FLOW_IN_ENTITY)),
            flow_out_temp=self._read_float(self._hub_val(CONF_FLOW_OUT_ENTITY)),
            outdoor_temp=t_out,
            cooling_active=cooling_active,
            shutter_closures=self._read_shutter_closures(),
            cloud_coverage_pct=cur_cloud,
            weather_condition=cur_cond,
            hp_offset_k=self._read_float(
                self._hub_val(CONF_HP_OFFSET_ENTITY)
            ),
            heating_cycle_age_s=heating_cycle_age_s,
            compressor_cycle_age_s=compressor_cycle_age_s,
            cycle_fatigue_min=cycle_fatigue_min,
            pv_power_w=pv_power_w,
            grid_export_w=grid_export_w,
            pv_forecast_next_hour_w=pv_forecast_next_hour_w,
            brine_in_temp=brine_in_c,
            hp_target_temp=hp_target_temp_c,
            hp_target_temp_unavailable=hp_target_temp_unavail,
            seconds_since_dhw_end=seconds_since_dhw_end,
            uncontrolled_valve_open=uncontrolled_valve_open,
        )
        return telemetry, False

    def _compute_live_solar_gains(
        self,
        now_utc: datetime,
        cur_cloud: float | None,
        cur_cond: str | None,
        shutter_closures: dict[str, float],
    ) -> tuple[dict[str, float], float, str | None, float | None]:
        """Compute live per-zone solar gains (W) with optional pyranometer override scaling."""
        cur_el, _ = solar_position(
            now_utc, self.system_config.latitude, self.system_config.longitude
        )
        q_sol_now, ghi_now = compute_zone_solar_watts(
            self.system_config,
            now_utc,
            cur_cloud,
            cur_cond,
            shutter_closures,
            is_future_forecast=False,
            current_sun_elevation_deg=cur_el,
            solar_multipliers=self.observer.solar_mult,
        )
        solar_override_entity = self._hub_val(CONF_SOLAR_IRRADIANCE_ENTITY)
        solar_override_wm2 = self._read_float(solar_override_entity)
        effective_ghi_wm2 = ghi_now
        if solar_override_wm2 is not None and solar_override_wm2 >= 0.0:
            effective_ghi_wm2 = solar_override_wm2
            if cur_el > 5.0 and ghi_now > 20.0:
                scale = max(0.1, min(1.5, solar_override_wm2 / ghi_now))
                q_sol_now = {zid: val * scale for zid, val in q_sol_now.items()}
        return q_sol_now, effective_ghi_wm2, solar_override_entity, solar_override_wm2

    def _prepare_optimizer_valves(
        self, valve_open: dict[str, bool]
    ) -> tuple[dict[str, bool], dict[str, float]]:
        """Select real or shadow-tracked valve states and dwell timestamps for the optimizer."""
        if self.shadow_mode:
            if self._shadow_valves is None:
                self._shadow_valves = dict(valve_open)
            else:
                for z in self.system_config.zones:
                    self._shadow_valves.setdefault(z.id, valve_open.get(z.id, False))
            return self._shadow_valves, self._shadow_last_change_ts
        self._shadow_valves = None
        return valve_open, self.last_valve_change_ts

    def _update_shadow_valves(
        self,
        decision: ControlDecision,
        opt_valves: dict[str, bool],
        now_ts: float,
    ) -> None:
        """Advance virtual valve state and dwell timestamps when running in shadow mode."""
        if not self.shadow_mode:
            return
        for z in self.system_config.zones:
            new_v = bool(decision.recommended_valves.get(z.id, False))
            old_v = bool(opt_valves.get(z.id, False))
            if new_v != old_v:
                self._shadow_last_change_ts[z.id] = now_ts
        self._shadow_valves = dict(decision.recommended_valves)

    async def _async_update_data(self) -> CoordinatorData:
        self._apply_runtime_zone_overrides()
        now_utc = datetime.now(timezone.utc)
        now_ts = now_utc.timestamp()
        dt_s = (
            max(10.0, min(1800.0, now_ts - self._last_tick_ts))
            if self._last_tick_ts is not None
            else float(UPDATE_INTERVAL_MINUTES * 60)
        )
        self._last_tick_ts = now_ts

        t_out, outdoor_temp_valid = self._read_outdoor_temp()

        weather_ent = self._hub_val(CONF_WEATHER_ENTITY)
        cloud_ent = self._hub_val(CONF_CLOUD_COVERAGE_ENTITY)
        forecast_steps, cur_cloud, cur_cond, weather_meta = await self._fetch_weather_forecast(
            weather_ent, cloud_ent, t_out
        )

        telemetry, brine_baseline_latched = self._build_telemetry_snapshot(
            now_utc, now_ts, t_out, cur_cloud, cur_cond
        )
        q_sol_now, effective_ghi_wm2, solar_override_entity, solar_override_wm2 = (
            self._compute_live_solar_gains(
                now_utc, cur_cloud, cur_cond, telemetry.shutter_closures
            )
        )
        q_int_now, q_int_burst_now = self._read_internal_gains_split()

        estimates_list = self.observer.predict_and_update(
            dt_s, telemetry, q_sol_now, q_int_now
        )
        estimates = {e.zone_id: e for e in estimates_list}

        opt_valves, opt_last_change = self._prepare_optimizer_valves(telemetry.valve_open)

        zone_schedule_h = await self._build_zone_schedule_horizon(now_utc)
        decision = self.optimizer.decide(
            self.system_config,
            self.observer,
            telemetry,
            forecast_steps,
            opt_valves,
            opt_last_change,
            now_ts,
            season_mode=self.season_mode,
            hp_write_history=self.hp_write_history,
            q_int_now=q_int_now,
            q_int_burst_now=q_int_burst_now,
            schedule_enabled=self.night_setback_enabled,
            local_tz_name=getattr(self.hass.config, "time_zone", None),
            cycle_trim_active=self._cycle_trim_active,
            cycle_trim_offset_k=self._cycle_trim_offset_k,
            comp_stopped_ts=self._comp_stopped_ts,
            zone_schedule_h=zone_schedule_h,
            adaptive_cold_setback=self.adaptive_cold_setback_enabled,
            zone_eco_cool=self.zone_eco_targets_cool,
            zone_presets=self.zone_preset_modes,
        )

        self._update_shadow_valves(decision, opt_valves, now_ts)
        await self._apply_decision(decision, telemetry, now_ts)

        self._tick_count += 1
        if self._tick_count % 6 == 0 or brine_baseline_latched:
            await self.async_save_storage()

        recent_writes = [
            ts for ts in self.hp_write_history if (now_ts - ts) < 86400.0
        ]
        self.hp_write_history = recent_writes

        weather_diag = WeatherDiagnostics(
            status=weather_meta["status"],
            weather_entity=weather_meta["weather_entity"],
            forecast_type=weather_meta["forecast_type"],
            forecast_steps=weather_meta["forecast_steps"],
            current_condition=weather_meta["current_condition"],
            current_cloud_pct=weather_meta["current_cloud_pct"],
            cloud_source=weather_meta["cloud_source"],
            forecast_has_cloud_pct=weather_meta["forecast_has_cloud_pct"],
            current_ghi_wm2=effective_ghi_wm2,
            outdoor_temp_c=t_out,
            outdoor_temp_valid=outdoor_temp_valid,
            solar_override_entity=solar_override_entity,
            solar_override_wm2=solar_override_wm2,
            last_error=weather_meta["last_error"],
        )

        return CoordinatorData(
            estimates=estimates,
            decision=decision,
            telemetry=telemetry,
            timestamp_utc=now_utc,
            hp_writes_today=len(recent_writes),
            weather=weather_diag,
        )

    async def _apply_decision(
        self, decision: ControlDecision, telemetry: TelemetrySnapshot, now_ts: float
    ) -> None:
        if self.shadow_mode:
            self._cycle_trim_active = False
            self._cycle_trim_offset_k = None
            _LOGGER.debug(
                "Shadow mode active — recommended valves=%s reason=%s hp_offset=%s (%s)",
                decision.recommended_valves,
                decision.reason,
                decision.recommended_hp_offset_k,
                decision.hp_control_reason,
            )
            return

        # Actuate physical relays atomically per zone
        need_save = False
        for z in self.system_config.zones:
            want_open = bool(decision.recommended_valves.get(z.id, False))
            want_switch_on = want_open if z.normally_closed else (not want_open)
            target_state = "on" if want_switch_on else "off"
            service = "turn_on" if want_switch_on else "turn_off"

            changed = False
            for eid in z.valve_entities:
                cur_state = self.hass.states.get(eid)
                if cur_state is None or str(cur_state.state).lower() in _UNAVAILABLE:
                    continue
                if str(cur_state.state).lower() != target_state:
                    await self.hass.services.async_call(
                        "switch", service, {"entity_id": eid}, blocking=True
                    )
                    changed = True
            if changed:
                self.last_valve_change_ts[z.id] = now_ts
                need_save = True

        # Optional bounded HP curve control & cycle-shaper state sync
        corr_entity = self._hub_val(CONF_HP_OFFSET_ENTITY)
        corr_state = self.hass.states.get(corr_entity) if corr_entity else None
        corr_available = (
            corr_state is not None and str(corr_state.state).lower() not in _UNAVAILABLE
        )
        if (
            self.hp_curve_control_enabled
            and corr_entity
            and corr_available
            and decision.recommended_hp_offset_k is not None
        ):
            await self.hass.services.async_call(
                "number",
                "set_value",
                {
                    "entity_id": corr_entity,
                    "value": decision.recommended_hp_offset_k,
                },
                blocking=True,
            )
            self.hp_write_history.append(now_ts)
            need_save = True

        if self.hp_curve_control_enabled and corr_entity:
            if corr_available:
                was_active = self._cycle_trim_active
                self._cycle_trim_active = decision.cycle_trim_active
                self._cycle_trim_offset_k = decision.cycle_trim_offset_k
                if self._cycle_trim_active != was_active:
                    need_save = True
        else:
            if self._cycle_trim_active:
                need_save = True
            self._cycle_trim_active = False
            self._cycle_trim_offset_k = None

        if need_save:
            await self.async_save_storage()

    async def async_set_zone_preset_temp(
        self, zone_id: str, mode: str, preset: str, temp_c: float
    ) -> None:
        """Update the Comfort or Eco temperature for heating or cooling."""
        is_eco = str(preset).lower() == PRESET_ECO
        if str(mode).lower() == "cool":
            if is_eco:
                self.zone_eco_targets_cool[zone_id] = float(temp_c)
            else:
                self.zone_targets_cool[zone_id] = float(temp_c)
        else:
            if is_eco:
                self.zone_eco_targets_heat[zone_id] = float(temp_c)
            else:
                self.zone_targets_heat[zone_id] = float(temp_c)
        self._apply_runtime_zone_overrides()
        await self.async_save_storage()
        await self.async_request_refresh()

    async def async_set_zone_preset(self, zone_id: str, preset_mode: str) -> None:
        """Switch a zone's active preset between comfort and eco."""
        norm = str(preset_mode).lower()
        if norm not in PRESET_MODES:
            return
        self.zone_preset_modes[zone_id] = norm
        await self.async_save_storage()
        await self.async_request_refresh()

    async def async_set_zone_target(
        self, zone_id: str, temp_c: float, mode: str | None = None
    ) -> None:
        active_mode = mode or self.zone_hvac_modes.get(zone_id, "heat")
        active_preset = self.zone_preset_modes.get(zone_id, PRESET_COMFORT)
        await self.async_set_zone_preset_temp(zone_id, active_mode, active_preset, temp_c)

    async def async_set_zone_hvac_mode(self, zone_id: str, hvac_mode: str) -> None:
        self.zone_hvac_modes[zone_id] = str(hvac_mode)
        self._apply_runtime_zone_overrides()
        await self.async_save_storage()
        await self.async_request_refresh()
