"""DataUpdateCoordinator bridging Home Assistant telemetry and the MPC engine."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import functools
import logging
import math
import re
from typing import Any, Callable

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CoreState, Event, HomeAssistant, callback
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
    CONF_HEAT_SOURCE_TYPE,
    CONF_HP_DEFROST_ENTITY,
    CONF_HP_ELEC_POWER_ENTITY,
    CONF_HP_FLOW_RATE_ENTITY,
    CONF_HP_HEAT_OUTPUT_ENTITY,
    CONF_HP_MODULATION_ENTITY,
    CONF_HP_OFFSET_ENTITY,
    CONF_HP_TARGET_WRITE_ENTITY,
    CONF_HP_STATUS_ENTITY,
    CONF_HP_TARGET_TEMP_ENTITY,
    CONF_HUB,
    CONF_HUB_NAME,
    CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY,
    CONF_MIN_HP_POWER_W,
    CONF_OUTDOOR_TEMP_ENTITY,
    CONF_AMBIENT_TEMP_C,
    CONF_AMBIENT_TEMP_ENTITY,
    CONF_PRICE_ENTITY,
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
    DEFAULT_AMBIENT_TEMP_C,
    DEFAULT_HUB_NAME,
    DEFAULT_MIN_SAFE_FLOW,
    DEFAULT_NOMINAL_HP_POWER_W,
    DOMAIN,
    DRIFT_CONSECUTIVE_DAYS,
    DRIFT_MAE_4H_THRESHOLD_C,
    DRIFT_U_OUT_SCALE_HIGH,
    DRIFT_U_OUT_SCALE_LOW,
    EPISODES_STORAGE_KEY_PREFIX,
    MIN_SAFE_FLOW_ALWAYS,
    PRESET_COMFORT,
    PRESET_ECO,
    PRESET_MODES,
    SEASON_AUTO,
    STORAGE_KEY_PREFIX,
    STORAGE_VERSION,
    UPDATE_INTERVAL_MINUTES,
)
from .engine.duty_cycle import DutyCycleLearner
from .engine.episodes import GoldenEpisodeLibrary, compute_topology_hash
from .engine.fallback import build_fallback_decision
from .engine.gain_persistence import (
    GAIN_PROFILE_SCHEMA_VERSION,
    GainPersistenceProfile,
)
from .engine.heat_source import (
    estimate_live_heat_output_w,
    is_defrost_active,
    is_dhw_active,
    is_heating_active,
)
from .engine.models import (
    ControlDecision,
    ForecastStep,
    SystemConfig,
    TelemetrySnapshot,
    ZoneConfig,
    ZoneEstimate,
)
from .engine.mpc.horizon import DHW_STATUSES as _DHW_STATUSES, resolve_local_tz
from .engine.observer import CoupledThermalObserver
from .engine.optimizer import HydronicMPCOptimizer
from .engine.pricing import PricePoint, parse_price_attributes
from .engine.valve_exercise import apply_valve_exercise
from .engine.probe import (
    GuidedProbeState,
    ZoneProbeAction,
    ZoneProbeState,
    create_guided_probe,
    create_zone_probe,
    step_guided_probe,
    step_zone_probe,
)
from .engine.schedule import ZoneScheduleStep
from .gain_history import async_refresh_gain_profiles
from .schedule_bridge import async_build_zone_schedule_horizon
from .telemetry import (
    UNAVAILABLE_STATES as _UNAVAILABLE,
    compute_live_solar_gains,
    compute_radiant_zone_gains,
    read_active_state_opt,
    read_bool_opt,
    read_controlled_valves,
    read_cooling_active_opt,
    read_float,
    read_flow_rate_l_min_opt,
    read_internal_gains_per_source,
    read_internal_gains_split,
    read_percent_opt,
    read_power_w,
    read_shutter_closures,
    read_str_opt,
    read_uncontrolled_valves,
)
from .weather import WeatherDiagnostics, WeatherForecastFetcher

_LOGGER = logging.getLogger(__name__)


@dataclass
class CoordinatorData:
    """Latest snapshot exposed to all HA platform entities."""

    estimates: dict[str, ZoneEstimate]
    decision: ControlDecision
    telemetry: TelemetrySnapshot
    timestamp_utc: datetime
    hp_writes_today: int
    weather: WeatherDiagnostics
    duty_cycle_summary: dict[str, Any] = field(default_factory=dict)
    fallback_active: bool = False
    fallback_reason: str = "ok"
    degraded_zones: list[str] = field(default_factory=list)
    solver_error: str | None = None
    consecutive_solver_errors: int = 0
    last_solver_error_utc: datetime | None = None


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
        self.duty_learner = DutyCycleLearner(
            self.system_config.tuning.heat_source_profile.source_type
        )
        self._last_in_setback_ramp: bool = False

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
        self.last_valve_open_ts: dict[str, float] = {}
        self._valve_exercise_started_ts: dict[str, float] = {}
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
        self._req_water_temp_ema: float | None = None
        self._last_known_valves: dict[str, bool] = {}
        self._last_known_uncontrolled_valves: dict[str, bool] = {}
        self._power_gain_ema: dict[str, float] = {}
        self.gain_profiles: dict[str, GainPersistenceProfile] = {}
        self._last_gain_watts: dict[str, float] = {}
        self._gain_profiles_task: asyncio.Task[Any] | None = None
        self._gain_profiles_last_attempt_ts: float = 0.0
        self._mid_cycle_closed_ts: dict[str, float] = {}
        self._last_comp_on: bool = False
        self._last_hp_status: str = ""
        self._last_cooling_active: bool = False
        self._last_valid_outdoor_temp: float | None = None
        self._last_valid_ambient_temp: float | None = None
        self._last_valid_zone_humidities: dict[str, float] = {}
        self._last_known_zone_temps: dict[str, float] = {}
        self._watched_schedule_entities: set[str] = set()
        self._consecutive_solver_errors: int = 0
        self._last_solver_error: str | None = None
        self._last_solver_error_utc: datetime | None = None
        self._active_fallback_notification_key: str | None = None
        self._shadow_valves: dict[str, bool] | None = None
        self._shadow_last_change_ts: dict[str, float] = {}
        self._unsub_listeners: list[Callable[[], None]] = []
        self._unsub_ha_started: Callable[[], None] | None = None
        self._unsub_ha_stop: Callable[[], None] | None = None
        self._debounce_handle: Any = None
        self.hub_device_id: str | None = None
        self._weather_fetcher = WeatherForecastFetcher()
        self.calibration_backup: dict[str, Any] | None = None
        self.last_calibration_meta: dict[str, Any] | None = None
        self.zone_probes: dict[str, ZoneProbeState] = {}
        self.guided_probe: GuidedProbeState | None = None
        self.episode_library: GoldenEpisodeLibrary = GoldenEpisodeLibrary()
        self._harvest_in_progress: bool = False
        self._drift_days: int = 0
        self._drift_last_check_ts: float | None = None
        self._drift_reasons: list[str] = []

        self._store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"{STORAGE_KEY_PREFIX}_{entry.entry_id}"
        )
        self._episodes_store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"{EPISODES_STORAGE_KEY_PREFIX}_{entry.entry_id}"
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
        if isinstance(hub_opts, dict) and key in hub_opts:
            return hub_opts[key]
        if key in self.entry.data:
            return self.entry.data[key]
        if key == CONF_HP_OFFSET_ENTITY:
            if isinstance(hub_opts, dict) and CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY in hub_opts:
                return hub_opts[CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY]
            return self.entry.data.get(CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY, default)
        return default

    def hub_data_dict(self) -> dict[str, Any]:
        """Return effective merged hub configuration dictionary."""
        merged = dict(self.entry.data)
        hub_opts = self.entry.options.get(CONF_HUB, {})
        if isinstance(hub_opts, dict):
            merged.update(hub_opts)
        if not merged.get(CONF_HP_OFFSET_ENTITY) and merged.get(
            CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY
        ):
            merged[CONF_HP_OFFSET_ENTITY] = merged[CONF_LEGACY_LUXTRONIK_CORRECTION_ENTITY]
        return merged

    def _merged_section(self, key: str, default: Any) -> Any:
        if key in self.entry.options:
            return self.entry.options[key]
        return self.entry.data.get(key, default)

    def _build_system_config(self) -> SystemConfig:
        tuning = dict(self._merged_section(CONF_TUNING, {}))
        hub_source = self._hub_val(CONF_HEAT_SOURCE_TYPE)
        if hub_source is not None:
            tuning[CONF_HEAT_SOURCE_TYPE] = hub_source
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
        if CONF_MIN_HP_POWER_W in tuning and tuning[CONF_MIN_HP_POWER_W] is None:
            tuning.pop(CONF_MIN_HP_POWER_W, None)
        raw_cfg = {
            "latitude": getattr(self.hass.config, "latitude", 52.23),
            "longitude": getattr(self.hass.config, "longitude", 21.01),
            "zones": self._merged_section(CONF_ZONES, []),
            "uncontrolled_zones": self._merged_section(CONF_UNCONTROLLED_ZONES, []),
            "windows": self._merged_section(CONF_WINDOWS, []),
            "gains": self._merged_section(CONF_GAINS, []),
            "couplings": self._merged_section(CONF_COUPLINGS, []),
            "tuning": tuning,
            "ambient_temp_c": float(
                self._hub_val(CONF_AMBIENT_TEMP_C, DEFAULT_AMBIENT_TEMP_C)
            ),
        }
        return SystemConfig.from_dict(raw_cfg)

    async def async_load_storage(self) -> None:
        """Restore persisted observer states, targets, and write budget."""
        ep_stored = await self._episodes_store.async_load()
        if isinstance(ep_stored, dict):
            self.episode_library = GoldenEpisodeLibrary.from_dict(ep_stored)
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
                self.zone_targets_heat[zid] = round(float(val), 1)
        for zid, val in stored.get("zone_eco_targets_heat", {}).items():
            if zid in self.zone_eco_targets_heat:
                self.zone_eco_targets_heat[zid] = round(float(val), 1)
        for zid, val in stored.get("zone_targets_cool", {}).items():
            if zid in self.zone_targets_cool:
                self.zone_targets_cool[zid] = round(float(val), 1)
        for zid, val in stored.get("zone_eco_targets_cool", {}).items():
            if zid in self.zone_eco_targets_cool:
                self.zone_eco_targets_cool[zid] = round(float(val), 1)
        for zid, val in stored.get("zone_preset_modes", {}).items():
            if zid in self.zone_preset_modes and str(val) in PRESET_MODES:
                self.zone_preset_modes[zid] = str(val)
        for zid, val in stored.get("last_sched_mode", {}).items():
            if zid in self.zone_targets_heat and str(val) in PRESET_MODES:
                self._last_sched_mode[zid] = str(val)
        for zid, val in stored.get("zone_hvac_modes", {}).items():
            if zid in self.zone_hvac_modes:
                self.zone_hvac_modes[zid] = str(val)
        valid_zids = {z.id for z in self.system_config.zones}
        self.last_valve_change_ts = {
            str(k): float(v)
            for k, v in stored.get("last_valve_change_ts", {}).items()
            if str(k) in valid_zids
        }
        self.last_valve_open_ts = {
            str(k): float(v)
            for k, v in stored.get("last_valve_open_ts", {}).items()
            if str(k) in valid_zids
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
        raw_zone_hum = stored.get("last_valid_zone_humidities")
        if isinstance(raw_zone_hum, dict):
            self._last_valid_zone_humidities = {}
            for zid, val in raw_zone_hum.items():
                if str(zid) not in valid_zids:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fval) and 0.0 <= fval <= 100.0:
                    self._last_valid_zone_humidities[str(zid)] = fval
        raw_req_ema = stored.get("req_water_temp_ema")
        self._req_water_temp_ema = float(raw_req_ema) if raw_req_ema is not None else None
        raw_cal_backup = stored.get("calibration_backup")
        self.calibration_backup = raw_cal_backup if isinstance(raw_cal_backup, dict) else None
        raw_cal_meta = stored.get("last_calibration_meta")
        self.last_calibration_meta = raw_cal_meta if isinstance(raw_cal_meta, dict) else None
        self._drift_days = max(0, int(stored.get("drift_days", 0)))
        raw_drift_ts = stored.get("drift_last_check_ts")
        self._drift_last_check_ts = float(raw_drift_ts) if raw_drift_ts is not None else None
        raw_drift_reasons = stored.get("drift_reasons")
        self._drift_reasons = (
            [str(r) for r in raw_drift_reasons]
            if isinstance(raw_drift_reasons, list)
            else []
        )
        raw_profiles = stored.get("gain_profiles")
        if isinstance(raw_profiles, dict):
            gain_map = {g.id: g for g in self.system_config.gains}
            loaded_profiles: dict[str, GainPersistenceProfile] = {}
            discarded_outdated = 0
            for gid, pdata in raw_profiles.items():
                if not isinstance(pdata, dict):
                    continue
                gcfg = gain_map.get(str(gid))
                if gcfg is None:
                    continue
                try:
                    prof = GainPersistenceProfile.from_dict(pdata)
                except (KeyError, TypeError, ValueError):
                    continue
                if prof.entity_id != gcfg.entity_id:
                    continue
                if prof.schema_version < GAIN_PROFILE_SCHEMA_VERSION:
                    discarded_outdated += 1
                    continue
                loaded_profiles[gcfg.id] = prof
            if discarded_outdated > 0:
                _LOGGER.info(
                    "Discarding %d outdated gain persistence profile(s) (schema < %d) for immediate refresh",
                    discarded_outdated,
                    GAIN_PROFILE_SCHEMA_VERSION,
                )
            self.gain_profiles = loaded_profiles
        raw_ema = stored.get("power_gain_ema")
        if isinstance(raw_ema, dict):
            valid_gids = {g.id for g in self.system_config.gains}
            loaded_ema: dict[str, float] = {}
            for gid, val in raw_ema.items():
                if str(gid) not in valid_gids:
                    continue
                try:
                    fval = float(val)
                    if math.isfinite(fval) and fval >= 0.0:
                        loaded_ema[str(gid)] = fval
                except (TypeError, ValueError):
                    continue
            self._power_gain_ema = loaded_ema
        self.duty_learner = DutyCycleLearner.from_dict(
            stored.get("duty_cycle"),
            self.system_config.tuning.heat_source_profile.source_type,
        )
        raw_probes = stored.get("zone_probes")
        if isinstance(raw_probes, dict):
            valid_zids = {z.id for z in self.system_config.zones}
            loaded_probes: dict[str, ZoneProbeState] = {}
            for zid, pdata in raw_probes.items():
                if str(zid) not in valid_zids or not isinstance(pdata, dict):
                    continue
                try:
                    loaded_probes[str(zid)] = ZoneProbeState.from_dict(pdata)
                except (KeyError, TypeError, ValueError):
                    continue
            self.zone_probes = loaded_probes
        raw_guided = stored.get("guided_probe")
        if isinstance(raw_guided, dict):
            try:
                loaded_guided = GuidedProbeState.from_dict(raw_guided)
                valid_zids = {z.id for z in self.system_config.zones}
                if all(zid in valid_zids for zid in loaded_guided.zone_ids):
                    self.guided_probe = loaded_guided
            except (KeyError, TypeError, ValueError):
                self.guided_probe = None
        raw_last_temps = stored.get("last_known_zone_temps")
        if isinstance(raw_last_temps, dict):
            valid_zids = {z.id for z in self.system_config.zones}
            loaded_temps: dict[str, float] = {}
            for zid, val in raw_last_temps.items():
                if str(zid) not in valid_zids:
                    continue
                try:
                    fval = float(val)
                    if math.isfinite(fval):
                        loaded_temps[str(zid)] = fval
                except (TypeError, ValueError):
                    continue
            self._last_known_zone_temps = loaded_temps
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
                "last_valve_open_ts": self.last_valve_open_ts,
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
                "last_valid_zone_humidities": {
                    zid: round(float(val), 2)
                    for zid, val in self._last_valid_zone_humidities.items()
                    if math.isfinite(val)
                },
                "last_known_zone_temps": {
                    zid: round(float(val), 3)
                    for zid, val in self._last_known_zone_temps.items()
                    if math.isfinite(val)
                },
                "req_water_temp_ema": self._req_water_temp_ema,
                "calibration_backup": self.calibration_backup,
                "last_calibration_meta": self.last_calibration_meta,
                "gain_profiles": {
                    gid: prof.to_dict() for gid, prof in self.gain_profiles.items()
                },
                "power_gain_ema": {
                    gid: round(float(val), 2)
                    for gid, val in self._power_gain_ema.items()
                    if math.isfinite(val) and val >= 0.0
                },
                "duty_cycle": self.duty_learner.to_dict(),
                "zone_probes": {
                    zid: st.to_dict() for zid, st in self.zone_probes.items()
                },
                "guided_probe": (
                    self.guided_probe.to_dict() if self.guided_probe is not None else None
                ),
                "drift_days": self._drift_days,
                "drift_last_check_ts": self._drift_last_check_ts,
                "drift_reasons": self._drift_reasons,
            }
        )

    async def async_save_episodes(self) -> None:
        """Persist the Golden Episodes library to its dedicated store."""
        await self._episodes_store.async_save(self.episode_library.to_dict())

    def episode_library_summary(self) -> dict[str, Any]:
        """Return topology-aware summary metadata for the Golden Episodes library."""
        has_hp = bool(self._hub_val(CONF_HP_HEAT_OUTPUT_ENTITY))
        topo_hash = compute_topology_hash(self.system_config, has_hp)
        return self.episode_library.summary(topo_hash)

    def drift_summary(self) -> dict[str, Any]:
        """Return read-only drift status and recalibration recommendation."""
        ep_sum = self.episode_library_summary()
        mae_4h = self.observer.horizon_mae_c.get("4h")
        if mae_4h is None and self._drift_last_check_ts is None:
            status = "insufficient_data"
        elif self._drift_days >= DRIFT_CONSECUTIVE_DAYS:
            status = "drift_detected"
        else:
            status = "ok"
        return {
            "status": status,
            "drift_days": self._drift_days,
            "reasons": list(self._drift_reasons),
            "recalibration_recommended": bool(
                status == "drift_detected" and ep_sum.get("ready_for_calibration", False)
            ),
        }

    def _update_drift_tracker(self, now_ts: float, cooling_active: bool) -> None:
        """Check daily whether 4h MAE or u_out_scale bounds indicate model drift."""
        if cooling_active or self.zone_probes or self.guided_probe is not None:
            return
        if (
            self._drift_last_check_ts is not None
            and (now_ts - self._drift_last_check_ts) < 86400.0
        ):
            return
        mae_4h = self.observer.horizon_mae_c.get("4h")
        if mae_4h is None:
            return
        reasons: list[str] = []
        if mae_4h >= DRIFT_MAE_4H_THRESHOLD_C:
            reasons.append(f"4h_mae_{mae_4h:.2f}C")
        for z in self.system_config.zones:
            scale = float(self.observer.u_out_scale.get(z.id, 1.0))
            if scale <= DRIFT_U_OUT_SCALE_LOW or scale >= DRIFT_U_OUT_SCALE_HIGH:
                reasons.append(f"u_out_scale_pinned:{z.id}={scale:.2f}")
        self._drift_last_check_ts = now_ts
        self._drift_reasons = reasons
        if reasons:
            self._drift_days += 1
        else:
            self._drift_days = 0

    def _maybe_schedule_harvest(self, now_ts: float, cooling_active: bool) -> None:
        """Schedule a non-blocking background Golden Episode harvest when due."""
        if self._harvest_in_progress or cooling_active or self._tick_count < 2:
            return
        last_ts = self.episode_library.last_harvest_ts
        if last_ts is None or not self.episode_library.episodes:
            if last_ts is not None and (now_ts - last_ts) < 86400.0:
                return
            days = 10
        elif (now_ts - last_ts) >= 86400.0:
            days = 3
        else:
            return
        self._harvest_in_progress = True

        async def _run_bg_harvest() -> None:
            from .calibration import async_harvest_golden_episodes

            try:
                await async_harvest_golden_episodes(self.hass, self, days=days)
            except Exception as err:  # pragma: no cover - defensive background log
                _LOGGER.debug("Background Golden Episode harvest skipped: %s", err)
            finally:
                self._harvest_in_progress = False

        self.hass.async_create_task(_run_bg_harvest())

    @property
    def cooling_configured(self) -> bool:
        """Return True when a cooling active/mode entity is configured on the hub."""
        return bool(self._hub_val(CONF_COOLING_ACTIVE_ENTITY))

    def get_zone_preset_temp(self, zone_id: str, mode: str, preset: str) -> float:
        """Return Comfort or Eco setpoint (°C) for heating or cooling."""
        is_eco = str(preset).lower() == PRESET_ECO
        if str(mode).lower() == "cool":
            if is_eco:
                return round(float(self.zone_eco_targets_cool.get(zone_id, 24.5)), 1)
            return round(float(self.zone_targets_cool.get(zone_id, 23.5)), 1)
        if is_eco:
            return round(float(self.zone_eco_targets_heat.get(zone_id, 21.0)), 1)
        return round(float(self.zone_targets_heat.get(zone_id, 21.5)), 1)

    def _apply_runtime_zone_overrides(self) -> None:
        for z in self.system_config.zones:
            z.target_heat_c = self.zone_targets_heat.get(z.id, z.target_heat_c)
            z.target_cool_c = self.zone_targets_cool.get(z.id, z.target_cool_c)
            z.eco_heat_c = self.zone_eco_targets_heat.get(z.id, z.eco_heat_c)
            z.eco_cool_c = self.zone_eco_targets_cool.get(z.id, z.eco_cool_c)
            z.hvac_mode = self.zone_hvac_modes.get(z.id, z.hvac_mode)

    def _is_hass_running(self) -> bool:
        """Return True when Home Assistant is running (or state is unset in minimal mocks)."""
        state = getattr(self.hass, "state", None)
        if state is None:
            return True
        return state == CoreState.running or str(state).lower() == "running"

    def _watch_schedule_entities(self, entity_ids: list[str]) -> None:
        """Subscribe to newly discovered schedule entities so transitions refresh promptly."""
        new_ents = [
            eid
            for eid in entity_ids
            if eid and eid not in self._watched_schedule_entities
        ]
        if not new_ents:
            return
        self._watched_schedule_entities.update(new_ents)
        self._unsub_listeners.append(
            async_track_state_change_event(
                self.hass, new_ents, self._handle_important_state_change
            )
        )

    @callback
    def async_setup_listeners(self) -> None:
        """Subscribe to compressor, HP mode, schedule changes, and HA lifecycle events."""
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
        sched_watch: list[str] = []
        hub_sched = self._hub_val(CONF_SCHEDULE_ENTITY)
        if hub_sched:
            sched_watch.append(str(hub_sched))
        for z in self.system_config.zones:
            if z.schedule_entity:
                sched_watch.append(str(z.schedule_entity))
        self._watch_schedule_entities(sched_watch)

        bus = getattr(self.hass, "bus", None)
        if bus is not None and hasattr(bus, "async_listen_once"):

            async def _on_ha_stop(_event: Event) -> None:
                self._unsub_ha_stop = None
                await self.async_save_storage()

            self._unsub_ha_stop = bus.async_listen_once(
                EVENT_HOMEASSISTANT_STOP, _on_ha_stop
            )
            if not self._is_hass_running():

                @callback
                def _on_ha_started(_event: Event) -> None:
                    self._unsub_ha_started = None
                    self._handle_important_state_change(_event)

                self._unsub_ha_started = bus.async_listen_once(
                    EVENT_HOMEASSISTANT_STARTED, _on_ha_started
                )

    @callback
    def async_teardown_listeners(self) -> None:
        for unsub in self._unsub_listeners:
            unsub()
        self._unsub_listeners.clear()
        if self._unsub_ha_stop is not None:
            self._unsub_ha_stop()
            self._unsub_ha_stop = None
        if self._unsub_ha_started is not None:
            self._unsub_ha_started()
            self._unsub_ha_started = None
        self._watched_schedule_entities.clear()
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
            self._debounce_handle = None
        if self._gain_profiles_task is not None and not self._gain_profiles_task.done():
            self._gain_profiles_task.cancel()
            self._gain_profiles_task = None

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

    def _read_cooling_active_opt(self, entity_id: str | None) -> bool | None:
        return read_cooling_active_opt(self.hass, entity_id)

    async def _build_zone_schedule_horizon(
        self, now_utc: datetime
    ) -> list[list[ZoneScheduleStep]] | None:
        """Build per-(step, zone) schedule lookahead from Scheduler Card & HA schedules."""
        res = await async_build_zone_schedule_horizon(
            self.hass,
            self.entry.entry_id,
            self.system_config,
            hub_schedule_entity=self._hub_val(CONF_SCHEDULE_ENTITY) or None,
            night_setback_enabled=self.night_setback_enabled,
            zone_targets_heat=self.zone_targets_heat,
            zone_eco_targets_heat=self.zone_eco_targets_heat,
            zone_preset_modes=self.zone_preset_modes,
            last_sched_mode=self._last_sched_mode,
            now_utc=now_utc,
        )
        self.zone_schedule_sources.update(res.zone_schedule_sources)
        self.zone_next_schedule_change.update(res.zone_next_schedule_change)
        discovered_sched: list[str] = []
        for src in res.zone_schedule_sources.values():
            if src:
                discovered_sched.extend(
                    re.findall(r"(?:switch|schedule)\.[a-z0-9_]+", str(src))
                )
        if discovered_sched:
            self._watch_schedule_entities(discovered_sched)
        return res.horizon

    def _read_internal_gains_split(
        self, dt_s: float = 300.0
    ) -> tuple[dict[str, float], dict[str, float]]:
        return read_internal_gains_split(
            self.hass,
            self.system_config.zones,
            self.system_config.gains,
            ema_state=self._power_gain_ema,
            dt_s=dt_s,
            gain_profiles=self.gain_profiles,
        )

    def _read_internal_gains_per_source(
        self, dt_s: float = 300.0
    ) -> tuple[dict[str, float], dict[str, float]]:
        return read_internal_gains_per_source(
            self.hass,
            self.system_config.zones,
            self.system_config.gains,
            ema_state=self._power_gain_ema,
            dt_s=dt_s,
            gain_profiles=self.gain_profiles,
        )

    def _maybe_schedule_gain_profile_refresh(self, now_ts: float) -> None:
        gains = self.system_config.gains
        if not gains:
            self.gain_profiles.clear()
            return
        if not hasattr(self.hass, "async_create_task"):
            return
        if self._gain_profiles_task is not None and not self._gain_profiles_task.done():
            return
        if (now_ts - self._gain_profiles_last_attempt_ts) < 900.0:
            return
        needs_refresh = any(
            (g.id not in self.gain_profiles)
            or (self.gain_profiles[g.id].entity_id != g.entity_id)
            or (self.gain_profiles[g.id].schema_version < GAIN_PROFILE_SCHEMA_VERSION)
            or ((now_ts - self.gain_profiles[g.id].updated_ts) >= 86400.0)
            for g in gains
        )
        if not needs_refresh:
            return
        self._gain_profiles_last_attempt_ts = now_ts
        local_tz_name = getattr(self.hass.config, "time_zone", None)
        zone_dbias_eids: dict[str, str] = {}
        try:
            from homeassistant.helpers import entity_registry as er

            ent_reg = er.async_get(self.hass)
            entry_id = getattr(self.entry, "entry_id", None)
            if ent_reg is not None and entry_id:
                for z in self.system_config.zones:
                    eid = ent_reg.async_get_entity_id(
                        "sensor", DOMAIN, f"{entry_id}_{z.id}_disturbance_bias_w"
                    )
                    if eid:
                        zone_dbias_eids[z.id] = eid
        except Exception:  # pragma: no cover - optional in mocked unit tests
            pass
        existing_profs = dict(self.gain_profiles)

        async def _run_refresh() -> None:
            try:
                refreshed = await async_refresh_gain_profiles(
                    self.hass,
                    list(self.system_config.gains),
                    local_tz_name=local_tz_name,
                    zone_dbias_eids=zone_dbias_eids or None,
                    existing_profiles=existing_profs,
                )
                if refreshed:
                    self.gain_profiles = refreshed
                    await self.async_save_storage()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # pragma: no cover - defensive background guard
                _LOGGER.debug("Background gain persistence refresh failed: %s", err)

        self._gain_profiles_task = self.hass.async_create_task(_run_refresh())

    async def _fetch_weather_forecast(
        self,
        weather_entity: str | None,
        cloud_override_entity: str | None,
        fallback_temp: float,
        now_ts: float | None = None,
    ) -> tuple[list[ForecastStep], float | None, str | None, dict[str, Any]]:
        return await self._weather_fetcher.async_fetch(
            self.hass,
            weather_entity,
            cloud_override_entity,
            fallback_temp,
            now_ts=now_ts,
        )

    def _read_outdoor_temp(self) -> tuple[float, bool]:
        """Read outdoor temperature with fallback to last valid reading or 5.0°C."""
        t_out_raw = read_float(self.hass, self._hub_val(CONF_OUTDOOR_TEMP_ENTITY))
        if t_out_raw is not None:
            self._last_valid_outdoor_temp = t_out_raw
            return t_out_raw, True
        if self._last_valid_outdoor_temp is not None:
            return self._last_valid_outdoor_temp, False
        return 5.0, False

    def _read_ambient_temp(self) -> float:
        """Read house-core / ambient reference temperature with fallback."""
        eid = self._hub_val(CONF_AMBIENT_TEMP_ENTITY)
        if eid:
            t_amb_raw = read_float(self.hass, eid)
            if t_amb_raw is not None and -10.0 <= t_amb_raw <= 50.0:
                self._last_valid_ambient_temp = t_amb_raw
                return t_amb_raw
            if self._last_valid_ambient_temp is not None:
                return self._last_valid_ambient_temp
        return float(self.system_config.ambient_temp_c)

    def _update_hp_cycle_state(
        self,
        now_ts: float,
        comp_on: bool,
        hp_status: str,
        *,
        has_active_entity: bool = True,
        has_status_entity: bool = True,
        cooling_active: bool = False,
        hp_defrost_on: bool = False,
        flow_in_temp: float | None = None,
        flow_out_temp: float | None = None,
    ) -> tuple[float | None, float | None, float | None, float]:
        """Track heating/compressor cycle ages, post-DHW window, and rolling fatigue."""
        profile = self.system_config.tuning.heat_source_profile
        defrost_now = is_defrost_active(
            profile, defrost_on=hp_defrost_on, hp_status=hp_status
        )
        is_heating_now = is_heating_active(
            profile,
            active_on=comp_on,
            hp_status=hp_status,
            has_active_entity=has_active_entity,
            has_status_entity=has_status_entity,
            cooling_active=cooling_active,
            defrost_active=defrost_now,
            flow_in_temp=flow_in_temp,
            flow_out_temp=flow_out_temp,
        )
        if is_heating_now:
            if self._heating_started_ts is None:
                self._heating_started_ts = now_ts
            heating_cycle_age_s: float | None = max(0.0, now_ts - self._heating_started_ts)
        elif defrost_now:
            # Preserve heating cycle timer across brief ASHP defrost interruptions
            heating_cycle_age_s = (
                max(0.0, now_ts - self._heating_started_ts)
                if self._heating_started_ts is not None
                else None
            )
        else:
            self._heating_started_ts = None
            heating_cycle_age_s = None

        is_dhw_now = is_dhw_active(profile, active_on=comp_on, hp_status=hp_status)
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
            self._cycle_fatigue_min = min(
                360.0,
                max(self._cycle_fatigue_min + dt_min, compressor_cycle_age_s / 60.0),
            )
            self._was_comp_on = True
        elif defrost_now:
            compressor_cycle_age_s = (
                max(0.0, now_ts - self._comp_started_ts)
                if self._comp_started_ts is not None
                else None
            )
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
    ) -> TelemetrySnapshot:
        """Collect all HA sensor states into a TelemetrySnapshot and update cycle timers."""
        hass = self.hass
        zone_temps = {z.id: read_float(hass, z.temp_entity) for z in self.system_config.zones}
        zone_hums: dict[str, float | None] = {}
        for z in self.system_config.zones:
            if not z.humidity_entity:
                zone_hums[z.id] = None
                continue
            raw_rh = read_float(hass, z.humidity_entity)
            if raw_rh is not None and math.isfinite(raw_rh) and 0.0 <= raw_rh <= 100.0:
                self._last_valid_zone_humidities[z.id] = raw_rh
                zone_hums[z.id] = raw_rh
            else:
                zone_hums[z.id] = self._last_valid_zone_humidities.get(z.id)
        valve_open = read_controlled_valves(
            hass, self.system_config.zones, self._last_known_valves
        )
        uncontrolled_valve_open = read_uncontrolled_valves(
            hass, self.system_config.uncontrolled_zones, self._last_known_uncontrolled_valves
        )

        hp_heat_raw = read_float(hass, self._hub_val(CONF_HP_HEAT_OUTPUT_ENTITY))
        # Handle either kW or W sensor automatically
        hp_heat_w = (
            hp_heat_raw * 1000.0
            if (hp_heat_raw is not None and 0.1 < hp_heat_raw < 50.0)
            else hp_heat_raw
        )

        defrost_ent = self._hub_val(CONF_HP_DEFROST_ENTITY)
        hp_defrost_raw = read_bool_opt(hass, defrost_ent)
        hp_defrost_on = bool(hp_defrost_raw) if hp_defrost_raw is not None else False
        elec_ent = self._hub_val(CONF_HP_ELEC_POWER_ENTITY)
        hp_elec_power_w = read_power_w(hass, elec_ent)
        hp_flow_rate_l_min = read_flow_rate_l_min_opt(hass, self._hub_val(CONF_HP_FLOW_RATE_ENTITY))
        mod_ent = self._hub_val(CONF_HP_MODULATION_ENTITY)
        hp_modulation_pct = read_percent_opt(hass, mod_ent)

        comp_ent = self._hub_val(CONF_COMPRESSOR_ENTITY)
        comp_raw = read_active_state_opt(hass, comp_ent)
        if comp_raw is not None:
            self._last_comp_on = comp_raw
            comp_on = comp_raw
        elif comp_ent:
            comp_on = self._last_comp_on
        elif hp_modulation_pct is not None:
            comp_on = hp_modulation_pct > 0.0
            self._last_comp_on = comp_on
        elif hp_elec_power_w is not None:
            elec_thresh = max(150.0, 0.03 * float(self.system_config.tuning.nominal_hp_power_w))
            comp_on = hp_elec_power_w > elec_thresh
            self._last_comp_on = comp_on
        elif mod_ent or elec_ent:
            comp_on = self._last_comp_on
        else:
            comp_on = False

        status_ent = self._hub_val(CONF_HP_STATUS_ENTITY)
        status_raw = read_str_opt(hass, status_ent)
        if status_raw is not None:
            self._last_hp_status = status_raw
            hp_status = status_raw
        elif status_ent:
            hp_status = self._last_hp_status
        else:
            hp_status = ""

        flow_in_c = read_float(hass, self._hub_val(CONF_FLOW_IN_ENTITY))
        flow_out_c = read_float(hass, self._hub_val(CONF_FLOW_OUT_ENTITY))
        brine_in_c = read_float(hass, self._hub_val(CONF_BRINE_IN_ENTITY))
        hp_target_ent = self._hub_val(CONF_HP_TARGET_TEMP_ENTITY)
        hp_target_temp_c = read_float(hass, hp_target_ent)
        hp_target_write_ent = self._hub_val(CONF_HP_TARGET_WRITE_ENTITY)
        hp_target_write_c = read_float(hass, hp_target_write_ent)
        if hp_target_temp_c is None and hp_target_write_c is not None:
            hp_target_temp_c = hp_target_write_c
        hp_target_temp_unavail = bool(hp_target_ent) and (hp_target_temp_c is None)

        cool_ent = self._hub_val(CONF_COOLING_ACTIVE_ENTITY)
        cool_raw = self._read_cooling_active_opt(cool_ent)
        if cool_raw is not None:
            self._last_cooling_active = cool_raw
            cooling_active = cool_raw
        elif cool_ent:
            cooling_active = self._last_cooling_active
        else:
            cooling_active = False

        has_active_ent = bool(
            comp_ent
            or self._hub_val(CONF_HP_MODULATION_ENTITY)
            or self._hub_val(CONF_HP_ELEC_POWER_ENTITY)
        )
        has_status_ent = bool(status_ent)
        (
            heating_cycle_age_s,
            compressor_cycle_age_s,
            seconds_since_dhw_end,
            cycle_fatigue_min,
        ) = self._update_hp_cycle_state(
            now_ts,
            comp_on,
            hp_status,
            has_active_entity=has_active_ent,
            has_status_entity=has_status_ent,
            cooling_active=cooling_active,
            hp_defrost_on=hp_defrost_on,
            flow_in_temp=flow_in_c,
            flow_out_temp=flow_out_c,
        )

        pv_power_w = read_power_w(hass, self._hub_val(CONF_PV_POWER_ENTITY))
        grid_export_w = read_power_w(hass, self._hub_val(CONF_GRID_EXPORT_ENTITY))
        pv_fc_ents = self._hub_val(CONF_PV_FORECAST_ENTITIES) or []
        if isinstance(pv_fc_ents, str):
            pv_fc_ents = [pv_fc_ents]
        pv_fc_vals = [
            v for v in (read_power_w(hass, eid) for eid in pv_fc_ents) if v is not None
        ]
        pv_forecast_next_hour_w = sum(pv_fc_vals) if pv_fc_vals else None

        price_current: float | None = None
        price_forecast: list[PricePoint] = []
        price_binary_is_cheap: bool | None = None
        price_source = "disabled"
        price_ent = self._hub_val(CONF_PRICE_ENTITY)
        if price_ent:
            price_state = hass.states.get(price_ent)
            if price_ent.startswith("binary_sensor."):
                if price_state is None or str(price_state.state).lower() in (
                    "unavailable",
                    "unknown",
                    "none",
                    "",
                ):
                    price_source = "unavailable"
                else:
                    is_on = str(price_state.state).lower() == "on"
                    mode = self.system_config.tuning.price_binary_mode
                    price_binary_is_cheap = is_on if mode == "off_peak_is_on" else (not is_on)
                    price_source = "binary"
            else:
                if price_state is None:
                    price_source = "unavailable"
                else:
                    local_tz = resolve_local_tz(getattr(self.hass.config, "time_zone", None))
                    price_current, price_forecast, price_source = parse_price_attributes(
                        price_state.state,
                        price_state.attributes,
                        now_utc,
                        local_tz=local_tz,
                    )

        telemetry = TelemetrySnapshot(
            timestamp_utc=now_utc,
            zone_temps=zone_temps,
            zone_humidities=zone_hums,
            valve_open=valve_open,
            compressor_on=comp_on,
            hp_status=hp_status,
            hp_heat_output_w=hp_heat_w,
            flow_in_temp=flow_in_c,
            flow_out_temp=flow_out_c,
            outdoor_temp=t_out,
            ambient_temp=self._read_ambient_temp(),
            cooling_active=cooling_active,
            shutter_closures=read_shutter_closures(hass, self.system_config.windows),
            cloud_coverage_pct=cur_cloud,
            weather_condition=cur_cond,
            hp_offset_k=read_float(hass, self._hub_val(CONF_HP_OFFSET_ENTITY)),
            heating_cycle_age_s=heating_cycle_age_s,
            compressor_cycle_age_s=compressor_cycle_age_s,
            cycle_fatigue_min=cycle_fatigue_min,
            pv_power_w=pv_power_w,
            grid_export_w=grid_export_w,
            pv_forecast_next_hour_w=pv_forecast_next_hour_w,
            brine_in_temp=brine_in_c,
            hp_target_temp=hp_target_temp_c,
            hp_target_temp_unavailable=hp_target_temp_unavail,
            hp_target_write_temp_c=hp_target_write_c,
            seconds_since_dhw_end=seconds_since_dhw_end,
            uncontrolled_valve_open=uncontrolled_valve_open,
            has_active_entity=has_active_ent,
            has_status_entity=has_status_ent,
            hp_defrost_on=hp_defrost_on,
            hp_elec_power_w=hp_elec_power_w,
            hp_flow_rate_l_min=hp_flow_rate_l_min,
            hp_modulation_pct=hp_modulation_pct,
            has_defrost_entity=bool(defrost_ent),
            price_current=price_current,
            price_forecast=price_forecast,
            price_binary_is_cheap=price_binary_is_cheap,
            price_source=price_source,
        )
        return telemetry

    def _compute_live_solar_gains(
        self,
        now_utc: datetime,
        cur_cloud: float | None,
        cur_cond: str | None,
        shutter_closures: dict[str, float],
    ) -> tuple[dict[str, float], float, str | None, float | None]:
        """Compute live per-zone solar gains (W) with optional pyranometer override scaling."""
        return compute_live_solar_gains(
            self.hass,
            self.system_config,
            self.observer.solar_mult,
            now_utc,
            cur_cloud,
            cur_cond,
            shutter_closures,
            self._hub_val(CONF_SOLAR_IRRADIANCE_ENTITY),
        )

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
            weather_ent, cloud_ent, t_out, now_ts=now_ts
        )

        telemetry = self._build_telemetry_snapshot(
            now_utc, now_ts, t_out, cur_cloud, cur_cond
        )
        q_sol_now, effective_ghi_wm2, solar_override_entity, solar_override_wm2 = (
            self._compute_live_solar_gains(
                now_utc, cur_cloud, cur_cond, telemetry.shutter_closures
            )
        )
        telemetry.solar_override_wm2 = solar_override_wm2
        q_int_now, gain_watts_now = self._read_internal_gains_per_source(dt_s)
        q_int_rad_now = compute_radiant_zone_gains(
            self.system_config.zones, self.system_config.gains, gain_watts_now
        )
        self._last_gain_watts = gain_watts_now
        self._maybe_schedule_gain_profile_refresh(now_ts)

        profile = self.system_config.tuning.heat_source_profile
        defrost_now = is_defrost_active(
            profile,
            defrost_on=telemetry.hp_defrost_on,
            hp_status=telemetry.hp_status,
        )
        is_heating_now = is_heating_active(
            profile,
            active_on=telemetry.compressor_on,
            hp_status=telemetry.hp_status,
            has_active_entity=telemetry.has_active_entity,
            has_status_entity=telemetry.has_status_entity,
            cooling_active=telemetry.cooling_active,
            defrost_active=defrost_now,
            flow_in_temp=telemetry.flow_in_temp,
            flow_out_temp=telemetry.flow_out_temp,
        )
        resolved_season = self.optimizer.resolve_season_mode(
            self.season_mode,
            telemetry,
            supports_cooling=profile.supports_cooling,
        )

        probe_actions: dict[str, ZoneProbeAction] = {}
        probes_dirty = False
        if self.zone_probes and resolved_season != "cooling":
            zone_map = {z.id: z for z in self.system_config.zones}
            for zid in list(self.zone_probes):
                zcfg = zone_map.get(zid)
                if zcfg is None or zcfg.hvac_mode != "heat":
                    self.zone_probes.pop(zid, None)
                    probes_dirty = True
                    _LOGGER.info(
                        "Zone probe for '%s' cancelled (zone missing or hvac_mode != heat)",
                        zid,
                    )
                    continue
                state = self.zone_probes[zid]
                next_state, action = step_zone_probe(
                    state,
                    now_ts,
                    telemetry.zone_temps.get(zid),
                    dt_s=dt_s,
                    piggyback_heating_active=bool(is_heating_now),
                )
                if next_state is None or action is None:
                    self.zone_probes.pop(zid, None)
                    probes_dirty = True
                    started_iso = datetime.fromtimestamp(
                        state.started_ts, tz=timezone.utc
                    ).isoformat()
                    _LOGGER.info(
                        "Zone probe for '%s' completed/expired after %d cycle(s); "
                        "started_at=%s (use as history_start/start_time for calibration)",
                        zid,
                        state.cycles_completed,
                        started_iso,
                    )
                else:
                    if next_state != state:
                        self.zone_probes[zid] = next_state
                        probes_dirty = True
                    probe_actions[zid] = action
        if self.guided_probe is not None and resolved_season != "cooling":
            zone_map = {z.id: z for z in self.system_config.zones}
            if not all(
                (zid in zone_map and zone_map[zid].hvac_mode == "heat")
                for zid in self.guided_probe.zone_ids
            ):
                self.guided_probe = None
                probes_dirty = True
                _LOGGER.info("Guided probe cancelled (zone missing or hvac_mode != heat)")
            else:
                local_tz = resolve_local_tz(getattr(self.hass.config, "time_zone", None))
                local_hour = datetime.now(local_tz).hour
                is_night_now = local_hour >= 22 or local_hour < 7
                zone_targets = {
                    zid: self.zone_targets_heat.get(zid, zone_map[zid].target_heat_c)
                    for zid in self.guided_probe.zone_ids
                }
                next_guided, guided_actions = step_guided_probe(
                    self.guided_probe,
                    now_ts,
                    telemetry.zone_temps,
                    zone_targets,
                    dt_s=dt_s,
                    piggyback_heating_active=bool(is_heating_now),
                    is_night=is_night_now,
                )
                if next_guided is None:
                    _LOGGER.info(
                        "Guided probe completed/expired after %d slot(s)",
                        self.guided_probe.slots_completed,
                    )
                    self.guided_probe = None
                    probes_dirty = True
                else:
                    if next_guided != self.guided_probe:
                        self.guided_probe = next_guided
                        probes_dirty = True
                    for zid, g_act in guided_actions.items():
                        if zid not in probe_actions:
                            probe_actions[zid] = g_act
        if probes_dirty:
            await self.async_save_storage()

        for z in self.system_config.zones:
            live_t = telemetry.zone_temps.get(z.id)
            if live_t is not None and math.isfinite(live_t):
                self._last_known_zone_temps[z.id] = float(live_t)

        solver_error: str | None = None
        try:
            estimates_list = self.observer.predict_and_update(
                dt_s,
                telemetry,
                q_sol_now,
                q_int_now,
                q_int_rad=q_int_rad_now,
                pause_adaptation_zones=set(probe_actions.keys()) if probe_actions else None,
            )
            estimates = {e.zone_id: e for e in estimates_list}
        except Exception as err:
            _LOGGER.exception("Observer failed; activating fallback hysteresis")
            solver_error = f"Observer {type(err).__name__}: {err}"
            estimates = self._build_fallback_estimates(telemetry, now_ts)

        opt_valves, opt_last_change = self._prepare_optimizer_valves(telemetry.valve_open)

        if self.duty_learner.source_type != profile.source_type:
            self.duty_learner.reset(profile.source_type)

        is_dhw_now = is_dhw_active(
            profile,
            active_on=telemetry.compressor_on,
            hp_status=telemetry.hp_status,
        )
        cooling_now = telemetry.cooling_active or self.season_mode == "cool"
        open_ctrl_w = sum(
            z.hydraulic_weight
            for z in self.system_config.zones
            if z.hvac_mode == "heat" and opt_valves.get(z.id, False)
        )
        total_ctrl_heat_w = sum(
            z.hydraulic_weight for z in self.system_config.zones if z.hvac_mode == "heat"
        )
        if open_ctrl_w > 0.0:
            mean_op_deficit_c = sum(
                z.hydraulic_weight
                * (
                    z.target_heat_c
                    - (estimates[z.id].t_operative if z.id in estimates else z.target_heat_c)
                )
                for z in self.system_config.zones
                if z.hvac_mode == "heat" and opt_valves.get(z.id, False)
            ) / open_ctrl_w
        else:
            mean_op_deficit_c = 0.0
        live_heat_w, _ = estimate_live_heat_output_w(
            profile,
            hp_heat_output_w=telemetry.hp_heat_output_w,
            flow_in_temp=telemetry.flow_in_temp,
            flow_out_temp=telemetry.flow_out_temp,
            hp_flow_rate_l_min=telemetry.hp_flow_rate_l_min,
            hp_elec_power_w=telemetry.hp_elec_power_w,
            hp_modulation_pct=telemetry.hp_modulation_pct,
            outdoor_temp=t_out,
            brine_in_temp=telemetry.brine_in_temp,
            nominal_hp_power_w=self.system_config.tuning.nominal_hp_power_w,
        )
        if solver_error is None:
            self.duty_learner.update(
                t_out,
                dt_s,
                profile,
                self.system_config.tuning.nominal_hp_power_w,
                is_heating_now=is_heating_now,
                is_dhw_now=is_dhw_now,
                cooling_active=cooling_now,
                open_ctrl_weight=open_ctrl_w,
                total_ctrl_heat_weight=total_ctrl_heat_w,
                mean_op_deficit_c=mean_op_deficit_c,
                in_setback_ramp=self._last_in_setback_ramp,
                hp_heat_output_w=telemetry.hp_heat_output_w,
                flow_in_temp=telemetry.flow_in_temp,
                flow_out_temp=telemetry.flow_out_temp,
                has_active_entity=telemetry.has_active_entity,
                has_status_entity=telemetry.has_status_entity,
                live_heat_output_w=live_heat_w,
            )
        if not is_heating_now and not defrost_now:
            self._mid_cycle_closed_ts.clear()
        else:
            for z in self.system_config.zones:
                if opt_valves.get(z.id, False):
                    self._mid_cycle_closed_ts.pop(z.id, None)

        # Ignore zones that are inactive for the current effective season
        if self.season_mode == "off":
            active_hvac_mode: str | None = None
        elif self.season_mode == "cool":
            active_hvac_mode = "cool"
        elif self.season_mode == "heat":
            active_hvac_mode = "heat"
        else:
            active_hvac_mode = "cool" if telemetry.cooling_active else "heat"

        degraded_zones = (
            []
            if active_hvac_mode is None
            else [
                z.id
                for z in self.system_config.zones
                if z.hvac_mode == active_hvac_mode
                and z.id in estimates
                and not estimates[z.id].sensor_healthy
            ]
        )

        zone_schedule_h = await self._build_zone_schedule_horizon(now_utc)
        if solver_error is None:
            try:
                config_snapshot = replace(
                    self.system_config,
                    zones=[replace(z) for z in self.system_config.zones],
                )
                decide_fn = functools.partial(
                    self.optimizer.decide,
                    config_snapshot,
                    self.observer,
                    telemetry,
                    forecast_steps,
                    opt_valves,
                    opt_last_change,
                    now_ts,
                    season_mode=self.season_mode,
                    hp_write_history=list(self.hp_write_history),
                    q_int_now=q_int_now,
                    schedule_enabled=self.night_setback_enabled,
                    local_tz_name=getattr(self.hass.config, "time_zone", None),
                    cycle_trim_active=self._cycle_trim_active,
                    cycle_trim_offset_k=self._cycle_trim_offset_k,
                    comp_stopped_ts=self._comp_stopped_ts,
                    zone_schedule_h=zone_schedule_h,
                    adaptive_cold_setback=self.adaptive_cold_setback_enabled,
                    zone_eco_cool=dict(self.zone_eco_targets_cool),
                    zone_presets=dict(self.zone_preset_modes),
                    mid_cycle_closed_ts=dict(self._mid_cycle_closed_ts),
                    prev_required_water_temp_c=self._req_water_temp_ema,
                    tick_dt_s=dt_s,
                    gain_watts_now=gain_watts_now,
                    gain_profiles=dict(self.gain_profiles),
                    duty_learner=self.duty_learner,
                    q_int_rad_now=q_int_rad_now,
                    probe_actions=dict(probe_actions) if probe_actions else None,
                    hp_curve_control_enabled=self.hp_curve_control_enabled,
                )
                if hasattr(self.hass, "async_add_executor_job"):
                    decision = await self.hass.async_add_executor_job(decide_fn)
                else:
                    decision = decide_fn()
            except Exception as err:
                _LOGGER.exception("MPC optimizer failed; activating fallback hysteresis")
                solver_error = f"Optimizer {type(err).__name__}: {err}"

        if solver_error is not None:
            self._consecutive_solver_errors += 1
            self._last_solver_error = solver_error
            self._last_solver_error_utc = now_utc
            decision = build_fallback_decision(
                self.system_config,
                telemetry,
                opt_valves,
                opt_last_change,
                now_ts,
                season_mode=self.season_mode,
                last_known_temps=self._last_known_zone_temps,
                zone_presets=self.zone_preset_modes,
                zone_eco_heat=self.zone_eco_targets_heat,
                zone_eco_cool=self.zone_eco_targets_cool,
                degraded_zones=degraded_zones,
                solver_error=solver_error,
            )
        else:
            self._consecutive_solver_errors = 0
            self._last_solver_error = None

        fallback_active = bool(decision.fallback_active)
        fallback_reason = decision.fallback_reason
        degraded_zones = list(decision.fallback_zones)

        self._last_in_setback_ramp = (
            decision.season_mode == "heating"
            and (
                decision.reason == "ramp"
                or any("ramp" in r for r in decision.zone_reasons.values())
            )
        )
        self._req_water_temp_ema = (
            decision.required_water_temp_c if decision.season_mode == "heating" else None
        )

        if is_heating_now:
            for z in self.system_config.zones:
                was_open = opt_valves.get(z.id, False)
                now_open = decision.recommended_valves.get(z.id, False)
                if was_open and not now_open:
                    self._mid_cycle_closed_ts[z.id] = now_ts
                elif (not was_open) and now_open:
                    self._mid_cycle_closed_ts.pop(z.id, None)

        _, exercise_state_changed = apply_valve_exercise(
            self.system_config,
            decision,
            telemetry,
            telemetry.valve_open,
            self.last_valve_open_ts,
            self._valve_exercise_started_ts,
            now_ts,
            shadow_mode=self.shadow_mode,
        )

        self._update_shadow_valves(decision, opt_valves, now_ts)
        applied_saved = await self._apply_decision(decision, telemetry, now_ts)
        if exercise_state_changed and not applied_saved:
            await self.async_save_storage()

        await self._async_sync_fallback_notification(
            fallback_active=fallback_active,
            fallback_reason=fallback_reason,
            degraded_zones=degraded_zones,
            solver_error=solver_error,
        )

        self._update_drift_tracker(now_ts, telemetry.cooling_active)
        self._maybe_schedule_harvest(now_ts, telemetry.cooling_active)

        self._tick_count += 1
        if self._tick_count % 6 == 0:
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
            forecast_cached=bool(weather_meta["forecast_cached"]),
            forecast_age_s=weather_meta["forecast_age_s"],
        )

        cycle_trim_or_offset = (not profile.is_modulating) and (
            self.system_config.tuning.cycle_trim_enabled or telemetry.hp_offset_k is not None
        )
        duty_summary = self.duty_learner.summary(
            t_out,
            profile,
            cycle_trim_active_or_offset=cycle_trim_or_offset,
        )

        return CoordinatorData(
            estimates=estimates,
            decision=decision,
            telemetry=telemetry,
            timestamp_utc=now_utc,
            hp_writes_today=len(recent_writes),
            weather=weather_diag,
            duty_cycle_summary=duty_summary,
            fallback_active=fallback_active,
            fallback_reason=fallback_reason,
            degraded_zones=degraded_zones,
            solver_error=solver_error,
            consecutive_solver_errors=self._consecutive_solver_errors,
            last_solver_error_utc=self._last_solver_error_utc,
        )

    def _build_fallback_estimates(
        self,
        telemetry: TelemetrySnapshot,
        now_ts: float,
    ) -> dict[str, ZoneEstimate]:
        """Build best-effort ZoneEstimate entries when the EKF observer raises."""
        timeout_s = self.system_config.tuning.sensor_unavailable_timeout_minutes * 60.0
        prev_estimates = self.data.estimates if self.data is not None else {}
        out: dict[str, ZoneEstimate] = {}
        for z in self.system_config.zones:
            live_t = telemetry.zone_temps.get(z.id)
            if live_t is not None and math.isfinite(live_t):
                t_val = float(live_t)
                healthy = True
            else:
                last_seen = self.observer._last_seen_temp_ts.get(z.id, now_ts)
                healthy = (now_ts - last_seen) <= timeout_s
                if z.id in self._last_known_zone_temps:
                    t_val = float(self._last_known_zone_temps[z.id])
                elif z.id in prev_estimates:
                    t_val = float(prev_estimates[z.id].t_operative)
                else:
                    t_val = float(z.target_heat_c)
            prev = prev_estimates.get(z.id)
            out[z.id] = ZoneEstimate(
                zone_id=z.id,
                t_air=t_val,
                t_slab=prev.t_slab if prev is not None else t_val,
                d_bias_w=prev.d_bias_w if prev is not None else 0.0,
                t_operative=t_val,
                solar_gain_w=0.0,
                ufh_power_w=0.0,
                internal_gain_w=0.0,
                u_out_scale=self.observer.u_out_scale.get(z.id, 1.0),
                solar_mult=self.observer.solar_mult.get(z.id, 1.0),
                dew_point_c=prev.dew_point_c if prev is not None else None,
                sensor_healthy=healthy,
                env_radiant_offset_c=0.0,
            )
        return out

    async def _async_sync_fallback_notification(
        self,
        *,
        fallback_active: bool,
        fallback_reason: str,
        degraded_zones: list[str],
        solver_error: str | None,
    ) -> None:
        """Create/update or auto-dismiss the persistent notification for fallback mode."""
        notif_id = f"{DOMAIN}_{self.entry.entry_id}_fallback"
        key = f"{fallback_reason}|{','.join(degraded_zones)}|{solver_error or ''}"
        if fallback_active:
            if key == self._active_fallback_notification_key:
                return
            name_map = {z.id: z.name for z in self.system_config.zones}
            parts: list[str] = []
            if degraded_zones:
                names = ", ".join(name_map.get(zid, zid) for zid in degraded_zones)
                timeout_min = self.system_config.tuning.sensor_unavailable_timeout_minutes
                parts.append(
                    f"Room temperature sensor(s) unavailable for more than {timeout_min} min: **{names}**."
                )
            if solver_error:
                parts.append(f"Controller solver/observer error: `{solver_error}`.")
            band_c = self.system_config.tuning.fallback_hysteresis_c
            parts.append(
                f"Affected zone(s) are running automatic ±{band_c:.2f} °C hysteresis fallback "
                "until normal operation resumes."
            )
            title = f"{self.hub_name}: Fallback Mode Active"
            message = "\n\n".join(parts)
            try:
                await self.hass.services.async_call(
                    "persistent_notification",
                    "create",
                    {
                        "notification_id": notif_id,
                        "title": title,
                        "message": message,
                    },
                    blocking=False,
                )
                self._active_fallback_notification_key = key
            except Exception:  # pragma: no cover - defensive
                _LOGGER.debug("Unable to create persistent notification %s", notif_id)
        elif self._active_fallback_notification_key is not None:
            try:
                await self.hass.services.async_call(
                    "persistent_notification",
                    "dismiss",
                    {"notification_id": notif_id},
                    blocking=False,
                )
            except Exception:  # pragma: no cover - defensive
                _LOGGER.debug("Unable to dismiss persistent notification %s", notif_id)
            self._active_fallback_notification_key = None

    async def _apply_decision(
        self, decision: ControlDecision, telemetry: TelemetrySnapshot, now_ts: float
    ) -> bool:
        if self.shadow_mode:
            self._cycle_trim_active = False
            self._cycle_trim_offset_k = None
            _LOGGER.debug(
                "Shadow mode active — recommended valves=%s reason=%s hp_offset=%s hp_target=%s (%s)",
                decision.recommended_valves,
                decision.reason,
                decision.recommended_hp_offset_k,
                decision.recommended_target_temp_c,
                decision.hp_control_reason,
            )
            return False

        if not self._is_hass_running():
            _LOGGER.debug(
                "Home Assistant is starting/stopping — deferring actuator writes"
            )
            return False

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
            if want_open:
                self.last_valve_open_ts[z.id] = now_ts
            if changed:
                # Anti-seize valve exercise must not update last_valve_change_ts,
                # otherwise min_dwell_minutes could hold the exercised valve open.
                if decision.zone_reasons.get(z.id) != "valve_exercise":
                    self.last_valve_change_ts[z.id] = now_ts
                need_save = True

        # Optional bounded HP curve offset OR direct target water-temp control
        target_write_entity = self._hub_val(CONF_HP_TARGET_WRITE_ENTITY)
        target_write_state = (
            self.hass.states.get(target_write_entity) if target_write_entity else None
        )
        target_write_available = (
            target_write_state is not None
            and str(target_write_state.state).lower() not in _UNAVAILABLE
        )
        corr_entity = self._hub_val(CONF_HP_OFFSET_ENTITY)
        corr_state = self.hass.states.get(corr_entity) if corr_entity else None
        corr_available = (
            corr_state is not None and str(corr_state.state).lower() not in _UNAVAILABLE
        )
        if (
            self.hp_curve_control_enabled
            and self.system_config.tuning.heat_source_profile.supports_curve_control
        ):
            if (
                target_write_entity
                and target_write_available
                and decision.recommended_target_temp_c is not None
            ):
                val = float(decision.recommended_target_temp_c)
                attrs = getattr(target_write_state, "attributes", {}) or {}
                if attrs.get("min") is not None:
                    try:
                        val = max(float(attrs["min"]), val)
                    except (TypeError, ValueError):
                        pass
                if attrs.get("max") is not None:
                    try:
                        val = min(float(attrs["max"]), val)
                    except (TypeError, ValueError):
                        pass
                clamped_val = round(val, 1)
                if (
                    telemetry.hp_target_write_temp_c is None
                    or abs(clamped_val - telemetry.hp_target_write_temp_c) >= 0.45
                ):
                    await self.hass.services.async_call(
                        "number",
                        "set_value",
                        {
                            "entity_id": target_write_entity,
                            "value": clamped_val,
                        },
                        blocking=True,
                    )
                    self.hp_write_history.append(now_ts)
                    need_save = True
            elif (
                corr_entity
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

        if self.hp_curve_control_enabled and corr_entity and not target_write_entity:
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
        return need_save

    async def async_set_zone_preset_temp(
        self, zone_id: str, mode: str, preset: str, temp_c: float
    ) -> None:
        """Update the Comfort or Eco temperature for heating or cooling."""
        val = round(float(temp_c), 1)
        is_eco = str(preset).lower() == PRESET_ECO
        if str(mode).lower() == "cool":
            if is_eco:
                self.zone_eco_targets_cool[zone_id] = val
            else:
                self.zone_targets_cool[zone_id] = val
        else:
            if is_eco:
                self.zone_eco_targets_heat[zone_id] = val
            else:
                self.zone_targets_heat[zone_id] = val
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
        if str(hvac_mode) != "heat" and zone_id in self.zone_probes:
            self.zone_probes.pop(zone_id, None)
        self._apply_runtime_zone_overrides()
        await self.async_save_storage()
        await self.async_request_refresh()

    async def async_start_zone_probe(
        self,
        zone_id: str,
        *,
        duration_hours: float = 72.0,
        min_temp: float = 18.5,
        max_temp: float = 21.5,
        max_heat_hours: float = 6.0,
        max_cool_hours: float = 10.0,
        piggyback_only: bool = False,
    ) -> dict[str, Any]:
        """Start (or replace) a Bounded Hysteresis active probe on a single zone."""
        zone_map = {z.id: z for z in self.system_config.zones}
        zcfg = zone_map.get(zone_id)
        if zcfg is None:
            raise ValueError(f"Unknown zone_id '{zone_id}'.")
        if zcfg.hvac_mode != "heat":
            raise ValueError(
                f"Zone '{zone_id}' has hvac_mode='{zcfg.hvac_mode}'; set it to 'heat' before probing."
            )
        now_ts = datetime.now(timezone.utc).timestamp()
        t_air = read_float(self.hass, zcfg.temp_entity)
        state = create_zone_probe(
            zone_id,
            now_ts,
            t_air,
            duration_hours=duration_hours,
            min_temp=min_temp,
            max_temp=max_temp,
            max_heat_hours=max_heat_hours,
            max_cool_hours=max_cool_hours,
            piggyback_only=piggyback_only,
        )
        self.zone_probes[zone_id] = state
        await self.async_save_storage()
        await self.async_request_refresh()
        return {
            "zone_id": zone_id,
            "phase": state.phase,
            "started_at": datetime.fromtimestamp(state.started_ts, tz=timezone.utc).isoformat(),
            "expires_at": datetime.fromtimestamp(state.expires_ts, tz=timezone.utc).isoformat(),
            "min_temp": state.min_temp,
            "max_temp": state.max_temp,
            "max_heat_hours": state.max_heat_hours,
            "max_cool_hours": state.max_cool_hours,
            "piggyback_only": state.piggyback_only,
        }

    async def async_start_guided_probe(
        self,
        zone_ids: list[str] | None = None,
        *,
        duration_hours: float = 168.0,
        slot_hours: float = 2.0,
        comfort_band_c: float = 0.5,
        piggyback_only: bool = True,
        overnight_only: bool = False,
    ) -> dict[str, Any]:
        """Start (or replace) a multi-zone Guided Subset SysID probe."""
        zone_map = {z.id: z for z in self.system_config.zones}
        if zone_ids:
            target_ids = [str(z).strip() for z in zone_ids if str(z).strip()]
            unknown = [zid for zid in target_ids if zid not in zone_map]
            if unknown:
                raise ValueError(f"Unknown zone_id(s): {', '.join(unknown)}.")
        else:
            target_ids = [z.id for z in self.system_config.zones if z.hvac_mode == "heat"]
        if not target_ids:
            raise ValueError("No heat-mode zones available for guided probing.")
        for zid in target_ids:
            if zone_map[zid].hvac_mode != "heat":
                raise ValueError(
                    f"Zone '{zid}' has hvac_mode='{zone_map[zid].hvac_mode}'; set it to 'heat' before probing."
                )

        now_ts = datetime.now(timezone.utc).timestamp()
        weights = {zid: zone_map[zid].hydraulic_weight for zid in target_ids}
        tuning = self.system_config.tuning
        min_flow = max(float(tuning.min_safe_flow_weight), float(tuning.min_active_flow_weight))
        state = create_guided_probe(
            target_ids,
            weights,
            now_ts,
            always_on_weight=float(tuning.always_on_weight),
            min_flow_weight=min_flow,
            duration_hours=duration_hours,
            slot_hours=slot_hours,
            comfort_band_c=comfort_band_c,
            piggyback_only=piggyback_only,
            overnight_only=overnight_only,
        )
        self.guided_probe = state
        await self.async_save_storage()
        await self.async_request_refresh()
        return {
            "zone_ids": list(state.zone_ids),
            "subsets": [list(s) for s in state.subsets],
            "started_at": datetime.fromtimestamp(state.started_ts, tz=timezone.utc).isoformat(),
            "expires_at": datetime.fromtimestamp(state.expires_ts, tz=timezone.utc).isoformat(),
            "slot_hours": state.slot_hours,
            "comfort_band_c": state.comfort_band_c,
            "piggyback_only": state.piggyback_only,
            "overnight_only": state.overnight_only,
        }

    async def async_stop_zone_probe(self, zone_id: str | None = None) -> list[str]:
        """Stop an active zone probe (or all probes including guided probe if zone_id is None)."""
        if zone_id is None:
            stopped = list(self.zone_probes.keys())
            self.zone_probes.clear()
            if self.guided_probe is not None:
                for zid in self.guided_probe.zone_ids:
                    if zid not in stopped:
                        stopped.append(zid)
                self.guided_probe = None
        else:
            if zone_id not in self.zone_probes:
                return []
            self.zone_probes.pop(zone_id)
            stopped = [zone_id]
        if stopped:
            await self.async_save_storage()
            await self.async_request_refresh()
        return stopped
