"""Diagnostics support for Hydronic Coupled MPC."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

try:
    from homeassistant.components.diagnostics import async_redact_data
except ImportError:  # pragma: no cover - lightweight test stubs
    def async_redact_data(data: Any, to_redact: set[str] | frozenset[str]) -> Any:
        """Recursively redact matching keys when HA diagnostics helper is unavailable."""
        if isinstance(data, dict):
            return {
                k: ("**REDACTED**" if k in to_redact else async_redact_data(v, to_redact))
                for k, v in data.items()
            }
        if isinstance(data, list):
            return [async_redact_data(item, to_redact) for item in data]
        return data


TO_REDACT = {"latitude", "longitude"}


def _json_safe(value: Any) -> Any:
    """Convert dataclasses, datetimes, sets, and tuples into JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant,
    entry: ConfigEntry,
) -> dict[str, Any]:
    """Return diagnostics for a Hydronic Coupled MPC config entry."""
    del hass
    payload: dict[str, Any] = {
        "entry": {
            "title": getattr(entry, "title", None),
            "version": getattr(entry, "version", 1),
            "data": async_redact_data(dict(getattr(entry, "data", {}) or {}), TO_REDACT),
            "options": async_redact_data(dict(getattr(entry, "options", {}) or {}), TO_REDACT),
        }
    }

    coordinator = getattr(entry, "runtime_data", None)
    if coordinator is None:
        payload["coordinator_ready"] = False
        return payload

    payload["coordinator_ready"] = True
    payload["runtime_state"] = _json_safe(
        {
            "shadow_mode": coordinator.shadow_mode,
            "hp_curve_control_enabled": coordinator.hp_curve_control_enabled,
            "night_setback_enabled": coordinator.night_setback_enabled,
            "adaptive_cold_setback_enabled": coordinator.adaptive_cold_setback_enabled,
            "season_mode": coordinator.season_mode,
            "tick_count": coordinator._tick_count,
            "zone_targets_heat": coordinator.zone_targets_heat,
            "zone_eco_targets_heat": coordinator.zone_eco_targets_heat,
            "zone_targets_cool": coordinator.zone_targets_cool,
            "zone_eco_targets_cool": coordinator.zone_eco_targets_cool,
            "zone_preset_modes": coordinator.zone_preset_modes,
            "zone_hvac_modes": coordinator.zone_hvac_modes,
            "zone_schedule_sources": coordinator.zone_schedule_sources,
            "zone_next_schedule_change": coordinator.zone_next_schedule_change,
            "zone_probes": {
                zid: st.to_dict()
                for zid, st in getattr(coordinator, "zone_probes", {}).items()
            },
            "guided_probe": (
                coordinator.guided_probe.to_dict()
                if getattr(coordinator, "guided_probe", None) is not None
                else None
            ),
            "fallback": {
                "consecutive_solver_errors": getattr(
                    coordinator, "_consecutive_solver_errors", 0
                ),
                "last_solver_error": getattr(coordinator, "_last_solver_error", None),
                "last_solver_error_utc": getattr(
                    coordinator, "_last_solver_error_utc", None
                ),
                "active_notification_key": getattr(
                    coordinator, "_active_fallback_notification_key", None
                ),
                "last_known_zone_temps": getattr(
                    coordinator, "_last_known_zone_temps", {}
                ),
            },
        }
    )
    payload["heat_source_profile"] = _json_safe(
        coordinator.system_config.tuning.heat_source_profile
    )
    payload["observer"] = _json_safe(coordinator.observer.to_dict())
    payload["duty_cycle_learner"] = _json_safe(coordinator.duty_learner.to_dict())
    payload["gain_profiles"] = {
        gid: _json_safe(prof.to_dict())
        for gid, prof in coordinator.gain_profiles.items()
    }
    payload["calibration"] = {
        "has_backup": coordinator.calibration_backup is not None,
        "last_calibration_meta": _json_safe(coordinator.last_calibration_meta),
        "golden_episodes": _json_safe(coordinator.episode_library_summary()),
        "drift": _json_safe(coordinator.drift_summary()),
    }

    data = getattr(coordinator, "data", None)
    if data is None:
        payload["latest_snapshot"] = None
    else:
        payload["latest_snapshot"] = {
            "timestamp_utc": data.timestamp_utc.isoformat(),
            "hp_writes_today": data.hp_writes_today,
            "weather": _json_safe(data.weather),
            "telemetry": _json_safe(data.telemetry),
            "decision": _json_safe(data.decision),
            "estimates": {
                zid: _json_safe(est) for zid, est in data.estimates.items()
            },
            "duty_cycle_summary": _json_safe(data.duty_cycle_summary),
        }

    return payload
