"""Home Assistant state and telemetry readers for Hydronic Coupled MPC."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
import math
from typing import Any

from homeassistant.core import HomeAssistant

from .engine.gain_persistence import GainPersistenceProfile, effective_release_tau_s
from .engine.models import (
    GainConfig,
    SystemConfig,
    UncontrolledZoneConfig,
    WindowConfig,
    ZoneConfig,
)
from .engine.solar import compute_zone_solar_watts, solar_position

UNAVAILABLE_STATES: frozenset[str] = frozenset({"unavailable", "unknown", "none", ""})


def is_unavailable(state: Any) -> bool:
    """Return True when an HA state object is missing or unavailable/unknown."""
    return state is None or str(state.state).lower() in UNAVAILABLE_STATES


def read_float(hass: HomeAssistant, entity_id: str | None) -> float | None:
    """Read a finite float value from an HA entity state, or None if unavailable."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    try:
        val = float(state.state)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def read_power_w(hass: HomeAssistant, entity_id: str | None) -> float | None:
    """Read a power sensor normalized to Watts (auto-converting kW/kWh units)."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    try:
        val = float(state.state)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    attrs = state.attributes if state.attributes else {}
    unit = str(attrs.get("unit_of_measurement", "")).strip().lower()
    if unit in ("kw", "kwh"):
        return val * 1000.0
    return val


def read_str(hass: HomeAssistant, entity_id: str | None, default: str = "") -> str:
    """Read a string state from an HA entity, returning default if unavailable."""
    if not entity_id:
        return default
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return default
    return str(state.state)


def read_str_opt(hass: HomeAssistant, entity_id: str | None) -> str | None:
    """Read an optional string state from an HA entity, or None if unavailable."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    return str(state.state)


def read_bool_opt(hass: HomeAssistant, entity_id: str | None) -> bool | None:
    """Read a tri-state boolean ('on' -> True, other -> False, unavailable -> None)."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    return str(state.state).lower() == "on"


def read_active_state_opt(hass: HomeAssistant, entity_id: str | None) -> bool | None:
    """Read compressor/heat-source active state from binary_sensor/switch or numeric Hz/RPM sensor."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    raw = str(state.state).strip()
    try:
        val = float(raw)
        if math.isfinite(val):
            return val > 0.0
    except (TypeError, ValueError):
        pass
    return raw.lower() in {"on", "true", "active", "running", "heating"}


def read_percent_opt(hass: HomeAssistant, entity_id: str | None) -> float | None:
    """Read a percentage sensor clamped to [0, 100]."""
    val = read_float(hass, entity_id)
    if val is None:
        return None
    return max(0.0, min(100.0, val))


def read_flow_rate_l_min_opt(hass: HomeAssistant, entity_id: str | None) -> float | None:
    """Read a hydronic flow-rate sensor normalized to L/min."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    try:
        val = float(state.state)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    attrs = getattr(state, "attributes", None) or {}
    unit = str(attrs.get("unit_of_measurement", "")).strip().lower().replace(" ", "")
    if unit in ("l/h", "lph"):
        return val / 60.0
    if unit in ("m³/h", "m3/h", "m3h", "m³/hr", "m3/hr"):
        return val * 1000.0 / 60.0
    if unit in ("l/s", "lps", "kg/s"):
        return val * 60.0
    if unit == "gpm":
        return val * 3.78541
    return val


def read_cooling_active_opt(hass: HomeAssistant, entity_id: str | None) -> bool | None:
    """Read whether active cooling is running from a binary, sensor, or climate entity."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    attrs = getattr(state, "attributes", None) or {}
    if str(attrs.get("hvac_action", "")).lower() == "cooling":
        return True
    val = str(state.state).strip().lower()
    return val in {"on", "true", "cool", "cooling", "active"}


def read_uncontrolled_entity_open(
    hass: HomeAssistant,
    entity_id: str | None,
    normally_closed: bool = True,
) -> bool | None:
    """Read whether an uncontrolled zone entity (switch, binary_sensor, or climate) is open."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if is_unavailable(state):
        return None
    if entity_id.startswith("climate."):
        attrs = getattr(state, "attributes", None) or {}
        action = attrs.get("hvac_action")
        if action is not None and str(action).strip().lower() not in UNAVAILABLE_STATES:
            return str(action).strip().lower() in {"heating", "preheating", "cooling"}
        return str(state.state).strip().lower() in {"heating", "preheating", "cooling", "on"}
    raw_on = str(state.state).strip().lower() == "on"
    return raw_on if normally_closed else (not raw_on)


def read_shutter_closures(
    hass: HomeAssistant, windows: Sequence[WindowConfig]
) -> dict[str, float]:
    """Read shutter closure fractions (0.0 = open, 1.0 = closed) for configured windows."""
    closures: dict[str, float] = {}
    for win in windows:
        eid = win.shutter_entity
        if not eid or eid in closures:
            continue
        state = hass.states.get(eid)
        if is_unavailable(state):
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


RADIANT_GAIN_EMA_TAU_S = 2700.0


def _resolve_gain_alpha(
    gain: GainConfig,
    gain_profiles: Mapping[str, GainPersistenceProfile] | None,
    dt_s: float,
    ema_tau_s: float,
    radiant_ema_tau_s: float,
) -> float | None:
    """Return EMA alpha for a gain, or None when release lag is instantaneous (<60s)."""
    if gain.thermal_lag_min is not None or (
        gain_profiles is not None and gain.id in gain_profiles
    ):
        tau_s = effective_release_tau_s(
            gain, gain_profiles.get(gain.id) if gain_profiles else None
        )
    elif gain.is_radiant:
        tau_s = radiant_ema_tau_s
    elif gain.gain_type == "power_sensor":
        tau_s = ema_tau_s
    else:
        tau_s = 0.0
    if tau_s < 60.0:
        return None
    return 1.0 - math.exp(-max(1.0, dt_s) / tau_s)


def _prune_stale_ema(ema_state: dict[str, float], gains: Sequence[GainConfig]) -> None:
    """Drop EMA entries whose gain IDs are no longer configured."""
    valid_ids = {g.id for g in gains}
    for stale_id in list(ema_state):
        if stale_id not in valid_ids:
            del ema_state[stale_id]


def read_internal_gains_split(
    hass: HomeAssistant,
    zones: Sequence[ZoneConfig],
    gains: Sequence[GainConfig],
    ema_state: dict[str, float] | None = None,
    dt_s: float = 300.0,
    ema_tau_s: float = 1200.0,
    burst_thresh_w: float = 300.0,
    radiant_ema_tau_s: float = RADIANT_GAIN_EMA_TAU_S,
    gain_profiles: Mapping[str, GainPersistenceProfile] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (total_watts, fast_burst_watts) per zone for observer vs. horizon decay.

    Gains with a thermal release lag (>= 60s) are low-pass filtered with a first-order
    energy-conserving reservoir (when ``ema_state`` is provided), and excess above
    ``burst_thresh_w`` (300 W) decays quickly (10-min tau) in the MPC horizon.
    """
    q_int: dict[str, float] = {z.id: 0.0 for z in zones}
    q_burst: dict[str, float] = {z.id: 0.0 for z in zones}
    if ema_state is not None:
        _prune_stale_ema(ema_state, gains)

    for gain in gains:
        w = 0.0
        w_burst = 0.0
        alpha_g = (
            _resolve_gain_alpha(gain, gain_profiles, dt_s, ema_tau_s, radiant_ema_tau_s)
            if ema_state is not None
            else None
        )
        if gain.gain_type == "power_sensor":
            p = read_float(hass, gain.entity_id)
            raw_w = p * gain.efficiency if (p is not None and p > 0.0) else 0.0
            if ema_state is not None and alpha_g is not None:
                if gain.id not in ema_state:
                    w = min(raw_w, burst_thresh_w)
                else:
                    prev_w = ema_state[gain.id]
                    w = prev_w + alpha_g * (raw_w - prev_w)
                ema_state[gain.id] = w
            else:
                w = raw_w
            w_burst = max(0.0, w - burst_thresh_w)
        else:
            st = read_str(hass, gain.entity_id).lower()
            raw_w = (
                max(0.0, gain.fixed_watts * gain.efficiency)
                if st in [s.lower() for s in gain.active_states]
                else 0.0
            )
            if ema_state is not None and alpha_g is not None:
                if gain.id not in ema_state:
                    w = raw_w
                else:
                    prev_w = ema_state[gain.id]
                    w = prev_w + alpha_g * (raw_w - prev_w)
                ema_state[gain.id] = w
            else:
                w = raw_w

        if w <= 1e-6:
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


def read_internal_gains_per_source(
    hass: HomeAssistant,
    zones: Sequence[ZoneConfig],
    gains: Sequence[GainConfig],
    ema_state: dict[str, float] | None = None,
    dt_s: float = 300.0,
    ema_tau_s: float = 1200.0,
    radiant_ema_tau_s: float = RADIANT_GAIN_EMA_TAU_S,
    gain_profiles: Mapping[str, GainPersistenceProfile] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (q_int_per_zone, per_gain_watts) using per-source thermal release EMA."""
    q_int: dict[str, float] = {z.id: 0.0 for z in zones}
    per_gain: dict[str, float] = {}
    if ema_state is not None:
        _prune_stale_ema(ema_state, gains)

    for gain in gains:
        w = 0.0
        alpha_g = (
            _resolve_gain_alpha(gain, gain_profiles, dt_s, ema_tau_s, radiant_ema_tau_s)
            if ema_state is not None
            else None
        )
        if gain.gain_type == "power_sensor":
            p = read_float(hass, gain.entity_id)
            raw_w = p * gain.efficiency if (p is not None and p > 0.0) else 0.0
        else:
            st = read_str(hass, gain.entity_id).lower()
            raw_w = (
                max(0.0, gain.fixed_watts * gain.efficiency)
                if st in [s.lower() for s in gain.active_states]
                else 0.0
            )
        if ema_state is not None and alpha_g is not None:
            if gain.id not in ema_state:
                w = raw_w
            else:
                prev_w = ema_state[gain.id]
                w = prev_w + alpha_g * (raw_w - prev_w)
            ema_state[gain.id] = w
        else:
            w = raw_w

        per_gain[gain.id] = max(0.0, w)
        if w <= 1e-6:
            continue
        if gain.secondary_zone_id and gain.secondary_zone_id in q_int:
            frac = max(0.0, min(1.0, gain.secondary_fraction))
            q_int[gain.secondary_zone_id] += w * frac
            if gain.zone_id in q_int:
                q_int[gain.zone_id] += w * (1.0 - frac)
        elif gain.zone_id in q_int:
            q_int[gain.zone_id] += w
    return q_int, per_gain


def compute_radiant_zone_gains(
    zones: Sequence[ZoneConfig],
    gains: Sequence[GainConfig],
    per_gain_watts: dict[str, float],
) -> dict[str, float]:
    """Aggregate radiant-flagged internal gains (W) per zone including secondary bleed."""
    q_rad: dict[str, float] = {z.id: 0.0 for z in zones}
    for gain in gains:
        if not gain.is_radiant:
            continue
        w = max(0.0, float(per_gain_watts.get(gain.id, 0.0)))
        if w <= 1e-6:
            continue
        if gain.secondary_zone_id and gain.secondary_zone_id in q_rad:
            frac = max(0.0, min(1.0, gain.secondary_fraction))
            q_rad[gain.secondary_zone_id] += w * frac
            if gain.zone_id in q_rad:
                q_rad[gain.zone_id] += w * (1.0 - frac)
        elif gain.zone_id in q_rad:
            q_rad[gain.zone_id] += w
    return q_rad


def read_controlled_valves(
    hass: HomeAssistant,
    zones: Sequence[ZoneConfig],
    last_known: dict[str, bool],
) -> dict[str, bool]:
    """Read live controlled manifold valve states with last-known fallback."""
    valve_open: dict[str, bool] = {}
    for z in zones:
        if not z.valve_entities:
            valve_open[z.id] = False
            continue
        raw_vals = [read_bool_opt(hass, eid) for eid in z.valve_entities]
        known = [v for v in raw_vals if v is not None]
        if not known:
            valve_open[z.id] = last_known.get(z.id, False)
        else:
            raw_on = any(known)
            val = raw_on if z.normally_closed else (not raw_on)
            valve_open[z.id] = val
            last_known[z.id] = val
    return valve_open


def read_uncontrolled_valves(
    hass: HomeAssistant,
    uncontrolled_zones: Sequence[UncontrolledZoneConfig],
    last_known: dict[str, bool],
) -> dict[str, bool]:
    """Read live uncontrolled zone valve/climate states with last-known fallback."""
    uncontrolled_valve_open: dict[str, bool] = {}
    for uz in uncontrolled_zones:
        if not uz.state_entities:
            uncontrolled_valve_open[uz.id] = False
            continue
        raw_vals = [
            read_uncontrolled_entity_open(hass, eid, normally_closed=uz.normally_closed)
            for eid in uz.state_entities
        ]
        known = [v for v in raw_vals if v is not None]
        if not known:
            uncontrolled_valve_open[uz.id] = last_known.get(uz.id, False)
        else:
            val = any(known)
            uncontrolled_valve_open[uz.id] = val
            last_known[uz.id] = val
    return uncontrolled_valve_open


def compute_live_solar_gains(
    hass: HomeAssistant,
    system_config: SystemConfig,
    solar_multipliers: dict[str, float],
    now_utc: datetime,
    cur_cloud: float | None,
    cur_cond: str | None,
    shutter_closures: dict[str, float],
    solar_override_entity: str | None,
) -> tuple[dict[str, float], float, str | None, float | None]:
    """Compute live per-zone solar gains (W) with optional pyranometer override scaling."""
    cur_el, _ = solar_position(now_utc, system_config.latitude, system_config.longitude)
    q_sol_now, ghi_now = compute_zone_solar_watts(
        system_config,
        now_utc,
        cur_cloud,
        cur_cond,
        shutter_closures,
        is_future_forecast=False,
        current_sun_elevation_deg=cur_el,
        solar_multipliers=solar_multipliers,
    )
    solar_override_wm2 = read_float(hass, solar_override_entity)
    effective_ghi_wm2 = ghi_now
    if solar_override_wm2 is not None and solar_override_wm2 >= 0.0:
        effective_ghi_wm2 = solar_override_wm2
        if cur_el > 5.0 and ghi_now > 20.0:
            scale = max(0.1, min(1.5, solar_override_wm2 / ghi_now))
            q_sol_now = {zid: val * scale for zid, val in q_sol_now.items()}
    return q_sol_now, effective_ghi_wm2, solar_override_entity, solar_override_wm2
