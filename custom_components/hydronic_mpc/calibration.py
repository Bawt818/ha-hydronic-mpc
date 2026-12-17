"""Home Assistant Recorder history loader and calibration apply/revert helpers."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import logging
import math
from typing import Any
from zoneinfo import ZoneInfo

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

try:
    from homeassistant.exceptions import HomeAssistantError
except ImportError:  # pragma: no cover - lightweight test stubs
    class HomeAssistantError(Exception):  # type: ignore[no-redef]
        pass

from .const import (
    CONF_AMBIENT_TEMP_C,
    CONF_AMBIENT_TEMP_ENTITY,
    CONF_CLOUD_COVERAGE_ENTITY,
    CONF_COMPRESSOR_ENTITY,
    CONF_COOLING_ACTIVE_ENTITY,
    CONF_COUPLINGS,
    CONF_FLOW_IN_ENTITY,
    CONF_FLOW_OUT_ENTITY,
    CONF_GAINS,
    CONF_HEAT_SOURCE_TYPE,
    CONF_HP_HEAT_OUTPUT_ENTITY,
    CONF_HP_STATUS_ENTITY,
    CONF_OUTDOOR_TEMP_ENTITY,
    CONF_SOLAR_IRRADIANCE_ENTITY,
    CONF_TUNING,
    CONF_UNCONTROLLED_ZONES,
    CONF_WEATHER_ENTITY,
    CONF_WINDOWS,
    CONF_ZONES,
    DEFAULT_AMBIENT_TEMP_C,
)
from .engine.calibration import (
    CalibrationDataset,
    CalibrationDiagnostics,
    CalibrationOptions,
    CalibrationResult,
    fit_thermal_model,
)
from .engine.episodes import (
    HarvestSummary,
    compute_topology_hash,
    extract_candidate_episodes,
)
from .engine.heat_source import is_heating_active
from .engine.models import SystemConfig, TuningConfig
from .engine.solar import compute_zone_solar_watts, solar_position
from .telemetry import UNAVAILABLE_STATES

_LOGGER = logging.getLogger(__name__)
_DT_S = 300.0


def _parse_ts(raw_ts: Any) -> float | None:
    if raw_ts is None:
        return None
    if isinstance(raw_ts, datetime):
        dt = raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        return val / 1000.0 if val > 1e11 else val
    if isinstance(raw_ts, str):
        try:
            dt = datetime.fromisoformat(raw_ts)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _extract_state_points(
    states: list[Any],
) -> list[tuple[float, str, dict[str, Any]]]:
    """Normalize Recorder State objects or serialized state dicts into sorted tuples."""
    pts: list[tuple[float, str, dict[str, Any]]] = []
    for st in states:
        if isinstance(st, dict):
            ts_raw = st.get("last_updated") or st.get("last_changed")
            val_raw = st.get("state")
            attrs = st.get("attributes") or {}
        else:
            ts_raw = getattr(st, "last_updated", None) or getattr(st, "last_changed", None)
            val_raw = getattr(st, "state", None)
            attrs = getattr(st, "attributes", None) or {}
        ts = _parse_ts(ts_raw)
        if ts is None or val_raw is None:
            continue
        pts.append((ts, str(val_raw), dict(attrs) if isinstance(attrs, dict) else {}))
    pts.sort(key=lambda x: x[0])
    dedup: list[tuple[float, str, dict[str, Any]]] = []
    for item in pts:
        if not dedup or item[0] > dedup[-1][0]:
            dedup.append(item)
        else:
            dedup[-1] = item
    return dedup


def _entity_is_kw(
    hass: HomeAssistant,
    entity_id: str | None,
    pts: list[tuple[float, str, dict[str, Any]]],
) -> bool:
    """Return True if an entity's live state or historical attributes report kW/kWh."""
    if entity_id:
        st = hass.states.get(entity_id)
        if st is not None and getattr(st, "attributes", None):
            unit = str(st.attributes.get("unit_of_measurement", "")).strip().lower()
            if unit in ("kw", "kwh"):
                return True
    for _, _, attrs in reversed(pts):
        unit = str(attrs.get("unit_of_measurement", "")).strip().lower()
        if unit:
            return unit in ("kw", "kwh")
    return False


def _normalize_power_val(
    num: float,
    unit: str,
    *,
    convert_kw: bool,
    assume_kw: bool,
    guess_kw: bool = True,
) -> float:
    if not convert_kw:
        return num
    low = unit.strip().lower()
    if low in ("kw", "kwh"):
        return num * 1000.0
    if not low and (assume_kw or (guess_kw and 0.1 < num < 50.0)):
        return num * 1000.0
    return num


def _resample_numeric_zoh(
    pts: list[tuple[float, str, dict[str, Any]]],
    grid: list[float],
    *,
    convert_kw: bool = False,
    assume_kw: bool = False,
) -> list[float | None]:
    """Zero-order hold resampling returning None when latest state is unavailable/missing."""
    out: list[float | None] = [None] * len(grid)
    if not pts:
        return out
    idx = 0
    n = len(pts)
    cur_val: float | None = None
    for gi, t in enumerate(grid):
        while idx < n and pts[idx][0] <= t:
            _, s_val, attrs = pts[idx]
            if s_val.strip().lower() in UNAVAILABLE_STATES:
                cur_val = None
            else:
                try:
                    num = float(s_val)
                    if math.isfinite(num):
                        cur_val = _normalize_power_val(
                            num,
                            str(attrs.get("unit_of_measurement", "")),
                            convert_kw=convert_kw,
                            assume_kw=assume_kw,
                        )
                except (TypeError, ValueError):
                    pass
            idx += 1
        out[gi] = cur_val
    return out


def _resample_str_zoh(
    pts: list[tuple[float, str, dict[str, Any]]],
    grid: list[float],
) -> list[tuple[str | None, dict[str, Any]]]:
    """Zero-order hold resampling for string states and attributes."""
    out: list[tuple[str | None, dict[str, Any]]] = [(None, {})] * len(grid)
    if not pts:
        return out
    idx = 0
    n = len(pts)
    cur_state: str | None = None
    cur_attrs: dict[str, Any] = {}
    for gi, t in enumerate(grid):
        while idx < n and pts[idx][0] <= t:
            _, s_val, attrs = pts[idx]
            if s_val.strip().lower() in UNAVAILABLE_STATES:
                cur_state = None
                cur_attrs = {}
            else:
                cur_state = s_val
                cur_attrs = attrs
            idx += 1
        out[gi] = (cur_state, cur_attrs)
    return out


def _resample_bool_zoh(
    pts: list[tuple[float, str, dict[str, Any]]],
    grid: list[float],
    *,
    normally_closed: bool = True,
    carry_forward: bool = True,
) -> list[bool | None]:
    """Zero-order hold resampling for binary/switch states."""
    out: list[bool | None] = [None] * len(grid)
    if not pts:
        return out
    idx = 0
    n = len(pts)
    cur_val: bool | None = None
    for gi, t in enumerate(grid):
        while idx < n and pts[idx][0] <= t:
            _, s_val, _ = pts[idx]
            low = s_val.strip().lower()
            if low in UNAVAILABLE_STATES:
                if not carry_forward:
                    cur_val = None
            else:
                raw_on = low == "on"
                cur_val = raw_on if normally_closed else (not raw_on)
            idx += 1
        out[gi] = cur_val
    return out


def _merge_statistics_fallback(
    series: list[float | None],
    stats_rows: list[dict[str, Any]],
    grid: list[float],
    *,
    convert_kw: bool = False,
    assume_kw: bool = False,
) -> list[float | None]:
    """Fill missing numeric grid slots from Recorder hourly statistics."""
    if not stats_rows:
        return series
    stat_pts: list[tuple[float, float]] = []
    for row in stats_rows:
        t = _parse_ts(row.get("start"))
        val = row.get("mean")
        if val is None:
            val = row.get("state")
        if t is None or val is None:
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        num = _normalize_power_val(
            num,
            str(row.get("unit_of_measurement") or ""),
            convert_kw=convert_kw,
            assume_kw=assume_kw,
        )
        stat_pts.append((t, num))
    if not stat_pts:
        return series
    stat_pts.sort(key=lambda x: x[0])

    out = series[:]
    si = 0
    ns = len(stat_pts)
    for gi, t in enumerate(grid):
        if out[gi] is not None:
            continue
        while si + 1 < ns and stat_pts[si + 1][0] <= t:
            si += 1
        if abs(t - stat_pts[si][0]) <= 5400.0:
            out[gi] = stat_pts[si][1]
    return out


def _get_local_tz(hass: HomeAssistant) -> Any:
    tz_name = getattr(getattr(hass, "config", None), "time_zone", None)
    if tz_name:
        try:
            return ZoneInfo(str(tz_name))
        except Exception:  # pragma: no cover - invalid tz name
            pass
    return timezone.utc


def _parse_utc_timestamp(value: datetime | str | None, local_tz: Any) -> float | None:
    """Parse a datetime or ISO-8601 date/datetime string into a UTC Unix timestamp."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=local_tz)
        return dt.astimezone(timezone.utc).timestamp()
    raw = str(value).strip()
    if not raw:
        return None
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_tz)
    return dt.astimezone(timezone.utc).timestamp()


async def async_load_calibration_dataset(
    hass: HomeAssistant,
    config: SystemConfig,
    hub_data: dict[str, Any],
    *,
    days: int = 10,
    now_utc: datetime | None = None,
    start_time: datetime | str | None = None,
    end_time: datetime | str | None = None,
    exclude_high_watt_gains: bool = True,
    high_watt_gain_threshold_w: float = 1500.0,
    high_watt_gain_cooldown_hours: float = 18.0,
) -> CalibrationDataset:
    """Fetch Recorder history for all configured entities and align onto a 5-min UTC grid."""
    try:
        from homeassistant.components.recorder import get_instance
        from homeassistant.components.recorder.history import get_significant_states
        from homeassistant.components.recorder.statistics import statistics_during_period
    except ImportError as err:
        raise HomeAssistantError(
            "Home Assistant Recorder component is required for historical calibration."
        ) from err

    rec = get_instance(hass)
    if rec is None:
        raise HomeAssistantError("Home Assistant Recorder is not initialized.")

    local_tz = _get_local_tz(hass)
    parsed_end_ts = _parse_utc_timestamp(end_time, local_tz)
    if parsed_end_ts is not None:
        end_ts = math.floor(parsed_end_ts / _DT_S) * _DT_S
    else:
        end_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        # Snap grid to exact 5-minute boundaries
        end_ts = math.floor(end_dt.timestamp() / _DT_S) * _DT_S

    parsed_start_ts = _parse_utc_timestamp(start_time, local_tz)
    if parsed_start_ts is not None:
        start_ts = math.floor(parsed_start_ts / _DT_S) * _DT_S
        span_s = end_ts - start_ts
        if span_s < 12 * 3600:
            raise ValueError(
                "Calibration window (end_time - start_time) must be at least 12 hours."
            )
        if span_s > 30 * 86400:
            raise ValueError(
                "Calibration window (end_time - start_time) cannot exceed 30 days."
            )
    else:
        start_ts = end_ts - max(1, int(days)) * 86400.0

    start_dt = datetime.fromtimestamp(start_ts, tz=timezone.utc)
    end_snap_dt = datetime.fromtimestamp(end_ts, tz=timezone.utc)

    comp_eid = hub_data.get(CONF_COMPRESSOR_ENTITY)
    flow_in_eid = hub_data.get(CONF_FLOW_IN_ENTITY)
    flow_out_eid = hub_data.get(CONF_FLOW_OUT_ENTITY)
    profile = config.tuning.heat_source_profile
    use_flow_delta = profile.allows_flow_delta_detection and not comp_eid

    entity_set: set[str] = set()
    for key in (
        CONF_COMPRESSOR_ENTITY,
        CONF_HP_STATUS_ENTITY,
        CONF_OUTDOOR_TEMP_ENTITY,
        CONF_AMBIENT_TEMP_ENTITY,
        CONF_HP_HEAT_OUTPUT_ENTITY,
        CONF_COOLING_ACTIVE_ENTITY,
        CONF_WEATHER_ENTITY,
        CONF_CLOUD_COVERAGE_ENTITY,
        CONF_SOLAR_IRRADIANCE_ENTITY,
    ):
        eid = hub_data.get(key)
        if isinstance(eid, str) and eid:
            entity_set.add(eid)
    if use_flow_delta:
        if isinstance(flow_in_eid, str) and flow_in_eid:
            entity_set.add(flow_in_eid)
        if isinstance(flow_out_eid, str) and flow_out_eid:
            entity_set.add(flow_out_eid)

    for z in config.zones:
        if z.temp_entity:
            entity_set.add(z.temp_entity)
        for v in z.valve_entities:
            if v:
                entity_set.add(v)
    for uz in config.uncontrolled_zones:
        for e in uz.state_entities:
            if e:
                entity_set.add(e)
    for w in config.windows:
        if w.shutter_entity:
            entity_set.add(w.shutter_entity)
    for g in config.gains:
        if g.entity_id:
            entity_set.add(g.entity_id)

    entity_ids = sorted(entity_set)
    if not entity_ids:
        raise HomeAssistantError("No entities configured to load calibration history.")

    def _fetch_history() -> dict[str, list[Any]]:
        return get_significant_states(
            hass,
            start_dt,
            end_snap_dt,
            entity_ids=entity_ids,
            include_start_time_state=True,
            significant_changes_only=False,
            minimal_response=False,
        )

    raw_states = await rec.async_add_executor_job(_fetch_history)
    points_by_entity = {
        eid: _extract_state_points(raw_states.get(eid, [])) for eid in entity_ids
    }

    n_steps = int(round((end_ts - start_ts) / _DT_S)) + 1
    grid = [start_ts + k * _DT_S for k in range(n_steps)]

    # Numeric sensors with optional long-term statistics fallback when grid has gaps
    outdoor_eid = hub_data.get(CONF_OUTDOOR_TEMP_ENTITY)
    ambient_eid = hub_data.get(CONF_AMBIENT_TEMP_ENTITY)
    heat_out_eid = hub_data.get(CONF_HP_HEAT_OUTPUT_ENTITY)

    t_out_raw = (
        _resample_numeric_zoh(points_by_entity.get(outdoor_eid, []), grid)
        if outdoor_eid
        else [None] * n_steps
    )
    t_amb_raw = (
        _resample_numeric_zoh(points_by_entity.get(ambient_eid, []), grid)
        if ambient_eid
        else None
    )
    heat_pts = points_by_entity.get(heat_out_eid, []) if heat_out_eid else []
    heat_is_kw = _entity_is_kw(hass, heat_out_eid, heat_pts) if heat_out_eid else False
    hp_heat_raw = (
        _resample_numeric_zoh(heat_pts, grid, convert_kw=True, assume_kw=heat_is_kw)
        if heat_out_eid
        else [None] * n_steps
    )

    power_gain_series: dict[str, list[float | None]] = {}
    for g in config.gains:
        if g.gain_type == "power_sensor" and g.entity_id and g.entity_id not in power_gain_series:
            power_gain_series[g.entity_id] = _resample_numeric_zoh(
                points_by_entity.get(g.entity_id, []), grid
            )

    sparse_stats_eids: list[str] = []
    if isinstance(outdoor_eid, str) and outdoor_eid and any(v is None for v in t_out_raw):
        sparse_stats_eids.append(outdoor_eid)
    if (
        isinstance(ambient_eid, str)
        and ambient_eid
        and t_amb_raw is not None
        and any(v is None for v in t_amb_raw)
        and ambient_eid not in sparse_stats_eids
    ):
        sparse_stats_eids.append(ambient_eid)
    if isinstance(heat_out_eid, str) and heat_out_eid and any(v is None for v in hp_heat_raw):
        sparse_stats_eids.append(heat_out_eid)
    for eid, series in sorted(power_gain_series.items()):
        if eid not in sparse_stats_eids and any(v is None for v in series):
            sparse_stats_eids.append(eid)

    stats_data: dict[str, list[dict[str, Any]]] = {}
    if sparse_stats_eids:
        def _fetch_stats() -> dict[str, list[dict[str, Any]]]:
            return statistics_during_period(
                hass,
                start_dt,
                end_snap_dt,
                set(sparse_stats_eids),
                "hour",
                None,
                {"mean", "state"},
            )

        try:
            stats_data = await rec.async_add_executor_job(_fetch_stats) or {}
        except Exception as err:  # pragma: no cover - recorder stats are optional fallback
            _LOGGER.debug("Recorder statistics fallback skipped: %s", err)

    if outdoor_eid and outdoor_eid in stats_data:
        t_out_raw = _merge_statistics_fallback(t_out_raw, stats_data[outdoor_eid], grid)
    if ambient_eid and t_amb_raw is not None and ambient_eid in stats_data:
        t_amb_raw = _merge_statistics_fallback(t_amb_raw, stats_data[ambient_eid], grid)
    if heat_out_eid and heat_out_eid in stats_data:
        hp_heat_raw = _merge_statistics_fallback(
            hp_heat_raw,
            stats_data[heat_out_eid],
            grid,
            convert_kw=True,
            assume_kw=heat_is_kw,
        )
    for eid in list(power_gain_series):
        if eid in stats_data:
            power_gain_series[eid] = _merge_statistics_fallback(
                power_gain_series[eid], stats_data[eid], grid
            )

    # Room temperatures (masking samples before each zone's optional history_start cutoff)
    t_meas_by_zone: list[list[float | None]] = []
    for z in config.zones:
        series = _resample_numeric_zoh(points_by_entity.get(z.temp_entity, []), grid)
        cutoff_ts = _parse_utc_timestamp(getattr(z, "history_start", None), local_tz)
        if cutoff_ts is not None:
            series = [
                None if grid[t] < cutoff_ts else series[t]
                for t in range(n_steps)
            ]
        t_meas_by_zone.append(series)
    t_meas = [[t_meas_by_zone[zi][t] for zi in range(len(config.zones))] for t in range(n_steps)]

    # Controlled valves (OR across valve_entities, respecting normally_closed)
    valve_open_by_zone: list[list[bool]] = []
    for z in config.zones:
        if not z.valve_entities:
            valve_open_by_zone.append([False] * n_steps)
            continue
        series_list = [
            _resample_bool_zoh(
                points_by_entity.get(ve, []),
                grid,
                normally_closed=z.normally_closed,
                carry_forward=True,
            )
            for ve in z.valve_entities
        ]
        valve_open_by_zone.append(
            [any(bool(s[t]) for s in series_list) for t in range(n_steps)]
        )
    valve_open = [
        [valve_open_by_zone[zi][t] for zi in range(len(config.zones))]
        for t in range(n_steps)
    ]

    # Uncontrolled zones (switch / binary_sensor / climate)
    unctrl_open_by_u: list[list[bool]] = []
    for uz in config.uncontrolled_zones:
        if not uz.state_entities:
            unctrl_open_by_u.append([False] * n_steps)
            continue
        ent_series: list[list[bool]] = []
        for eid in uz.state_entities:
            if eid.startswith("climate."):
                str_s = _resample_str_zoh(points_by_entity.get(eid, []), grid)
                vals: list[bool] = []
                for st_val, attrs in str_s:
                    action = attrs.get("hvac_action")
                    if action is not None and str(action).strip().lower() not in UNAVAILABLE_STATES:
                        vals.append(
                            str(action).strip().lower() in {"heating", "preheating", "cooling"}
                        )
                    elif st_val is not None:
                        vals.append(
                            st_val.strip().lower() in {"heating", "preheating", "cooling", "on"}
                        )
                    else:
                        vals.append(False)
                ent_series.append(vals)
            else:
                b_s = _resample_bool_zoh(
                    points_by_entity.get(eid, []),
                    grid,
                    normally_closed=uz.normally_closed,
                    carry_forward=True,
                )
                ent_series.append([bool(v) for v in b_s])
        unctrl_open_by_u.append([any(s[t] for s in ent_series) for t in range(n_steps)])
    uncontrolled_open = [
        [unctrl_open_by_u[ui][t] for ui in range(len(config.uncontrolled_zones))]
        for t in range(n_steps)
    ]

    # Heat pump compressor, status, cooling, and heat output
    comp_eid = hub_data.get(CONF_COMPRESSOR_ENTITY)
    status_eid = hub_data.get(CONF_HP_STATUS_ENTITY)
    cool_eid = hub_data.get(CONF_COOLING_ACTIVE_ENTITY)
    comp_series = (
        _resample_bool_zoh(points_by_entity.get(comp_eid, []), grid, carry_forward=True)
        if comp_eid
        else [False] * n_steps
    )
    flow_in_series = (
        _resample_numeric_zoh(points_by_entity.get(flow_in_eid, []), grid)
        if (use_flow_delta and flow_in_eid)
        else [None] * n_steps
    )
    flow_out_series = (
        _resample_numeric_zoh(points_by_entity.get(flow_out_eid, []), grid)
        if (use_flow_delta and flow_out_eid)
        else [None] * n_steps
    )
    status_series = (
        _resample_str_zoh(points_by_entity.get(status_eid, []), grid)
        if status_eid
        else [(None, {})] * n_steps
    )
    cool_series = (
        _resample_str_zoh(points_by_entity.get(cool_eid, []), grid)
        if cool_eid
        else [(None, {})] * n_steps
    )

    hp_heat_w: list[float] = [0.0] * n_steps
    t_out: list[float] = [5.0] * n_steps
    valid_step: list[bool] = [True] * n_steps
    cooling_excluded_steps = 0

    for t in range(n_steps):
        tout_v = t_out_raw[t]
        if tout_v is None or not math.isfinite(tout_v):
            valid_step[t] = False
        else:
            t_out[t] = float(tout_v)

        hp_st_raw, _ = status_series[t]
        hp_st = hp_st_raw.strip().lower() if hp_st_raw else ""

        cool_st_raw, cool_attrs = cool_series[t]
        is_cooling = hp_st == "cooling"
        if cool_st_raw is not None:
            if str(cool_attrs.get("hvac_action", "")).lower() == "cooling":
                is_cooling = True
            elif cool_st_raw.strip().lower() in {"on", "true", "cool", "cooling", "active"}:
                is_cooling = True
        if is_cooling:
            valid_step[t] = False
            cooling_excluded_steps += 1
            continue

        if is_heating_active(
            profile,
            active_on=bool(comp_series[t]),
            hp_status=hp_st,
            has_active_entity=bool(comp_eid),
            has_status_entity=bool(status_eid),
            cooling_active=is_cooling,
            flow_in_temp=flow_in_series[t],
            flow_out_temp=flow_out_series[t],
        ):
            hw = hp_heat_raw[t]
            if hw is not None and math.isfinite(hw) and hw > 500.0:
                hp_heat_w[t] = float(hw)
            else:
                hp_heat_w[t] = config.tuning.nominal_hp_power_w

    # Weather, shutters, solar irradiance override -> q_sol_base & ghi_eff
    weather_eid = hub_data.get(CONF_WEATHER_ENTITY)
    cloud_eid = hub_data.get(CONF_CLOUD_COVERAGE_ENTITY)
    irrad_eid = hub_data.get(CONF_SOLAR_IRRADIANCE_ENTITY)

    weather_series = (
        _resample_str_zoh(points_by_entity.get(weather_eid, []), grid)
        if weather_eid
        else [(None, {})] * n_steps
    )
    cloud_series = (
        _resample_numeric_zoh(points_by_entity.get(cloud_eid, []), grid)
        if cloud_eid
        else [None] * n_steps
    )
    irrad_series = (
        _resample_numeric_zoh(points_by_entity.get(irrad_eid, []), grid)
        if irrad_eid
        else [None] * n_steps
    )
    shutter_series: dict[str, list[float]] = {}
    for w in config.windows:
        se = w.shutter_entity
        if se and se not in shutter_series:
            raw_sh = _resample_str_zoh(points_by_entity.get(se, []), grid)
            vals_sh: list[float] = []
            for st_s, attrs in raw_sh:
                pos = attrs.get("current_position")
                if pos is not None:
                    try:
                        vals_sh.append(max(0.0, min(1.0, 1.0 - float(pos) / 100.0)))
                        continue
                    except (TypeError, ValueError):
                        pass
                vals_sh.append(1.0 if (st_s or "").strip().lower() == "closed" else 0.0)
            shutter_series[se] = vals_sh

    q_sol_base: list[list[float]] = []
    ghi_eff: list[float] = []
    z_ids = [z.id for z in config.zones]
    for t in range(n_steps):
        dt_t = datetime.fromtimestamp(grid[t], tz=timezone.utc)
        w_cond, w_attrs = weather_series[t]
        cloud_pct = cloud_series[t]
        if cloud_pct is None and "cloud_coverage" in w_attrs:
            try:
                c_val = float(w_attrs["cloud_coverage"])
                if math.isfinite(c_val):
                    cloud_pct = c_val
            except (TypeError, ValueError):
                pass
        closures_t = {se: vals[t] for se, vals in shutter_series.items()}
        el_deg, _ = solar_position(dt_t, config.latitude, config.longitude)
        q_s_map, ghi_now = compute_zone_solar_watts(
            config,
            dt_t,
            cloud_pct,
            w_cond,
            closures_t,
            is_future_forecast=False,
            current_sun_elevation_deg=el_deg,
            solar_multipliers=None,
        )
        irrad_v = irrad_series[t]
        eff_ghi = ghi_now
        if irrad_v is not None and irrad_v >= 0.0:
            eff_ghi = irrad_v
            if el_deg > 5.0 and ghi_now > 20.0:
                scale = max(0.1, min(1.5, irrad_v / ghi_now))
                q_s_map = {zid: val * scale for zid, val in q_s_map.items()}
        q_sol_base.append([q_s_map.get(zid, 0.0) for zid in z_ids])
        ghi_eff.append(eff_ghi)

    # Explicit internal heat gains (+ optional loss-masking of high-wattage state_step disturbances
    # without breaking multi-day slab continuity)
    n_z = len(config.zones)
    q_int = [[0.0] * n_z for _ in range(n_steps)]
    q_int_rad = [[0.0] * n_z for _ in range(n_steps)]
    z_idx = config.zone_index()
    gain_excluded_zone_mask = [[False] * n_z for _ in range(n_steps)]
    air_track_zones = [[False] * n_z for _ in range(n_steps)]
    any_air_track = False
    any_zone_excluded = False
    gain_excluded_names: list[str] = []
    cooldown_steps = max(0, int(round(high_watt_gain_cooldown_hours * 3600.0 / _DT_S)))
    strong_neighbors: dict[int, list[int]] = {i: [] for i in range(n_z)}
    for c in config.couplings:
        if c.conductance_wk >= 15.0:
            ia = z_idx.get(c.zone_a)
            ib = z_idx.get(c.zone_b)
            if ia is not None and ib is not None and ia != ib:
                strong_neighbors[ia].append(ib)
                strong_neighbors[ib].append(ia)
    for gain in config.gains:
        if not gain.entity_id:
            continue
        zi = z_idx.get(gain.zone_id)
        si = z_idx.get(gain.secondary_zone_id) if gain.secondary_zone_id else None
        if gain.gain_type == "power_sensor":
            num_s = power_gain_series.get(gain.entity_id) or _resample_numeric_zoh(
                points_by_entity.get(gain.entity_id, []), grid
            )
            w_series = [
                max(0.0, v * gain.efficiency) if (v is not None and math.isfinite(v)) else 0.0
                for v in num_s
            ]
        else:
            active_set = {s.lower() for s in gain.active_states}
            str_s = _resample_str_zoh(points_by_entity.get(gain.entity_id, []), grid)
            eff_watts = gain.fixed_watts * gain.efficiency
            active_flags = [
                st_v is not None and st_v.strip().lower() in active_set for st_v, _ in str_s
            ]
            w_series = [eff_watts if act else 0.0 for act in active_flags]
            if (
                exclude_high_watt_gains
                and eff_watts >= high_watt_gain_threshold_w
                and any(active_flags)
            ):
                label = gain.name or gain.entity_id
                if label not in gain_excluded_names:
                    gain_excluded_names.append(label)
                masked_zones: list[int] = []
                if zi is not None:
                    masked_zones.append(zi)
                    for nb in strong_neighbors.get(zi, ()):
                        if nb not in masked_zones:
                            masked_zones.append(nb)
                if si is not None:
                    if si not in masked_zones:
                        masked_zones.append(si)
                    for nb in strong_neighbors.get(si, ()):
                        if nb not in masked_zones:
                            masked_zones.append(nb)
                cooldown_rem = 0
                for t in range(n_steps):
                    if active_flags[t]:
                        for mz in masked_zones:
                            gain_excluded_zone_mask[t][mz] = True
                            any_zone_excluded = True
                        cooldown_rem = cooldown_steps
                        if zi is not None:
                            air_track_zones[t][zi] = True
                            any_air_track = True
                        if si is not None:
                            air_track_zones[t][si] = True
                            any_air_track = True
                    elif cooldown_rem > 0:
                        for mz in masked_zones:
                            gain_excluded_zone_mask[t][mz] = True
                            any_zone_excluded = True
                        cooldown_rem -= 1
        if gain.is_radiant and w_series:
            alpha_rad = 1.0 - math.exp(-_DT_S / 2700.0)
            ema_w = w_series[0]
            smoothed: list[float] = []
            for wt in w_series:
                ema_w = ema_w + alpha_rad * (wt - ema_w)
                smoothed.append(ema_w)
            w_series = smoothed

        frac = max(0.0, min(1.0, gain.secondary_fraction))
        for t in range(n_steps):
            wt = w_series[t]
            if wt <= 0.0:
                continue
            if si is not None:
                q_int[t][si] += wt * frac
                if zi is not None:
                    q_int[t][zi] += wt * (1.0 - frac)
                if gain.is_radiant:
                    q_int_rad[t][si] += wt * frac
                    if zi is not None:
                        q_int_rad[t][zi] += wt * (1.0 - frac)
            elif zi is not None:
                q_int[t][zi] += wt
                if gain.is_radiant:
                    q_int_rad[t][zi] += wt

    zone_loss_mask: list[list[bool]] | None = None
    gain_excluded_steps = 0
    if any_zone_excluded:
        zone_loss_mask = [
            [valid_step[t] and not gain_excluded_zone_mask[t][i] for i in range(n_z)]
            for t in range(n_steps)
        ]
        for t in range(n_steps):
            if valid_step[t] and any(gain_excluded_zone_mask[t]):
                gain_excluded_steps += 1

    t_amb_series: list[float] | None = None
    if t_amb_raw is not None and any(v is not None for v in t_amb_raw):
        fallback_amb = float(config.ambient_temp_c)
        t_amb_series = []
        last_amb = fallback_amb
        for v in t_amb_raw:
            if v is not None and math.isfinite(v) and -10.0 <= v <= 50.0:
                last_amb = float(v)
            t_amb_series.append(last_amb)

    return CalibrationDataset(
        dt_s=_DT_S,
        timestamps=grid,
        t_meas=t_meas,
        valve_open=valve_open,
        uncontrolled_open=uncontrolled_open,
        hp_heat_w=hp_heat_w,
        t_out=t_out,
        q_sol_base=q_sol_base,
        ghi_eff=ghi_eff,
        q_int=q_int,
        q_int_rad=q_int_rad,
        valid_step=valid_step,
        has_heat_output_sensor=bool(heat_out_eid and any(v is not None for v in hp_heat_raw)),
        cooling_excluded_steps=cooling_excluded_steps,
        gain_excluded_steps=gain_excluded_steps,
        gain_excluded_names=gain_excluded_names,
        loss_mask=None,
        zone_loss_mask=zone_loss_mask,
        air_track_zones=air_track_zones if any_air_track else None,
        t_amb=t_amb_series,
    )


def build_system_config_from_dict(
    hass: HomeAssistant, raw: dict[str, Any], hub_data: dict[str, Any]
) -> SystemConfig:
    """Build a SystemConfig from an OptionsFlow draft or entry options/data dict."""
    tuning = dict(raw.get(CONF_TUNING) or {})
    if CONF_HEAT_SOURCE_TYPE in hub_data:
        tuning[CONF_HEAT_SOURCE_TYPE] = hub_data[CONF_HEAT_SOURCE_TYPE]
    tuning.setdefault("always_on_weight", hub_data.get("always_on_weight", 6.0))
    tuning.setdefault("nominal_hp_power_w", hub_data.get("nominal_hp_power_w", 10500.0))
    tuning.setdefault("min_safe_flow_weight", hub_data.get("min_safe_flow_weight", 0.0))
    tuning.setdefault("min_safe_flow_mode", hub_data.get("min_safe_flow_mode", "always"))
    return SystemConfig.from_dict(
        {
            "latitude": getattr(hass.config, "latitude", 52.23),
            "longitude": getattr(hass.config, "longitude", 21.01),
            "zones": raw.get(CONF_ZONES, []),
            "uncontrolled_zones": raw.get(CONF_UNCONTROLLED_ZONES, []),
            "windows": raw.get(CONF_WINDOWS, []),
            "gains": raw.get(CONF_GAINS, []),
            "couplings": raw.get(CONF_COUPLINGS, []),
            "tuning": tuning,
            "ambient_temp_c": float(hub_data.get(CONF_AMBIENT_TEMP_C, DEFAULT_AMBIENT_TEMP_C)),
        }
    )


async def async_harvest_golden_episodes(
    hass: HomeAssistant,
    coordinator: Any,
    *,
    days: int = 10,
) -> HarvestSummary:
    """Scan HA Recorder history and admit clean 24h Golden Episodes into storage."""
    config = coordinator.system_config
    hub_data = coordinator.hub_data_dict()
    dataset = await async_load_calibration_dataset(
        hass,
        config,
        hub_data,
        days=max(1, min(30, int(days))),
    )
    candidates = await hass.async_add_executor_job(
        lambda: extract_candidate_episodes(dataset, config)
    )
    topo_hash = compute_topology_hash(config, dataset.has_heat_output_sensor)
    summary = coordinator.episode_library.admit(candidates, topo_hash)
    coordinator.episode_library.last_harvest_ts = datetime.now(timezone.utc).timestamp()
    await coordinator.async_save_episodes()
    return summary


async def async_run_calibration(
    hass: HomeAssistant,
    coordinator: Any,
    *,
    days: int = 10,
    zones: list[str] | tuple[str, ...] | None = None,
    start_time: datetime | str | None = None,
    end_time: datetime | str | None = None,
    options: CalibrationOptions | None = None,
    system_config_override: SystemConfig | None = None,
    hub_data_override: dict[str, Any] | None = None,
    data_source: str = "auto",
) -> CalibrationResult:
    """Load Recorder / Golden Episode history and execute pure-Python calibration."""
    config = system_config_override or coordinator.system_config
    hub_data = hub_data_override if hub_data_override is not None else coordinator.hub_data_dict()
    opts = options or CalibrationOptions()
    if zones is not None and not opts.target_zones:
        opts.target_zones = tuple(zones)

    src = (data_source or "auto").strip().lower()
    if start_time is not None or end_time is not None:
        src = "recorder"

    has_hp_sensor = bool(hub_data.get(CONF_HP_HEAT_OUTPUT_ENTITY))
    golden_used = 0
    golden_hours = 0.0
    dataset: CalibrationDataset | None = None

    if src == "golden":
        dataset, golden_used, golden_hours = coordinator.episode_library.to_calibration_dataset(
            config,
            has_heat_output_sensor=has_hp_sensor,
            base_dataset=None,
        )
        if dataset is None or not dataset.timestamps:
            diag = CalibrationDiagnostics(
                total_hours=0.0,
                usable_hours=0.0,
                heating_hours=0.0,
                cooling_excluded_hours=0.0,
                t_out_min_c=0.0,
                t_out_max_c=0.0,
                t_out_span_c=0.0,
                blocking_errors=[
                    "No compatible Golden Episodes stored for the current house topology."
                ],
            )
            return CalibrationResult(
                success=False,
                improved=False,
                diagnostics=diag,
                target_zones=opts.target_zones,
            )
    else:
        recorder_ds = await async_load_calibration_dataset(
            hass,
            config,
            hub_data,
            days=max(2, min(30, int(days))),
            start_time=start_time,
            end_time=end_time,
            exclude_high_watt_gains=opts.exclude_high_watt_gains,
            high_watt_gain_threshold_w=opts.high_watt_gain_threshold_w,
            high_watt_gain_cooldown_hours=opts.high_watt_gain_cooldown_hours,
        )
        if src == "auto" and hasattr(coordinator, "episode_library"):
            merged_ds, golden_used, golden_hours = (
                coordinator.episode_library.to_calibration_dataset(
                    config,
                    has_heat_output_sensor=has_hp_sensor,
                    base_dataset=recorder_ds,
                )
            )
            dataset = merged_ds if merged_ds is not None else recorder_ds
        else:
            dataset = recorder_ds

    baseline_u = dict(getattr(coordinator.observer, "u_out_scale", {}) or {})
    baseline_s = dict(getattr(coordinator.observer, "solar_mult", {}) or {})
    result = await hass.async_add_executor_job(
        lambda: fit_thermal_model(
            config,
            dataset,
            opts,
            baseline_u_out_scales=baseline_u,
            baseline_solar_mults=baseline_s,
        )
    )
    result.diagnostics.golden_episodes_used = golden_used
    result.diagnostics.golden_episodes_hours = golden_hours
    return result


def build_calibrated_options(
    entry_data: dict[str, Any],
    entry_options: dict[str, Any],
    result: CalibrationResult,
) -> dict[str, Any]:
    """Merge fitted zone, uncontrolled zone, and coupling params into an options dict."""
    merged = copy.deepcopy(dict(entry_options))
    for key in (CONF_ZONES, CONF_UNCONTROLLED_ZONES, CONF_WINDOWS, CONF_GAINS, CONF_COUPLINGS):
        if key not in merged:
            merged[key] = copy.deepcopy(entry_data.get(key, []))
    if CONF_TUNING not in merged:
        merged[CONF_TUNING] = copy.deepcopy(entry_data.get(CONF_TUNING, TuningConfig().to_dict()))

    fitted_z_map = {z.id: z for z in result.fitted_zones}
    for z_dict in merged[CONF_ZONES]:
        fz = fitted_z_map.get(z_dict.get("id"))
        if fz is None:
            continue
        z_dict["hydraulic_weight"] = fz.hydraulic_weight
        z_dict["pass_through_links"] = [lnk.to_dict() for lnk in fz.pass_through_links]
        z_dict["c_slab_mj_k"] = fz.c_slab_mj_k
        z_dict["c_air_mj_k"] = fz.c_air_mj_k
        z_dict["g_sa_wk"] = fz.g_sa_wk
        z_dict["u_out_wk"] = fz.u_out_wk
        z_dict["ambient_coupling_wk"] = fz.ambient_coupling_wk
        z_dict["base_gain_w"] = fz.base_gain_w
        z_dict["fallback_solar_area_m2"] = fz.fallback_solar_area_m2

    fitted_u_map = {u.id: u for u in result.fitted_uncontrolled_zones}
    for u_dict in merged[CONF_UNCONTROLLED_ZONES]:
        fu = fitted_u_map.get(u_dict.get("id"))
        if fu is not None:
            u_dict["hydraulic_weight"] = fu.hydraulic_weight

    fitted_c_map = {c.id: c for c in result.fitted_couplings}
    for c_dict in merged[CONF_COUPLINGS]:
        fc = fitted_c_map.get(c_dict.get("id"))
        if fc is not None:
            c_dict["conductance_wk"] = fc.conductance_wk

    return merged


async def async_apply_calibration(
    hass: HomeAssistant,
    entry: ConfigEntry,
    coordinator: Any,
    result: CalibrationResult,
    *,
    force: bool = False,
    update_entry: bool = True,
    base_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate gate, save 1-click rollback snapshot, update observer scales & options."""
    if not result.success:
        msg = "; ".join(result.diagnostics.blocking_errors) or "Calibration did not succeed."
        raise HomeAssistantError(msg)
    if not result.improved and not force:
        raise HomeAssistantError(
            "Calibration did not improve held-out 4h RMSE over baseline. "
            "Pass force=true (or explicitly confirm in the UI) to apply anyway."
        )

    src_opts = base_options if base_options is not None else entry.options
    backup_zones = copy.deepcopy(src_opts.get(CONF_ZONES, entry.data.get(CONF_ZONES, [])))
    backup_unctrl = copy.deepcopy(
        src_opts.get(CONF_UNCONTROLLED_ZONES, entry.data.get(CONF_UNCONTROLLED_ZONES, []))
    )
    backup_couplings = copy.deepcopy(
        src_opts.get(CONF_COUPLINGS, entry.data.get(CONF_COUPLINGS, []))
    )

    coordinator.calibration_backup = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "zones": backup_zones,
        "uncontrolled_zones": backup_unctrl,
        "couplings": backup_couplings,
        "u_out_scale": dict(coordinator.observer.u_out_scale),
        "solar_mult": dict(coordinator.observer.solar_mult),
    }
    coordinator.last_calibration_meta = {
        "timestamp_utc": coordinator.calibration_backup["timestamp_utc"],
        "usable_hours": result.diagnostics.usable_hours,
        "rolling_4h_rmse_c": (
            result.calibrated_metrics.rolling_4h_rmse_c if result.calibrated_metrics else None
        ),
        "open_loop_rmse_c": (
            result.calibrated_metrics.open_loop_rmse_c if result.calibrated_metrics else None
        ),
    }

    frozen_ids = {
        zs.zone_id
        for zs in result.diagnostics.zone_stats
        if zs.frozen_due_to_missing_data or zs.frozen_by_selection
    }
    for fz in result.fitted_zones:
        if fz.id in frozen_ids:
            continue
        coordinator.observer.u_out_scale[fz.id] = 1.0
        if fz.id in result.fitted_solar_mults:
            coordinator.observer.solar_mult[fz.id] = float(result.fitted_solar_mults[fz.id])

    await coordinator.async_save_storage()
    new_options = build_calibrated_options(entry.data, src_opts, result)
    if update_entry:
        hass.config_entries.async_update_entry(entry, options=new_options)
    return new_options


async def async_revert_calibration(
    hass: HomeAssistant,
    entry: ConfigEntry,
    coordinator: Any,
    *,
    update_entry: bool = True,
    base_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore pre-calibration parameters and observer scales from storage backup."""
    backup = coordinator.calibration_backup
    if not backup:
        raise HomeAssistantError("No pre-calibration backup snapshot is available to revert.")

    src_opts = base_options if base_options is not None else entry.options
    restored = copy.deepcopy(dict(src_opts))
    for key in (CONF_ZONES, CONF_UNCONTROLLED_ZONES, CONF_WINDOWS, CONF_GAINS, CONF_COUPLINGS):
        if key not in restored:
            restored[key] = copy.deepcopy(entry.data.get(key, []))
    if CONF_TUNING not in restored:
        restored[CONF_TUNING] = copy.deepcopy(entry.data.get(CONF_TUNING, TuningConfig().to_dict()))

    # Merge backed-up calibrated fields by ID so post-calibration structural edits are preserved
    backup_z_map = {z.get("id"): z for z in (backup.get("zones") or []) if z.get("id")}
    for z_dict in restored[CONF_ZONES]:
        bz = backup_z_map.get(z_dict.get("id"))
        if bz is None:
            continue
        for field_key in (
            "hydraulic_weight",
            "pass_through_links",
            "c_slab_mj_k",
            "c_air_mj_k",
            "g_sa_wk",
            "u_out_wk",
            "ambient_coupling_wk",
            "base_gain_w",
            "fallback_solar_area_m2",
        ):
            if field_key in bz:
                z_dict[field_key] = copy.deepcopy(bz[field_key])

    backup_u_map = {
        u.get("id"): u for u in (backup.get("uncontrolled_zones") or []) if u.get("id")
    }
    for u_dict in restored[CONF_UNCONTROLLED_ZONES]:
        bu = backup_u_map.get(u_dict.get("id"))
        if bu is not None and "hydraulic_weight" in bu:
            u_dict["hydraulic_weight"] = bu["hydraulic_weight"]

    backup_c_map = {c.get("id"): c for c in (backup.get("couplings") or []) if c.get("id")}
    for c_dict in restored[CONF_COUPLINGS]:
        bc = backup_c_map.get(c_dict.get("id"))
        if bc is not None and "conductance_wk" in bc:
            c_dict["conductance_wk"] = bc["conductance_wk"]

    current_zone_ids = {z.get("id") for z in restored[CONF_ZONES] if z.get("id")}
    for zid, val in (backup.get("u_out_scale") or {}).items():
        if str(zid) in current_zone_ids:
            coordinator.observer.u_out_scale[str(zid)] = float(val)
    for zid, val in (backup.get("solar_mult") or {}).items():
        if str(zid) in current_zone_ids:
            coordinator.observer.solar_mult[str(zid)] = float(val)

    coordinator.calibration_backup = None
    await coordinator.async_save_storage()
    if update_entry:
        hass.config_entries.async_update_entry(entry, options=restored)
    return restored


def format_calibration_summary_markdown(result: CalibrationResult) -> str:
    """Format a compact, readable validation and parameter-diff summary for the Options UI."""
    d = result.diagnostics
    lines: list[str] = [
        f"**History analyzed:** {d.usable_hours:.1f} h usable ({d.heating_hours:.1f} h heating, "
        f"outdoor {d.t_out_min_c:.1f}–{d.t_out_max_c:.1f} °C) in {result.elapsed_s:.1f}s "
        f"({result.iterations_run} steps).",
    ]
    if d.auto_disturbance_excluded_hours > 0.0:
        lines.append(
            f"**Auto-masked disturbances:** {d.auto_disturbance_excluded_hours:.1f} h excluded."
        )
    if d.golden_episodes_used > 0:
        lines.append(
            f"**Golden Episodes used:** {d.golden_episodes_used} ({d.golden_episodes_hours:.1f} h)."
        )
    if result.baseline_metrics and result.calibrated_metrics:
        b = result.baseline_metrics
        c = result.calibrated_metrics
        verdict = "Improved" if result.improved else "Did not improve — Apply disabled by default"
        lines.append(
            f"**Held-out validation ({verdict}):**\n"
            f"- 4h forecast RMSE: `{b.rolling_4h_rmse_c:.3f} °C` -> **`{c.rolling_4h_rmse_c:.3f} °C`**\n"
            f"- 6h forecast RMSE: `{b.rolling_6h_rmse_c:.3f} °C` -> **`{c.rolling_6h_rmse_c:.3f} °C`**\n"
            f"- Open-loop RMSE: `{b.open_loop_rmse_c:.3f} °C` -> **`{c.open_loop_rmse_c:.3f} °C`**"
        )
    if d.warnings:
        lines.append("**Warnings:**\n" + "\n".join(f"- {w}" for w in d.warnings))

    zones_diffs = result.param_diffs.get("zones", [])
    z_rows: list[str] = []
    amb_rows: list[str] = []
    tm_rows: list[str] = []
    pt_rows: list[str] = []
    for zd in zones_diffs:
        w0, w1 = zd["hydraulic_weight"]
        u0, u1 = zd["u_out_wk"]
        b0, b1 = zd["base_gain_w"]
        if "solar_mult" in zd:
            s0, s1 = zd["solar_mult"]
            sol_cell = f"×{s0} → {s1}"
        elif "fallback_solar_area_m2" in zd:
            a0, a1 = zd["fallback_solar_area_m2"]
            sol_cell = f"{a0} → {a1} m²"
        else:
            sol_cell = "—"
        z_rows.append(
            f"| **{zd['name']}** | {w0} → {w1} | {u0} → {u1} | {b0} → {b1} | {sol_cell} |"
        )
        amb = zd.get("ambient_coupling_wk")
        if amb and (amb[0] > 0.0 or amb[1] > 0.0):
            amb_rows.append(f"| **{zd['name']}** | {amb[0]} → {amb[1]} |")
        cs = zd.get("c_slab_mj_k")
        ca = zd.get("c_air_mj_k")
        gsa = zd.get("g_sa_wk")
        if cs and ca and gsa and (cs[0] != cs[1] or ca[0] != ca[1] or gsa[0] != gsa[1]):
            tm_rows.append(
                f"| **{zd['name']}** | {cs[0]} → {cs[1]} | {ca[0]} → {ca[1]} | {gsa[0]} → {gsa[1]} |"
            )
        for pt in zd.get("pass_through_links") or []:
            pt_rows.append(
                f"| **{zd['name']}** | `{pt['source']}` | {pt['before']} → {pt['after']} |"
            )
    if z_rows:
        lines.append(
            "**Zones:**\n"
            "| Zone | w | U_out (W/K) | Base (W) | Solar |\n"
            "| :--- | :---: | :---: | :---: | :---: |\n"
            + "\n".join(z_rows)
        )
    if amb_rows:
        lines.append(
            "**House-Core Coupling (W/K):**\n"
            "| Zone | G_amb (W/K) |\n"
            "| :--- | :---: |\n"
            + "\n".join(amb_rows)
        )
    if tm_rows:
        lines.append(
            "**Thermal Mass:**\n"
            "| Zone | C_slab (MJ/K) | C_air (MJ/K) | G_sa (W/K) |\n"
            "| :--- | :---: | :---: | :---: |\n"
            + "\n".join(tm_rows)
        )
    if pt_rows:
        lines.append(
            "**Pass-Through Links:**\n"
            "| Zone | Source | Weight |\n"
            "| :--- | :--- | :---: |\n"
            + "\n".join(pt_rows)
        )

    u_rows = [
        f"| **{ud['name']}** | {ud['hydraulic_weight'][0]} → {ud['hydraulic_weight'][1]} |"
        for ud in result.param_diffs.get("uncontrolled_zones", [])
    ]
    if u_rows:
        lines.append(
            "**Uncontrolled Zones:**\n"
            "| Zone | w |\n"
            "| :--- | :---: |\n"
            + "\n".join(u_rows)
        )

    c_rows = [
        f"| **{cd['zone_a']} ↔ {cd['zone_b']}** | {cd['conductance_wk'][0]} → {cd['conductance_wk'][1]} |"
        for cd in result.param_diffs.get("couplings", [])
    ]
    if c_rows:
        lines.append(
            "**Couplings:**\n"
            "| Zones | Conductance (W/K) |\n"
            "| :--- | :---: |\n"
            + "\n".join(c_rows)
        )

    return "\n\n".join(lines)
