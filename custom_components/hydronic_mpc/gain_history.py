"""Home Assistant Recorder loader for per-source internal heat gain persistence."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
import logging
import math
from typing import Any

from homeassistant.core import HomeAssistant

from .calibration import (
    _entity_is_kw,
    _extract_state_points,
    _normalize_power_val,
    _parse_ts,
)
from .engine.gain_persistence import (
    GainPersistenceProfile,
    learn_gain_persistence_profile,
    learn_gain_release_tau_s,
)
from .engine.models import GainConfig
from .engine.mpc.horizon import resolve_local_tz
from .telemetry import UNAVAILABLE_STATES

_LOGGER = logging.getLogger(__name__)
_BIN_S = 1800.0
_TAU_BIN_S = 300.0
_RAW_LOOKBACK_DAYS = 14


def _bin_power_points(
    pts: list[tuple[float, str, dict[str, Any]]],
    grid_ts: list[float],
    *,
    convert_kw: bool,
    assume_kw: bool,
    bin_s: float = _BIN_S,
    clamp_nonneg: bool = True,
) -> list[float | None]:
    """Compute time-weighted bin averages from raw numeric state transitions."""
    n_bins = len(grid_ts)
    out: list[float | None] = [None] * n_bins
    if not pts or n_bins == 0:
        return out

    # Convert state strings into numeric Watts (or None for unavailable)
    events: list[tuple[float, float | None]] = []
    for ts, s_val, attrs in pts:
        if s_val.strip().lower() in UNAVAILABLE_STATES:
            events.append((ts, None))
            continue
        try:
            num = float(s_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        w = _normalize_power_val(
            num,
            str(attrs.get("unit_of_measurement", "")),
            convert_kw=convert_kw,
            assume_kw=assume_kw,
            guess_kw=False,
        )
        events.append((ts, max(0.0, w) if clamp_nonneg else w))

    if not events:
        return out

    first_ts = events[0][0]
    ev_idx = 0
    n_ev = len(events)
    cur_val: float | None = None

    for bi, bin_start in enumerate(grid_ts):
        bin_end = bin_start + bin_s
        while ev_idx < n_ev and events[ev_idx][0] <= bin_start:
            cur_val = events[ev_idx][1]
            ev_idx += 1

        if bin_end <= first_ts:
            continue

        t_cursor = max(bin_start, first_ts)
        weighted_sum = 0.0
        valid_dur = 0.0
        cur_in_bin = cur_val

        scan = ev_idx
        while scan < n_ev and events[scan][0] < bin_end:
            ev_t, ev_v = events[scan]
            if ev_t > t_cursor and cur_in_bin is not None:
                dt = ev_t - t_cursor
                weighted_sum += cur_in_bin * dt
                valid_dur += dt
            t_cursor = max(t_cursor, ev_t)
            cur_in_bin = ev_v
            scan += 1

        if bin_end > t_cursor and cur_in_bin is not None:
            dt = bin_end - t_cursor
            weighted_sum += cur_in_bin * dt
            valid_dur += dt

        if valid_dur > 0.0:
            out[bi] = weighted_sum / valid_dur
        cur_val = cur_in_bin
        ev_idx = scan

    return out


def _bin_state_step_points(
    pts: list[tuple[float, str, dict[str, Any]]],
    grid_ts: list[float],
    active_states: Sequence[str],
    active_watts: float,
    *,
    bin_s: float = _BIN_S,
) -> list[float | None]:
    """Compute binned Watts from state_step entity state transitions."""
    n_bins = len(grid_ts)
    out: list[float | None] = [None] * n_bins
    if not pts or n_bins == 0:
        return out

    active_set = {s.strip().lower() for s in active_states if s.strip()}
    events: list[tuple[float, bool | None]] = []
    for ts, s_val, _ in pts:
        low = s_val.strip().lower()
        if low in UNAVAILABLE_STATES:
            events.append((ts, None))
        else:
            events.append((ts, low in active_set))

    if not events:
        return out

    first_ts = events[0][0]
    ev_idx = 0
    n_ev = len(events)
    cur_on: bool | None = None

    for bi, bin_start in enumerate(grid_ts):
        bin_end = bin_start + bin_s
        while ev_idx < n_ev and events[ev_idx][0] <= bin_start:
            cur_on = events[ev_idx][1]
            ev_idx += 1

        if bin_end <= first_ts:
            continue

        t_cursor = max(bin_start, first_ts)
        on_dur = 0.0
        valid_dur = 0.0
        cur_in_bin = cur_on

        scan = ev_idx
        while scan < n_ev and events[scan][0] < bin_end:
            ev_t, ev_on = events[scan]
            if ev_t > t_cursor and cur_in_bin is not None:
                dt = ev_t - t_cursor
                valid_dur += dt
                if cur_in_bin:
                    on_dur += dt
            t_cursor = max(t_cursor, ev_t)
            cur_in_bin = ev_on
            scan += 1

        if bin_end > t_cursor and cur_in_bin is not None:
            dt = bin_end - t_cursor
            valid_dur += dt
            if cur_in_bin:
                on_dur += dt

        if valid_dur > 0.0:
            out[bi] = active_watts if (on_dur / valid_dur) >= 0.5 else 0.0
        cur_on = cur_in_bin
        ev_idx = scan

    return out


def _overlay_hourly_statistics(
    bins: list[float | None],
    stats_rows: list[dict[str, Any]],
    start_ts: float,
    *,
    convert_kw: bool,
    assume_kw: bool,
) -> None:
    """Fill missing 30-min slots from Recorder hourly statistics means."""
    n_bins = len(bins)
    for row in stats_rows:
        t_stat = _parse_ts(row.get("start"))
        val = row.get("mean")
        if val is None:
            val = row.get("state")
        if t_stat is None or val is None:
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        w = max(
            0.0,
            _normalize_power_val(
                num,
                str(row.get("unit_of_measurement") or ""),
                convert_kw=convert_kw,
                assume_kw=assume_kw,
                guess_kw=False,
            ),
        )
        base_idx = int(round((t_stat - start_ts) / _BIN_S))
        for offset in (0, 1):
            idx = base_idx + offset
            if 0 <= idx < n_bins and bins[idx] is None:
                bins[idx] = w


def _trim_leading_nones(
    grid_ts: list[float],
    bins: list[float | None],
) -> tuple[list[float], list[float | None]]:
    for idx, val in enumerate(bins):
        if val is not None:
            return grid_ts[idx:], bins[idx:]
    return [], []


async def async_refresh_gain_profiles(
    hass: HomeAssistant,
    gains: Sequence[GainConfig],
    local_tz_name: str | None = None,
    lookback_days: int = 21,
    now_utc: datetime | None = None,
    zone_dbias_eids: Mapping[str, str] | None = None,
    existing_profiles: Mapping[str, GainPersistenceProfile] | None = None,
) -> dict[str, GainPersistenceProfile]:
    """Query HA Recorder and learn per-gain persistence profiles."""
    if not gains:
        return {}
    try:
        from homeassistant.components.recorder import get_instance
        from homeassistant.components.recorder.history import get_significant_states
        from homeassistant.components.recorder.statistics import statistics_during_period
    except ImportError:
        _LOGGER.debug("Recorder component unavailable; skipping gain persistence refresh.")
        return {}

    rec = get_instance(hass)
    if rec is None:
        _LOGGER.debug("Recorder instance not initialized; skipping gain persistence refresh.")
        return {}

    end_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    end_ts = math.floor(end_dt.timestamp() / _BIN_S) * _BIN_S
    days_clamped = max(1, int(lookback_days))
    start_ts = end_ts - days_clamped * 86400.0
    n_bins = int(round((end_ts - start_ts) / _BIN_S))
    grid_ts = [start_ts + i * _BIN_S for i in range(n_bins)]

    start_dt = datetime.fromtimestamp(start_ts, tz=timezone.utc)
    raw_days = min(days_clamped, _RAW_LOOKBACK_DAYS)
    raw_start_dt = datetime.fromtimestamp(end_ts - raw_days * 86400.0, tz=timezone.utc)
    end_snap_dt = datetime.fromtimestamp(end_ts, tz=timezone.utc)

    gain_eids = sorted({g.entity_id for g in gains if g.entity_id})
    if not gain_eids:
        return {}
    dbias_eids = sorted({eid for eid in (zone_dbias_eids or {}).values() if eid})
    all_eids = sorted(set(gain_eids) | set(dbias_eids))
    power_eids = sorted(
        {g.entity_id for g in gains if g.gain_type == "power_sensor" and g.entity_id}
    )

    def _fetch_raw() -> dict[str, list[Any]]:
        return get_significant_states(
            hass,
            raw_start_dt,
            end_snap_dt,
            entity_ids=all_eids,
            include_start_time_state=True,
            significant_changes_only=True,
            minimal_response=True,
            no_attributes=True,
        )

    raw_states = await rec.async_add_executor_job(_fetch_raw) or {}
    points_by_entity = {
        eid: _extract_state_points(raw_states.get(eid, [])) for eid in all_eids
    }

    stats_data: dict[str, list[dict[str, Any]]] = {}
    if power_eids:
        def _fetch_stats() -> dict[str, list[dict[str, Any]]]:
            return statistics_during_period(
                hass,
                start_dt,
                end_snap_dt,
                set(power_eids),
                "hour",
                None,
                {"mean"},
            )

        try:
            stats_data = await rec.async_add_executor_job(_fetch_stats) or {}
        except Exception as err:  # pragma: no cover - optional recorder stats
            _LOGGER.debug("Gain statistics query skipped: %s", err)

    local_tz = resolve_local_tz(local_tz_name)
    updated_ts = end_dt.timestamp()
    profiles: dict[str, GainPersistenceProfile] = {}

    for gain in gains:
        if not gain.entity_id:
            continue
        pts = points_by_entity.get(gain.entity_id, [])
        if gain.gain_type == "power_sensor":
            is_kw = _entity_is_kw(hass, gain.entity_id, pts)
            raw_bins = _bin_power_points(
                pts, grid_ts, convert_kw=True, assume_kw=is_kw
            )
            bins: list[float | None] = [None] * n_bins
            if gain.entity_id in stats_data:
                _overlay_hourly_statistics(
                    bins,
                    stats_data[gain.entity_id],
                    start_ts,
                    convert_kw=True,
                    assume_kw=is_kw,
                )
            for idx, rval in enumerate(raw_bins):
                if rval is not None:
                    bins[idx] = rval
            eff = max(0.0, float(gain.efficiency))
            bins = [
                (v * eff) if v is not None else None
                for v in bins
            ]
        else:
            active_w = max(0.0, float(gain.fixed_watts) * float(gain.efficiency))
            bins = _bin_state_step_points(
                pts, grid_ts, gain.active_states, active_w
            )

        trimmed_ts, trimmed_vals = _trim_leading_nones(grid_ts, bins)
        if not trimmed_ts:
            continue
        profiles[gain.id] = learn_gain_persistence_profile(
            gain,
            trimmed_ts,
            trimmed_vals,
            step_h=0.5,
            local_tz=local_tz,
            updated_ts=updated_ts,
        )

    if zone_dbias_eids and profiles:
        raw_start_ts = end_ts - raw_days * 86400.0
        n_tau_bins = int(round((end_ts - raw_start_ts) / _TAU_BIN_S))
        tau_grid_ts = [raw_start_ts + i * _TAU_BIN_S for i in range(n_tau_bins)]
        raw_watts_5m: dict[str, list[float | None]] = {}
        for g in gains:
            if not g.entity_id:
                continue
            pts = points_by_entity.get(g.entity_id, [])
            if not pts:
                continue
            if g.gain_type == "power_sensor":
                is_kw = _entity_is_kw(hass, g.entity_id, pts)
                b5 = _bin_power_points(
                    pts, tau_grid_ts, convert_kw=True, assume_kw=is_kw, bin_s=_TAU_BIN_S
                )
                eff = max(0.0, float(g.efficiency))
                raw_watts_5m[g.id] = [(v * eff) if v is not None else None for v in b5]
            else:
                active_w = max(0.0, float(g.fixed_watts) * float(g.efficiency))
                raw_watts_5m[g.id] = _bin_state_step_points(
                    pts, tau_grid_ts, g.active_states, active_w, bin_s=_TAU_BIN_S
                )

        dbias_5m: dict[str, list[float | None]] = {}
        for zid, db_eid in zone_dbias_eids.items():
            db_pts = points_by_entity.get(db_eid, [])
            if db_pts:
                dbias_5m[zid] = _bin_power_points(
                    db_pts,
                    tau_grid_ts,
                    convert_kw=False,
                    assume_kw=False,
                    bin_s=_TAU_BIN_S,
                    clamp_nonneg=False,
                )

        for gain in gains:
            prof = profiles.get(gain.id)
            if prof is None or gain.thermal_lag_min is not None:
                continue
            db_series = dbias_5m.get(gain.zone_id)
            g_series = raw_watts_5m.get(gain.id)
            if db_series is None or g_series is None:
                continue
            other_series = [0.0] * n_tau_bins
            for og in gains:
                if og.id == gain.id:
                    continue
                if og.zone_id != gain.zone_id and og.secondary_zone_id != gain.zone_id:
                    continue
                o_vals = raw_watts_5m.get(og.id)
                if o_vals is None:
                    continue
                o_frac = max(0.0, min(1.0, og.secondary_fraction))
                o_share = (
                    o_frac
                    if og.secondary_zone_id == gain.zone_id
                    else ((1.0 - o_frac) if og.secondary_zone_id else 1.0)
                )
                for k in range(n_tau_bins):
                    val = o_vals[k]
                    if val is not None:
                        other_series[k] += val * o_share
            g_share = (
                (1.0 - max(0.0, min(1.0, gain.secondary_fraction)))
                if gain.secondary_zone_id
                else 1.0
            )
            prev_prof = existing_profiles.get(gain.id) if existing_profiles else None
            learned_tau, n_ev = learn_gain_release_tau_s(
                gain,
                tau_grid_ts,
                g_series,
                db_series,
                other_zone_watts_series=other_series,
                step_s=_TAU_BIN_S,
                active_threshold_w=prof.active_threshold_w,
                share=g_share,
                prev_tau_s=prev_prof.learned_tau_release_s if prev_prof else None,
            )
            prof.learned_tau_release_s = learned_tau
            prof.tau_release_n_events = n_ev

    return profiles
