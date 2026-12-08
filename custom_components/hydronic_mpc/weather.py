"""Weather telemetry diagnostics and cached forecast fetcher for Home Assistant."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
from typing import Any

from homeassistant.core import HomeAssistant

from .engine.models import ForecastStep
from .telemetry import is_unavailable, read_float

_LOGGER = logging.getLogger(__name__)

FORECAST_TYPES: tuple[str, ...] = ("hourly", "twice_daily", "daily")
DEFAULT_FORECAST_CACHE_TTL_S: float = 900.0  # 15 minutes
DEFAULT_FAILURE_RETRY_S: float = 60.0  # 1 minute (avoids burst spam, retries next 5-min tick)
DEFAULT_STALE_GRACE_S: float = 3600.0  # 60 minutes fallback on transient refresh errors
DEFAULT_REPROBE_HOURLY_S: float = 3600.0  # Re-check hourly availability once per hour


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
    forecast_cached: bool = False
    forecast_age_s: float | None = None


@dataclass(frozen=True, slots=True)
class _RawForecastItem:
    """Parsed forecast item before overlaying live fallback temp/cloud/condition."""

    timestamp_utc: datetime
    outdoor_temp: float | None
    raw_cloud_pct: float | None
    raw_condition: str | None


def _parse_forecast_items(fc_list: list[dict[str, Any]]) -> tuple[list[_RawForecastItem], bool]:
    """Parse up to 24 weather.get_forecasts entries into raw forecast items."""
    parsed: list[_RawForecastItem] = []
    has_cc = False
    for item in fc_list[:24]:
        if not isinstance(item, dict):
            continue
        dt_raw = item.get("datetime")
        if not dt_raw:
            continue
        try:
            dt = datetime.fromisoformat(str(dt_raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        raw_temp = item.get("temperature")
        parsed_temp: float | None = None
        if raw_temp is not None:
            try:
                t_val = float(raw_temp)
                if math.isfinite(t_val):
                    parsed_temp = t_val
            except (TypeError, ValueError):
                pass

        raw_cc = item.get("cloud_coverage")
        parsed_cc: float | None = None
        if raw_cc is not None:
            try:
                cc_val = float(raw_cc)
                if math.isfinite(cc_val):
                    parsed_cc = max(0.0, min(100.0, cc_val))
                    has_cc = True
            except (TypeError, ValueError):
                pass

        raw_cond = item.get("condition")
        parsed.append(
            _RawForecastItem(
                timestamp_utc=dt.astimezone(timezone.utc),
                outdoor_temp=parsed_temp,
                raw_cloud_pct=parsed_cc,
                raw_condition=str(raw_cond) if raw_cond is not None else None,
            )
        )
    return parsed, has_cc


def _materialize_steps(
    items: tuple[_RawForecastItem, ...],
    fallback_temp: float,
    cur_cloud: float | None,
    cur_cond: str | None,
) -> list[ForecastStep]:
    """Build ForecastStep objects from cached raw items using fresh live defaults."""
    return [
        ForecastStep(
            timestamp_utc=item.timestamp_utc,
            outdoor_temp=(
                item.outdoor_temp if item.outdoor_temp is not None else float(fallback_temp)
            ),
            cloud_coverage_pct=(
                item.raw_cloud_pct if item.raw_cloud_pct is not None else cur_cloud
            ),
            weather_condition=(
                item.raw_condition if item.raw_condition is not None else cur_cond
            ),
        )
        for item in items
    ]


class WeatherForecastFetcher:
    """Fetches live weather attributes every tick while caching weather.get_forecasts."""

    def __init__(
        self,
        *,
        cache_ttl_s: float = DEFAULT_FORECAST_CACHE_TTL_S,
        failure_retry_s: float = DEFAULT_FAILURE_RETRY_S,
        stale_grace_s: float = DEFAULT_STALE_GRACE_S,
        reprobe_hourly_s: float = DEFAULT_REPROBE_HOURLY_S,
    ) -> None:
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._failure_retry_s = max(0.0, float(failure_retry_s))
        self._stale_grace_s = max(self._cache_ttl_s, float(stale_grace_s))
        self._reprobe_hourly_s = max(self._cache_ttl_s, float(reprobe_hourly_s))

        self._cached_entity: str | None = None
        self._cached_items: tuple[_RawForecastItem, ...] = ()
        self._cached_type: str = "none"
        self._cached_has_cloud_pct: bool = False
        self._fetched_ts: float | None = None
        self._last_failure_ts: float | None = None
        self._last_full_probe_ts: float | None = None
        self._last_error: str | None = None

    def invalidate(self) -> None:
        """Clear all cached forecast state."""
        self._cached_entity = None
        self._cached_items = ()
        self._cached_type = "none"
        self._cached_has_cloud_pct = False
        self._fetched_ts = None
        self._last_failure_ts = None
        self._last_full_probe_ts = None
        self._last_error = None

    def _has_fresh_cache(self, now_ts: float) -> bool:
        return (
            bool(self._cached_items)
            and self._fetched_ts is not None
            and 0.0 <= (now_ts - self._fetched_ts) < self._cache_ttl_s
        )

    def _has_stale_grace_cache(self, now_ts: float) -> bool:
        return (
            bool(self._cached_items)
            and self._fetched_ts is not None
            and 0.0 <= (now_ts - self._fetched_ts) < self._stale_grace_s
        )

    def _in_failure_backoff(self, now_ts: float) -> bool:
        return (
            self._last_failure_ts is not None
            and 0.0 <= (now_ts - self._last_failure_ts) < self._failure_retry_s
        )

    def _select_probe_order(self, now_ts: float) -> tuple[tuple[str, ...], bool]:
        if (
            self._cached_type in FORECAST_TYPES
            and self._cached_type != "hourly"
            and self._last_full_probe_ts is not None
            and 0.0 <= (now_ts - self._last_full_probe_ts) < self._reprobe_hourly_s
        ):
            ordered = (
                self._cached_type,
                *(t for t in FORECAST_TYPES if t != self._cached_type),
            )
            return ordered, False
        return FORECAST_TYPES, True

    async def async_fetch(
        self,
        hass: HomeAssistant,
        weather_entity: str | None,
        cloud_override_entity: str | None,
        fallback_temp: float,
        now_ts: float | None = None,
    ) -> tuple[list[ForecastStep], float | None, str | None, dict[str, Any]]:
        """Read live weather/cloud telemetry and return cached or fresh forecast steps."""
        ts = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()

        # 1. Always read live cloud override and current weather entity attributes
        cloud_override = read_float(hass, cloud_override_entity)
        cur_cloud: float | None = None
        cloud_source = "default"
        if cloud_override is not None:
            cur_cloud = max(0.0, min(100.0, cloud_override))
            cloud_source = "override_entity"

        w_state = hass.states.get(weather_entity) if weather_entity else None
        w_unavail = is_unavailable(w_state)
        cur_cond = None if w_unavail else str(w_state.state)

        if cur_cloud is None and w_state is not None and w_state.attributes:
            raw_cc = w_state.attributes.get("cloud_coverage")
            if raw_cc is not None:
                try:
                    cc_val = float(raw_cc)
                    if math.isfinite(cc_val):
                        cur_cloud = max(0.0, min(100.0, cc_val))
                        cloud_source = "weather_attribute"
                except (TypeError, ValueError):
                    pass

        if cur_cloud is None and cur_cond is not None:
            cloud_source = "condition_fallback"

        # 2. Resolve cached or live forecast steps
        steps: list[ForecastStep] = []
        forecast_type = "none"
        forecast_has_cloud_pct = False
        last_error: str | None = None
        forecast_cached = False
        forecast_age_s: float | None = None

        if not weather_entity:
            if self._cached_entity is not None:
                self.invalidate()
        else:
            if weather_entity != self._cached_entity:
                self.invalidate()
                self._cached_entity = weather_entity

            if self._has_fresh_cache(ts):
                steps = _materialize_steps(
                    self._cached_items, fallback_temp, cur_cloud, cur_cond
                )
                forecast_type = self._cached_type
                forecast_has_cloud_pct = self._cached_has_cloud_pct
                last_error = self._last_error
                forecast_cached = True
                forecast_age_s = ts - (self._fetched_ts or ts)
            elif self._in_failure_backoff(ts):
                last_error = self._last_error
                if not w_unavail and self._has_stale_grace_cache(ts):
                    steps = _materialize_steps(
                        self._cached_items, fallback_temp, cur_cloud, cur_cond
                    )
                    forecast_type = self._cached_type
                    forecast_has_cloud_pct = self._cached_has_cloud_pct
                    forecast_cached = True
                    forecast_age_s = ts - (self._fetched_ts or ts)
            else:
                probe_order, did_full_probe = self._select_probe_order(ts)
                fetched_items: list[_RawForecastItem] = []
                fetched_type = "none"
                fetched_has_cc = False
                fetch_err: str | None = None

                for ftype in probe_order:
                    try:
                        resp = await hass.services.async_call(
                            "weather",
                            "get_forecasts",
                            {"entity_id": weather_entity, "type": ftype},
                            blocking=True,
                            return_response=True,
                        )
                        fc_list = (resp or {}).get(weather_entity, {}).get("forecast", [])
                        if fc_list:
                            parsed, has_cc = _parse_forecast_items(fc_list)
                            if parsed:
                                fetched_items = parsed
                                fetched_type = ftype
                                fetched_has_cc = has_cc
                                fetch_err = None
                                break
                    except Exception as err:
                        fetch_err = str(err)
                        _LOGGER.debug("Weather %s forecast fetch failed (%s)", ftype, err)

                if did_full_probe:
                    self._last_full_probe_ts = ts

                if fetched_items:
                    self._cached_items = tuple(fetched_items)
                    self._cached_type = fetched_type
                    self._cached_has_cloud_pct = fetched_has_cc
                    self._fetched_ts = ts
                    self._last_failure_ts = None
                    self._last_error = None

                    steps = _materialize_steps(
                        self._cached_items, fallback_temp, cur_cloud, cur_cond
                    )
                    forecast_type = fetched_type
                    forecast_has_cloud_pct = fetched_has_cc
                    last_error = None
                    forecast_cached = False
                    forecast_age_s = 0.0
                else:
                    self._last_failure_ts = ts
                    self._last_error = fetch_err
                    last_error = fetch_err
                    if not w_unavail and self._has_stale_grace_cache(ts):
                        steps = _materialize_steps(
                            self._cached_items, fallback_temp, cur_cloud, cur_cond
                        )
                        forecast_type = self._cached_type
                        forecast_has_cloud_pct = self._cached_has_cloud_pct
                        forecast_cached = True
                        forecast_age_s = ts - (self._fetched_ts or ts)
                    else:
                        self._cached_items = ()
                        self._cached_type = "none"
                        self._cached_has_cloud_pct = False
                        self._fetched_ts = None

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
            "forecast_cached": forecast_cached,
            "forecast_age_s": forecast_age_s,
        }
        return steps, cur_cloud, cur_cond, meta
