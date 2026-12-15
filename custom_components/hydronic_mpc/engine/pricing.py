"""Dynamic electricity price parsing and MPC horizon normalization.

Pure-Python module (no Home Assistant or voluptuous imports) that converts
common HA electricity price sensors (Nordpool, ENTSO-E, Tibber, EPEX Spot,
Amber, Octopus, or generic forecast attributes) and peak/off-peak binary
sensors into normalized horizon cost multipliers.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
import math
from typing import TYPE_CHECKING, Any, Mapping

from .comfort import clamp

if TYPE_CHECKING:
    from .models import TelemetrySnapshot

_UNAVAILABLE_STATES = frozenset({"unavailable", "unknown", "none", ""})
_START_KEYS = ("start", "startsAt", "starts_at", "time", "from", "valid_from", "datetime")
_END_KEYS = ("end", "endsAt", "ends_at", "to", "valid_to")
_VALUE_KEYS = ("value", "price", "total", "per_kwh", "value_inc_vat", "price_per_kwh")
_SINGLE_LIST_KEYS = ("prices", "forecast", "data", "rates", "entries")


@dataclass(frozen=True)
class PricePoint:
    """Single electricity price slot in UTC."""

    start_utc: datetime
    end_utc: datetime | None
    price: float


@dataclass(frozen=True)
class PriceHorizon:
    """Normalized price multipliers and diagnostics over the MPC horizon."""

    factors: list[float]
    raw_prices: list[float | None]
    ref_price: float | None
    has_variation: bool
    source: str  # "disabled" | "forecast" | "current_only" | "binary" | "unavailable"
    current_tier: str  # "disabled" | "unavailable" | "flat" | "cheap" | "normal" | "expensive"
    slot_count: int


def _parse_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if s.lower() in _UNAVAILABLE_STATES:
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _parse_dt_utc(val: Any, local_tz: tzinfo | None) -> datetime | None:
    dt: datetime | None = None
    if isinstance(val, datetime):
        dt = val
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
    else:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_tz or timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_dict_points(
    items: Any,
    local_tz: tzinfo | None,
) -> list[PricePoint]:
    if not isinstance(items, (list, tuple)):
        return []
    out: list[PricePoint] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        start_dt: datetime | None = None
        for k in _START_KEYS:
            if k in item:
                start_dt = _parse_dt_utc(item[k], local_tz)
                if start_dt is not None:
                    break
        if start_dt is None:
            continue

        price_val: float | None = None
        for k in _VALUE_KEYS:
            if k in item:
                price_val = _parse_float(item[k])
                if price_val is not None:
                    break
        if price_val is None:
            continue

        end_dt: datetime | None = None
        for k in _END_KEYS:
            if k in item:
                end_dt = _parse_dt_utc(item[k], local_tz)
                if end_dt is not None:
                    break
        if end_dt is not None and end_dt <= start_dt:
            end_dt = None

        out.append(PricePoint(start_utc=start_dt, end_utc=end_dt, price=price_val))
    return out


def _extract_float_array_points(
    arr: Any,
    day_midnight_local: datetime,
) -> list[PricePoint]:
    if not isinstance(arr, (list, tuple)) or len(arr) == 0:
        return []
    n = len(arr)
    if n in (23, 24, 25):
        slot_minutes = 60
    elif n in (46, 48, 50):
        slot_minutes = 30
    elif n in (92, 96, 100):
        slot_minutes = 15
    elif n >= 12 and 1440 % n == 0:
        slot_minutes = 1440 // n
    else:
        return []
    slot_td = timedelta(minutes=slot_minutes)
    start_utc_base = day_midnight_local.astimezone(timezone.utc)
    out: list[PricePoint] = []
    for idx, raw in enumerate(arr):
        p = _parse_float(raw)
        if p is None:
            continue
        start_utc = start_utc_base + idx * slot_td
        end_utc = start_utc + slot_td
        out.append(
            PricePoint(
                start_utc=start_utc,
                end_utc=end_utc,
                price=p,
            )
        )
    return out


def _finalize_points(points: list[PricePoint]) -> list[PricePoint]:
    if not points:
        return []
    # Deduplicate by start_utc (later entries overwrite earlier ones), then sort
    by_start: dict[datetime, PricePoint] = {}
    for pt in points:
        by_start[pt.start_utc] = pt
    sorted_pts = sorted(by_start.values(), key=lambda p: p.start_utc)

    # Infer missing end_utc from adjacent points or median step (default 60 min)
    diffs_s = [
        (sorted_pts[i + 1].start_utc - sorted_pts[i].start_utc).total_seconds()
        for i in range(len(sorted_pts) - 1)
        if sorted_pts[i + 1].start_utc > sorted_pts[i].start_utc
    ]
    if diffs_s:
        diffs_s.sort()
        default_s = diffs_s[len(diffs_s) // 2]
        if default_s <= 0.0:
            default_s = 3600.0
    else:
        default_s = 3600.0
    default_td = timedelta(seconds=default_s)

    finalized: list[PricePoint] = []
    for i, pt in enumerate(sorted_pts):
        if pt.end_utc is not None:
            finalized.append(pt)
        elif i + 1 < len(sorted_pts) and sorted_pts[i + 1].start_utc > pt.start_utc:
            next_td = sorted_pts[i + 1].start_utc - pt.start_utc
            # Cap inferred gap at 2x default_td to avoid stretching across missing days
            end_utc = pt.start_utc + (next_td if next_td <= 2 * default_td else default_td)
            finalized.append(PricePoint(start_utc=pt.start_utc, end_utc=end_utc, price=pt.price))
        else:
            finalized.append(
                PricePoint(start_utc=pt.start_utc, end_utc=pt.start_utc + default_td, price=pt.price)
            )
    return finalized


def parse_price_attributes(
    state_val: Any,
    attributes: Mapping[str, Any] | None,
    now_utc: datetime,
    local_tz: tzinfo | None = None,
) -> tuple[float | None, list[PricePoint], str]:
    """Auto-detect and parse HA electricity price sensor state and attributes.

    Returns ``(current_price, points_utc, source)`` where ``source`` is one of
    ``"forecast"``, ``"current_only"``, or ``"unavailable"``.
    """
    if state_val is None:
        return None, [], "unavailable"
    if isinstance(state_val, str) and state_val.strip().lower() in _UNAVAILABLE_STATES:
        return None, [], "unavailable"

    current_price = _parse_float(state_val)
    attrs = attributes or {}
    tz = local_tz or timezone.utc
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    points: list[PricePoint] = []

    # 1. Nordpool / ENTSO-E dict lists: (raw_today, raw_tomorrow) or (prices_today, prices_tomorrow)
    for k_today, k_tomorrow in (("raw_today", "raw_tomorrow"), ("prices_today", "prices_tomorrow")):
        if k_today in attrs or k_tomorrow in attrs:
            pts_today = _extract_dict_points(attrs.get(k_today), tz)
            pts_tomorrow = _extract_dict_points(attrs.get(k_tomorrow), tz)
            combined = pts_today + pts_tomorrow
            if combined:
                points = _finalize_points(combined)
                break

    # 2. Single list of dicts under common keys
    if not points:
        for k in _SINGLE_LIST_KEYS:
            if k in attrs:
                pts = _extract_dict_points(attrs.get(k), tz)
                if pts:
                    points = _finalize_points(pts)
                    break

    # 3. Nordpool float arrays: today / tomorrow (24 hourly or 96 quarter-hourly slots)
    if not points and ("today" in attrs or "tomorrow" in attrs):
        now_local = now_utc.astimezone(tz)
        today_midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        tomorrow_midnight = today_midnight + timedelta(days=1)
        pts_today = _extract_float_array_points(attrs.get("today"), today_midnight)
        pts_tomorrow = _extract_float_array_points(attrs.get("tomorrow"), tomorrow_midnight)
        combined = pts_today + pts_tomorrow
        if combined:
            points = _finalize_points(combined)

    if points:
        return current_price, points, "forecast"
    if current_price is not None:
        return current_price, [], "current_only"
    return None, [], "unavailable"


def build_price_horizon(
    telemetry: TelemetrySnapshot,
    now_utc: datetime,
    n_steps: int,
    step_minutes: int,
    commit_steps: int,
    price_weight: float,
) -> PriceHorizon:
    """Build normalized per-step price factors over the MPC horizon."""
    n = max(1, int(n_steps))
    src = telemetry.price_source

    if src == "disabled" or price_weight <= 0.0:
        return PriceHorizon(
            factors=[1.0] * n,
            raw_prices=[None] * n,
            ref_price=None,
            has_variation=False,
            source="disabled",
            current_tier="disabled",
            slot_count=0,
        )

    if src == "unavailable":
        return PriceHorizon(
            factors=[1.0] * n,
            raw_prices=[None] * n,
            ref_price=None,
            has_variation=False,
            source="unavailable",
            current_tier="unavailable",
            slot_count=0,
        )

    if src == "binary":
        is_cheap = telemetry.price_binary_is_cheap
        if is_cheap is None:
            return PriceHorizon(
                factors=[1.0] * n,
                raw_prices=[None] * n,
                ref_price=None,
                has_variation=False,
                source="unavailable",
                current_tier="unavailable",
                slot_count=0,
            )
        f0 = 0.60 if is_cheap else 1.50
        factors = [f0 if k < commit_steps else 1.0 for k in range(n)]
        return PriceHorizon(
            factors=factors,
            raw_prices=[None] * n,
            ref_price=None,
            has_variation=True,
            source="binary",
            current_tier="cheap" if is_cheap else "expensive",
            slot_count=0,
        )

    if src == "forecast" and telemetry.price_forecast:
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        step_td = timedelta(minutes=step_minutes)
        raw_prices: list[float | None] = []
        for k in range(n):
            t0 = now_utc + k * step_td
            t1 = t0 + step_td
            weighted_sum = 0.0
            total_overlap = 0.0
            for pt in telemetry.price_forecast:
                pt_end = pt.end_utc if pt.end_utc is not None else (pt.start_utc + timedelta(hours=1))
                ov_start = pt.start_utc if pt.start_utc > t0 else t0
                ov_end = pt_end if pt_end < t1 else t1
                if ov_end > ov_start:
                    dur = (ov_end - ov_start).total_seconds()
                    weighted_sum += dur * pt.price
                    total_overlap += dur
            if total_overlap > 0.0:
                raw_prices.append(weighted_sum / total_overlap)
            else:
                raw_prices.append(None)

        if raw_prices[0] is None and telemetry.price_current is not None:
            raw_prices[0] = telemetry.price_current

        known = [p for p in raw_prices if p is not None]
        if known:
            p_mean = sum(known) / len(known)
            filled = [p if p is not None else p_mean for p in raw_prices]
            p_min = min(filled)
            p_max = max(filled)
            p_span = p_max - p_min
            slot_count = len(telemetry.price_forecast)

            if p_span < 1e-6 or (p_min >= 0.0 and p_max / max(p_min, 1e-6) < 1.05):
                return PriceHorizon(
                    factors=[1.0] * n,
                    raw_prices=raw_prices,
                    ref_price=p_mean,
                    has_variation=False,
                    source="forecast",
                    current_tier="flat",
                    slot_count=slot_count,
                )

            factors: list[float] = []
            if p_min >= 0.0 and p_mean > 1e-6:
                for p in filled:
                    factors.append(clamp(p / p_mean, 0.0, 2.5))
            else:
                denom = max(abs(p_mean), p_span, 1e-6)
                for p in filled:
                    if p <= 0.0:
                        factors.append(0.0)
                    else:
                        factors.append(clamp(1.0 + (p - p_mean) / denom, 0.0, 2.5))

            p0 = raw_prices[0]
            if factors[0] <= 0.85 or (p0 is not None and p0 <= 0.0):
                tier = "cheap"
            elif factors[0] >= 1.15:
                tier = "expensive"
            else:
                tier = "normal"

            return PriceHorizon(
                factors=factors,
                raw_prices=raw_prices,
                ref_price=p_mean,
                has_variation=True,
                source="forecast",
                current_tier=tier,
                slot_count=slot_count,
            )

    # Fallback: current_only (no forecast slots)
    raw_cur = [telemetry.price_current] + [None] * (n - 1)
    return PriceHorizon(
        factors=[1.0] * n,
        raw_prices=raw_cur,
        ref_price=telemetry.price_current,
        has_variation=False,
        source="current_only" if telemetry.price_current is not None else "unavailable",
        current_tier="flat" if telemetry.price_current is not None else "unavailable",
        slot_count=0,
    )
