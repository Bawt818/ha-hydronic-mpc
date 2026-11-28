"""Pure-Python schedule evaluation & lookahead builder (Scheduler Card + HA Schedule)."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

_DAY_NAMES = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
_SHORT_DAY_MAP = {name[:3]: idx for idx, name in enumerate(_DAY_NAMES)}
_FULL_DAY_MAP = {name: idx for idx, name in enumerate(_DAY_NAMES)}


@dataclass
class ZoneScheduleStep:
    """Target and lookahead transition metadata for one zone at one MPC horizon step."""

    target_c: float
    mode: str  # "comfort" | "eco"
    hrs_to_step_up: float | None = None
    next_up_target_c: float | None = None
    hrs_to_step_down: float | None = None
    next_change_dt: datetime | None = None
    next_change_mode: str | None = None
    next_change_is_flat: bool = False


def _weekday_matches(weekdays: list[str] | tuple[str, ...] | None, dt_local: datetime) -> bool:
    if not weekdays:
        return True
    wd = dt_local.weekday()  # 0=Mon..6=Sun
    for raw in weekdays:
        tok = str(raw).strip().lower()
        if tok in ("daily", "all", "*"):
            return True
        if tok == "workday" and wd < 5:
            return True
        if tok == "weekend" and wd >= 5:
            return True
        if tok in _FULL_DAY_MAP and _FULL_DAY_MAP[tok] == wd:
            return True
        if tok[:3] in _SHORT_DAY_MAP and _SHORT_DAY_MAP[tok[:3]] == wd:
            return True
    return False


def _parse_hhmm(text: str, *, allow_24: bool = False) -> float | None:
    s = str(text).strip()
    if not s or ":" not in s:
        return None
    parts = s.split(":")
    try:
        hh = int(parts[0])
        mm = int(parts[1]) if len(parts) > 1 else 0
        ss = int(float(parts[2])) if len(parts) > 2 else 0
    except ValueError:
        return None
    val = hh + mm / 60.0 + ss / 3600.0
    if allow_24 and abs(val) < 1e-6:
        return 24.0
    return val


def _in_clock_range(h_cur: float, start_h: float, end_h: float) -> bool:
    if start_h == 0.0 and end_h == 24.0:
        return True
    if start_h < end_h:
        return start_h <= h_cur < end_h
    if start_h > end_h:
        return h_cur >= start_h or h_cur < end_h
    return False


def _classify_temp_mode(temp: float, comfort_c: float, eco_c: float) -> str:
    """Classify an explicit temperature block as comfort vs eco."""
    if comfort_c > eco_c + 0.05:
        midpoint = 0.5 * (comfort_c + eco_c)
        return "eco" if temp < midpoint else "comfort"
    return "eco" if temp < comfort_c - 0.05 else "comfort"


def _resolve_scheduler_action(
    action: dict[str, Any],
    comfort_c: float,
    eco_c: float,
) -> tuple[float, str] | None:
    service = str(action.get("service", "")).strip().lower()
    data = action.get("data") or action.get("service_data") or {}
    if not isinstance(data, dict):
        data = {}

    if service == "climate.set_preset_mode":
        preset = str(data.get("preset_mode", "")).strip().lower()
        if preset == "eco":
            return (float(eco_c), "eco")
        if preset == "comfort":
            return (float(comfort_c), "comfort")
        return None

    if service == "climate.set_temperature" and "temperature" in data:
        try:
            temp = float(data["temperature"])
        except (TypeError, ValueError):
            return None
        return (temp, _classify_temp_mode(temp, float(comfort_c), float(eco_c)))

    return None


def evaluate_scheduler_card_at(
    attrs: dict[str, Any],
    dt_local: datetime,
    comfort_c: float,
    eco_c: float,
) -> tuple[float, str] | None:
    """Evaluate a Scheduler Component (switch.schedule_*) entry at dt_local."""
    if not _weekday_matches(attrs.get("weekdays"), dt_local):
        return None
    timeslots = attrs.get("timeslots") or []
    actions = attrs.get("actions") or []
    h_cur = dt_local.hour + dt_local.minute / 60.0 + dt_local.second / 3600.0

    for idx, slot in enumerate(timeslots):
        if not isinstance(slot, str) or " - " not in slot:
            continue
        start_s, end_s = slot.split(" - ", 1)
        start_h = _parse_hhmm(start_s, allow_24=False)
        end_h = _parse_hhmm(end_s, allow_24=True)
        if start_h is None or end_h is None:
            continue
        if _in_clock_range(h_cur, start_h, end_h):
            act = actions[idx] if idx < len(actions) else (actions[0] if actions else {})
            if isinstance(act, dict):
                resolved = _resolve_scheduler_action(act, comfort_c, eco_c)
                if resolved is not None:
                    return resolved
    return None


def make_scheduler_card_evaluator(
    attrs_list: list[dict[str, Any]],
    comfort_c: float,
    eco_c: float,
) -> Callable[[datetime], tuple[float, str]]:
    """Build a total evaluator across one or more Scheduler Card entities for a zone."""
    # Determine sensible fallback outside defined slots (if any slot sets comfort, fallback is eco)
    has_comfort_slot = False
    for attrs in attrs_list:
        for act in attrs.get("actions") or []:
            if isinstance(act, dict):
                res = _resolve_scheduler_action(act, comfort_c, eco_c)
                if res is not None and res[1] == "comfort":
                    has_comfort_slot = True
                    break
    fallback = (float(eco_c), "eco") if has_comfort_slot else (float(comfort_c), "comfort")

    def _eval(dt_local: datetime) -> tuple[float, str]:
        for attrs in attrs_list:
            hit = evaluate_scheduler_card_at(attrs, dt_local, comfort_c, eco_c)
            if hit is not None:
                return hit
        return fallback

    return _eval


def evaluate_ha_schedule_at(
    week_blocks: dict[str, list[dict[str, Any]]],
    dt_local: datetime,
    comfort_c: float,
    eco_c: float,
) -> tuple[float, str]:
    """Evaluate a native HA schedule.get_schedule weekly block dict at dt_local."""
    day_key = _DAY_NAMES[dt_local.weekday()]
    blocks = week_blocks.get(day_key) or []
    h_cur = dt_local.hour + dt_local.minute / 60.0 + dt_local.second / 3600.0

    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        start_h = _parse_hhmm(str(blk.get("from", "")), allow_24=False)
        end_h = _parse_hhmm(str(blk.get("to", "")), allow_24=True)
        if start_h is None or end_h is None:
            continue
        if _in_clock_range(h_cur, start_h, end_h):
            data = blk.get("data")
            if isinstance(data, dict) and "temperature" in data:
                try:
                    temp = float(data["temperature"])
                    return (temp, _classify_temp_mode(temp, float(comfort_c), float(eco_c)))
                except (TypeError, ValueError):
                    pass
            return (float(comfort_c), "comfort")

    return (float(eco_c), "eco")


def _refine_transition_dt(
    eval_fn: Callable[[datetime], tuple[float, str]],
    t_prev: datetime,
    t_curr: datetime,
    predicate: Callable[[float, str], bool],
) -> datetime:
    """Refine a 5-min grid transition to 1-minute resolution when raw eval_fn agrees."""
    if (t_curr - t_prev).total_seconds() <= 60.0:
        return t_curr
    if predicate(*eval_fn(t_prev)) or not predicate(*eval_fn(t_curr)):
        return t_curr
    probe = t_prev.replace(second=0, microsecond=0) + timedelta(minutes=1)
    while probe < t_curr:
        if predicate(*eval_fn(probe)):
            return probe
        probe += timedelta(minutes=1)
    return t_curr


def build_zone_schedule_horizon(
    step_datetimes_local: list[datetime],
    eval_fn: Callable[[datetime], tuple[float, str]] | None,
    comfort_c: float,
    eco_c: float,
    current_preset: str,
    lookahead_hours: float = 12.0,
    step_minutes: int = 30,
) -> list[ZoneScheduleStep]:
    """Build per-horizon target/mode and upcoming step-up/step-down lead times."""
    n_steps = len(step_datetimes_local)
    if n_steps == 0:
        return []

    active_mode = "eco" if str(current_preset).lower() == "eco" else "comfort"
    if eval_fn is None:
        val = float(eco_c) if active_mode == "eco" else float(comfort_c)
        return [ZoneScheduleStep(target_c=val, mode=active_mode) for _ in range(n_steps)]

    t0 = step_datetimes_local[0]
    display_lookahead_h = max(lookahead_hours, 24.0)
    t_end = max(
        step_datetimes_local[-1] + timedelta(hours=lookahead_hours),
        t0 + timedelta(hours=display_lookahead_h),
    ) + timedelta(minutes=5)
    t0_floor = t0.replace(second=0, microsecond=0)
    first_mark = t0_floor + timedelta(minutes=(5 - (t0_floor.minute % 5)))
    grid_times: list[datetime] = [t0]
    cur = first_mark
    while cur <= t_end:
        grid_times.append(cur)
        cur += timedelta(minutes=5)
    grid: list[tuple[float, str]] = [eval_fn(dt) for dt in grid_times]

    # Respect manual preset override on the climate entity until next scheduled transition
    sched0_target, sched0_mode = grid[0]
    if active_mode != sched0_mode:
        override_target = float(eco_c) if active_mode == "eco" else float(comfort_c)
        trans_idx = next(
            (
                idx
                for idx in range(1, len(grid))
                if grid[idx][1] != sched0_mode or abs(grid[idx][0] - sched0_target) > 0.05
            ),
            len(grid),
        )
        for idx in range(trans_idx):
            grid[idx] = (override_target, active_mode)

    out: list[ZoneScheduleStep] = []
    for k, dt_k in enumerate(step_datetimes_local):
        g_idx = max(0, min(len(grid) - 1, bisect_right(grid_times, dt_k) - 1))
        cur_target, cur_mode = grid[g_idx]

        hrs_up: float | None = None
        next_up_target: float | None = None
        hrs_down: float | None = None
        next_change_dt: datetime | None = None
        next_change_mode: str | None = None
        next_change_is_flat = False

        opt_cutoff = dt_k + timedelta(hours=lookahead_hours)
        disp_cutoff = dt_k + timedelta(hours=display_lookahead_h if k == 0 else lookahead_hours)
        for j in range(g_idx + 1, len(grid)):
            if grid_times[j] > disp_cutoff + timedelta(minutes=5):
                break
            cand_t, cand_mode = grid[j]
            if hrs_up is None and cand_t > cur_target + 0.05:
                trans_dt = _refine_transition_dt(
                    eval_fn,
                    grid_times[j - 1],
                    grid_times[j],
                    lambda t, _m, ct=cur_target: t > ct + 0.05,
                )
                if trans_dt <= opt_cutoff:
                    hrs_up = round(max(0.0, (trans_dt - dt_k).total_seconds()) / 3600.0, 3)
                    next_up_target = cand_t
            if hrs_down is None and cand_t < cur_target - 0.05:
                trans_dt = _refine_transition_dt(
                    eval_fn,
                    grid_times[j - 1],
                    grid_times[j],
                    lambda t, _m, ct=cur_target: t < ct - 0.05,
                )
                if trans_dt <= opt_cutoff:
                    hrs_down = round(max(0.0, (trans_dt - dt_k).total_seconds()) / 3600.0, 3)
            if next_change_dt is None and (abs(cand_t - cur_target) > 0.05 or cand_mode != cur_mode):
                is_temp_change = abs(cand_t - cur_target) > 0.05
                trans_dt = _refine_transition_dt(
                    eval_fn,
                    grid_times[j - 1],
                    grid_times[j],
                    lambda t, m, ct=cur_target, cm=cur_mode: abs(t - ct) > 0.05 or m != cm,
                )
                if trans_dt <= disp_cutoff:
                    next_change_dt = trans_dt
                    next_change_is_flat = not is_temp_change
                    next_change_mode = cand_mode if cand_mode != cur_mode else f"{cand_t:.1f}°C"
            if hrs_up is not None and hrs_down is not None and next_change_dt is not None:
                break

        out.append(
            ZoneScheduleStep(
                target_c=cur_target,
                mode=cur_mode,
                hrs_to_step_up=hrs_up,
                next_up_target_c=next_up_target,
                hrs_to_step_down=hrs_down,
                next_change_dt=next_change_dt,
                next_change_mode=next_change_mode,
                next_change_is_flat=next_change_is_flat,
            )
        )
    return out
