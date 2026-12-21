"""Per-source internal heat gain persistence learning and horizon forecasting."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone, tzinfo
import math
import statistics
from typing import Any

from .comfort import clamp
from .models import GainConfig

# v2 invalidates pre-fix profiles potentially scaled by the legacy kW-guessing heuristic.
GAIN_PROFILE_SCHEMA_VERSION = 2

PRIOR_TAU_MIN_H = 0.35
PRIOR_TAU_MAX_H = 4.0
PRIOR_P_REF_W = 150.0
PRIOR_ALPHA = 0.7
PRIOR_WEIGHT_M0 = 3.0

EXCESS_RELAX_TAU_H = 1.0
SURVIVAL_CAP_MAX = 0.95
SURVIVAL_LAGS_H: tuple[float, ...] = tuple(0.5 * i for i in range(1, 17))

HABITUAL_MIN_DAYS = 7.0
HABITUAL_PROB_LOW = 0.40
HABITUAL_PROB_HIGH = 0.65
HABITUAL_CONSERVATIVE_SCALE = 0.85
HABITUAL_OFF_RAMP_TAU_H = 1.5

_MAX_EPISODE_CAP_H = 4.0
_ALWAYS_ON_DUTY_THRESH = 0.60
_POWER_ACTIVE_FLOOR_MIN_W = 15.0
_POWER_ACTIVE_FLOOR_MAX_W = 50.0

DEFAULT_POWER_GAIN_TAU_S = 1200.0
DEFAULT_RADIANT_GAIN_TAU_S = 2700.0
TAU_RELEASE_MIN_S = 300.0
TAU_RELEASE_MAX_S = 14400.0
TAU_RELEASE_GRID_S: tuple[float, ...] = (
    300.0,
    600.0,
    900.0,
    1200.0,
    1800.0,
    2700.0,
    3600.0,
    5400.0,
    7200.0,
    10800.0,
    14400.0,
)
TAU_RELEASE_MIN_EVENTS = 4
TAU_RELEASE_MIN_IMPROVEMENT = 0.10
TAU_RELEASE_MIN_PEAK_W = 100.0


@dataclass
class GainPersistenceProfile:
    """Learned empirical persistence and diurnal activity profile for one heat gain."""

    gain_id: str
    entity_id: str
    active_threshold_w: float
    p_active_w: float
    n_eff: float
    days_observed: float
    duty_cycle: float
    survival_lags_h: list[float] = field(default_factory=lambda: list(SURVIVAL_LAGS_H))
    survival_probs: list[float] = field(default_factory=list)
    habitual_weekday_prob: list[float] = field(default_factory=lambda: [0.0] * 24)
    habitual_weekday_watts: list[float] = field(default_factory=lambda: [0.0] * 24)
    habitual_weekend_prob: list[float] = field(default_factory=lambda: [0.0] * 24)
    habitual_weekend_watts: list[float] = field(default_factory=lambda: [0.0] * 24)
    habitual_all_prob: list[float] = field(default_factory=lambda: [0.0] * 24)
    habitual_all_watts: list[float] = field(default_factory=lambda: [0.0] * 24)
    weekday_days: float = 0.0
    weekend_days: float = 0.0
    updated_ts: float = 0.0
    learned_tau_release_s: float | None = None
    tau_release_n_events: int = 0
    schema_version: int = GAIN_PROFILE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain_id": self.gain_id,
            "entity_id": self.entity_id,
            "active_threshold_w": round(self.active_threshold_w, 3),
            "p_active_w": round(self.p_active_w, 3),
            "n_eff": round(self.n_eff, 3),
            "days_observed": round(self.days_observed, 3),
            "duty_cycle": round(self.duty_cycle, 4),
            "survival_lags_h": [round(x, 3) for x in self.survival_lags_h],
            "survival_probs": [round(x, 4) for x in self.survival_probs],
            "habitual_weekday_prob": [round(x, 4) for x in self.habitual_weekday_prob],
            "habitual_weekday_watts": [round(x, 2) for x in self.habitual_weekday_watts],
            "habitual_weekend_prob": [round(x, 4) for x in self.habitual_weekend_prob],
            "habitual_weekend_watts": [round(x, 2) for x in self.habitual_weekend_watts],
            "habitual_all_prob": [round(x, 4) for x in self.habitual_all_prob],
            "habitual_all_watts": [round(x, 2) for x in self.habitual_all_watts],
            "weekday_days": round(self.weekday_days, 3),
            "weekend_days": round(self.weekend_days, 3),
            "updated_ts": float(self.updated_ts),
            "learned_tau_release_s": (
                round(self.learned_tau_release_s, 1)
                if self.learned_tau_release_s is not None
                else None
            ),
            "tau_release_n_events": int(self.tau_release_n_events),
            "schema_version": int(self.schema_version),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GainPersistenceProfile:
        def _vec24(key: str) -> list[float]:
            raw = data.get(key)
            if isinstance(raw, list) and len(raw) == 24:
                return [float(x) for x in raw]
            return [0.0] * 24

        lags = [float(x) for x in (data.get("survival_lags_h") or SURVIVAL_LAGS_H)]
        probs = [float(x) for x in (data.get("survival_probs") or [])]
        if len(probs) != len(lags):
            probs = []
        raw_tau = data.get("learned_tau_release_s")
        learned_tau: float | None = None
        if raw_tau is not None:
            try:
                tau_f = float(raw_tau)
                if math.isfinite(tau_f) and tau_f > 0.0:
                    learned_tau = clamp(tau_f, TAU_RELEASE_MIN_S, TAU_RELEASE_MAX_S)
            except (TypeError, ValueError):
                pass
        return cls(
            gain_id=str(data["gain_id"]),
            entity_id=str(data.get("entity_id", "")),
            active_threshold_w=float(data.get("active_threshold_w", 15.0)),
            p_active_w=float(data.get("p_active_w", 0.0)),
            n_eff=max(0.0, float(data.get("n_eff", 0.0))),
            days_observed=max(0.0, float(data.get("days_observed", 0.0))),
            duty_cycle=clamp(float(data.get("duty_cycle", 0.0)), 0.0, 1.0),
            survival_lags_h=lags,
            survival_probs=probs,
            habitual_weekday_prob=_vec24("habitual_weekday_prob"),
            habitual_weekday_watts=_vec24("habitual_weekday_watts"),
            habitual_weekend_prob=_vec24("habitual_weekend_prob"),
            habitual_weekend_watts=_vec24("habitual_weekend_watts"),
            habitual_all_prob=_vec24("habitual_all_prob"),
            habitual_all_watts=_vec24("habitual_all_watts"),
            weekday_days=max(0.0, float(data.get("weekday_days", 0.0))),
            weekend_days=max(0.0, float(data.get("weekend_days", 0.0))),
            updated_ts=float(data.get("updated_ts", 0.0)),
            learned_tau_release_s=learned_tau,
            tau_release_n_events=max(0, int(data.get("tau_release_n_events", 0))),
            schema_version=int(data.get("schema_version", 1)),
        )


def default_release_tau_s(gain: GainConfig) -> float:
    """Return default thermal release time constant (seconds) for an internal gain."""
    if gain.thermal_lag_min is not None:
        return max(0.0, float(gain.thermal_lag_min) * 60.0)
    if gain.is_radiant:
        return DEFAULT_RADIANT_GAIN_TAU_S
    if gain.gain_type == "power_sensor":
        return DEFAULT_POWER_GAIN_TAU_S
    return 0.0


def effective_release_tau_s(
    gain: GainConfig, profile: GainPersistenceProfile | None
) -> float:
    """Return effective thermal release time constant (seconds): manual > learned > default."""
    if gain.thermal_lag_min is not None:
        return max(0.0, float(gain.thermal_lag_min) * 60.0)
    if profile is not None and profile.learned_tau_release_s is not None:
        return clamp(
            float(profile.learned_tau_release_s), TAU_RELEASE_MIN_S, TAU_RELEASE_MAX_S
        )
    return default_release_tau_s(gain)


def _ema_series(
    raw_watts_series: list[float | None], tau_s: float, step_s: float
) -> list[float]:
    """Compute energy-conserving first-order thermal reservoir output series (W)."""
    if not raw_watts_series:
        return []
    alpha = 1.0 - math.exp(-max(1.0, step_s) / tau_s) if tau_s >= 60.0 else 1.0
    out: list[float] = []
    state: float | None = None
    for val in raw_watts_series:
        p = max(0.0, float(val)) if (val is not None and math.isfinite(val)) else 0.0
        if state is None:
            state = p
        else:
            state = state + alpha * (p - state)
        out.append(state)
    return out


def learn_gain_release_tau_s(
    gain: GainConfig,
    timestamps_utc: list[float],
    raw_watts_series: list[float | None],
    zone_dbias_series: list[float | None],
    *,
    other_zone_watts_series: list[float] | None = None,
    step_s: float = 300.0,
    active_threshold_w: float = 15.0,
    share: float = 1.0,
    prev_tau_s: float | None = None,
) -> tuple[float | None, int]:
    """Learn per-source thermal release lag (seconds) from isolated d_bias residuals."""
    n = min(len(timestamps_utc), len(raw_watts_series), len(zone_dbias_series))
    if n < 16 or share <= 1e-6:
        return prev_tau_s, 0

    tau_ref = (
        float(prev_tau_s)
        if (prev_tau_s is not None and math.isfinite(prev_tau_s) and prev_tau_s > 0.0)
        else default_release_tau_s(gain)
    )
    pre_bins = max(4, int(round(1800.0 / step_s)))
    post_bins = max(6, int(round(10800.0 / step_s)))
    bridge_bins = max(1, int(round(900.0 / step_s)))

    raw_clean = [
        max(0.0, float(v)) if (v is not None and math.isfinite(v)) else 0.0
        for v in raw_watts_series[:n]
    ]
    active = [w >= active_threshold_w for w in raw_clean]
    # Bridge short gaps (<= 15 min) within an active appliance episode
    bridged = active[:]
    idx = 0
    while idx < n:
        if bridged[idx]:
            idx += 1
            continue
        if idx > 0 and bridged[idx - 1]:
            end_gap = idx
            while end_gap < n and not bridged[end_gap] and (end_gap - idx) <= bridge_bins:
                end_gap += 1
            if end_gap < n and bridged[end_gap] and (end_gap - idx) <= bridge_bins:
                for k in range(idx, end_gap):
                    bridged[k] = True
                idx = end_gap
                continue
        idx += 1

    # Extract raw (start, end) spans
    spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if bridged[i]:
            s = i
            while i < n and bridged[i]:
                i += 1
            spans.append((s, i))
        else:
            i += 1

    events: list[tuple[int, int, float]] = []
    for s_idx, (t_start, t_end) in enumerate(spans):
        if t_start < pre_bins:
            continue
        if any(active[k] for k in range(t_start - pre_bins, t_start)):
            continue
        peak_w = max(raw_clean[t_start:t_end], default=0.0) * share
        if peak_w < TAU_RELEASE_MIN_PEAK_W:
            continue
        next_start = spans[s_idx + 1][0] if (s_idx + 1) < len(spans) else n
        eval_end = min(n, t_end + post_bins, next_start)
        if eval_end <= t_start:
            continue
        if other_zone_watts_series is not None:
            if any(
                other_zone_watts_series[k] > 50.0
                for k in range(t_start, min(eval_end, len(other_zone_watts_series)))
            ):
                continue
        pre_db = [
            float(zone_dbias_series[k])
            for k in range(t_start - pre_bins, t_start)
            if zone_dbias_series[k] is not None and math.isfinite(zone_dbias_series[k])
        ]
        if len(pre_db) < 3:
            continue
        eval_valid = sum(
            1
            for k in range(t_start, eval_end)
            if zone_dbias_series[k] is not None and math.isfinite(zone_dbias_series[k])
        )
        if eval_valid < 4:
            continue
        base_db = statistics.median(pre_db)
        events.append((t_start, eval_end, base_db))

    if len(events) < TAU_RELEASE_MIN_EVENTS:
        return prev_tau_s, len(events)

    ref_ema = _ema_series(raw_watts_series[:n], tau_ref, step_s)
    sse_ref = 0.0
    for t_start, eval_end, base_db in events:
        for k in range(t_start, eval_end):
            db = zone_dbias_series[k]
            if db is None or not math.isfinite(db):
                continue
            diff = float(db) - base_db
            sse_ref += diff * diff

    if sse_ref <= 1e-6:
        return prev_tau_s, len(events)

    best_tau = tau_ref
    best_sse = sse_ref
    for cand_tau in TAU_RELEASE_GRID_S:
        cand_ema = _ema_series(raw_watts_series[:n], cand_tau, step_s)
        sse = 0.0
        for t_start, eval_end, base_db in events:
            for k in range(t_start, eval_end):
                db = zone_dbias_series[k]
                if db is None or not math.isfinite(db):
                    continue
                err = (float(db) - base_db) - share * (cand_ema[k] - ref_ema[k])
                sse += err * err
        if sse < best_sse:
            best_sse = sse
            best_tau = cand_tau

    if best_sse > (1.0 - TAU_RELEASE_MIN_IMPROVEMENT) * sse_ref:
        return prev_tau_s, len(events)

    anchor = (
        clamp(tau_ref, TAU_RELEASE_MIN_S, TAU_RELEASE_MAX_S)
        if tau_ref >= TAU_RELEASE_MIN_S
        else DEFAULT_POWER_GAIN_TAU_S
    )
    w = min(0.5, len(events) / (len(events) + 6.0))
    new_tau = clamp(
        math.exp((1.0 - w) * math.log(anchor) + w * math.log(best_tau)),
        TAU_RELEASE_MIN_S,
        TAU_RELEASE_MAX_S,
    )
    return round(new_tau, 1), len(events)


def power_prior_tau_h(p_rep_w: float) -> float:
    """Power-law fallback persistence time constant (hours)."""
    if p_rep_w <= 1e-6 or not math.isfinite(p_rep_w):
        return 2.0
    raw = PRIOR_TAU_MAX_H * ((p_rep_w / PRIOR_P_REF_W) ** (-PRIOR_ALPHA))
    return clamp(raw, PRIOR_TAU_MIN_H, PRIOR_TAU_MAX_H)


def _interpolate_series(xs: list[float], ys: list[float], x: float) -> float:
    if not xs or not ys or len(xs) != len(ys):
        return 0.0
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            span = xs[i + 1] - xs[i]
            if span <= 1e-9:
                return ys[i]
            frac = (x - xs[i]) / span
            return ys[i] + frac * (ys[i + 1] - ys[i])
    return ys[-1]


def _fill_empirical_survival_grid(
    step_h: float,
    raw_survival_by_lag: dict[float, float],
) -> list[float]:
    """Map measured survival onto SURVIVAL_LAGS_H, filling 0.5h intermediates if step_h > 0.5."""
    lags = list(SURVIVAL_LAGS_H)
    values: list[float | None] = [None] * len(lags)
    for idx, lag in enumerate(lags):
        for m_lag, val in raw_survival_by_lag.items():
            if abs(m_lag - lag) < 1e-6:
                values[idx] = val
                break

    if step_h > 0.5 + 1e-6:
        for idx, lag in enumerate(lags):
            if values[idx] is not None:
                continue
            if idx == 0 and idx + 1 < len(lags) and values[idx + 1] is not None:
                values[idx] = math.sqrt(clamp(values[idx + 1] or 0.0, 0.0, 1.0))
            elif idx > 0 and idx + 1 < len(lags):
                left = values[idx - 1]
                right = values[idx + 1]
                if left is not None and right is not None:
                    values[idx] = math.sqrt(max(0.0, left * right))

    filled: list[float] = []
    last_val = 1.0
    for val in values:
        v = last_val if val is None else val
        v = clamp(v, 0.0, SURVIVAL_CAP_MAX)
        v = min(v, last_val)
        filled.append(v)
        last_val = v
    return filled


def learn_gain_persistence_profile(
    gain: GainConfig,
    timestamps_utc: list[float],
    watts_series: list[float | None],
    step_h: float = 0.5,
    local_tz: tzinfo = timezone.utc,
    updated_ts: float = 0.0,
) -> GainPersistenceProfile:
    """Learn empirical survival and diurnal habitual profile from uniformly spaced samples."""
    n = min(len(timestamps_utc), len(watts_series))
    ts_list = timestamps_utc[:n]
    vals = watts_series[:n]
    step_h_eff = max(0.25, float(step_h))

    valid_vals = [
        float(v) for v in vals if v is not None and math.isfinite(float(v))
    ]
    valid_count = len(valid_vals)
    days_observed = valid_count * step_h_eff / 24.0

    if gain.gain_type == "state_step":
        nominal_w = max(0.0, float(gain.fixed_watts) * float(gain.efficiency))
        w_on = 0.5 * max(1.0, nominal_w)
    else:
        pos_vals = sorted(v for v in valid_vals if v > 0.0)
        if pos_vals:
            p95_idx = int(0.95 * (len(pos_vals) - 1))
            p95 = pos_vals[p95_idx]
        else:
            p95 = 0.0
        w_on = min(
            _POWER_ACTIVE_FLOOR_MAX_W,
            max(_POWER_ACTIVE_FLOOR_MIN_W, 0.10 * p95),
        )

    active: list[bool] = [
        (v is not None and math.isfinite(float(v)) and float(v) >= w_on)
        for v in vals
    ]
    active_vals = [float(v) for v, is_act in zip(vals, active) if is_act and v is not None]

    if active_vals:
        p_active_w = float(statistics.median(active_vals))
    elif gain.gain_type == "state_step":
        p_active_w = max(0.0, float(gain.fixed_watts) * float(gain.efficiency))
    else:
        p_active_w = 0.0

    duty = (len(active_vals) / valid_count) if valid_count > 0 else 0.0

    # Group contiguous active bins into episodes and cap individual episode weight
    ep_spans: list[tuple[int, int]] = []
    idx = 0
    while idx < n:
        if active[idx]:
            end = idx
            while end < n and active[end]:
                end += 1
            ep_spans.append((idx, end))
            idx = end
        else:
            idx += 1

    max_ep_bins = _MAX_EPISODE_CAP_H / step_h_eff
    bin_weights = [0.0] * n
    for ep_start, ep_end in ep_spans:
        ep_len = ep_end - ep_start
        w_each = (
            1.0
            if duty > _ALWAYS_ON_DUTY_THRESH
            else min(1.0, max_ep_bins / max(1, ep_len))
        )
        for j in range(ep_start, ep_end):
            bin_weights[j] = w_each

    # Distinct local dates for active days and weekday/weekend coverage
    act_dates = set()
    wkday_dates = set()
    wkend_dates = set()
    wk_act_sum = [0.0] * 24
    wk_w_sum = [0.0] * 24
    wk_cnt = [0] * 24
    we_act_sum = [0.0] * 24
    we_w_sum = [0.0] * 24
    we_cnt = [0] * 24
    all_act_sum = [0.0] * 24
    all_w_sum = [0.0] * 24
    all_cnt = [0] * 24

    for ts_val, raw_v, is_act in zip(ts_list, vals, active):
        if raw_v is None or not math.isfinite(float(raw_v)):
            continue
        v_clean = max(0.0, float(raw_v))
        dt_loc = datetime.fromtimestamp(ts_val, tz=timezone.utc).astimezone(local_tz)
        d_loc = dt_loc.date()
        hr = dt_loc.hour
        is_weekend = dt_loc.weekday() >= 5
        if is_weekend:
            wkend_dates.add(d_loc)
            we_cnt[hr] += 1
            if is_act:
                we_act_sum[hr] += 1.0
            we_w_sum[hr] += v_clean
        else:
            wkday_dates.add(d_loc)
            wk_cnt[hr] += 1
            if is_act:
                wk_act_sum[hr] += 1.0
            wk_w_sum[hr] += v_clean

        all_cnt[hr] += 1
        if is_act:
            act_dates.add(d_loc)
            all_act_sum[hr] += 1.0
        all_w_sum[hr] += v_clean

    act_days = len(act_dates)
    if len(ep_spans) > 1:
        n_eff = float(min(len(ep_spans), act_days))
    else:
        n_eff = float(act_days)

    raw_survival: dict[float, float] = {}
    if n_eff > 0.0:
        for lag_h in SURVIVAL_LAGS_H:
            ratio = lag_h / step_h_eff
            k_steps = int(round(ratio))
            if k_steps < 1 or abs(ratio - k_steps) > 1e-6 or k_steps >= n:
                continue
            num = 0.0
            den = 0.0
            for i in range(n - k_steps):
                if not active[i]:
                    continue
                window = vals[i + 1 : i + k_steps + 1]
                if any(x is None or not math.isfinite(float(x)) for x in window):
                    continue
                w_i = bin_weights[i]
                den += w_i
                if all(active[i + 1 : i + k_steps + 1]):
                    num += w_i
            if den > 1e-9:
                raw_survival[lag_h] = num / den

    survival_probs = (
        _fill_empirical_survival_grid(step_h_eff, raw_survival)
        if raw_survival
        else []
    )

    wk_prob = [wk_act_sum[h] / wk_cnt[h] if wk_cnt[h] > 0 else 0.0 for h in range(24)]
    wk_watts = [wk_w_sum[h] / wk_cnt[h] if wk_cnt[h] > 0 else 0.0 for h in range(24)]
    we_prob = [we_act_sum[h] / we_cnt[h] if we_cnt[h] > 0 else 0.0 for h in range(24)]
    we_watts = [we_w_sum[h] / we_cnt[h] if we_cnt[h] > 0 else 0.0 for h in range(24)]
    all_prob = [all_act_sum[h] / all_cnt[h] if all_cnt[h] > 0 else 0.0 for h in range(24)]
    all_watts = [all_w_sum[h] / all_cnt[h] if all_cnt[h] > 0 else 0.0 for h in range(24)]

    return GainPersistenceProfile(
        gain_id=gain.id,
        entity_id=gain.entity_id,
        active_threshold_w=w_on,
        p_active_w=p_active_w,
        n_eff=n_eff,
        days_observed=days_observed,
        duty_cycle=duty,
        survival_lags_h=list(SURVIVAL_LAGS_H),
        survival_probs=survival_probs,
        habitual_weekday_prob=wk_prob,
        habitual_weekday_watts=wk_watts,
        habitual_weekend_prob=we_prob,
        habitual_weekend_watts=we_watts,
        habitual_all_prob=all_prob,
        habitual_all_watts=all_watts,
        weekday_days=float(len(wkday_dates)),
        weekend_days=float(len(wkend_dates)),
        updated_ts=float(updated_ts),
    )


def blended_survival(
    profile: GainPersistenceProfile | None,
    lag_h: float,
    fallback_power_w: float,
) -> float:
    """Blend empirical survival curve with power-law prior using Bayesian shrinkage."""
    lag = max(0.0, float(lag_h))
    if lag <= 1e-9:
        return 1.0
    p_rep = (
        profile.p_active_w
        if (profile is not None and profile.p_active_w > 1e-6)
        else fallback_power_w
    )
    tau_prior = power_prior_tau_h(p_rep)
    s_prior = math.exp(-lag / tau_prior)

    if (
        profile is not None
        and profile.n_eff > 0.0
        and profile.survival_probs
        and len(profile.survival_probs) == len(profile.survival_lags_h)
    ):
        s_emp = _interpolate_series(profile.survival_lags_h, profile.survival_probs, lag)
        blended = (
            profile.n_eff * s_emp + PRIOR_WEIGHT_M0 * s_prior
        ) / (profile.n_eff + PRIOR_WEIGHT_M0)
        return clamp(blended, 0.0, SURVIVAL_CAP_MAX)
    return clamp(s_prior, 0.0, SURVIVAL_CAP_MAX)


def effective_tau_h(
    profile: GainPersistenceProfile | None,
    fallback_power_w: float,
) -> float:
    """Return equivalent 2h-matched exponential decay time constant (hours) for diagnostics."""
    s_2h = blended_survival(profile, 2.0, fallback_power_w)
    s_clamped = clamp(s_2h, 1e-4, 0.99)
    return -2.0 / math.log(s_clamped)


def habitual_expected_watts(
    profile: GainPersistenceProfile | None,
    local_dt: datetime,
    lag_h: float,
    currently_active: bool,
) -> float:
    """Return conservative expected habitual gain (W) at future local time."""
    if profile is None or profile.days_observed < HABITUAL_MIN_DAYS:
        return 0.0
    hr = local_dt.hour % 24
    is_weekend = local_dt.weekday() >= 5
    if is_weekend:
        bucket_prob = profile.habitual_weekend_prob[hr]
        bucket_watts = profile.habitual_weekend_watts[hr]
        bucket_days = profile.weekend_days
    else:
        bucket_prob = profile.habitual_weekday_prob[hr]
        bucket_watts = profile.habitual_weekday_watts[hr]
        bucket_days = profile.weekday_days

    w_day = min(1.0, max(0.0, bucket_days) / 4.0)
    prob = w_day * bucket_prob + (1.0 - w_day) * profile.habitual_all_prob[hr]
    mean_w = w_day * bucket_watts + (1.0 - w_day) * profile.habitual_all_watts[hr]

    conf = clamp(
        (prob - HABITUAL_PROB_LOW) / (HABITUAL_PROB_HIGH - HABITUAL_PROB_LOW),
        0.0,
        1.0,
    )
    if conf <= 1e-6 or mean_w <= 1e-6:
        return 0.0

    w_hab = mean_w * conf * HABITUAL_CONSERVATIVE_SCALE
    if not currently_active:
        w_hab *= 1.0 - math.exp(-max(0.0, float(lag_h)) / HABITUAL_OFF_RAMP_TAU_H)
    return max(0.0, w_hab)


def forecast_gain_watts(
    gain: GainConfig,
    live_watts: float,
    profile: GainPersistenceProfile | None,
    lag_h: float,
    step_local_dt: datetime,
) -> float:
    """Forecast future heat gain (W) at lag_h for one GainConfig source."""
    live_w = max(0.0, float(live_watts))
    p_fallback = (
        max(0.0, float(gain.fixed_watts) * float(gain.efficiency))
        if gain.gain_type == "state_step"
        else live_w
    )
    w_on = (
        profile.active_threshold_w
        if (profile is not None and profile.active_threshold_w > 1e-6)
        else _POWER_ACTIVE_FLOOR_MIN_W
    )
    currently_active = (
        live_w >= 0.5 * w_on if gain.gain_type == "power_sensor" else live_w > 1e-6
    )

    if live_w <= 1e-6:
        w_live = 0.0
    else:
        surv = blended_survival(profile, lag_h, p_fallback)
        p_act = (
            profile.p_active_w
            if (profile is not None and profile.p_active_w > 1e-6)
            else p_fallback
        )
        if gain.gain_type == "power_sensor" and p_act > 1e-6 and live_w > p_act:
            excess = live_w - p_act
            w_live = surv * (
                p_act + excess * math.exp(-max(0.0, float(lag_h)) / EXCESS_RELAX_TAU_H)
            )
        else:
            w_live = live_w * surv
        tau_rel_h = effective_release_tau_s(gain, profile) / 3600.0
        if tau_rel_h > 1e-3:
            w_tail = live_w * math.exp(-max(0.0, float(lag_h)) / tau_rel_h)
            w_live = max(w_live, w_tail)

    w_hab = (
        habitual_expected_watts(profile, step_local_dt, lag_h, currently_active)
        if gain.predict_habitual
        else 0.0
    )
    return max(w_live, w_hab)
