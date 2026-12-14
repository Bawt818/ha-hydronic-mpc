"""Pure-Python Bounded Hysteresis active probing state machine for zone SysID."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

ProbePhase = Literal["heat", "cool"]


@dataclass(frozen=True)
class ZoneProbeState:
    """Persisted state for an active single-zone system-identification probe."""

    zone_id: str
    phase: ProbePhase
    started_ts: float
    phase_started_ts: float
    expires_ts: float
    min_temp: float = 18.5
    max_temp: float = 21.5
    max_heat_hours: float = 6.0
    max_cool_hours: float = 10.0
    piggyback_only: bool = False
    cycles_completed: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize probe state to JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZoneProbeState:
        """Deserialize probe state from a persisted dict."""
        phase_raw = str(data.get("phase", "heat"))
        phase: ProbePhase = "cool" if phase_raw == "cool" else "heat"
        return cls(
            zone_id=str(data["zone_id"]),
            phase=phase,
            started_ts=float(data["started_ts"]),
            phase_started_ts=float(data["phase_started_ts"]),
            expires_ts=float(data["expires_ts"]),
            min_temp=float(data.get("min_temp", 18.5)),
            max_temp=float(data.get("max_temp", 21.5)),
            max_heat_hours=max(0.25, float(data.get("max_heat_hours", 6.0))),
            max_cool_hours=max(0.25, float(data.get("max_cool_hours", 10.0))),
            piggyback_only=bool(data.get("piggyback_only", False)),
            cycles_completed=max(0, int(data.get("cycles_completed", 0))),
        )


@dataclass(frozen=True)
class ZoneProbeAction:
    """Per-tick MPC override directive emitted by an active zone probe."""

    zone_id: str
    phase: ProbePhase
    force_valve: bool
    piggyback_only: bool
    exclude_from_safe_flow_padding: bool


def create_zone_probe(
    zone_id: str,
    now_ts: float,
    t_air: float | None,
    *,
    duration_hours: float = 72.0,
    min_temp: float = 18.5,
    max_temp: float = 21.5,
    max_heat_hours: float = 6.0,
    max_cool_hours: float = 10.0,
    piggyback_only: bool = False,
) -> ZoneProbeState:
    """Create and validate a new Bounded Hysteresis probe for a zone."""
    if min_temp >= max_temp:
        raise ValueError("min_temp must be strictly less than max_temp.")
    if duration_hours <= 0.0:
        raise ValueError("duration_hours must be positive.")
    if max_heat_hours <= 0.0 or max_cool_hours <= 0.0:
        raise ValueError("max_heat_hours and max_cool_hours must be positive.")

    initial_phase: ProbePhase = (
        "cool" if (t_air is not None and math.isfinite(t_air) and t_air >= max_temp) else "heat"
    )
    return ZoneProbeState(
        zone_id=zone_id,
        phase=initial_phase,
        started_ts=float(now_ts),
        phase_started_ts=float(now_ts),
        expires_ts=float(now_ts) + float(duration_hours) * 3600.0,
        min_temp=float(min_temp),
        max_temp=float(max_temp),
        max_heat_hours=float(max_heat_hours),
        max_cool_hours=float(max_cool_hours),
        piggyback_only=bool(piggyback_only),
        cycles_completed=0,
    )


def step_zone_probe(
    state: ZoneProbeState,
    now_ts: float,
    t_air: float | None,
    *,
    dt_s: float = 0.0,
    piggyback_heating_active: bool = True,
) -> tuple[ZoneProbeState | None, ZoneProbeAction | None]:
    """Advance probe state by one tick and return (next_state, action) or (None, None) on expiry."""
    if now_ts >= state.expires_ts:
        return None, None

    if t_air is None or not math.isfinite(t_air):
        # Sensor unavailable: hold valve safely closed without advancing phase timers
        return state, ZoneProbeAction(
            zone_id=state.zone_id,
            phase=state.phase,
            force_valve=False,
            piggyback_only=state.piggyback_only,
            exclude_from_safe_flow_padding=True,
        )

    phase = state.phase
    phase_started_ts = state.phase_started_ts
    cycles_completed = state.cycles_completed
    elapsed_s = max(0.0, now_ts - state.phase_started_ts)

    if phase == "heat":
        if state.piggyback_only and not piggyback_heating_active:
            if t_air >= state.max_temp:
                phase = "cool"
                phase_started_ts = float(now_ts)
            else:
                # Pause max_heat_hours timer while waiting for another room to demand heat
                phase_started_ts = min(
                    float(now_ts), state.phase_started_ts + max(0.0, float(dt_s))
                )
        elif t_air >= state.max_temp or elapsed_s >= state.max_heat_hours * 3600.0:
            phase = "cool"
            phase_started_ts = float(now_ts)
    else:
        if t_air <= state.min_temp or elapsed_s >= state.max_cool_hours * 3600.0:
            phase = "heat"
            phase_started_ts = float(now_ts)
            cycles_completed += 1

    next_state = ZoneProbeState(
        zone_id=state.zone_id,
        phase=phase,
        started_ts=state.started_ts,
        phase_started_ts=phase_started_ts,
        expires_ts=state.expires_ts,
        min_temp=state.min_temp,
        max_temp=state.max_temp,
        max_heat_hours=state.max_heat_hours,
        max_cool_hours=state.max_cool_hours,
        piggyback_only=state.piggyback_only,
        cycles_completed=cycles_completed,
    )
    action = ZoneProbeAction(
        zone_id=next_state.zone_id,
        phase=phase,
        force_valve=(phase == "heat"),
        piggyback_only=next_state.piggyback_only,
        exclude_from_safe_flow_padding=(phase == "cool"),
    )
    return next_state, action
