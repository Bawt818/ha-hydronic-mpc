"""Pure-Python Bounded Hysteresis active probing state machine for zone SysID."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Literal, Sequence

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


@dataclass(frozen=True)
class GuidedProbeState:
    """Persisted state for a multi-zone Guided Subset SysID probe."""

    zone_ids: tuple[str, ...]
    subsets: tuple[tuple[str, ...], ...]
    started_ts: float
    slot_started_ts: float
    expires_ts: float
    subset_index: int = 0
    slot_hours: float = 2.0
    comfort_band_c: float = 0.5
    piggyback_only: bool = True
    overnight_only: bool = False
    slots_completed: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize guided probe state to JSON-compatible dict."""
        return {
            "zone_ids": list(self.zone_ids),
            "subsets": [list(s) for s in self.subsets],
            "started_ts": self.started_ts,
            "slot_started_ts": self.slot_started_ts,
            "expires_ts": self.expires_ts,
            "subset_index": self.subset_index,
            "slot_hours": self.slot_hours,
            "comfort_band_c": self.comfort_band_c,
            "piggyback_only": self.piggyback_only,
            "overnight_only": self.overnight_only,
            "slots_completed": self.slots_completed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuidedProbeState:
        """Deserialize guided probe state from a persisted dict."""
        zone_ids = tuple(str(z) for z in data.get("zone_ids", ()))
        raw_subsets = data.get("subsets", ())
        subsets = tuple(tuple(str(z) for z in s) for s in raw_subsets)
        if not zone_ids or not subsets:
            raise ValueError("GuidedProbeState requires non-empty zone_ids and subsets.")
        idx = int(data.get("subset_index", 0)) % len(subsets)
        return cls(
            zone_ids=zone_ids,
            subsets=subsets,
            started_ts=float(data["started_ts"]),
            slot_started_ts=float(data["slot_started_ts"]),
            expires_ts=float(data["expires_ts"]),
            subset_index=idx,
            slot_hours=max(0.5, float(data.get("slot_hours", 2.0))),
            comfort_band_c=max(0.15, float(data.get("comfort_band_c", 0.5))),
            piggyback_only=bool(data.get("piggyback_only", True)),
            overnight_only=bool(data.get("overnight_only", False)),
            slots_completed=max(0, int(data.get("slots_completed", 0))),
        )


def _indicator_rank(subsets: Sequence[tuple[str, ...]], zids: tuple[str, ...]) -> int:
    """Compute column rank of the binary subset indicator matrix over GF(R)."""
    n = len(zids)
    idx_map = {z: i for i, z in enumerate(zids)}
    rows: list[list[float]] = []
    for sub in subsets:
        row = [0.0] * n
        for z in sub:
            row[idx_map[z]] = 1.0
        rows.append(row)
    rank = 0
    for col in range(n):
        piv = None
        for r in range(rank, len(rows)):
            if abs(rows[r][col]) > 1e-9:
                piv = r
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv_p = 1.0 / rows[rank][col]
        for c in range(col, n):
            rows[rank][c] *= inv_p
        for r in range(len(rows)):
            if r != rank and abs(rows[r][col]) > 1e-9:
                factor = rows[r][col]
                for c in range(col, n):
                    rows[r][c] -= factor * rows[rank][c]
        rank += 1
    return rank


def build_probe_subsets(
    zone_ids: Sequence[str],
    zone_weights: dict[str, float],
    *,
    always_on_weight: float = 0.0,
    min_flow_weight: float = 0.0,
) -> tuple[tuple[str, ...], ...]:
    """Generate linearly independent valve subsets where every subset meets min_flow_weight."""
    zids = tuple(dict.fromkeys(str(z) for z in zone_ids if z))
    n = len(zids)
    if n == 0:
        raise ValueError("zone_ids must be non-empty.")
    if n == 1:
        return ((zids[0],), ())

    idx_map = {z: i for i, z in enumerate(zids)}
    ao_w = max(0.0, float(always_on_weight))
    req_w = max(0.0, float(min_flow_weight))

    def _sub_w(sub: Sequence[str]) -> float:
        return ao_w + sum(max(0.1, float(zone_weights.get(z, 1.0))) for z in sub)

    def _canon(sub: Sequence[str]) -> tuple[str, ...]:
        return tuple(sorted(dict.fromkeys(sub), key=lambda z: idx_map[z]))

    if req_w > 0.0:
        if ao_w >= req_w:
            k = 1
        else:
            k = n
            for cand_k in range(1, n + 1):
                if all(
                    _sub_w([zids[(i + off) % n] for off in range(cand_k)]) >= req_w
                    for i in range(n)
                ):
                    k = cand_k
                    break
    elif ao_w > 0.0:
        k = 1
    else:
        k = min(2, n)

    subsets: list[tuple[str, ...]] = []
    seen: set[frozenset[str]] = set()

    def _try_add(raw: Sequence[str]) -> None:
        sub = _canon(raw)
        if not sub:
            return
        key = frozenset(sub)
        if key in seen:
            return
        if req_w > 0.0 and _sub_w(sub) < req_w:
            return
        seen.add(key)
        subsets.append(sub)

    for i in range(n):
        _try_add([zids[(i + off) % n] for off in range(k)])

    if 1 < k < n and _indicator_rank(subsets, zids) < n:
        for shift in range(1, n - k + 1):
            for i in range(n):
                cand = [zids[(i + off) % n] for off in range(k - 1)]
                cand.append(zids[(i + k - 1 + shift) % n])
                if len(set(cand)) == k:
                    _try_add(cand)
            if _indicator_rank(subsets, zids) >= n:
                break

    if not subsets:
        subsets.append(zids)
    return tuple(subsets)


def create_guided_probe(
    zone_ids: Sequence[str],
    zone_weights: dict[str, float],
    now_ts: float,
    *,
    always_on_weight: float = 0.0,
    min_flow_weight: float = 0.0,
    duration_hours: float = 168.0,
    slot_hours: float = 2.0,
    comfort_band_c: float = 0.5,
    piggyback_only: bool = True,
    overnight_only: bool = False,
) -> GuidedProbeState:
    """Create and validate a new multi-zone Guided Subset probe."""
    if duration_hours <= 0.0:
        raise ValueError("duration_hours must be positive.")
    if slot_hours < 0.5:
        raise ValueError("slot_hours must be at least 0.5.")
    if comfort_band_c < 0.15:
        raise ValueError("comfort_band_c must be at least 0.15.")
    zids = tuple(dict.fromkeys(str(z) for z in zone_ids if z))
    subsets = build_probe_subsets(
        zids,
        zone_weights,
        always_on_weight=always_on_weight,
        min_flow_weight=min_flow_weight,
    )
    return GuidedProbeState(
        zone_ids=zids,
        subsets=subsets,
        started_ts=float(now_ts),
        slot_started_ts=float(now_ts),
        expires_ts=float(now_ts) + float(duration_hours) * 3600.0,
        subset_index=0,
        slot_hours=float(slot_hours),
        comfort_band_c=float(comfort_band_c),
        piggyback_only=bool(piggyback_only),
        overnight_only=bool(overnight_only),
        slots_completed=0,
    )


def step_guided_probe(
    state: GuidedProbeState,
    now_ts: float,
    zone_temps: dict[str, float | None],
    zone_targets: dict[str, float],
    *,
    dt_s: float = 0.0,
    piggyback_heating_active: bool = True,
    is_night: bool = True,
) -> tuple[GuidedProbeState | None, dict[str, ZoneProbeAction]]:
    """Advance multi-zone guided probe by one tick and emit comfort-bounded ZoneProbeActions."""
    if now_ts >= state.expires_ts:
        return None, {}

    slot_started_ts = state.slot_started_ts
    subset_index = state.subset_index % len(state.subsets)
    slots_completed = state.slots_completed

    if state.overnight_only and not is_night:
        paused_state = GuidedProbeState(
            zone_ids=state.zone_ids,
            subsets=state.subsets,
            started_ts=state.started_ts,
            slot_started_ts=min(float(now_ts), slot_started_ts + max(0.0, float(dt_s))),
            expires_ts=state.expires_ts,
            subset_index=subset_index,
            slot_hours=state.slot_hours,
            comfort_band_c=state.comfort_band_c,
            piggyback_only=state.piggyback_only,
            overnight_only=state.overnight_only,
            slots_completed=slots_completed,
        )
        return paused_state, {}

    if state.piggyback_only and not piggyback_heating_active:
        paused_state = GuidedProbeState(
            zone_ids=state.zone_ids,
            subsets=state.subsets,
            started_ts=state.started_ts,
            slot_started_ts=min(float(now_ts), slot_started_ts + max(0.0, float(dt_s))),
            expires_ts=state.expires_ts,
            subset_index=subset_index,
            slot_hours=state.slot_hours,
            comfort_band_c=state.comfort_band_c,
            piggyback_only=state.piggyback_only,
            overnight_only=state.overnight_only,
            slots_completed=slots_completed,
        )
        return paused_state, {}

    if (now_ts - slot_started_ts) >= state.slot_hours * 3600.0:
        subset_index = (subset_index + 1) % len(state.subsets)
        slots_completed += 1
        slot_started_ts = float(now_ts)

    next_state = GuidedProbeState(
        zone_ids=state.zone_ids,
        subsets=state.subsets,
        started_ts=state.started_ts,
        slot_started_ts=slot_started_ts,
        expires_ts=state.expires_ts,
        subset_index=subset_index,
        slot_hours=state.slot_hours,
        comfort_band_c=state.comfort_band_c,
        piggyback_only=state.piggyback_only,
        overnight_only=state.overnight_only,
        slots_completed=slots_completed,
    )

    active_set = set(state.subsets[subset_index])
    actions: dict[str, ZoneProbeAction] = {}
    for zid in state.zone_ids:
        t_air = zone_temps.get(zid)
        target = float(zone_targets.get(zid, 21.0))
        if t_air is None or not math.isfinite(t_air):
            actions[zid] = ZoneProbeAction(
                zone_id=zid,
                phase="cool",
                force_valve=False,
                piggyback_only=False,
                exclude_from_safe_flow_padding=True,
            )
            continue
        if zid in active_set:
            if t_air < target + state.comfort_band_c:
                # Piggyback gating (if enabled) was already satisfied above; emit direct force_valve
                # so all-zone guided probing never deadlocks waiting on unprobed zones.
                actions[zid] = ZoneProbeAction(
                    zone_id=zid,
                    phase="heat",
                    force_valve=True,
                    piggyback_only=False,
                    exclude_from_safe_flow_padding=False,
                )
        else:
            if t_air > target - state.comfort_band_c:
                actions[zid] = ZoneProbeAction(
                    zone_id=zid,
                    phase="cool",
                    force_valve=False,
                    piggyback_only=False,
                    exclude_from_safe_flow_padding=True,
                )
    return next_state, actions
