"""Pure-Python anti-seize valve exercise logic for idle/summer periods."""
from __future__ import annotations

from .models import ControlDecision, SystemConfig, TelemetrySnapshot


def apply_valve_exercise(
    config: SystemConfig,
    decision: ControlDecision,
    telemetry: TelemetrySnapshot,
    current_valves: dict[str, bool],
    last_valve_open_ts: dict[str, float],
    exercise_started_ts: dict[str, float],
    now_ts: float,
    *,
    shadow_mode: bool = False,
) -> tuple[list[str], bool]:
    """Mutate ``decision`` to run periodic anti-seize valve exercise pulses.

    Tracks the last timestamp each controlled zone valve was naturally open in
    ``last_valve_open_ts`` (mutated in place) and active exercise pulse start
    times in ``exercise_started_ts`` (mutated in place).

    Safety invariants:
    - Never opens valves during active cooling (``telemetry.cooling_active``,
      ``hp_status == "cooling"``, cooling compressor running, or any zone
      actively recommended open in cooling season).
    - Never opens valves during defrost or shadow mode.
    - Immediately aborts any in-progress exercise pulse if a safety guard engages.
    - Initializes missing zone timestamps to ``now_ts`` so fresh installs and
      upgrades do not immediately open every valve.

    Returns ``(exercising_zone_ids, exercise_state_changed)``.
    ``exercise_state_changed`` is True only when a pulse starts or finishes
    (routine ``last_valve_open_ts`` updates persist on the coordinator's
    regular periodic save cadence to avoid unnecessary disk writes every tick).
    """
    for z in config.zones:
        if z.id not in last_valve_open_ts:
            last_valve_open_ts[z.id] = now_ts
        elif current_valves.get(z.id, False) and z.id not in exercise_started_ts:
            last_valve_open_ts[z.id] = now_ts

    is_actively_cooling = (
        bool(telemetry.cooling_active)
        or telemetry.hp_status.lower() == "cooling"
        or (decision.season_mode == "cooling" and bool(telemetry.compressor_on))
        or (
            decision.season_mode == "cooling"
            and any(decision.recommended_valves.values())
        )
    )

    tuning = config.tuning
    if (
        not tuning.valve_exercise_enabled
        or shadow_mode
        or is_actively_cooling
        or telemetry.hp_defrost_on
    ):
        exercise_started_ts.clear()
        return ([], False)

    interval_s = float(tuning.valve_exercise_interval_days) * 86400.0
    duration_s = float(tuning.valve_exercise_duration_minutes) * 60.0
    # 15s tolerance so a 5-min coordinator tick completes a 5-min pulse cleanly.
    complete_after_s = max(0.0, duration_s - 15.0)

    exercising_zones: list[str] = []
    exercise_state_changed = False
    for z in config.zones:
        if not z.valve_entities:
            exercise_started_ts.pop(z.id, None)
            continue

        if decision.recommended_valves.get(z.id, False):
            if exercise_started_ts.pop(z.id, None) is not None:
                exercise_state_changed = True
            last_valve_open_ts[z.id] = now_ts
            continue

        if z.id in exercise_started_ts:
            if (now_ts - exercise_started_ts[z.id]) >= complete_after_s:
                exercise_started_ts.pop(z.id, None)
                last_valve_open_ts[z.id] = now_ts
                exercise_state_changed = True
            else:
                decision.recommended_valves[z.id] = True
                decision.zone_reasons[z.id] = "valve_exercise"
                exercising_zones.append(z.id)
        elif (now_ts - last_valve_open_ts[z.id]) >= interval_s:
            exercise_started_ts[z.id] = now_ts
            last_valve_open_ts[z.id] = now_ts
            exercise_state_changed = True
            decision.recommended_valves[z.id] = True
            decision.zone_reasons[z.id] = "valve_exercise"
            exercising_zones.append(z.id)

    if exercising_zones and decision.reason == "season_off":
        decision.reason = "valve_exercise"

    return (exercising_zones, exercise_state_changed)
