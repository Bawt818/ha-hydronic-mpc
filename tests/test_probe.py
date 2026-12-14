"""Pure-engine tests for Bounded Hysteresis active zone probing."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = ROOT / "custom_components" / "hydronic_mpc"
if str(COMP_ROOT) not in sys.path:
    sys.path.insert(0, str(COMP_ROOT))

import pytest

from engine.probe import ZoneProbeState, create_zone_probe, step_zone_probe


def test_create_probe_initial_phase_and_validation() -> None:
    st_cold = create_zone_probe("gym", 1000.0, 17.0, min_temp=18.5, max_temp=21.5)
    assert st_cold.phase == "heat"
    assert st_cold.expires_ts == 1000.0 + 72.0 * 3600.0

    st_warm = create_zone_probe("gym", 1000.0, 22.0, min_temp=18.5, max_temp=21.5)
    assert st_warm.phase == "cool"

    with pytest.raises(ValueError):
        create_zone_probe("gym", 1000.0, 18.0, min_temp=22.0, max_temp=21.0)
    with pytest.raises(ValueError):
        create_zone_probe("gym", 1000.0, 18.0, duration_hours=0.0)


def test_probe_hysteresis_temp_and_time_cap_transitions() -> None:
    st = create_zone_probe(
        "gym",
        0.0,
        17.5,
        duration_hours=72.0,
        min_temp=18.5,
        max_temp=21.5,
        max_heat_hours=6.0,
        max_cool_hours=10.0,
    )
    # Still below max_temp and under 6h -> stays in heat
    st, act = step_zone_probe(st, 3600.0, 20.0)
    assert st is not None and act is not None
    assert st.phase == "heat"
    assert act.force_valve is True
    assert act.exclude_from_safe_flow_padding is False

    # Hits max_temp -> switches to cool
    st, act = step_zone_probe(st, 7200.0, 21.5)
    assert st is not None and act is not None
    assert st.phase == "cool"
    assert st.phase_started_ts == 7200.0
    assert act.force_valve is False
    assert act.exclude_from_safe_flow_padding is True

    # Hits max_cool_hours cap (even if temp is still 20.0 > min_temp) -> switches to heat, increments cycles
    st, act = step_zone_probe(st, 7200.0 + 10.0 * 3600.0, 20.0)
    assert st is not None and act is not None
    assert st.phase == "heat"
    assert st.cycles_completed == 1

    # Hits max_heat_hours cap -> switches to cool
    st, act = step_zone_probe(st, st.phase_started_ts + 6.0 * 3600.0, 20.5)
    assert st is not None and act is not None
    assert st.phase == "cool"

    # Hits min_temp -> switches to heat and increments cycles
    st, act = step_zone_probe(st, st.phase_started_ts + 1800.0, 18.4)
    assert st is not None and act is not None
    assert st.phase == "heat"
    assert st.cycles_completed == 2


def test_probe_sensor_unavailable_and_expiry_and_roundtrip() -> None:
    st = create_zone_probe("gym", 1000.0, 18.0, duration_hours=24.0, piggyback_only=True)
    # Sensor unavailable -> holds valve closed without mutating phase timers
    st_unavail, act = step_zone_probe(st, 2000.0, None)
    assert st_unavail == st
    assert act is not None
    assert act.force_valve is False
    assert act.exclude_from_safe_flow_padding is True
    assert act.piggyback_only is True

    # Round-trip serialization
    restored = ZoneProbeState.from_dict(st.to_dict())
    assert restored == st

    # Expiry
    done_state, done_act = step_zone_probe(st, 1000.0 + 24.0 * 3600.0, 19.0)
    assert done_state is None
    assert done_act is None


def test_piggyback_probe_pauses_heat_timer_while_waiting_closed() -> None:
    st = create_zone_probe(
        "gym",
        0.0,
        18.0,
        duration_hours=72.0,
        min_temp=18.5,
        max_temp=21.5,
        max_heat_hours=6.0,
        max_cool_hours=10.0,
        piggyback_only=True,
    )
    # Simulate 8h (exceeding max_heat_hours=6h) with no piggyback heating active -> stays in "heat"
    now = 0.0
    for _ in range(96):  # 96 * 5 min = 8h
        now += 300.0
        st, act = step_zone_probe(st, now, 19.0, dt_s=300.0, piggyback_heating_active=False)
        assert st is not None and act is not None
        assert st.phase == "heat"

    # Safety max_temp still flips to cool even when piggyback_heating_active=False
    st_hot, _ = step_zone_probe(st, now + 300.0, 21.5, dt_s=300.0, piggyback_heating_active=False)
    assert st_hot is not None and st_hot.phase == "cool"

    # Once piggyback_heating_active=True, 6h of active heating trips max_heat_hours -> cool
    st_active, _ = step_zone_probe(
        st, now + 6.0 * 3600.0, 20.0, dt_s=300.0, piggyback_heating_active=True
    )
    assert st_active is not None and st_active.phase == "cool"

