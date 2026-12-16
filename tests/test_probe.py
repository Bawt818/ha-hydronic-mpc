"""Pure-engine tests for Bounded Hysteresis active zone probing."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = ROOT / "custom_components" / "hydronic_mpc"
if str(COMP_ROOT) not in sys.path:
    sys.path.insert(0, str(COMP_ROOT))

import pytest

from engine.probe import (
    GuidedProbeState,
    ZoneProbeState,
    _indicator_rank,
    build_probe_subsets,
    create_guided_probe,
    create_zone_probe,
    step_guided_probe,
    step_zone_probe,
)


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


def test_build_probe_subsets_respects_min_flow_and_full_rank() -> None:
    zids = ["a", "b", "c", "d"]
    weights = {"a": 2.0, "b": 2.0, "c": 2.0, "d": 2.0}
    # With min_flow_weight=3.5 and always_on=0, subsets must have size >= 2 and full rank 4
    subs = build_probe_subsets(zids, weights, always_on_weight=0.0, min_flow_weight=3.5)
    assert all(len(s) >= 2 for s in subs)
    assert _indicator_rank(subs, tuple(zids)) == 4

    # Unequal weights: living=3.0, bedroom=2.0, min_flow=2.5 -> bedroom alone (2.0 < 2.5) must NOT be emitted,
    # and k==n must not emit duplicate permutations
    subs_unequal = build_probe_subsets(
        ["living", "bedroom"],
        {"living": 3.0, "bedroom": 2.0},
        always_on_weight=0.0,
        min_flow_weight=2.5,
    )
    assert subs_unequal == (("living", "bedroom"),)

    # n=6, k=3 (gcd(3, 6) = 3): cyclic triples alone have rank 4; strided subsets must bring rank to 6
    zids6 = ["z0", "z1", "z2", "z3", "z4", "z5"]
    w6 = {z: 1.5 for z in zids6}
    subs6 = build_probe_subsets(zids6, w6, always_on_weight=0.0, min_flow_weight=4.0)
    assert all(sum(w6[z] for z in s) >= 4.0 for s in subs6)
    assert _indicator_rank(subs6, tuple(zids6)) == 6

    # With always_on_weight=4.0 >= min_flow_weight, singletons are allowed
    subs_single = build_probe_subsets(zids, weights, always_on_weight=4.0, min_flow_weight=3.5)
    assert subs_single == (("a",), ("b",), ("c",), ("d",))


def test_guided_probe_rotation_comfort_gates_and_roundtrip() -> None:
    st = create_guided_probe(
        ["living", "kitchen", "bedroom"],
        {"living": 3.0, "kitchen": 2.0, "bedroom": 2.0},
        1000.0,
        min_flow_weight=3.5,
        duration_hours=48.0,
        slot_hours=2.0,
        comfort_band_c=0.5,
        piggyback_only=True,
        overnight_only=True,
    )
    restored = GuidedProbeState.from_dict(st.to_dict())
    assert restored == st

    temps = {"living": 21.0, "kitchen": 21.0, "bedroom": 20.0}
    targets = {"living": 21.0, "kitchen": 21.0, "bedroom": 20.0}

    # Daytime with overnight_only=True -> paused, no overrides emitted
    st_day, act_day = step_guided_probe(
        st, 1300.0, temps, targets, dt_s=300.0, piggyback_heating_active=True, is_night=False
    )
    assert st_day is not None
    assert act_day == {}

    # Piggyback_only=True with HP idle -> returns {} so normal MPC runs unhindered (no deadlock)
    st_idle, act_idle = step_guided_probe(
        st_day, 1450.0, temps, targets, dt_s=300.0, piggyback_heating_active=False, is_night=True
    )
    assert st_idle is not None
    assert act_idle == {}

    # Nighttime + piggyback active -> active subset forced open, inactive forced closed
    st_n1, act_n1 = step_guided_probe(
        st_idle, 1600.0, temps, targets, dt_s=300.0, piggyback_heating_active=True, is_night=True
    )
    assert st_n1 is not None
    assert act_n1["living"].force_valve is True
    assert act_n1["kitchen"].force_valve is True
    assert act_n1["bedroom"].force_valve is False

    # Comfort band protection: if inactive bedroom drops <= target - 0.5, omit force-close override
    st_cold, act_cold = step_guided_probe(
        st_n1,
        1900.0,
        {"living": 21.0, "kitchen": 21.0, "bedroom": 19.4},
        targets,
        dt_s=300.0,
        piggyback_heating_active=True,
        is_night=True,
    )
    assert "bedroom" not in act_cold

    # After slot_hours=2h of active heating, subset rotates
    assert st_cold is not None
    st_rot, _ = step_guided_probe(
        st_cold,
        st_cold.slot_started_ts + 2.0 * 3600.0 + 10.0,
        temps,
        targets,
        dt_s=300.0,
        piggyback_heating_active=True,
        is_night=True,
    )
    assert st_rot is not None
    assert st_rot.subset_index == 1
    assert st_rot.slots_completed == 1

    # Expiry returns (None, {})
    st_exp, act_exp = step_guided_probe(
        st_rot, st_rot.expires_ts + 1.0, temps, targets, is_night=True
    )
    assert st_exp is None and act_exp == {}

