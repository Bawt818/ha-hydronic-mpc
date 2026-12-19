"""Pure-engine unit tests for summer anti-seize valve exercise."""
from __future__ import annotations

from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"))

from engine.models import (  # noqa: E402
    ControlDecision,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from engine.valve_exercise import apply_valve_exercise  # noqa: E402

DAY_S = 86400.0
MIN_S = 60.0


def _make_config(
    *,
    enabled: bool = True,
    interval_days: int = 7,
    duration_minutes: int = 5,
    with_valve: bool = True,
) -> SystemConfig:
    z = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"] if with_valve else [],
    )
    z2 = ZoneConfig(
        id="bedroom",
        name="Bedroom",
        temp_entity="sensor.t_bed",
        valve_entities=["switch.v_bed"],
    )
    tuning = TuningConfig(
        valve_exercise_enabled=enabled,
        valve_exercise_interval_days=interval_days,
        valve_exercise_duration_minutes=duration_minutes,
    )
    return SystemConfig(latitude=52.0, longitude=21.0, zones=[z, z2], tuning=tuning)


def _make_telemetry(
    now_ts: float,
    *,
    cooling_active: bool = False,
    hp_status: str = "idle",
    compressor_on: bool = False,
    hp_defrost_on: bool = False,
    valve_open: dict[str, bool] | None = None,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp_utc=datetime.fromtimestamp(now_ts, tz=timezone.utc),
        outdoor_temp=24.0,
        zone_temps={"living": 23.0, "bedroom": 22.5},
        zone_humidities={},
        valve_open=valve_open or {"living": False, "bedroom": False},
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        cooling_active=cooling_active,
        hp_status=hp_status,
        compressor_on=compressor_on,
        hp_defrost_on=hp_defrost_on,
    )


def _make_decision(
    *,
    season_mode: str = "off",
    recommended_valves: dict[str, bool] | None = None,
    reason: str = "season_off",
) -> ControlDecision:
    rv = recommended_valves or {"living": False, "bedroom": False}
    return ControlDecision(
        season_mode=season_mode,
        recommended_valves=dict(rv),
        dew_point_locked={"living": False, "bedroom": False},
        predicted_6h_peak_c={"living": 23.0, "bedroom": 22.5},
        active_flow_fraction=0.0,
        reason=reason,
        zone_reasons={k: "season_off" for k in rv},
    )


def test_first_run_initializes_without_firing():
    cfg = _make_config()
    now = 1_000_000.0
    last_open: dict[str, float] = {}
    started: dict[str, float] = {}
    dec = _make_decision()
    tel = _make_telemetry(now)

    ex, changed = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, now)
    assert ex == []
    assert changed is False
    assert last_open == {"living": now, "bedroom": now}
    assert started == {}
    assert dec.recommended_valves == {"living": False, "bedroom": False}


def test_triggers_after_7_days_and_completes_on_next_5min_tick():
    cfg = _make_config(interval_days=7, duration_minutes=5)
    t0 = 1_000_000.0
    last_open = {"living": t0, "bedroom": t0}
    started: dict[str, float] = {}

    # 6.9 days later -> does not fire
    t_early = t0 + 6.9 * DAY_S
    dec = _make_decision()
    tel = _make_telemetry(t_early)
    ex, _ = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_early)
    assert ex == []
    assert dec.recommended_valves == {"living": False, "bedroom": False}

    # 7.0 days later -> starts pulse
    t_fire = t0 + 7.0 * DAY_S
    dec = _make_decision()
    tel = _make_telemetry(t_fire)
    ex, changed = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_fire)
    assert ex == ["living", "bedroom"]
    assert changed is True
    assert dec.recommended_valves == {"living": True, "bedroom": True}
    assert dec.zone_reasons == {"living": "valve_exercise", "bedroom": "valve_exercise"}
    assert dec.reason == "valve_exercise"

    # Next 5-min tick (with 15s tolerance) -> finishes and closes cleanly
    t_done = t_fire + 5.0 * MIN_S - 5.0
    dec = _make_decision()
    tel = _make_telemetry(t_done, valve_open={"living": True, "bedroom": True})
    ex, changed = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_done)
    assert ex == []
    assert changed is True
    assert started == {}
    assert dec.recommended_valves == {"living": False, "bedroom": False}
    assert last_open == {"living": t_done, "bedroom": t_done}


def test_multi_tick_duration_holds_then_closes():
    cfg = _make_config(interval_days=7, duration_minutes=10)
    t0 = 1_000_000.0
    last_open = {"living": t0, "bedroom": t0}
    started: dict[str, float] = {}

    t_fire = t0 + 7.0 * DAY_S
    dec = _make_decision()
    tel = _make_telemetry(t_fire)
    ex, _ = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_fire)
    assert ex == ["living", "bedroom"]

    t_mid = t_fire + 5.0 * MIN_S
    dec = _make_decision()
    tel = _make_telemetry(t_mid, valve_open={"living": True, "bedroom": True})
    ex, _ = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_mid)
    assert ex == ["living", "bedroom"]
    assert dec.recommended_valves == {"living": True, "bedroom": True}

    t_end = t_fire + 10.0 * MIN_S
    dec = _make_decision()
    tel = _make_telemetry(t_end, valve_open={"living": True, "bedroom": True})
    ex, _ = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_end)
    assert ex == []
    assert dec.recommended_valves == {"living": False, "bedroom": False}


def test_blocked_during_active_cooling_and_aborts_in_progress():
    cfg = _make_config(interval_days=7, duration_minutes=10)
    t0 = 1_000_000.0
    t_fire = t0 + 7.0 * DAY_S

    cases = [
        ("cooling_active", _make_telemetry(t_fire, cooling_active=True), _make_decision(season_mode="off")),
        ("hp_status_cooling", _make_telemetry(t_fire, hp_status="cooling"), _make_decision(season_mode="off")),
        ("cooling_compressor", _make_telemetry(t_fire, compressor_on=True), _make_decision(season_mode="cooling")),
        (
            "other_zone_cooling",
            _make_telemetry(t_fire),
            _make_decision(season_mode="cooling", recommended_valves={"living": False, "bedroom": True}),
        ),
    ]
    for label, tel, dec in cases:
        last_open = {"living": t0, "bedroom": t0}
        started = {"living": t_fire - 60.0}
        ex, _ = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_fire)
        assert ex == [], label
        assert started == {}, label
        if label != "other_zone_cooling":
            assert dec.recommended_valves["living"] is False, label


def test_allowed_in_cooling_season_when_hp_idle_and_no_zones_open():
    cfg = _make_config(interval_days=7, duration_minutes=5)
    t0 = 1_000_000.0
    t_fire = t0 + 7.0 * DAY_S
    last_open = {"living": t0, "bedroom": t0}
    started: dict[str, float] = {}
    dec = _make_decision(season_mode="cooling", reason="cooling_idle")
    tel = _make_telemetry(t_fire, cooling_active=False, hp_status="idle", compressor_on=False)

    ex, _ = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_fire)
    assert ex == ["living", "bedroom"]
    assert dec.recommended_valves == {"living": True, "bedroom": True}
    assert dec.zone_reasons == {"living": "valve_exercise", "bedroom": "valve_exercise"}


def test_blocked_when_disabled_shadow_defrost_or_no_valve_entities():
    t0 = 1_000_000.0
    t_fire = t0 + 7.0 * DAY_S

    # Disabled
    cfg_off = _make_config(enabled=False)
    dec = _make_decision()
    tel = _make_telemetry(t_fire)
    ex, _ = apply_valve_exercise(cfg_off, dec, tel, tel.valve_open, {"living": t0, "bedroom": t0}, {}, t_fire)
    assert ex == []

    # Shadow mode
    cfg = _make_config()
    dec = _make_decision()
    ex, _ = apply_valve_exercise(
        cfg, dec, tel, tel.valve_open, {"living": t0, "bedroom": t0}, {}, t_fire, shadow_mode=True
    )
    assert ex == []

    # Defrost
    dec = _make_decision()
    tel_def = _make_telemetry(t_fire, hp_defrost_on=True)
    ex, _ = apply_valve_exercise(cfg, dec, tel_def, tel_def.valve_open, {"living": t0, "bedroom": t0}, {}, t_fire)
    assert ex == []

    # Zone with no valve_entities skipped
    cfg_no_v = _make_config(with_valve=False)
    dec = _make_decision()
    ex, _ = apply_valve_exercise(cfg_no_v, dec, tel, tel.valve_open, {"living": t0, "bedroom": t0}, {}, t_fire)
    assert ex == ["bedroom"]
    assert dec.recommended_valves["living"] is False
    assert dec.recommended_valves["bedroom"] is True


def test_natural_open_resets_timer_and_clears_exercise():
    cfg = _make_config(interval_days=7, duration_minutes=10)
    t0 = 1_000_000.0
    t_fire = t0 + 7.0 * DAY_S
    last_open = {"living": t0, "bedroom": t0}
    started = {"living": t_fire - 60.0}
    dec = _make_decision(recommended_valves={"living": True, "bedroom": False})
    tel = _make_telemetry(t_fire, valve_open={"living": True, "bedroom": False})

    ex, changed = apply_valve_exercise(cfg, dec, tel, tel.valve_open, last_open, started, t_fire)
    assert ex == ["bedroom"]
    assert changed is True
    assert "living" not in started
    assert last_open["living"] == t_fire
    assert dec.zone_reasons["living"] != "valve_exercise"
