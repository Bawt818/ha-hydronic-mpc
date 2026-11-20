"""Tests for coupled thermal model and 3N-state EKF observer."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from engine.models import (  # noqa: E402
    CouplingConfig,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    ZoneConfig,
)
from engine.observer import CoupledThermalObserver  # noqa: E402
from engine.thermal import compute_ufh_power_w, step_thermal_model  # noqa: E402


def _two_zone_cfg() -> SystemConfig:
    z1 = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t1",
        valve_entities=["switch.v1"],
        hydraulic_weight=8.0,
        c_slab_mj_k=15.0,
        c_air_mj_k=2.0,
        g_sa_wk=400.0,
        u_out_wk=25.0,
    )
    z2 = ZoneConfig(
        id="bedroom",
        name="Bedroom",
        temp_entity="sensor.t2",
        valve_entities=["switch.v2"],
        hydraulic_weight=2.0,
        pass_through_weight=0.25,
        c_slab_mj_k=6.0,
        c_air_mj_k=1.0,
        g_sa_wk=150.0,
        u_out_wk=12.0,
    )
    return SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z1, z2],
        couplings=[CouplingConfig("c1", "living", "bedroom", 20.0)],
        tuning=TuningConfig(always_on_weight=6.0, nominal_hp_power_w=10000.0),
    )


def test_dhw_cycle_injects_zero_ufh_power():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    t0 = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)
    tel_dhw = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": True, "bedroom": True},
        compressor_on=True,
        hp_status="hot_water",
        hp_heat_output_w=10500.0,
        flow_in_temp=45.0,
        flow_out_temp=40.0,
        outdoor_temp=2.0,
    )
    ests = obs.predict_and_update(300.0, tel_dhw, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})
    assert all(e.ufh_power_w == 0.0 for e in ests)


def test_pass_through_power_distribution():
    cfg = _two_zone_cfg()
    # Living closed, Bedroom closed -> Bedroom still gets pass_through_weight / 6.0 share
    q = compute_ufh_power_w(cfg, [False, False], 6000.0)
    assert q[0] == 0.0
    assert abs(q[1] - 6000.0 * (0.25 / 6.0)) < 1e-6


def test_missing_sensor_and_serialization_roundtrip():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    t0 = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)

    # Corrupt initial slab temp intentionally & verify observer updates toward warm measurement
    obs.t_slab[0] = 19.0
    for k in range(12):
        tel = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": 22.0, "bedroom": None},  # bedroom unavailable!
            zone_humidities={},
            valve_open={"living": True, "bedroom": False},
            compressor_on=True,
            hp_status="heating",
            hp_heat_output_w=10000.0,
            flow_in_temp=28.0,
            flow_out_temp=24.0,
            outdoor_temp=0.0,
        )
        ests = obs.predict_and_update(300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})
        assert ests[1].t_air == ests[1].t_air  # finite, no NaN

    assert obs.t_slab[0] > 20.5

    restored = CoupledThermalObserver.from_dict(cfg, obs.to_dict())
    assert restored.t_air == obs.t_air
    assert restored.t_slab == obs.t_slab
    assert restored.d_bias == obs.d_bias
    assert restored.P == obs.P


def test_slab_never_drops_unphysically_under_overestimated_gain():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 22.5, "bedroom": 20.0})
    t0 = datetime(2026, 11, 19, 15, 0, tzinfo=timezone.utc)

    est_liv = None
    for k in range(36):
        tel = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": 22.5, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=24.0,
            flow_out_temp=23.0,
            outdoor_temp=6.0,
        )
        ests = obs.predict_and_update(
            300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 2500.0, "bedroom": 0.0}
        )
        est_liv = ests[0]

    assert est_liv is not None
    assert est_liv.t_slab >= est_liv.t_air - 3.01
    assert est_liv.t_slab >= 19.5
    assert est_liv.t_operative >= 21.8
    assert est_liv.d_bias_w < -500.0


def test_sunny_day_slab_lag_and_solar_split():
    cfg = _two_zone_cfg()
    # 1. Direct solar warms slab even when T_slab == T_air and q_ufh == 0
    ta_next, ts_next, _ = step_thermal_model(
        cfg,
        [21.0, 20.0],
        [21.0, 20.0],
        [0.0, 0.0],
        300.0,
        [0.0, 0.0],
        [1500.0, 0.0],
        [0.0, 0.0],
        15.0,
    )
    assert ts_next[0] > 21.0
    assert ta_next[0] > 21.0

    # 2. Sunny unheated jump in air temp lets slab lag naturally below T_air - 0.5
    obs = CoupledThermalObserver(cfg, {"living": 20.0, "bedroom": 20.0})
    obs.t_slab = [20.0, 20.0]
    t0 = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)
    est_liv = None
    for k in range(24):
        tel = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": 23.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=12.0,
        )
        ests = obs.predict_and_update(
            300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
        )
        est_liv = ests[0]

    assert est_liv is not None
    assert est_liv.t_slab < est_liv.t_air - 0.7
    assert est_liv.t_slab >= est_liv.t_air - 3.01


def test_first_tick_initializes_from_sensors():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg)  # No initial_temps passed
    t0 = datetime(2026, 11, 19, 15, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.8, "bedroom": 19.9},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=24.0,
        flow_out_temp=23.0,
        outdoor_temp=5.0,
    )
    ests = obs.predict_and_update(
        300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert 22.6 <= ests[0].t_air <= 23.0
    assert 22.6 <= ests[0].t_slab <= 23.3
    assert abs(ests[0].d_bias_w) < 50.0
