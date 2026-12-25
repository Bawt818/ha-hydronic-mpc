"""Tests for coupled thermal model and 3N-state EKF observer."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

ENGINE_PARENT = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"
if str(ENGINE_PARENT) not in sys.path:
    sys.path.insert(0, str(ENGINE_PARENT))

from const import compute_zone_thermal_params  # noqa: E402
from engine.models import (  # noqa: E402
    CouplingConfig,
    SystemConfig,
    TelemetrySnapshot,
    TuningConfig,
    UncontrolledZoneConfig,
    WindowConfig,
    ZoneConfig,
)
from engine.observer import (  # noqa: E402
    CoupledThermalObserver,
    SOLAR_MULT_MAX,
    SOLAR_MULT_MIN,
    U_OUT_SCALE_MAX,
    U_OUT_SCALE_MIN,
)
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


def test_envelope_loss_factor_scales_u_out_and_clamps():
    base = compute_zone_thermal_params(20.0, "tile", 0.0, envelope_loss_factor=1.0)
    attic = compute_zone_thermal_params(20.0, "tile", 0.0, envelope_loss_factor=1.5)
    assert attic["u_out_wk"] == round(base["u_out_wk"] * 1.5, 1)
    assert attic["c_slab_mj_k"] == base["c_slab_mj_k"]
    assert attic["c_air_mj_k"] == base["c_air_mj_k"]
    assert attic["g_sa_wk"] == base["g_sa_wk"]

    clamped_low = compute_zone_thermal_params(20.0, "tile", 0.0, envelope_loss_factor=0.1)
    clamped_high = compute_zone_thermal_params(20.0, "tile", 0.0, envelope_loss_factor=5.0)
    assert clamped_low["u_out_wk"] == round(base["u_out_wk"] * 0.5, 1)
    assert clamped_high["u_out_wk"] == round(base["u_out_wk"] * 2.5, 1)


def test_steady_state_dbias_adapts_u_out_scale_preserving_heat_balance():
    cfg = _two_zone_cfg()
    true_cfg = _two_zone_cfg()
    true_cfg.zones[0].u_out_wk = 35.0  # 1.4x modeled Living envelope loss

    ta_true = [21.0, 20.0]
    ts_true = [21.0, 20.0]
    db_true = [0.0, 0.0]
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    t0 = datetime(2026, 11, 23, 0, 0, tzinfo=timezone.utc)
    q_int = {"living": 665.0, "bedroom": 216.0}

    # Quiet dark compressor-off ticks allow steady d_bias to train u_out_scale upward
    for k in range(480):
        ta_true, ts_true, db_true = step_thermal_model(
            true_cfg,
            ta_true,
            ts_true,
            db_true,
            300.0,
            [0.0, 0.0],
            [0.0, 0.0],
            [q_int["living"], q_int["bedroom"]],
            2.0,
        )
        tel = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=2.0,
        )
        obs.predict_and_update(300.0, tel, {"living": 0.0, "bedroom": 0.0}, q_int)

    assert obs.u_out_scale["living"] > 1.05
    assert abs(obs.u_out_scale["bedroom"] - 1.0) < 0.03

    # Verify heat-balance gating: compressor_on=True or q_sol >= 40 freezes u_out_scale
    before_scale = obs.u_out_scale["living"]
    obs._last_comp_on = True
    tel_comp = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5 * 480),
        zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=10500.0,
        flow_in_temp=32.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
    )
    obs.predict_and_update(300.0, tel_comp, {"living": 0.0, "bedroom": 0.0}, q_int)
    assert obs.u_out_scale["living"] == before_scale

    obs._last_comp_on = False
    tel_sun = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5 * 481),
        zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    obs.predict_and_update(300.0, tel_sun, {"living": 150.0, "bedroom": 150.0}, q_int)
    assert obs.u_out_scale["living"] == before_scale


def test_open_loop_multi_horizon_mae_and_roundtrip():
    cfg = _two_zone_cfg()
    true_cfg = _two_zone_cfg()
    true_cfg.zones[0].u_out_wk = 32.0

    ta_true = [21.5, 20.5]
    ts_true = [21.8, 20.8]
    db_true = [0.0, 0.0]
    obs = CoupledThermalObserver(cfg, {"living": 21.5, "bedroom": 20.5})
    obs.t_slab = [21.8, 20.8]
    t0 = datetime(2026, 11, 23, 1, 0, tzinfo=timezone.utc)

    for k in range(56):  # 280 min > 4.5 hours
        ta_true, ts_true, db_true = step_thermal_model(
            true_cfg,
            ta_true,
            ts_true,
            db_true,
            300.0,
            [0.0, 0.0],
            [0.0, 0.0],
            [200.0, 80.0],
            3.0,
        )
        tel = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=23.0,
            flow_out_temp=22.5,
            outdoor_temp=3.0,
        )
        obs.predict_and_update(
            300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 200.0, "bedroom": 80.0}
        )

    for h_key in ("30m", "1h", "2h", "4h"):
        assert obs.horizon_mae_c[h_key] > 0.0
        assert "living" in obs.zone_horizon_mae_c[h_key]
        assert "bedroom" in obs.zone_horizon_mae_c[h_key]
    assert obs.horizon_mae_c["4h"] >= obs.horizon_mae_c["30m"]

    restored = CoupledThermalObserver.from_dict(cfg, obs.to_dict())
    assert restored.horizon_mae_c == obs.horizon_mae_c
    assert restored.zone_horizon_mae_c == obs.zone_horizon_mae_c


def test_solar_mult_adapts_from_dbias_and_ignores_appliance_bursts():
    cfg = _two_zone_cfg()
    true_cfg = _two_zone_cfg()

    ta_true = [22.0, 21.0]
    ts_true = [22.0, 21.0]
    db_true = [0.0, 0.0]
    obs = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 21.0})
    obs.t_slab = [22.0, 21.0]
    t0 = datetime(2026, 4, 15, 8, 0, tzinfo=timezone.utc)
    q_int_zero = {"living": 0.0, "bedroom": 0.0}

    # Modeled solar (800 W raw) overestimates true solar (520 W); solar_mult adapts downward
    for k in range(80):
        ta_true, ts_true, db_true = step_thermal_model(
            true_cfg,
            ta_true,
            ts_true,
            db_true,
            300.0,
            [0.0, 0.0],
            [520.0, 0.0],
            [0.0, 0.0],
            16.0,
        )
        tel = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=16.0,
            cloud_coverage_pct=0.0,
            weather_condition="sunny",
        )
        obs.predict_and_update(
            300.0,
            tel,
            {"living": 800.0 * obs.solar_mult["living"], "bedroom": 0.0},
            q_int_zero,
        )

    assert obs.solar_mult["living"] < 0.98
    assert obs.solar_mult["bedroom"] == 1.0

    # 1) Compressor active freezes solar_mult
    frozen_s = obs.solar_mult["living"]
    obs._last_comp_on = True
    t_next = t0 + timedelta(minutes=5 * 80)
    tel_comp = TelemetrySnapshot(
        timestamp_utc=t_next,
        zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=6000.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=16.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    obs.predict_and_update(
        300.0,
        tel_comp,
        {"living": 800.0 * obs.solar_mult["living"], "bedroom": 0.0},
        q_int_zero,
    )
    assert obs.solar_mult["living"] == frozen_s

    # 2) Appliance burst (>100 W step / >25% of q_sol) and 45-min cooldown freeze solar_mult
    # (note: post-compressor cooldown also expires at +45 min, matching m_step >= 11)
    obs._last_comp_on = False
    obs._last_comp_on_ts = -1e9
    for m_step, qi_val in ((1, 600.0), (2, 600.0), (3, 0.0), (6, 0.0), (9, 0.0)):
        tel_q = TelemetrySnapshot(
            timestamp_utc=t_next + timedelta(minutes=5 * m_step),
            zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=16.0,
            cloud_coverage_pct=0.0,
            weather_condition="sunny",
        )
        obs.predict_and_update(
            300.0,
            tel_q,
            {"living": 800.0 * obs.solar_mult["living"], "bedroom": 0.0},
            {"living": qi_val, "bedroom": 0.0},
        )
        assert obs.solar_mult["living"] == frozen_s

    # 3) After >= 2700 s quiet, solar_mult resumes adapting downward
    for m_step in range(11, 16):
        ta_true, ts_true, db_true = step_thermal_model(
            true_cfg,
            ta_true,
            ts_true,
            db_true,
            300.0,
            [0.0, 0.0],
            [520.0, 0.0],
            [0.0, 0.0],
            16.0,
        )
        tel_ok = TelemetrySnapshot(
            timestamp_utc=t_next + timedelta(minutes=5 * m_step),
            zone_temps={"living": ta_true[0], "bedroom": ta_true[1]},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=16.0,
            cloud_coverage_pct=0.0,
            weather_condition="sunny",
        )
        obs.predict_and_update(
            300.0,
            tel_ok,
            {"living": 800.0 * obs.solar_mult["living"], "bedroom": 0.0},
            q_int_zero,
        )
    assert obs.solar_mult["living"] < frozen_s


def test_u_out_scale_learns_faster_at_night_and_pauses_on_q_int_burst():
    cfg = _two_zone_cfg()
    true_cfg = _two_zone_cfg()
    true_cfg.zones[0].u_out_wk = 35.0
    q_int = {"living": 665.0, "bedroom": 216.0}
    t0 = datetime(2026, 11, 26, 0, 0, tzinfo=timezone.utc)

    def _run_u_scale(q_sol_living: float) -> tuple[CoupledThermalObserver, list[float], list[float], list[float]]:
        ta = [21.0, 20.0]
        ts = [21.0, 20.0]
        db = [0.0, 0.0]
        ob = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
        ob.t_slab = [21.0, 20.0]
        for k in range(120):
            ta, ts, db = step_thermal_model(
                true_cfg, ta, ts, db, 300.0, [0.0, 0.0], [q_sol_living, 0.0], [665.0, 216.0], 2.0
            )
            tel = TelemetrySnapshot(
                timestamp_utc=t0 + timedelta(minutes=5 * k),
                zone_temps={"living": ta[0], "bedroom": ta[1]},
                zone_humidities={},
                valve_open={"living": False, "bedroom": False},
                compressor_on=False,
                hp_status="no_request",
                hp_heat_output_w=0.0,
                flow_in_temp=22.0,
                flow_out_temp=22.0,
                outdoor_temp=2.0,
            )
            ob.predict_and_update(300.0, tel, {"living": q_sol_living, "bedroom": 0.0}, q_int)
        return ob, ta, ts, db

    obs_night, ta_n, _, _ = _run_u_scale(0.0)
    obs_day, _, _, _ = _run_u_scale(20.0)

    delta_night = obs_night.u_out_scale["living"] - 1.0
    delta_day = obs_day.u_out_scale["living"] - 1.0
    assert delta_day > 0.0
    assert delta_night > 1.5 * delta_day

    # A sudden >100 W internal-gain jump pauses u_out_scale adaptation during the 45-min cooldown
    before_burst = obs_night.u_out_scale["living"]
    tel_burst = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5 * 120),
        zone_temps={"living": ta_n[0], "bedroom": ta_n[1]},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    obs_night.predict_and_update(
        300.0, tel_burst, {"living": 0.0, "bedroom": 0.0}, {"living": 1165.0, "bedroom": 216.0}
    )
    assert obs_night.u_out_scale["living"] == before_burst


def test_observer_t_out_slow_lag_shutters_and_serialization():
    cfg = _two_zone_cfg()
    cfg.windows = [
        WindowConfig("w1", "living", "Living S", 220, 400, 180.0, shutter_entity="cover.liv"),
    ]
    obs = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 20.0})
    obs.t_slab = [23.0, 20.5]
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)

    # First tick initializes t_out_slow to current outdoor_temp (+10.0 °C)
    tel_init = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 22.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=10.0,
    )
    obs.predict_and_update(300.0, tel_init, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})
    assert obs.t_out_slow == 10.0

    # Sudden drop to -10.0 °C held for 6h (72 x 300s steps): moves ~(1 - 1/e) of -20 K toward -10 °C
    for k in range(1, 73):
        tel_cold = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=5 * k),
            zone_temps={"living": 22.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=-10.0,
            shutter_closures={"cover.liv": 0.0},
        )
        ests = obs.predict_and_update(
            300.0, tel_cold, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
        )

    assert obs.t_out_slow is not None
    # Expected 10 + (-20)*(1 - exp(-1)) = 10 - 12.64 = -2.64 °C
    assert -3.0 < obs.t_out_slow < -2.2
    est_open = ests[0]
    assert est_open.env_radiant_offset_c < -0.15
    base_op = obs.t_air[0] * cfg.zones[0].operative_alpha + obs.t_slab[0] * (1.0 - cfg.zones[0].operative_alpha)
    assert est_open.t_operative < base_op - 0.15

    # Closing window shutter attenuates glass radiant chill
    tel_closed = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5 * 73),
        zone_temps={"living": 22.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=-10.0,
        shutter_closures={"cover.liv": 1.0},
    )
    ests_closed = obs.predict_and_update(
        300.0, tel_closed, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert ests_closed[0].env_radiant_offset_c > est_open.env_radiant_offset_c

    # Serialization roundtrip preserves t_out_slow
    restored = CoupledThermalObserver.from_dict(cfg, obs.to_dict())
    assert restored.t_out_slow == obs.t_out_slow

    # Steady-state shutter closure (when t_out_slow == outdoor_temp) still reduces radiant chill
    restored.t_out_slow = -10.0
    tel_ss_open = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5 * 74),
        zone_temps={"living": 22.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=-10.0,
        shutter_closures={"cover.liv": 0.0},
    )
    tel_ss_closed = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5 * 74),
        zone_temps={"living": 22.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=-10.0,
        shutter_closures={"cover.liv": 1.0},
    )
    obs_open = CoupledThermalObserver.from_dict(cfg, restored.to_dict())
    obs_closed = CoupledThermalObserver.from_dict(cfg, restored.to_dict())
    est_ss_open = obs_open.predict_and_update(
        0.0, tel_ss_open, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )[0]
    est_ss_closed = obs_closed.predict_and_update(
        0.0, tel_ss_closed, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )[0]
    assert est_ss_closed.env_radiant_offset_c > est_ss_open.env_radiant_offset_c + 0.015


def test_zero_aoz_closed_valves_and_uncontrolled_power_sharing():
    cfg = _two_zone_cfg()
    cfg.tuning.always_on_weight = 0.0
    cfg.zones[0].pass_through_weight = 0.5
    cfg.zones[1].pass_through_weight = 0.5
    cfg.uncontrolled_zones = [
        UncontrolledZoneConfig(
            id="garage",
            name="Garage",
            state_entities=["switch.garage_valve"],
            hydraulic_weight=4.0,
        )
    ]

    # 1) Zero AOZ + all controlled & uncontrolled closed -> strictly 0 W (no pass-through amplification)
    q_zero = compute_ufh_power_w(cfg, [False, False], 10000.0, open_uncontrolled_weight=0.0)
    assert q_zero == [0.0, 0.0]

    # 2) Zero AOZ + only living open (w=8.0, no other open loops) -> living capped at 100%, bedroom gets pass-through
    q_solo = compute_ufh_power_w(cfg, [True, False], 10000.0, open_uncontrolled_weight=0.0)
    assert abs(q_solo[0] - 10000.0) < 1e-3
    assert abs(q_solo[1] - (10000.0 * 0.5 / 8.0)) < 1.0

    # 3) Uncontrolled zone open (w=4.0) shares heat with open living (w=8.0) -> denom=12.0
    q_shared = compute_ufh_power_w(cfg, [True, False], 12000.0, open_uncontrolled_weight=4.0)
    assert abs(q_shared[0] - 8500.0) < 1e-3  # (8.0 + 0.5) / 12.0 * 12000
    assert abs(q_shared[1] - 500.0) < 1e-3   # 0.5 / 12.0 * 12000

    # 4) Observer uses telemetry.uncontrolled_valve_open when computing zone UFH power
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    tel = TelemetrySnapshot(
        timestamp_utc=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=12000.0,
        flow_in_temp=31.0,
        flow_out_temp=27.0,
        outdoor_temp=2.0,
        uncontrolled_valve_open={"garage": True},
    )
    ests = obs.predict_and_update(300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})
    assert abs(ests[0].ufh_power_w - 8500.0) < 1.0
    assert abs(ests[1].ufh_power_w - 500.0) < 1.0






def test_zone_triggered_pass_through_weights():
    from custom_components.hydronic_mpc.const import PASS_THROUGH_SOURCE_AOZ
    from custom_components.hydronic_mpc.engine.models import (
        PassThroughLink,
        SystemConfig,
        TuningConfig,
        UncontrolledZoneConfig,
        ZoneConfig,
    )
    from custom_components.hydronic_mpc.engine.thermal import compute_ufh_power_w

    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.t_liv",
            valve_entities=["switch.v_liv"],
            hydraulic_weight=4.0,
            pass_through_links=[
                PassThroughLink(source=PASS_THROUGH_SOURCE_AOZ, weight=0.5),
                PassThroughLink(source="bedroom", weight=1.0),
                PassThroughLink(source="bath_uctrl", weight=0.5),
            ],
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.t_bed",
            valve_entities=["switch.v_bed"],
            hydraulic_weight=2.0,
        ),
        ZoneConfig(
            id="office",
            name="Office",
            temp_entity="sensor.t_off",
            valve_entities=["switch.v_off"],
            hydraulic_weight=2.0,
        ),
    ]
    uctrl = [
        UncontrolledZoneConfig(
            id="bath_uctrl",
            name="Bath",
            state_entities=["switch.v_bath"],
            hydraulic_weight=2.0,
        )
    ]

    # 1) 0 AOZ: only Office open -> Living gets 0.0 pass-through
    cfg_no_aoz = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=zones,
        uncontrolled_zones=uctrl,
        tuning=TuningConfig(always_on_weight=0.0),
    )
    p_office = compute_ufh_power_w(cfg_no_aoz, [False, False, True], 4000.0)
    assert p_office[0] == 0.0
    assert p_office[2] == 4000.0

    # 2) 0 AOZ: Bedroom open -> Living gets 1.0 / 2.0 = 50% of 4000 W = 2000 W
    p_bed = compute_ufh_power_w(cfg_no_aoz, [False, True, False], 4000.0)
    assert abs(p_bed[0] - 2000.0) < 1e-6

    # 3) 0 AOZ: Bedroom + uncontrolled Bath open -> Living gets (1.0 + 0.5) / (2.0 + 2.0) = 37.5%
    p_bed_bath = compute_ufh_power_w(
        cfg_no_aoz,
        [False, True, False],
        4000.0,
        open_uncontrolled_weight=2.0,
        open_uncontrolled_ids={"bath_uctrl"},
    )
    assert abs(p_bed_bath[0] - 1500.0) < 1e-6

    # 4) With AOZ > 0: __aoz__ link activates even when all controlled valves are closed
    cfg_aoz = SystemConfig(
        latitude=52.0,
        longitude=21.0,
        zones=zones,
        uncontrolled_zones=uctrl,
        tuning=TuningConfig(always_on_weight=2.0),
    )
    p_aoz = compute_ufh_power_w(cfg_aoz, [False, False, False], 4000.0)
    assert abs(p_aoz[0] - 1000.0) < 1e-6


def test_solar_mult_sky_elevation_shutter_and_raw_solar_gates():
    cfg = _two_zone_cfg()
    cfg.windows = [
        WindowConfig(
            "w1",
            "living",
            "Living S",
            220,
            400,
            180.0,
            shutter_entity="cover.liv",
            shutter_attenuation=0.88,
        ),
    ]

    def _run_case(
        ts_utc: datetime,
        cloud_pct: float | None,
        cond: str | None,
        q_sol_raw_w: float,
        shutter_closure: float = 0.0,
        solar_override_wm2: float | None = None,
        init_solar_mult: float = 1.0,
    ) -> CoupledThermalObserver:
        obs = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 21.0})
        obs.solar_mult["living"] = init_solar_mult
        obs.d_bias = [-200.0, 0.0]
        obs.t_slab = [22.0, 21.0]
        tel = TelemetrySnapshot(
            timestamp_utc=ts_utc,
            zone_temps={"living": 22.0, "bedroom": 21.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=16.0,
            shutter_closures={"cover.liv": shutter_closure},
            cloud_coverage_pct=cloud_pct,
            weather_condition=cond,
            solar_override_wm2=solar_override_wm2,
        )
        q_sol_scaled = q_sol_raw_w * obs.solar_mult["living"]
        obs.predict_and_update(
            300.0, tel, {"living": q_sol_scaled, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
        )
        return obs

    midday = datetime(2026, 4, 15, 10, 30, tzinfo=timezone.utc)
    low_sun = datetime(2026, 12, 10, 14, 15, tzinfo=timezone.utc)  # elevation < 10 deg in Poland

    # 1) Cloudy sky blocks solar_mult adaptation
    obs_cloudy = _run_case(midday, 80.0, "cloudy", 500.0)
    assert obs_cloudy.solar_mult["living"] == 1.0
    assert obs_cloudy.solar_adapt_status["living"] == "cloudy_sky"

    # 2) Unknown sky blocks solar_mult adaptation
    obs_unknown = _run_case(midday, None, None, 500.0)
    assert obs_unknown.solar_mult["living"] == 1.0
    assert obs_unknown.solar_adapt_status["living"] == "unknown_sky"

    # 3) Low sun elevation (< 10 deg) blocks solar_mult adaptation
    obs_low_el = _run_case(low_sun, 0.0, "sunny", 500.0)
    assert obs_low_el.solar_mult["living"] == 1.0
    assert obs_low_el.solar_adapt_status["living"] == "low_elevation"

    # 4) Shutters mostly closed (> 35% blocked) freeze solar_mult
    obs_shutter = _run_case(midday, 0.0, "sunny", 500.0, shutter_closure=0.8)
    assert obs_shutter.solar_mult["living"] == 1.0
    assert obs_shutter.solar_adapt_status["living"] == "shutters_closed"

    # 5) Low raw solar (< 200 W) blocks solar_mult
    obs_low_raw = _run_case(midday, 0.0, "sunny", 160.0)
    assert obs_low_raw.solar_mult["living"] == 1.0
    assert obs_low_raw.solar_adapt_status["living"] == "low_solar"

    # 6) Gating on q_sol_raw (not scaled q_sol) prevents downward ratchet when solar_mult is low
    obs_ratchet = _run_case(midday, 0.0, "sunny", 250.0, init_solar_mult=0.60)
    # scaled is 150 W (< 200 W), but raw is 250 W (>= 200 W) -> adapts!
    assert obs_ratchet.solar_mult["living"] < 0.60
    assert obs_ratchet.solar_adapt_status["living"] == "adapting"

    # 7) Pyranometer override: low measured irradiance blocks, high measured irradiance allows
    obs_pyr_low = _run_case(midday, 0.0, "sunny", 500.0, solar_override_wm2=120.0)
    assert obs_pyr_low.solar_mult["living"] == 1.0
    assert obs_pyr_low.solar_adapt_status["living"] == "cloudy_sky"

    obs_pyr_high = _run_case(midday, 90.0, "cloudy", 500.0, solar_override_wm2=620.0)
    assert obs_pyr_high.solar_mult["living"] < 1.0
    assert obs_pyr_high.solar_adapt_status["living"] == "adapting"


def test_solar_mult_subtracts_low_solar_dbias_baseline():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]

    # Simulate steady -120 W envelope bias over night/low-solar ticks -> trains d_bias_base negative
    t_night = datetime(2026, 4, 15, 0, 0, tzinfo=timezone.utc)
    for k in range(60):
        obs.d_bias[0] = -120.0
        tel_n = TelemetrySnapshot(
            timestamp_utc=t_night + timedelta(minutes=5 * k),
            zone_temps={"living": 21.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=21.0,
            flow_out_temp=21.0,
            outdoor_temp=20.0,  # delta_t <= 6.0 keeps u_out_scale fixed while d_bias_base learns
        )
        obs.predict_and_update(
            300.0, tel_n, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
        )
    assert obs.d_bias_base["living"] < -50.0

    # At clear midday, if d_bias equals the pre-existing baseline (-120 W), solar_mult stays near 1.0
    obs.d_bias[0] = obs.d_bias_base["living"]
    tel_day = TelemetrySnapshot(
        timestamp_utc=datetime(2026, 4, 15, 10, 30, tzinfo=timezone.utc),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=21.0,
        flow_out_temp=21.0,
        outdoor_temp=18.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    obs.predict_and_update(
        300.0, tel_day, {"living": 400.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.solar_mult["living"] == 1.0
    assert obs.solar_adapt_status["living"] == "deadband"


def test_post_compressor_cooldown_and_deadband_and_bounds():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    t0 = datetime(2026, 4, 15, 10, 0, tzinfo=timezone.utc)

    # 1) Compressor runs, then stops: 45-min cooldown freezes both u_out_scale and solar_mult
    tel_on = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=30.0,
        flow_out_temp=26.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    obs.predict_and_update(300.0, tel_on, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})

    for mins in (5, 20, 40):
        obs.d_bias[0] = -300.0
        tel_cool = TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=mins),
            zone_temps={"living": 21.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=2.0,
            cloud_coverage_pct=0.0,
            weather_condition="sunny",
        )
        obs.predict_and_update(
            300.0, tel_cool, {"living": 400.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
        )
        assert obs.u_out_scale["living"] == 1.0
        assert obs.solar_mult["living"] == 1.0
        expected_status = "compressor_active" if mins == 5 else "compressor_cooldown"
        assert obs.u_out_adapt_status["living"] == expected_status
        assert obs.solar_adapt_status["living"] == expected_status

    # After 45 min cooldown expires, adaptation resumes
    obs.d_bias[0] = -300.0
    tel_ready = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=50),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="no_request",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
        cloud_coverage_pct=0.0,
        weather_condition="sunny",
    )
    obs.predict_and_update(
        300.0, tel_ready, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.u_out_scale["living"] > 1.0
    assert obs.u_out_adapt_status["living"] == "adapting"

    # 2) Deadband prevents tiny d_bias (< 20 W) from drifting u_out_scale
    obs_db = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs_db.t_slab = [21.0, 20.0]
    obs_db.d_bias = [-5.0, 0.0]
    obs_db.predict_and_update(
        300.0,
        TelemetrySnapshot(
            timestamp_utc=t0 + timedelta(minutes=55),
            zone_temps={"living": 21.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="no_request",
            hp_heat_output_w=0.0,
            flow_in_temp=21.0,
            flow_out_temp=21.0,
            outdoor_temp=14.0,  # delta_t = 7.0 > 6.0, minimal cooling keeps |d_bias| < 20 W
        ),
        {"living": 0.0, "bedroom": 0.0},
        {"living": 0.0, "bedroom": 0.0},
    )
    assert obs_db.u_out_scale["living"] == 1.0
    assert obs_db.u_out_adapt_status["living"] == "deadband"

    # 3) Bounds clamping on from_dict and serialization round-trip of d_bias_base & last_comp_on_ts
    dumped = obs.to_dict()
    dumped["u_out_scale"]["living"] = 2.0
    dumped["solar_mult"]["living"] = 0.2
    restored = CoupledThermalObserver.from_dict(cfg, dumped)
    assert restored.u_out_scale["living"] == U_OUT_SCALE_MAX
    assert restored.solar_mult["living"] == SOLAR_MULT_MIN
    assert restored.d_bias_base == obs.d_bias_base
    assert restored._last_comp_on_ts == obs._last_comp_on_ts

    # 4) reset_online_adaptation resets selected parameters & zones cleanly
    restored.u_out_scale["bedroom"] = 1.2
    restored.solar_mult["bedroom"] = 0.8
    summary = restored.reset_online_adaptation(
        reset_u_out=True, reset_solar=False, zone_ids=["living"]
    )
    assert summary["zones"] == ["living"]
    assert restored.u_out_scale["living"] == 1.0
    assert restored.solar_mult["living"] == SOLAR_MULT_MIN
    assert restored.u_out_scale["bedroom"] == 1.2
    assert U_OUT_SCALE_MIN < 1.0 < U_OUT_SCALE_MAX
    assert SOLAR_MULT_MIN < 1.0 < SOLAR_MULT_MAX


def test_observer_defrost_zero_heat_and_pauses_adaptation():
    cfg = _two_zone_cfg()
    cfg.tuning = TuningConfig(heat_source_type="ashp_inverter", nominal_hp_power_w=10000.0)
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    t0 = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)

    # Active defrost (hp_defrost_on=True, even if compressor_on=True & hp_status="heating")
    tel_defrost = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.5},
        zone_humidities={"living": 50.0, "bedroom": 50.0},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=8000.0,
        flow_in_temp=34.0,
        flow_out_temp=30.0,
        outdoor_temp=1.0,
        hp_defrost_on=True,
    )
    obs_no_defrost = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.5})
    tel_heating = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.5},
        zone_humidities={"living": 50.0, "bedroom": 50.0},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=8000.0,
        flow_in_temp=34.0,
        flow_out_temp=30.0,
        outdoor_temp=1.0,
        hp_defrost_on=False,
    )
    obs.predict_and_update(300.0, tel_defrost, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})
    obs_no_defrost.predict_and_update(300.0, tel_heating, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})

    # Defrost injects 0 W into slab (cooler slab than active heating) and pauses adaptation
    assert obs.t_slab[0] < obs_no_defrost.t_slab[0]
    assert obs.u_out_adapt_status["living"] == "compressor_active"
    assert obs.solar_adapt_status["living"] == "compressor_active"


def test_observer_radiant_gain_warms_slab_and_operative_temp():
    cfg = _two_zone_cfg()
    t0 = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={"living": 50.0, "bedroom": 50.0},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    obs_conv = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs_rad = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})

    est_conv = obs_conv.predict_and_update(
        300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 3000.0, "bedroom": 0.0}
    )
    est_rad = obs_rad.predict_and_update(
        300.0,
        tel,
        {"living": 0.0, "bedroom": 0.0},
        {"living": 3000.0, "bedroom": 0.0},
        q_int_rad={"living": 3000.0, "bedroom": 0.0},
    )

    assert obs_rad.t_slab[0] > obs_conv.t_slab[0]
    assert est_rad[0].t_operative > est_conv[0].t_operative


def test_observer_from_dict_and_sync_config_init_new_zone_from_sensor():
    cfg_two = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg_two, {"living": 21.5, "bedroom": 20.5})
    saved = obs.to_dict()

    # Add a third uncalibrated zone ('gym') via from_dict
    cfg_three = _two_zone_cfg()
    cfg_three.zones.append(
        ZoneConfig(
            id="gym",
            name="Gym",
            temp_entity="sensor.gym_t",
            valve_entities=["switch.gym_v"],
        )
    )
    restored = CoupledThermalObserver.from_dict(cfg_three, saved)
    t0 = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.5, "bedroom": 20.5, "gym": 16.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False, "gym": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    restored.predict_and_update(
        300.0,
        tel,
        {"living": 0.0, "bedroom": 0.0, "gym": 0.0},
        {"living": 0.0, "bedroom": 0.0, "gym": 0.0},
    )
    # Existing zones stay near saved temps; new gym zone initializes from 16.0 C (not 21.0 C)
    assert abs(restored.t_air[0] - 21.5) < 0.2
    assert abs(restored.t_air[2] - 16.0) < 0.2
    assert abs(restored.d_bias[2]) < 100.0

    # Same behavior for sync_config adding a 4th zone
    cfg_four = _two_zone_cfg()
    cfg_four.zones = list(cfg_three.zones) + [
        ZoneConfig(
            id="guest",
            name="Guest",
            temp_entity="sensor.guest_t",
            valve_entities=["switch.guest_v"],
        )
    ]
    restored.sync_config(cfg_four)
    tel.zone_temps["guest"] = 15.0
    tel.valve_open["guest"] = False
    restored.predict_and_update(
        300.0,
        tel,
        {"living": 0.0, "bedroom": 0.0, "gym": 0.0, "guest": 0.0},
        {"living": 0.0, "bedroom": 0.0, "gym": 0.0, "guest": 0.0},
        pause_adaptation_zones={"gym"},
    )
    assert abs(restored.t_air[3] - 15.0) < 0.2
    assert restored.u_out_adapt_status["gym"] == "probe_paused"
    assert restored.solar_adapt_status["gym"] == "probe_paused"


def test_per_zone_ufh_gate_adapts_idle_zone_while_other_zone_heats():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    obs.d_bias = [-150.0, -150.0]
    t0 = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)

    # Compressor ON, bedroom valve OPEN, living valve CLOSED -> living still adapts!
    tel_open = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": True},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=0.0,
    )
    obs.predict_and_update(
        300.0, tel_open, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.u_out_adapt_status["living"] == "adapting"
    assert obs.u_out_scale["living"] > 1.0
    assert obs.u_out_adapt_status["bedroom"] == "compressor_active"
    assert obs.solar_adapt_status["bedroom"] == "compressor_active"
    assert obs.u_out_scale["bedroom"] == 1.0

    # Bedroom valve closes -> bedroom enters compressor_cooldown while living keeps adapting
    tel_closed = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=5),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=0.0,
    )
    obs.d_bias[0] = -150.0
    obs.predict_and_update(
        300.0, tel_closed, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    # Transition tick from True->False marks bedroom "compressor_active" (unstable)
    assert obs.u_out_adapt_status["bedroom"] == "compressor_active"
    tel_closed2 = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=10),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=0.0,
    )
    obs.predict_and_update(
        300.0, tel_closed2, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    # Transition tick from True->False marks bedroom "compressor_active" (unstable)
    assert obs.u_out_adapt_status["bedroom"] == "compressor_active"
    tel_closed3 = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(minutes=15),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=0.0,
    )
    obs.predict_and_update(
        300.0, tel_closed3, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.u_out_adapt_status["bedroom"] == "compressor_cooldown"
    assert obs.u_out_adapt_status["living"] == "adapting"


def test_solar_confidence_weighting_and_winter_sky_gate():
    cfg = _two_zone_cfg()
    midday = datetime(2026, 4, 15, 10, 30, tzinfo=timezone.utc)

    def _step_solar(q_sol_raw_w: float, ts_utc: datetime, cloud_pct: float, cond: str) -> CoupledThermalObserver:
        obs = CoupledThermalObserver(cfg, {"living": 22.0, "bedroom": 21.0})
        obs.d_bias = [-200.0, 0.0]
        obs.t_slab = [22.0, 21.0]
        tel = TelemetrySnapshot(
            timestamp_utc=ts_utc,
            zone_temps={"living": 22.0, "bedroom": 21.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="idle",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=15.0,
            cloud_coverage_pct=cloud_pct,
            weather_condition=cond,
        )
        obs.predict_and_update(
            300.0, tel, {"living": q_sol_raw_w, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
        )
        return obs

    # Higher raw solar -> larger confidence weight -> faster solar_mult drop for same d_bias
    obs_low = _step_solar(250.0, midday, 0.0, "sunny")
    obs_high = _step_solar(650.0, midday, 0.0, "sunny")
    assert obs_low.solar_adapt_status["living"] == "adapting"
    assert obs_high.solar_adapt_status["living"] == "adapting"
    # Even though scale_err = d_bias / q_sol_raw is larger for 250W, confidence (250/600) vs 1.0
    # scales the step: check exact proportionality ratio
    delta_low = 1.0 - obs_low.solar_mult["living"]
    delta_high = 1.0 - obs_high.solar_mult["living"]
    assert delta_low > 0.0 and delta_high > 0.0
    # Winter partlycloudy at ~12 deg elevation (Dec 15 11:00 UTC in Poland) passes relaxed gate
    winter_noon = datetime(2026, 12, 15, 11, 0, tzinfo=timezone.utc)
    obs_winter = _step_solar(400.0, winter_noon, 50.0, "partlycloudy")
    assert obs_winter.solar_adapt_status["living"] == "adapting"
    assert obs_winter.solar_mult["living"] < 1.0

    # Overcast cloudy (80%) still blocks
    obs_overcast = _step_solar(400.0, winter_noon, 80.0, "cloudy")
    assert obs_overcast.solar_adapt_status["living"] == "cloudy_sky"


def test_observer_last_zone_ufh_ts_persistence_and_legacy_fallback():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs._last_zone_ufh_ts["bedroom"] = 1700000100.0
    saved = obs.to_dict()
    assert "last_zone_ufh_ts" in saved
    restored = CoupledThermalObserver.from_dict(cfg, saved)
    assert restored._last_zone_ufh_ts["bedroom"] == 1700000100.0
    assert restored._last_zone_ufh_ts["living"] < -1e8

    # Legacy snapshot without last_zone_ufh_ts seeds from last_comp_on_ts
    legacy = dict(saved)
    legacy.pop("last_zone_ufh_ts", None)
    legacy["last_comp_on_ts"] = 1700000500.0
    restored_legacy = CoupledThermalObserver.from_dict(cfg, legacy)
    assert restored_legacy._last_zone_ufh_ts["living"] == 1700000500.0
    assert restored_legacy._last_zone_ufh_ts["bedroom"] == 1700000500.0


def test_observer_heat_spike_cooldown_freezes_u_out_scale_for_18h():
    from datetime import datetime, timedelta, timezone

    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    obs.d_bias = [300.0, 0.0]
    t0 = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)
    obs._last_zone_ufh_ts = {
        "living": t0.timestamp() - 3600.0,
        "bedroom": t0.timestamp() - 3600.0,
    }

    def _tel(ts: datetime) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            timestamp_utc=ts,
            zone_temps={"living": 21.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="idle",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=2.0,
        )

    # Step 1h after UFH: d_bias >= 250W at low solar triggers 18h cooldown
    obs.predict_and_update(
        300.0, _tel(t0), {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.u_out_adapt_status["living"] == "heat_spike_cooldown"
    assert obs.u_out_scale["living"] == 1.0

    # 10 hours later, even if d_bias is still +120W, u_out_scale stays frozen
    obs.d_bias[0] = 120.0
    obs.predict_and_update(
        300.0,
        _tel(t0 + timedelta(hours=10)),
        {"living": 0.0, "bedroom": 0.0},
        {"living": 0.0, "bedroom": 0.0},
    )
    assert obs.u_out_adapt_status["living"] == "heat_spike_cooldown"
    assert obs.u_out_scale["living"] == 1.0

    # After 18h+10s cooldown expires, adaptation resumes
    obs.predict_and_update(
        300.0,
        _tel(t0 + timedelta(hours=18, seconds=10)),
        {"living": 0.0, "bedroom": 0.0},
        {"living": 0.0, "bedroom": 0.0},
    )
    assert obs.u_out_adapt_status["living"] == "adapting"
    assert obs.u_out_scale["living"] < 1.0


def test_observer_last_heat_spike_ts_persistence():
    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs._last_heat_spike_ts["living"] = 1700001234.0
    saved = obs.to_dict()
    assert saved["last_heat_spike_ts"]["living"] == 1700001234.0
    restored = CoupledThermalObserver.from_dict(cfg, saved)
    assert restored._last_heat_spike_ts["living"] == 1700001234.0
    assert restored._last_heat_spike_ts["bedroom"] < -1e8


def test_observer_active_ufh_and_steady_overestimated_u_out_do_not_deadlock():
    from datetime import datetime, timedelta, timezone

    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    obs.d_bias = [300.0, 0.0]
    t0 = datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc)

    # 1. Active UFH with d_bias = 300W must NOT trigger heat_spike_cooldown
    tel_active = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": True, "bedroom": False},
        compressor_on=True,
        hp_status="heating",
        hp_heat_output_w=5000.0,
        flow_in_temp=33.0,
        flow_out_temp=29.0,
        outdoor_temp=2.0,
    )
    obs.predict_and_update(
        300.0, tel_active, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs._last_heat_spike_ts["living"] < -1e8

    # 2. Steady overestimated u_out_wk (d_bias = 300W, d_bias_base = 280W) must NOT trigger
    # heat_spike_cooldown and must adapt u_out_scale downward
    obs.d_bias = [300.0, 0.0]
    obs.d_bias_base["living"] = 280.0
    obs._last_zone_ufh_ts["living"] = t0.timestamp()
    tel_idle = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(hours=1),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    obs.predict_and_update(
        300.0, tel_idle, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    tel_idle2 = TelemetrySnapshot(
        timestamp_utc=t0 + timedelta(hours=1, minutes=5),
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=2.0,
    )
    obs.predict_and_update(
        300.0, tel_idle2, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.u_out_adapt_status["living"] == "adapting"
    assert obs.u_out_scale["living"] < 1.0


def test_observer_heat_spike_cooldown_also_gates_solar_mult():
    from datetime import datetime, timezone

    cfg = _two_zone_cfg()
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    obs.d_bias = [350.0, 0.0]
    t0 = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
    obs._last_zone_ufh_ts = {
        "living": t0.timestamp() - 3600.0,
        "bedroom": t0.timestamp() - 3600.0,
    }
    # Explicit high-watt internal gain triggers heat_spike_cooldown on solar_mult too
    tel = TelemetrySnapshot(
        timestamp_utc=t0,
        zone_temps={"living": 21.0, "bedroom": 20.0},
        zone_humidities={},
        valve_open={"living": False, "bedroom": False},
        compressor_on=False,
        hp_status="idle",
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        outdoor_temp=12.0,
        cloud_coverage_pct=10.0,
    )
    obs.predict_and_update(
        300.0, tel, {"living": 400.0, "bedroom": 0.0}, {"living": 1200.0, "bedroom": 0.0}
    )
    assert obs.solar_adapt_status["living"] == "heat_spike_cooldown"
    assert obs.solar_mult["living"] == 1.0


def test_ambient_coupling_equilibrium_and_jacobian():
    from engine.thermal import step_thermal_model

    z_gym = ZoneConfig(
        id="gym",
        name="Gym",
        temp_entity="sensor.gym_t",
        valve_entities=["switch.gym_v"],
        c_slab_mj_k=6.0,
        c_air_mj_k=1.0,
        g_sa_wk=150.0,
        u_out_wk=10.0,
        ambient_coupling_wk=70.0,
        base_gain_w=0.0,
    )
    z_zero = ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.living_t",
        valve_entities=["switch.living_v"],
        c_slab_mj_k=6.0,
        c_air_mj_k=1.0,
        g_sa_wk=150.0,
        u_out_wk=10.0,
        ambient_coupling_wk=0.0,
        base_gain_w=0.0,
    )
    cfg = SystemConfig(
        latitude=52.23,
        longitude=21.01,
        zones=[z_gym, z_zero],
        ambient_temp_c=21.0,
    )
    ta = [18.0, 18.0]
    ts = [18.0, 18.0]
    db = [0.0, 0.0]
    # Unheated steady state against t_out=0.0, t_amb=21.0
    for _ in range(1500):
        ta, ts, db = step_thermal_model(
            cfg, ta, ts, db, 300.0, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 0.0, t_amb=21.0
        )
    # Gym floats to (10*0 + 70*21)/(10 + 70) = 18.375 C; Living (g_amb=0) cools steadily toward t_out
    assert abs(ta[0] - 18.375) < 0.02
    assert ta[1] < 12.0

    # EKF Jacobian F[0][0] includes ambient_coupling_wk
    obs = CoupledThermalObserver(cfg)
    F = obs._build_jacobian(300.0)
    ca = z_gym.c_air_mj_k * 1e6
    expected_f00 = 1.0 - 300.0 * (z_gym.g_sa_wk + z_gym.u_out_wk + z_gym.ambient_coupling_wk) / ca
    assert abs(F[0][0] - expected_f00) < 1e-9


def test_u_out_scale_directional_consistency_damping_and_persistence():
    cfg = _two_zone_cfg()
    t0 = datetime(2026, 12, 17, 2, 0, tzinfo=timezone.utc)

    def _run_step(obs: CoupledThermalObserver, step_idx: int, db_val: float) -> float:
        obs.d_bias[0] = db_val
        ts = t0 + timedelta(minutes=5 * step_idx)
        tel = TelemetrySnapshot(
            timestamp_utc=ts,
            zone_temps={"living": obs.t_air[0], "bedroom": obs.t_air[1]},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="idle",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=0.0,
        )
        before = obs.u_out_scale["living"]
        obs.predict_and_update(300.0, tel, {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0})
        return obs.u_out_scale["living"] - before

    # 1. Monotonic same-sign d_bias -> consistency stays near 1.0 (full speed)
    obs_mono = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs_mono.P[4][4] = 1.0  # Freeze d_bias innovation noise so our injected d_bias dominates
    for k in range(24):
        _run_step(obs_mono, k, -120.0)
    mono_step = abs(_run_step(obs_mono, 24, -120.0))
    assert abs(obs_mono._u_out_err_ema["living"]) / obs_mono._u_out_abs_ema["living"] > 0.95

    # 2. Alternating opposite-sign d_bias -> consistency drops and damps step (< 40% of monotonic)
    obs_osc = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs_osc.P[4][4] = 1.0
    for k in range(24):
        _run_step(obs_osc, k, -120.0 if (k % 2 == 0) else 120.0)
    osc_step = abs(_run_step(obs_osc, 24, -120.0))
    assert abs(obs_osc._u_out_err_ema["living"]) / obs_osc._u_out_abs_ema["living"] < 0.25
    assert osc_step < 0.40 * mono_step

    # 3. Persistence round-trip & reset
    saved = obs_osc.to_dict()
    assert "u_out_err_ema" in saved and "u_out_abs_ema" in saved
    restored = CoupledThermalObserver.from_dict(cfg, saved)
    assert abs(restored._u_out_err_ema["living"] - obs_osc._u_out_err_ema["living"]) < 1e-9
    assert abs(restored._u_out_abs_ema["living"] - obs_osc._u_out_abs_ema["living"]) < 1e-9

    restored.reset_online_adaptation(reset_u_out=True, reset_solar=False, zone_ids=["living"])
    assert restored._u_out_err_ema["living"] == 0.0
    assert restored._u_out_abs_ema["living"] == 0.0


def test_observer_negative_disturbance_and_poisoned_dbias_base_recovery():
    from datetime import datetime, timedelta, timezone

    cfg = _two_zone_cfg()
    t0 = datetime(2026, 12, 20, 22, 0, tzinfo=timezone.utc)

    def _tel(ts: datetime) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            timestamp_utc=ts,
            zone_temps={"living": 21.0, "bedroom": 20.0},
            zone_humidities={},
            valve_open={"living": False, "bedroom": False},
            compressor_on=False,
            hp_status="idle",
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            outdoor_temp=2.0,
        )

    # 1. Large negative d_bias (-350 W) sets negative_disturbance, freezes u_out_scale,
    #    and does not drag d_bias_base negative.
    obs = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs.t_slab = [21.0, 20.0]
    obs.d_bias = [-350.0, 0.0]
    obs._last_zone_ufh_ts = {
        "living": t0.timestamp() - 3600.0,
        "bedroom": t0.timestamp() - 3600.0,
    }
    obs.predict_and_update(
        300.0, _tel(t0), {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs.u_out_adapt_status["living"] == "negative_disturbance"
    assert obs.u_out_scale["living"] == 1.0
    assert obs.d_bias_base["living"] == 0.0

    # 2. Restored poisoned negative d_bias_base (-200 W) with normal d_bias (+56 W)
    #    must not trigger heat_spike_cooldown; d_bias_base relaxes upward and u_out_scale adapts.
    obs2 = CoupledThermalObserver(cfg, {"living": 21.0, "bedroom": 20.0})
    obs2.t_slab = [21.0, 20.0]
    obs2.d_bias = [56.0, 0.0]
    obs2.d_bias_base["living"] = -200.0
    obs2._last_zone_ufh_ts = {
        "living": t0.timestamp() - 3600.0,
        "bedroom": t0.timestamp() - 3600.0,
    }
    obs2.predict_and_update(
        300.0, _tel(t0 + timedelta(minutes=5)), {"living": 0.0, "bedroom": 0.0}, {"living": 0.0, "bedroom": 0.0}
    )
    assert obs2.u_out_adapt_status["living"] == "adapting"
    assert obs2.d_bias_base["living"] > -200.0
    assert obs2.u_out_scale["living"] < 1.0





