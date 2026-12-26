"""Pure-engine tests for Golden Episodes harvesting, storage, and calibration."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
COMP_ROOT = ROOT / "custom_components" / "hydronic_mpc"
if str(COMP_ROOT) not in sys.path:
    sys.path.insert(0, str(COMP_ROOT))

import pytest

from engine.calibration import (
    CalibrationDataset,
    CalibrationOptions,
    _detect_unmodeled_disturbances,
    fit_thermal_model,
)
from engine.episodes import (
    BUCKET_CAPS,
    GoldenEpisode,
    GoldenEpisodeLibrary,
    compute_topology_hash,
    extract_candidate_episodes,
)
from engine.models import SystemConfig, TuningConfig, ZoneConfig
from engine.thermal import step_thermal_model


def _make_config(with_gym: bool = False) -> SystemConfig:
    zones = [
        ZoneConfig(
            id="living",
            name="Living",
            temp_entity="sensor.living_t",
            valve_entities=["switch.living_v"],
            hydraulic_weight=3.0,
            c_slab_mj_k=8.0,
            c_air_mj_k=1.5,
            g_sa_wk=200.0,
            u_out_wk=25.0,
            base_gain_w=40.0,
            fallback_solar_area_m2=1.5,
        ),
        ZoneConfig(
            id="bedroom",
            name="Bedroom",
            temp_entity="sensor.bedroom_t",
            valve_entities=["switch.bedroom_v"],
            hydraulic_weight=2.0,
            c_slab_mj_k=6.0,
            c_air_mj_k=1.2,
            g_sa_wk=150.0,
            u_out_wk=18.0,
            base_gain_w=30.0,
            fallback_solar_area_m2=1.0,
        ),
    ]
    if with_gym:
        zones.append(
            ZoneConfig(
                id="gym",
                name="Gym",
                temp_entity="sensor.gym_t",
                valve_entities=["switch.gym_v"],
                hydraulic_weight=1.5,
                c_slab_mj_k=5.0,
                c_air_mj_k=1.0,
                g_sa_wk=130.0,
                u_out_wk=15.0,
                base_gain_w=20.0,
            )
        )
    return SystemConfig(
        latitude=52.2,
        longitude=21.0,
        zones=zones,
        tuning=TuningConfig(always_on_weight=0.0, nominal_hp_power_w=5000.0),
    )


def _simulate_dataset(
    config: SystemConfig,
    *,
    hours: int,
    start_ts: float = 1_700_000_000.0,
    dt_s: float = 300.0,
    t_out_fn=None,
    ghi_fn=None,
    q_int_fn=None,
    valve_fn=None,
    inject_spike_at_step: int | None = None,
) -> CalibrationDataset:
    n_steps = int(round(hours * 3600.0 / dt_s))
    n = len(config.zones)
    ta = [21.0] * n
    ts = [22.2] * n
    timestamps: list[float] = []
    t_meas: list[list[float | None]] = []
    valve_open: list[list[bool]] = []
    uncontrolled_open: list[list[bool]] = []
    hp_heat_w: list[float] = []
    t_out_list: list[float] = []
    q_sol_base: list[list[float]] = []
    ghi_eff: list[float] = []
    q_int_list: list[list[float]] = []
    valid_step: list[bool] = []

    for step in range(n_steps):
        ts_now = start_ts + step * dt_s
        timestamps.append(ts_now)
        t_out = float(t_out_fn(step) if t_out_fn else 2.0)
        ghi = float(ghi_fn(step) if ghi_fn else 0.0)
        vo = list(valve_fn(step) if valve_fn else [step % 24 < 8, step % 36 < 10])
        q_int = list(q_int_fn(step) if q_int_fn else [0.0] * n)
        hp_w = 4500.0 if any(vo) else 0.0

        t_meas_step = [round(v, 3) for v in ta]
        if inject_spike_at_step is not None and inject_spike_at_step <= step < inject_spike_at_step + 6:
            t_meas_step[0] += 1.5 * (step - inject_spike_at_step + 1) / 6.0

        t_meas.append(t_meas_step)
        valve_open.append(vo)
        uncontrolled_open.append([])
        hp_heat_w.append(hp_w)
        t_out_list.append(t_out)
        q_sol_base.append([ghi * z.fallback_solar_area_m2 * 0.25 for z in config.zones])
        ghi_eff.append(ghi)
        q_int_list.append(q_int)
        valid_step.append(True)

        q_hyd = [0.0] * n
        open_w = sum(z.hydraulic_weight for i, z in enumerate(config.zones) if vo[i])
        if open_w > 0.0 and hp_w > 0.0:
            for i, z in enumerate(config.zones):
                if vo[i]:
                    q_hyd[i] = hp_w * (z.hydraulic_weight / open_w)
        q_sol_t = q_sol_base[-1]
        ta, ts, _ = step_thermal_model(
            config,
            ta,
            ts,
            [0.0] * n,
            dt_s,
            q_hyd,
            q_sol_t,
            q_int,
            t_out,
        )

    return CalibrationDataset(
        dt_s=dt_s,
        timestamps=timestamps,
        t_meas=t_meas,
        valve_open=valve_open,
        uncontrolled_open=uncontrolled_open,
        hp_heat_w=hp_heat_w,
        t_out=t_out_list,
        q_sol_base=q_sol_base,
        ghi_eff=ghi_eff,
        q_int=q_int_list,
        valid_step=valid_step,
        has_heat_output_sensor=True,
    )


def test_episode_compact_roundtrip() -> None:
    cfg = _make_config()
    ds = _simulate_dataset(cfg, hours=24)
    eps = extract_candidate_episodes(ds, cfg, pre_quiet_hours=0)
    assert len(eps) == 1
    ep = eps[0]
    raw = ep.to_dict()
    restored = GoldenEpisode.from_dict(raw)

    assert restored.episode_id == ep.episode_id
    assert restored.n_steps == ep.n_steps == 288
    assert restored.bucket == ep.bucket
    assert restored.topology_hash == ep.topology_hash
    assert restored.valve_open == ep.valve_open
    assert restored.valid_step == ep.valid_step
    for t in range(ep.n_steps):
        for i in range(len(cfg.zones)):
            assert abs((restored.t_meas[t][i] or 0.0) - (ep.t_meas[t][i] or 0.0)) <= 0.011
        assert abs(restored.t_out[t] - ep.t_out[t]) <= 0.11


def test_pre_episode_quiet_margin_and_pocket_extraction() -> None:
    cfg = _make_config()
    # 5 days (120h): fireplace burn at h=6..10 and h=90..94.
    # Clean pocket with 24h quiet margin after h=10 starts at h=34..90 (56h clean).
    def q_int_fn(step: int) -> list[float]:
        h = step / 12.0
        if (6.0 <= h < 10.0) or (90.0 <= h < 94.0):
            return [3500.0, 0.0]
        return [0.0, 0.0]

    ds = _simulate_dataset(cfg, hours=120, q_int_fn=q_int_fn)
    eps = extract_candidate_episodes(ds, cfg, pre_quiet_hours=24)
    assert len(eps) >= 1
    burn1_end_ts = ds.timestamps[0] + 10.0 * 3600.0
    burn2_start_ts = ds.timestamps[0] + 90.0 * 3600.0
    for ep in eps:
        assert ep.start_ts >= burn1_end_ts + 24.0 * 3600.0 - 1.0
        assert ep.end_ts <= burn2_start_ts + 1.0


def test_contiguous_stitching_vs_gap_sentinel_and_boundary_safety() -> None:
    cfg = _make_config()
    ds = _simulate_dataset(cfg, hours=48)
    # Extract two back-to-back 24h episodes manually and stitch them:
    # gap == 0 -> no sentinel, forms 576 contiguous steps (48h).
    eps = extract_candidate_episodes(ds, cfg, stride_hours=24, pre_quiet_hours=0)
    assert len(eps) == 2
    lib = GoldenEpisodeLibrary(episodes=eps)
    merged_contig, n_used, hours_used = lib.to_calibration_dataset(
        cfg, has_heat_output_sensor=True
    )
    assert merged_contig is not None
    assert n_used == 2
    assert hours_used == pytest.approx(48.0)
    assert len(merged_contig.timestamps) == 576
    assert all(merged_contig.valid_step)

    # Now separate ep2 by 6 hours -> sentinel inserted, and _detect_unmodeled_disturbances
    # must NOT bleed across the valid_step=False sentinel.
    ep1, ep2 = eps[0], eps[1]
    ep2_shifted = GoldenEpisode.from_dict(ep2.to_dict())
    ep2_shifted.start_ts += 6 * 3600.0
    ep2_shifted.end_ts += 6 * 3600.0
    # Make ep2 start warmer than ep1 end (+3 C offset) to test cross-boundary lookback immunity
    for k in range(ep2_shifted.n_steps):
        if ep2_shifted.t_meas[k][0] is not None:
            ep2_shifted.t_meas[k][0] = round(ep2_shifted.t_meas[k][0] + 3.0, 2)
    lib_gap = GoldenEpisodeLibrary(episodes=[ep1, ep2_shifted])
    merged_gap, n_gap, _ = lib_gap.to_calibration_dataset(
        cfg, has_heat_output_sensor=True
    )
    assert merged_gap is not None
    assert n_gap == 2
    assert len(merged_gap.timestamps) == 577
    assert merged_gap.valid_step[288] is False

    zlm, _, auto_h = _detect_unmodeled_disturbances(cfg, merged_gap)
    assert auto_h == 0.0
    assert zlm is not None and all(zlm[289])


def test_bucket_caps_eviction_and_topology_filter() -> None:
    cfg = _make_config(with_gym=False)
    topo = compute_topology_hash(cfg, True)
    ds = _simulate_dataset(cfg, hours=24)
    base_ep = extract_candidate_episodes(ds, cfg, pre_quiet_hours=0)[0]

    lib = GoldenEpisodeLibrary()
    # Admit 6 cold_night episodes with increasing scores -> cap is 4, lowest 2 evicted
    for idx in range(6):
        raw = base_ep.to_dict()
        raw["episode_id"] = f"ep_cn_{idx}"
        raw["start_ts"] = base_ep.start_ts + idx * 48 * 3600.0
        raw["end_ts"] = raw["start_ts"] + 24 * 3600.0
        raw["bucket"] = "cold_night"
        raw["score"] = 50.0 + idx * 5.0
        lib.admit([GoldenEpisode.from_dict(raw)], topo)

    compat = lib.compatible_episodes(topo)
    assert len(compat) == BUCKET_CAPS["cold_night"] == 4
    assert min(ep.score for ep in compat) == pytest.approx(60.0)

    # Adding Gym changes topology hash -> old episodes are safely skipped
    cfg_gym = _make_config(with_gym=True)
    topo_gym = compute_topology_hash(cfg_gym, True)
    assert topo_gym != topo
    merged_gym, n_gym, h_gym = lib.to_calibration_dataset(
        cfg_gym, has_heat_output_sensor=True
    )
    assert merged_gym is None
    assert n_gym == 0
    assert h_gym == 0.0


def test_fit_thermal_model_on_disjoint_golden_episodes() -> None:
    cfg = _make_config()
    lib = GoldenEpisodeLibrary()
    # Create 4 disjoint 24h episodes across 2 weeks with different valve combos
    for idx in range(4):
        def _vf(step: int, seed: int = idx) -> list[bool]:
            phase = (step + seed * 7) % 36
            if phase < 12:
                return [True, False]
            if phase < 24:
                return [False, True]
            return [True, True]

        ds = _simulate_dataset(
            cfg,
            hours=24,
            start_ts=1_700_000_000.0 + idx * 72 * 3600.0,
            t_out_fn=lambda _s, i=idx: -2.0 + i * 2.5,
            ghi_fn=lambda s: 320.0 if 108 <= (s % 288) <= 180 else 0.0,
            valve_fn=_vf,
        )
        cands = extract_candidate_episodes(ds, cfg, pre_quiet_hours=0)
        assert len(cands) == 1
        # Force distinct non-overlapping storage across buckets
        cands[0].bucket = "cold_night" if idx < 2 else "active_heating"
        lib.admit(cands, cands[0].topology_hash)

    merged, n_used, hours_used = lib.to_calibration_dataset(
        cfg, has_heat_output_sensor=True
    )
    assert merged is not None
    assert n_used == 4
    assert hours_used == pytest.approx(96.0)

    # Perturb priors and verify fit_thermal_model succeeds and produces train + val windows
    perturbed = _make_config()
    perturbed.zones[0].u_out_wk = 35.0
    perturbed.zones[1].u_out_wk = 12.0
    opts = CalibrationOptions(
        n_iters=40,
        fit_couplings=False,
        fit_pass_through=False,
        window_hours=24,
        window_stride_hours=24,
    )
    res = fit_thermal_model(perturbed, merged, opts)
    assert res.success is True
    assert res.calibrated_metrics is not None
    assert res.calibrated_metrics.rolling_4h_rmse_c < 0.25


def test_golden_episode_t_amb_round_trip_and_mixed_merge():
    cfg = _make_config()
    cfg.ambient_temp_c = 20.8
    ds_with = _simulate_dataset(
        cfg,
        hours=24,
        start_ts=1_700_000_000.0,
        t_out_fn=lambda _s: 0.0,
        ghi_fn=lambda s: 200.0 if 108 <= (s % 288) <= 180 else 0.0,
        valve_fn=lambda s: [((s // 12) % 2) == 0, ((s // 12) % 2) == 1],
    )
    ds_with.t_amb = [20.5 + 0.01 * (t % 10) for t in range(len(ds_with.timestamps))]
    eps_with = extract_candidate_episodes(ds_with, cfg, pre_quiet_hours=0)
    assert len(eps_with) == 1
    assert eps_with[0].t_amb is not None

    # Round-trip serialization preserves t_amb
    restored = GoldenEpisode.from_dict(eps_with[0].to_dict())
    assert restored.t_amb is not None
    assert len(restored.t_amb) == len(eps_with[0].t_amb)

    # Mixed merge: one episode with t_amb + one legacy episode without t_amb
    ds_no = _simulate_dataset(
        cfg,
        hours=24,
        start_ts=ds_with.timestamps[-1] + 86400.0,
        t_out_fn=lambda _s: 2.0,
        ghi_fn=lambda s: 200.0 if 108 <= (s % 288) <= 180 else 0.0,
        valve_fn=lambda s: [((s // 12) % 2) == 0, ((s // 12) % 2) == 1],
    )
    eps_no = extract_candidate_episodes(ds_no, cfg, pre_quiet_hours=0)
    assert len(eps_no) == 1
    assert eps_no[0].t_amb is None

    lib = GoldenEpisodeLibrary()
    eps_no[0].bucket = "active_heating"
    lib.admit([restored], restored.topology_hash)
    lib.admit(eps_no, eps_no[0].topology_hash)
    merged, n_used, _ = lib.to_calibration_dataset(cfg, has_heat_output_sensor=True)
    assert merged is not None
    assert n_used == 2
    assert merged.t_amb is not None
    assert len(merged.t_amb) == len(merged.timestamps)


def test_high_watt_duration_gate_allows_brief_spike_blocks_sustained_burn() -> None:
    """Spikes < 30 min do not veto episodes; sustained >= 30 min events do."""
    cfg = _make_config()

    # Brief 15-min (3 steps at 5-min dt) >= 1500 W spike in the middle of a 24h window.
    def brief_spike_fn(step: int) -> list[float]:
        if 100 <= step < 103:
            return [1650.0, 0.0]
        return [0.0, 0.0]

    ds_brief = _simulate_dataset(cfg, hours=24, q_int_fn=brief_spike_fn)
    eps_brief = extract_candidate_episodes(ds_brief, cfg, pre_quiet_hours=0)
    assert len(eps_brief) == 1

    # Sustained 30-min (6 steps) >= 1500 W event vetoes the 24h window.
    def sustained_burn_fn(step: int) -> list[float]:
        if 100 <= step < 106:
            return [1650.0, 0.0]
        return [0.0, 0.0]

    ds_sustained = _simulate_dataset(cfg, hours=24, q_int_fn=sustained_burn_fn)
    eps_sustained = extract_candidate_episodes(ds_sustained, cfg, pre_quiet_hours=0)
    assert eps_sustained == []

    # Same 30-min event inside the 24h pre-quiet margin also vetoes the following 24h episode.
    ds_pre = _simulate_dataset(cfg, hours=48, q_int_fn=sustained_burn_fn)
    eps_pre = extract_candidate_episodes(ds_pre, cfg, pre_quiet_hours=24)
    assert eps_pre == []


def test_cooldown_mask_not_double_stacked_with_pre_quiet_margin() -> None:
    """18h cooldown tails on base_zlm/auto_spike_step must not stack into a 42h lockout."""
    cfg = _make_config()

    # Case A: Fireplace burn at h=6..10 with 18h cooldown in zone_loss_mask (h=6..28).
    # Episode starting at h=36 (26h after burn end, 8h after cooldown end) must be admitted.
    def q_int_fn(step: int) -> list[float]:
        h = step / 12.0
        if 6.0 <= h < 10.0:
            return [3500.0, 0.0]
        return [0.0, 0.0]

    ds_a = _simulate_dataset(cfg, hours=64, q_int_fn=q_int_fn)
    n_steps = len(ds_a.timestamps)
    ds_a.zone_loss_mask = [
        [not (6 * 12 <= t < 28 * 12), True] for t in range(n_steps)
    ]
    eps_a = extract_candidate_episodes(ds_a, cfg, pre_quiet_hours=24)
    assert len(eps_a) >= 1
    burn_end_ts = ds_a.timestamps[0] + 10.0 * 3600.0
    for ep in eps_a:
        assert ep.start_ts >= burn_end_ts + 24.0 * 3600.0 - 1.0

    # Case B: Unmodeled +1.5 C spike at h=9..10 (valve closed) triggers auto_spike_step
    # with 1h lookback + 18h cooldown (h=8..28). Episode starting at h=36 must be admitted.
    ds_b = _simulate_dataset(
        cfg,
        hours=64,
        valve_fn=lambda step: [
            False if 9 * 12 <= step < 10 * 12 else (step % 24 < 8),
            step % 36 < 10,
        ],
    )
    for k in range(9 * 12, 10 * 12):
        frac = (k - 9 * 12 + 1) / 12.0
        if ds_b.t_meas[k][0] is not None:
            ds_b.t_meas[k][0] = round(ds_b.t_meas[k][0] + 1.5 * frac, 3)
    # Keep the elevated reading briefly so the 1h rise check sees >= 1.1 C at h=10.
    if ds_b.t_meas[10 * 12][0] is not None:
        ds_b.t_meas[10 * 12][0] = round(ds_b.t_meas[10 * 12][0] + 1.5, 3)

    eps_b = extract_candidate_episodes(ds_b, cfg, pre_quiet_hours=24)
    assert len(eps_b) >= 1
    spike_end_ts = ds_b.timestamps[0] + 10.0 * 3600.0
    for ep in eps_b:
        assert ep.start_ts >= spike_end_ts + 24.0 * 3600.0 - 1.0


def test_modeled_gain_does_not_false_trigger_2h_disturbance_after_cooldown() -> None:
    """A room holding/cooling after a modeled >=500W gain must not trigger rise_2h."""
    cfg = _make_config()

    # Valve closed in zone 0; 1000W modeled gain runs for 30 min at h=6.0..6.5.
    def q_int_fn(step: int) -> list[float]:
        if 6 * 12 <= step < 6 * 12 + 6:
            return [1000.0, 0.0]
        return [0.0, 0.0]

    ds = _simulate_dataset(
        cfg,
        hours=24,
        q_int_fn=q_int_fn,
        valve_fn=lambda step: [False, step % 36 < 10],
    )
    # Inject a realistic +0.9 C rise during the modeled gain, then gently cool from
    # h=7.0 onward so around h=7.7..8.0 rise_2h >= 0.75 while rise_1h <= 0.0.
    for k in range(6 * 12, len(ds.timestamps)):
        if ds.t_meas[k][0] is None:
            continue
        if k < 7 * 12:
            frac = (k - 6 * 12 + 1) / 12.0
            ds.t_meas[k][0] = round(ds.t_meas[k][0] + 0.9 * frac, 3)
        else:
            drop = min(0.25, (k - 7 * 12) * 0.01)
            ds.t_meas[k][0] = round(ds.t_meas[k][0] + 0.9 - drop, 3)

    _, _, auto_h = _detect_unmodeled_disturbances(cfg, ds)
    assert auto_h == 0.0


def test_2h_stride_captures_tight_26h_clean_pocket() -> None:
    """Default 2h stride finds a 26h clean pocket misaligned with a 6h grid."""
    cfg = _make_config()

    # Disturbance 1 ends at h=7 -> 24h quiet margin ends at h=31.
    # Disturbance 2 starts at h=57 -> clean pocket is h=31..57 (26h).
    # A 6h stride checks s=30 (too early) and s=36 (ends at 60 -> overlaps burn 2).
    # Default 2h stride checks s=32 (ends at 56 <= 57 -> admitted).
    def q_int_fn(step: int) -> list[float]:
        h = step / 12.0
        if (6.0 <= h < 7.0) or (57.0 <= h < 58.0):
            return [3500.0, 0.0]
        return [0.0, 0.0]

    ds = _simulate_dataset(cfg, hours=72, q_int_fn=q_int_fn)
    eps_6h = extract_candidate_episodes(ds, cfg, stride_hours=6, pre_quiet_hours=24)
    assert eps_6h == []

    eps_2h = extract_candidate_episodes(ds, cfg, pre_quiet_hours=24)
    assert len(eps_2h) == 1
    burn1_end_ts = ds.timestamps[0] + 7.0 * 3600.0
    burn2_start_ts = ds.timestamps[0] + 57.0 * 3600.0
    assert eps_2h[0].start_ts >= burn1_end_ts + 24.0 * 3600.0 - 1.0
    assert eps_2h[0].end_ts <= burn2_start_ts + 1.0


def test_winter_bucketing_populates_high_solar_and_balances_cold_night() -> None:
    """Sunny heating days go to high_solar; cold cloudy heating days balance across cold_night & active_heating."""
    cfg = _make_config(with_gym=False)
    topo = compute_topology_hash(cfg, True)

    def _vf(step: int) -> list[bool]:
        phase = step % 36
        if phase < 12:
            return [True, False]
        if phase < 24:
            return [False, True]
        return [True, True]

    # 1. Sunny winter heating day -> high_solar (not swallowed by active_heating)
    ds_sun = _simulate_dataset(
        cfg,
        hours=24,
        start_ts=1_700_000_000.0,
        t_out_fn=lambda _s: 2.0,
        ghi_fn=lambda s: 350.0 if 96 <= (s % 288) <= 180 else 0.0,
        valve_fn=_vf,
    )
    cands_sun = extract_candidate_episodes(ds_sun, cfg, pre_quiet_hours=0)
    assert len(cands_sun) == 1
    assert cands_sun[0].bucket == "high_solar"

    # 2. 6 cold cloudy winter heating days -> balanced across active_heating and cold_night
    lib = GoldenEpisodeLibrary()
    for idx in range(6):
        ds_cold = _simulate_dataset(
            cfg,
            hours=24,
            start_ts=1_700_500_000.0 + idx * 48 * 3600.0,
            t_out_fn=lambda _s: -1.0,
            ghi_fn=lambda _s: 20.0,
            valve_fn=_vf,
        )
        cands = extract_candidate_episodes(ds_cold, cfg, pre_quiet_hours=0)
        assert len(cands) == 1
        lib.admit(cands, topo)

    counts = lib.bucket_counts(topo)
    assert counts["active_heating"] == 3
    assert counts["cold_night"] == 3
    assert len(lib.compatible_episodes(topo)) == 6


def test_reharvest_overlapping_episodes_preserves_bucket_balance_and_caps() -> None:
    """Re-harvesting identical overlapping days must not drain cold_night or exceed BUCKET_CAPS."""
    cfg = _make_config(with_gym=False)
    topo = compute_topology_hash(cfg, True)

    def _vf(step: int) -> list[bool]:
        phase = step % 36
        if phase < 12:
            return [True, False]
        if phase < 24:
            return [False, True]
        return [True, True]

    datasets = [
        _simulate_dataset(
            cfg,
            hours=24,
            start_ts=1_701_000_000.0 + idx * 48 * 3600.0,
            t_out_fn=lambda _s: -1.0,
            ghi_fn=lambda _s: 20.0,
            valve_fn=_vf,
        )
        for idx in range(8)
    ]

    lib = GoldenEpisodeLibrary()
    for ds in datasets:
        cands = extract_candidate_episodes(ds, cfg, pre_quiet_hours=0)
        assert len(cands) == 1
        lib.admit(cands, topo)

    counts_1 = lib.bucket_counts(topo)
    assert counts_1["active_heating"] == BUCKET_CAPS["active_heating"] == 4
    assert counts_1["cold_night"] == BUCKET_CAPS["cold_night"] == 4

    # Re-harvest the exact same 8 days
    for ds in datasets:
        cands = extract_candidate_episodes(ds, cfg, pre_quiet_hours=0)
        assert len(cands) == 1
        lib.admit(cands, topo)

    counts_2 = lib.bucket_counts(topo)
    assert counts_2["cold_night"] == 4
    assert counts_2["active_heating"] == 4
    for b, cnt in counts_2.items():
        assert cnt <= BUCKET_CAPS[b]






