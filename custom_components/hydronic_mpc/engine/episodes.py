"""Golden Episodes harvester, stratified library, and dataset merger.

Pure-Python module (no Home Assistant imports). Extracts clean, high-excitation
24-hour thermal episodes from historical ``CalibrationDataset`` traces, stores them
in a compact stratified 4-bucket library, and stitches compatible episodes into
``CalibrationDataset`` objects for ``fit_thermal_model``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any

from .calibration import CalibrationDataset, _detect_unmodeled_disturbances
from .models import SystemConfig

EPISODE_HOURS = 24
EPISODE_STRIDE_HOURS = 2
PRE_EPISODE_QUIET_HOURS = 24
MASK_COOLDOWN_HOURS = 18
MAX_EPISODES = 12

BUCKET_CAPS: dict[str, int] = {
    "cold_night": 4,
    "active_heating": 4,
    "high_solar": 2,
    "general_clean": 2,
}
BUCKET_ORDER: tuple[str, ...] = (
    "cold_night",
    "active_heating",
    "high_solar",
    "general_clean",
)


def compute_topology_hash(config: SystemConfig, has_heat_output_sensor: bool) -> str:
    """Compute a deterministic short hash of the zone/sensor/window topology.

    Any change to controlled zones, their temperature sensors, uncontrolled zones,
    window definitions, or heat-output sensor presence invalidates old episodes so
    misaligned columns are never merged into calibration.
    """
    payload = {
        "zones": [(z.id, z.temp_entity) for z in config.zones],
        "uncontrolled": [u.id for u in config.uncontrolled_zones],
        "windows": sorted(
            (w.zone_id, round(w.azimuth_deg, 1), round(w.area_m2, 3))
            for w in config.windows
        ),
        "has_heat_output_sensor": bool(has_heat_output_sensor),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _pack_bool_list(flags: list[bool]) -> list[int]:
    """Pack a flat list of booleans into 30-bit integer chunks."""
    chunks: list[int] = []
    acc = 0
    bit = 0
    for f in flags:
        if f:
            acc |= 1 << bit
        bit += 1
        if bit == 30:
            chunks.append(acc)
            acc = 0
            bit = 0
    if bit > 0:
        chunks.append(acc)
    return chunks


def _unpack_bool_list(chunks: list[int], length: int) -> list[bool]:
    """Unpack 30-bit integer chunks back into a boolean list of ``length``."""
    out = [False] * length
    for idx in range(length):
        c_idx = idx // 30
        b_idx = idx % 30
        if c_idx < len(chunks):
            out[idx] = bool((chunks[c_idx] >> b_idx) & 1)
    return out


def _pack_bool_matrix(rows: list[list[bool]]) -> list[int]:
    """Pack each row of booleans into a single integer bitmask."""
    masks: list[int] = []
    for row in rows:
        m = 0
        for i, val in enumerate(row):
            if val:
                m |= 1 << i
        masks.append(m)
    return masks


def _unpack_bool_matrix(masks: list[int], width: int) -> list[list[bool]]:
    """Unpack integer bitmasks back into ``[T][width]`` boolean rows."""
    return [[bool((m >> i) & 1) for i in range(width)] for m in masks]


def _round_opt(val: float | None, ndigits: int) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


@dataclass
class GoldenEpisode:
    """A clean, high-excitation 24-hour historical calibration episode."""

    episode_id: str
    start_ts: float
    end_ts: float
    dt_s: float
    n_steps: int
    bucket: str
    score: float
    topology_hash: str
    zone_ids: list[str]
    uncontrolled_zone_ids: list[str]
    has_heat_output_sensor: bool
    metrics: dict[str, Any]
    t_meas: list[list[float | None]]
    valve_open: list[list[bool]]
    uncontrolled_open: list[list[bool]]
    hp_heat_w: list[float]
    t_out: list[float]
    q_sol_base: list[list[float]]
    ghi_eff: list[float]
    q_int: list[list[float]]
    valid_step: list[bool]
    zone_loss_mask: list[list[bool]] | None = None
    air_track_zones: list[list[bool]] | None = None
    q_int_rad: list[list[float]] | None = None
    t_amb: list[float] | None = None
    alt_buckets: dict[str, float] = field(default_factory=dict, repr=False, compare=False)

    def overlaps(self, start_ts: float, end_ts: float) -> bool:
        """Return True if this episode's time span overlaps [start_ts, end_ts]."""
        return not (self.end_ts <= start_ts or self.start_ts >= end_ts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a compact JSON-friendly dict for HA .storage."""
        has_rad = self.q_int_rad is not None and any(
            abs(v) > 0.5 for row in self.q_int_rad for v in row
        )
        data: dict[str, Any] = {
            "episode_id": self.episode_id,
            "start_ts": round(self.start_ts, 3),
            "end_ts": round(self.end_ts, 3),
            "dt_s": round(self.dt_s, 3),
            "n_steps": self.n_steps,
            "bucket": self.bucket,
            "score": round(self.score, 4),
            "topology_hash": self.topology_hash,
            "zone_ids": list(self.zone_ids),
            "uncontrolled_zone_ids": list(self.uncontrolled_zone_ids),
            "has_heat_output_sensor": bool(self.has_heat_output_sensor),
            "metrics": dict(self.metrics),
            "t_meas": [[_round_opt(v, 2) for v in row] for row in self.t_meas],
            "valve_open": _pack_bool_matrix(self.valve_open),
            "uncontrolled_open": _pack_bool_matrix(self.uncontrolled_open),
            "hp_heat_w": [int(round(v)) for v in self.hp_heat_w],
            "t_out": [round(float(v), 1) for v in self.t_out],
            "q_sol_base": [[int(round(v)) for v in row] for row in self.q_sol_base],
            "ghi_eff": [int(round(v)) for v in self.ghi_eff],
            "q_int": [[int(round(v)) for v in row] for row in self.q_int],
            "valid_step": _pack_bool_list(self.valid_step),
        }
        if self.zone_loss_mask is not None:
            data["zone_loss_mask"] = _pack_bool_matrix(self.zone_loss_mask)
        if self.air_track_zones is not None:
            data["air_track_zones"] = _pack_bool_matrix(self.air_track_zones)
        if has_rad and self.q_int_rad is not None:
            data["q_int_rad"] = [[int(round(v)) for v in row] for row in self.q_int_rad]
        if self.t_amb is not None:
            data["t_amb"] = [round(float(v), 2) for v in self.t_amb]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenEpisode:
        """Deserialize a GoldenEpisode from compact dict storage."""
        n_steps = int(data["n_steps"])
        zone_ids = [str(z) for z in data.get("zone_ids", [])]
        unctrl_ids = [str(u) for u in data.get("uncontrolled_zone_ids", [])]
        nz = len(zone_ids)
        nu = len(unctrl_ids)
        zlm_raw = data.get("zone_loss_mask")
        atz_raw = data.get("air_track_zones")
        rad_raw = data.get("q_int_rad")
        t_amb_raw = data.get("t_amb")
        return cls(
            episode_id=str(data["episode_id"]),
            start_ts=float(data["start_ts"]),
            end_ts=float(data["end_ts"]),
            dt_s=float(data["dt_s"]),
            n_steps=n_steps,
            bucket=str(data.get("bucket", "general_clean")),
            score=float(data.get("score", 0.0)),
            topology_hash=str(data["topology_hash"]),
            zone_ids=zone_ids,
            uncontrolled_zone_ids=unctrl_ids,
            has_heat_output_sensor=bool(data.get("has_heat_output_sensor", False)),
            metrics=dict(data.get("metrics", {})),
            t_meas=[
                [float(v) if v is not None else None for v in row]
                for row in data["t_meas"]
            ],
            valve_open=_unpack_bool_matrix(data["valve_open"], nz),
            uncontrolled_open=_unpack_bool_matrix(data["uncontrolled_open"], nu),
            hp_heat_w=[float(v) for v in data["hp_heat_w"]],
            t_out=[float(v) for v in data["t_out"]],
            q_sol_base=[[float(v) for v in row] for row in data["q_sol_base"]],
            ghi_eff=[float(v) for v in data["ghi_eff"]],
            q_int=[[float(v) for v in row] for row in data["q_int"]],
            valid_step=_unpack_bool_list(data["valid_step"], n_steps),
            zone_loss_mask=(
                _unpack_bool_matrix(zlm_raw, nz) if zlm_raw is not None else None
            ),
            air_track_zones=(
                _unpack_bool_matrix(atz_raw, nz) if atz_raw is not None else None
            ),
            q_int_rad=(
                [[float(v) for v in row] for row in rad_raw]
                if rad_raw is not None
                else None
            ),
            t_amb=([float(v) for v in t_amb_raw] if t_amb_raw is not None else None),
        )


@dataclass
class HarvestSummary:
    """Result summary of admitting candidate Golden Episodes."""

    candidates_found: int = 0
    admitted: int = 0
    replaced: int = 0
    skipped: int = 0
    total_compatible: int = 0
    total_stored: int = 0
    buckets: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates_found": self.candidates_found,
            "admitted": self.admitted,
            "replaced": self.replaced,
            "skipped": self.skipped,
            "total_compatible": self.total_compatible,
            "total_stored": self.total_stored,
            "buckets": dict(self.buckets),
        }


def _shannon_entropy(counts: dict[tuple[bool, ...], int]) -> float:
    total = sum(counts.values())
    if total <= 0 or len(counts) <= 1:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        if p > 0.0:
            ent -= p * math.log2(p)
    return ent


def extract_candidate_episodes(
    dataset: CalibrationDataset,
    config: SystemConfig,
    *,
    episode_hours: int = EPISODE_HOURS,
    stride_hours: int = EPISODE_STRIDE_HOURS,
    pre_quiet_hours: int = PRE_EPISODE_QUIET_HOURS,
    high_watt_gain_threshold_w: float = 1500.0,
    high_watt_min_minutes: float = 30.0,
    min_valid_fraction: float = 0.95,
    min_zone_unmasked_fraction: float = 0.85,
    min_mean_unmasked_fraction: float = 0.92,
    max_auto_disturbance_hours: float = 1.0,
) -> list[GoldenEpisode]:
    """Scan ``dataset`` for clean, high-excitation 24h Golden Episodes.

    Enforces a ``pre_quiet_hours`` (default 24h) quiet margin prior to each
    episode's start so residual radiant heat from sustained fireplaces/ovens
    has dissipated and slab initialization begins near equilibrium. Brief
    high-watt spikes shorter than ``high_watt_min_minutes`` (default 30 min)
    are ignored so short kitchen/appliance bursts do not veto entire windows.
    """
    n_steps = len(dataset.timestamps)
    n_zones = len(config.zones)
    if n_steps == 0 or n_zones == 0 or dataset.dt_s <= 0.0:
        return []

    steps_per_hour = max(1, int(round(3600.0 / dataset.dt_s)))
    ep_steps = max(12, episode_hours * steps_per_hour)
    stride_steps = max(1, stride_hours * steps_per_hour)
    pre_steps = max(0, pre_quiet_hours * steps_per_hour)
    # zone_loss_mask and auto_spike_step already include an 18h post-event
    # cooldown tail; only require the remaining margin before s so the total
    # quiet window stays at pre_quiet_hours instead of stacking to 42h.
    mask_pre_steps = (
        max(1, max(0, pre_quiet_hours - MASK_COOLDOWN_HOURS) * steps_per_hour)
        if pre_steps > 0
        else 0
    )
    if n_steps < ep_steps:
        return []

    # Run sensorless disturbance detector once across the input dataset.
    auto_zlm, auto_atz, _ = _detect_unmodeled_disturbances(config, dataset)

    # Identify steps belonging to a sustained high-watt gain run (>= high_watt_min_minutes)
    # or auto-detected disturbance so brief appliance spikes do not veto clean windows.
    raw_high = [
        any(abs(v) >= high_watt_gain_threshold_w for v in dataset.q_int[t])
        for t in range(n_steps)
    ]
    min_run_steps = max(
        1, int(math.ceil(max(0.0, high_watt_min_minutes) * 60.0 / dataset.dt_s))
    )
    high_gain_step = [False] * n_steps
    run_start: int | None = None
    for t in range(n_steps + 1):
        is_hi = t < n_steps and raw_high[t]
        if is_hi and run_start is None:
            run_start = t
        elif (not is_hi) and run_start is not None:
            if (t - run_start) >= min_run_steps:
                for k in range(run_start, t):
                    high_gain_step[k] = True
            run_start = None
    base_zlm = dataset.zone_loss_mask
    auto_spike_step = [False] * n_steps
    for t in range(n_steps):
        if auto_zlm is not None:
            for i in range(n_zones):
                base_ok = base_zlm[t][i] if base_zlm is not None else True
                if base_ok and not auto_zlm[t][i]:
                    auto_spike_step[t] = True
                    break

    topo_hash = compute_topology_hash(config, dataset.has_heat_output_sensor)
    zone_ids = [z.id for z in config.zones]
    unctrl_ids = [u.id for u in config.uncontrolled_zones]
    step_hours = dataset.dt_s / 3600.0

    candidates: list[GoldenEpisode] = []
    s = 0
    while s + ep_steps <= n_steps:
        e = s + ep_steps

        # 1. Valid-step coverage gate (also catches cooling/missing-data steps).
        valid_cnt = sum(1 for t in range(s, e) if dataset.valid_step[t])
        valid_frac = valid_cnt / ep_steps
        if valid_frac < min_valid_fraction:
            s += stride_steps
            continue

        # 2. Pre-episode quiet margin + in-window high-watt gain gate.
        lookback_s = max(0, s - pre_steps)
        if any(high_gain_step[t] for t in range(lookback_s, e)):
            s += stride_steps
            continue
        # Both auto_spike_step and base_zlm already carry an 18h post-event
        # cooldown tail, so only check the remaining margin before s.
        mask_lookback_s = max(0, s - mask_pre_steps)
        if mask_pre_steps > 0 and any(
            auto_spike_step[t] for t in range(mask_lookback_s, s)
        ):
            s += stride_steps
            continue
        # Also reject if base zone_loss_mask was already actively masked just before s
        if (
            mask_pre_steps > 0
            and base_zlm is not None
            and any(
                not all(base_zlm[t])
                for t in range(mask_lookback_s, s)
                if dataset.valid_step[t]
            )
        ):
            s += stride_steps
            continue

        # 3. Auto-disturbance inside the window & per-zone unmasked coverage.
        auto_dist_steps = sum(1 for t in range(s, e) if auto_spike_step[t])
        auto_dist_hours = auto_dist_steps * step_hours
        if auto_dist_hours > max_auto_disturbance_hours:
            s += stride_steps
            continue

        zone_unmasked_fracs: list[float] = []
        for i in range(n_zones):
            unmasked_i = 0
            for t in range(s, e):
                if not dataset.valid_step[t]:
                    continue
                if dataset.loss_mask is not None and not dataset.loss_mask[t]:
                    continue
                if auto_zlm is not None and not auto_zlm[t][i]:
                    continue
                unmasked_i += 1
            zone_unmasked_fracs.append(unmasked_i / max(1, valid_cnt))

        min_zone_unmasked = min(zone_unmasked_fracs)
        mean_zone_unmasked = sum(zone_unmasked_fracs) / max(1, len(zone_unmasked_fracs))
        if (
            min_zone_unmasked < min_zone_unmasked_fraction
            or mean_zone_unmasked < min_mean_unmasked_fraction
        ):
            s += stride_steps
            continue

        # 4. Compute model-independent excitation & cleanliness metrics.
        t_out_vals = [dataset.t_out[t] for t in range(s, e) if dataset.valid_step[t]]
        t_out_mean = sum(t_out_vals) / max(1, len(t_out_vals))
        t_out_min = min(t_out_vals) if t_out_vals else 0.0

        air_temps: list[float] = []
        for t in range(s, e):
            if not dataset.valid_step[t]:
                continue
            for i in range(n_zones):
                v = dataset.t_meas[t][i]
                if v is not None and math.isfinite(v):
                    air_temps.append(float(v))
        t_air_mean = sum(air_temps) / len(air_temps) if air_temps else 21.0
        mean_dt = max(0.0, t_air_mean - t_out_mean)

        heating_steps = 0
        combo_counts: dict[tuple[bool, ...], int] = {}
        for t in range(s, e):
            if not dataset.valid_step[t]:
                continue
            vo = tuple(bool(x) for x in dataset.valve_open[t])
            if dataset.hp_heat_w[t] > 0.0 or any(vo):
                heating_steps += 1
                combo_counts[vo] = combo_counts.get(vo, 0) + 1
        heating_hours = heating_steps * step_hours
        valve_combo_count = len(combo_counts)
        combo_entropy = _shannon_entropy(combo_counts)

        ghi_vals = [dataset.ghi_eff[t] for t in range(s, e) if dataset.valid_step[t]]
        ghi_max = max(ghi_vals) if ghi_vals else 0.0
        ghi_mean = sum(ghi_vals) / max(1, len(ghi_vals))

        # 5. Score all eligible buckets; prefer high_solar -> active_heating -> cold_night -> general_clean,
        # and record alternate eligible buckets so admit() can balance winter buckets.
        clean_bonus = 20.0 if min_zone_unmasked >= 0.999 else 0.0
        clean_score = 30.0 * mean_zone_unmasked + 10.0 * valid_frac + clean_bonus

        eligible_scores: dict[str, float] = {}
        if ghi_max >= 250.0 and ghi_mean >= 50.0:
            eligible_scores["high_solar"] = (
                clean_score
                + min(35.0, ghi_max / 20.0)
                + min(20.0, ghi_mean / 10.0)
            )
        if heating_hours >= 3.0 and valve_combo_count >= 3:
            eligible_scores["active_heating"] = (
                clean_score
                + min(30.0, heating_hours * 1.5)
                + min(25.0, valve_combo_count * 3.0 + combo_entropy * 8.0)
                + min(15.0, mean_dt * 0.75)
            )
        if (t_out_mean <= 5.0 or mean_dt >= 15.0) and ghi_max < 250.0:
            eligible_scores["cold_night"] = (
                clean_score
                + min(40.0, mean_dt * 2.0)
                + max(0.0, 10.0 - ghi_mean * 0.1)
                + min(10.0, heating_hours * 0.8)
            )
        if not eligible_scores:
            eligible_scores["general_clean"] = (
                clean_score + min(25.0, mean_dt * 1.2) + min(15.0, heating_hours)
            )

        for pref in ("high_solar", "active_heating", "cold_night", "general_clean"):
            if pref in eligible_scores:
                bucket = pref
                score = eligible_scores[pref]
                break
        alt_buckets = {b: float(sc) for b, sc in eligible_scores.items() if b != bucket}

        ep_start_ts = float(dataset.timestamps[s])
        ep_end_ts = float(dataset.timestamps[e - 1] + dataset.dt_s)
        ep_id = f"ep_{int(ep_start_ts)}_{bucket}"

        candidates.append(
            GoldenEpisode(
                episode_id=ep_id,
                start_ts=ep_start_ts,
                end_ts=ep_end_ts,
                dt_s=float(dataset.dt_s),
                n_steps=ep_steps,
                bucket=bucket,
                score=float(score),
                alt_buckets=alt_buckets,
                topology_hash=topo_hash,
                zone_ids=zone_ids,
                uncontrolled_zone_ids=unctrl_ids,
                has_heat_output_sensor=bool(dataset.has_heat_output_sensor),
                metrics={
                    "t_out_mean_c": round(t_out_mean, 2),
                    "t_out_min_c": round(t_out_min, 2),
                    "mean_dt_c": round(mean_dt, 2),
                    "heating_hours": round(heating_hours, 2),
                    "valve_combo_count": valve_combo_count,
                    "ghi_max_wm2": round(ghi_max, 1),
                    "ghi_mean_wm2": round(ghi_mean, 1),
                    "unmasked_fraction": round(mean_zone_unmasked, 3),
                    "auto_disturbance_hours": round(auto_dist_hours, 2),
                },
                t_meas=[list(dataset.t_meas[t]) for t in range(s, e)],
                valve_open=[list(dataset.valve_open[t]) for t in range(s, e)],
                uncontrolled_open=[list(dataset.uncontrolled_open[t]) for t in range(s, e)],
                hp_heat_w=[float(dataset.hp_heat_w[t]) for t in range(s, e)],
                t_out=[float(dataset.t_out[t]) for t in range(s, e)],
                q_sol_base=[list(dataset.q_sol_base[t]) for t in range(s, e)],
                ghi_eff=[float(dataset.ghi_eff[t]) for t in range(s, e)],
                q_int=[list(dataset.q_int[t]) for t in range(s, e)],
                valid_step=[bool(dataset.valid_step[t]) for t in range(s, e)],
                zone_loss_mask=(
                    [list(auto_zlm[t]) for t in range(s, e)]
                    if auto_zlm is not None
                    else None
                ),
                air_track_zones=(
                    [list(auto_atz[t]) for t in range(s, e)]
                    if auto_atz is not None
                    else None
                ),
                q_int_rad=(
                    [list(dataset.q_int_rad[t]) for t in range(s, e)]
                    if dataset.q_int_rad is not None
                    else None
                ),
                t_amb=(
                    [float(dataset.t_amb[t]) for t in range(s, e)]
                    if dataset.t_amb is not None
                    else None
                ),
            )
        )
        s += stride_steps

    # Greedily select non-overlapping windows (highest score first).
    candidates.sort(key=lambda ep: ep.score, reverse=True)
    selected: list[GoldenEpisode] = []
    for cand in candidates:
        if any(cand.overlaps(sel.start_ts, sel.end_ts) for sel in selected):
            continue
        selected.append(cand)
    selected.sort(key=lambda ep: ep.start_ts)
    return selected


class GoldenEpisodeLibrary:
    """Stratified persistent library of Golden Episodes."""

    def __init__(
        self,
        episodes: list[GoldenEpisode] | None = None,
        last_harvest_ts: float | None = None,
    ) -> None:
        self.episodes: list[GoldenEpisode] = list(episodes or [])
        self.last_harvest_ts: float | None = last_harvest_ts

    def compatible_episodes(self, topology_hash: str) -> list[GoldenEpisode]:
        """Return episodes matching ``topology_hash`` sorted chronologically."""
        return sorted(
            [ep for ep in self.episodes if ep.topology_hash == topology_hash],
            key=lambda ep: ep.start_ts,
        )

    def bucket_counts(self, topology_hash: str) -> dict[str, int]:
        counts = {b: 0 for b in BUCKET_ORDER}
        for ep in self.compatible_episodes(topology_hash):
            if ep.bucket in counts:
                counts[ep.bucket] += 1
        return counts

    def admit(
        self,
        candidates: list[GoldenEpisode],
        topology_hash: str,
    ) -> HarvestSummary:
        """Admit candidate episodes into stratified buckets with eviction."""
        summary = HarvestSummary(candidates_found=len(candidates))

        for cand in candidates:
            if cand.topology_hash != topology_hash:
                summary.skipped += 1
                continue

            compat = self.compatible_episodes(topology_hash)
            options = {
                b: float(sc)
                for b, sc in {cand.bucket: cand.score, **cand.alt_buckets}.items()
                if b in BUCKET_CAPS
            } or {"general_clean": float(cand.score)}
            overlapping = [
                ep for ep in compat if ep.overlaps(cand.start_ts, cand.end_ts)
            ]
            if overlapping:
                # Same-bucket comparison when overlapping episodes share a single eligible bucket
                ov_buckets = {ep.bucket for ep in overlapping}
                if len(ov_buckets) == 1:
                    ov_b = next(iter(ov_buckets))
                    if ov_b in options:
                        if all(options[ov_b] > ep.score + 1e-6 for ep in overlapping):
                            overlap_ids = {ep.episode_id for ep in overlapping}
                            self.episodes = [
                                ep for ep in self.episodes if ep.episode_id not in overlap_ids
                            ]
                            if ov_b != cand.bucket:
                                cand.bucket = ov_b
                                cand.score = options[ov_b]
                                cand.episode_id = f"ep_{int(cand.start_ts)}_{ov_b}"
                            self.episodes.append(cand)
                            summary.replaced += 1
                        else:
                            summary.skipped += 1
                        continue
                # Cross-bucket overlap: only replace if strictly better AND target bucket stays within cap
                target_b = cand.bucket if cand.bucket in BUCKET_CAPS else "general_clean"
                remaining_in_target = sum(
                    1
                    for ep in compat
                    if ep.bucket == target_b and ep not in overlapping
                )
                if (
                    remaining_in_target < BUCKET_CAPS[target_b]
                    and all(cand.score > ep.score + 1e-6 for ep in overlapping)
                ):
                    overlap_ids = {ep.episode_id for ep in overlapping}
                    self.episodes = [
                        ep for ep in self.episodes if ep.episode_id not in overlap_ids
                    ]
                    self.episodes.append(cand)
                    summary.replaced += 1
                else:
                    summary.skipped += 1
                continue

            compat_now = compat
            bucket_prio = ("high_solar", "cold_night", "active_heating", "general_clean")
            if cand.alt_buckets:
                under_cap = [
                    b
                    for b in options
                    if sum(1 for ep in compat_now if ep.bucket == b) < BUCKET_CAPS[b]
                ]
                if under_cap:
                    chosen_bucket = min(
                        under_cap,
                        key=lambda b: (
                            sum(1 for ep in compat_now if ep.bucket == b) / BUCKET_CAPS[b],
                            bucket_prio.index(b) if b in bucket_prio else 99,
                        ),
                    )
                    if chosen_bucket != cand.bucket:
                        cand.bucket = chosen_bucket
                        cand.score = float(options[chosen_bucket])
                        cand.episode_id = f"ep_{int(cand.start_ts)}_{chosen_bucket}"
                    self.episodes.append(cand)
                    summary.admitted += 1
                else:
                    best_replace: tuple[float, str, GoldenEpisode] | None = None
                    for b, b_score in options.items():
                        in_b = [ep for ep in compat_now if ep.bucket == b]
                        worst = min(in_b, key=lambda ep: ep.score)
                        margin = b_score - worst.score
                        if margin > 1e-6 and (
                            best_replace is None or margin > best_replace[0]
                        ):
                            best_replace = (margin, b, worst)
                    if best_replace is not None:
                        _, chosen_bucket, worst = best_replace
                        self.episodes = [
                            ep
                            for ep in self.episodes
                            if ep.episode_id != worst.episode_id
                        ]
                        if chosen_bucket != cand.bucket:
                            cand.bucket = chosen_bucket
                            cand.score = float(options[chosen_bucket])
                            cand.episode_id = f"ep_{int(cand.start_ts)}_{chosen_bucket}"
                        self.episodes.append(cand)
                        summary.replaced += 1
                    else:
                        summary.skipped += 1
                continue

            bucket = cand.bucket if cand.bucket in BUCKET_CAPS else "general_clean"
            cap = BUCKET_CAPS[bucket]
            in_bucket = [ep for ep in compat_now if ep.bucket == bucket]
            if len(in_bucket) < cap:
                self.episodes.append(cand)
                summary.admitted += 1
            else:
                worst = min(in_bucket, key=lambda ep: ep.score)
                if cand.score > worst.score + 1e-6:
                    self.episodes = [
                        ep
                        for ep in self.episodes
                        if ep.episode_id != worst.episode_id
                    ]
                    self.episodes.append(cand)
                    summary.replaced += 1
                else:
                    summary.skipped += 1

        # Cap incompatible legacy episodes so storage remains bounded.
        compat_now = [ep for ep in self.episodes if ep.topology_hash == topology_hash]
        incompat_now = [
            ep for ep in self.episodes if ep.topology_hash != topology_hash
        ]
        if len(incompat_now) > MAX_EPISODES:
            incompat_now.sort(key=lambda ep: ep.start_ts, reverse=True)
            incompat_now = incompat_now[:MAX_EPISODES]
        self.episodes = sorted(
            compat_now + incompat_now, key=lambda ep: ep.start_ts
        )

        summary.total_compatible = len(compat_now)
        summary.total_stored = len(self.episodes)
        summary.buckets = self.bucket_counts(topology_hash)
        return summary

    def clear(self) -> int:
        """Clear all stored episodes and return count removed."""
        removed = len(self.episodes)
        self.episodes.clear()
        return removed

    def summary(self, topology_hash: str) -> dict[str, Any]:
        """Return diagnostic summary metadata for HA sensors & diagnostics."""
        compat = self.compatible_episodes(topology_hash)
        total_hours = sum(ep.n_steps * ep.dt_s / 3600.0 for ep in compat)
        return {
            "compatible_episodes": len(compat),
            "total_episodes": len(self.episodes),
            "total_hours": round(total_hours, 1),
            "buckets": self.bucket_counts(topology_hash),
            "ready_for_calibration": total_hours >= 48.0,
            "last_harvest_ts": self.last_harvest_ts,
            "topology_hash": topology_hash,
        }

    def to_calibration_dataset(
        self,
        config: SystemConfig,
        *,
        has_heat_output_sensor: bool,
        base_dataset: CalibrationDataset | None = None,
    ) -> tuple[CalibrationDataset | None, int, float]:
        """Combine compatible Golden Episodes (and optional Recorder dataset).

        Contiguous episodes (gap <= 1.5 * dt_s) are stitched seamlessly so back-to-back
        24h pockets form 48h+ shooting blocks. Non-contiguous segments are separated by
        a single ``valid_step=False`` sentinel so shooting windows never roll across gaps.
        """
        topo_hash = compute_topology_hash(config, has_heat_output_sensor)
        compat = self.compatible_episodes(topo_hash)

        if base_dataset is not None and base_dataset.timestamps:
            base_start = float(base_dataset.timestamps[0])
            base_end = float(base_dataset.timestamps[-1] + base_dataset.dt_s)
            compat = [
                ep for ep in compat if not ep.overlaps(base_start, base_end)
            ]

        if not compat and base_dataset is None:
            return None, 0, 0.0
        if not compat and base_dataset is not None:
            return base_dataset, 0, 0.0

        dt_s = float(base_dataset.dt_s if base_dataset is not None else compat[0].dt_s)
        n_zones = len(config.zones)
        n_unctrl = len(config.uncontrolled_zones)

        # Build chronological list of segments as CalibrationDataset slices.
        segments: list[tuple[float, float, CalibrationDataset]] = []
        for ep in compat:
            ep_ds = CalibrationDataset(
                dt_s=ep.dt_s,
                timestamps=[ep.start_ts + k * ep.dt_s for k in range(ep.n_steps)],
                t_meas=[list(r) for r in ep.t_meas],
                valve_open=[list(r) for r in ep.valve_open],
                uncontrolled_open=[list(r) for r in ep.uncontrolled_open],
                hp_heat_w=list(ep.hp_heat_w),
                t_out=list(ep.t_out),
                q_sol_base=[list(r) for r in ep.q_sol_base],
                ghi_eff=list(ep.ghi_eff),
                q_int=[list(r) for r in ep.q_int],
                valid_step=list(ep.valid_step),
                has_heat_output_sensor=ep.has_heat_output_sensor,
                zone_loss_mask=(
                    [list(r) for r in ep.zone_loss_mask]
                    if ep.zone_loss_mask is not None
                    else [[True] * n_zones for _ in range(ep.n_steps)]
                ),
                air_track_zones=(
                    [list(r) for r in ep.air_track_zones]
                    if ep.air_track_zones is not None
                    else [[False] * n_zones for _ in range(ep.n_steps)]
                ),
                q_int_rad=(
                    [list(r) for r in ep.q_int_rad]
                    if ep.q_int_rad is not None
                    else [[0.0] * n_zones for _ in range(ep.n_steps)]
                ),
                t_amb=(list(ep.t_amb) if ep.t_amb is not None else None),
            )
            segments.append((ep.start_ts, ep.end_ts, ep_ds))

        if base_dataset is not None and base_dataset.timestamps:
            b_start = float(base_dataset.timestamps[0])
            b_end = float(base_dataset.timestamps[-1] + base_dataset.dt_s)
            segments.append((b_start, b_end, base_dataset))

        segments.sort(key=lambda item: item[0])

        timestamps: list[float] = []
        t_meas: list[list[float | None]] = []
        valve_open: list[list[bool]] = []
        uncontrolled_open: list[list[bool]] = []
        hp_heat_w: list[float] = []
        t_out: list[float] = []
        q_sol_base: list[list[float]] = []
        ghi_eff: list[float] = []
        q_int: list[list[float]] = []
        valid_step: list[bool] = []
        zone_loss_mask: list[list[bool]] = []
        air_track_zones: list[list[bool]] = []
        q_int_rad: list[list[float]] = []

        has_any_t_amb = any(seg.t_amb is not None for _, _, seg in segments)
        t_amb_merged: list[float] | None = [] if has_any_t_amb else None
        fallback_t_amb = float(config.ambient_temp_c)

        prev_end_ts: float | None = None
        for seg_start, seg_end, seg in segments:
            if prev_end_ts is not None and (seg_start - prev_end_ts) > dt_s * 1.5:
                # Insert a single valid_step=False sentinel across time gaps.
                timestamps.append(prev_end_ts)
                t_meas.append([None] * n_zones)
                valve_open.append([False] * n_zones)
                uncontrolled_open.append([False] * n_unctrl)
                hp_heat_w.append(0.0)
                t_out.append(seg.t_out[0] if seg.t_out else 10.0)
                q_sol_base.append([0.0] * n_zones)
                ghi_eff.append(0.0)
                q_int.append([0.0] * n_zones)
                valid_step.append(False)
                zone_loss_mask.append([True] * n_zones)
                air_track_zones.append([False] * n_zones)
                q_int_rad.append([0.0] * n_zones)
                if t_amb_merged is not None:
                    t_amb_merged.append(fallback_t_amb)

            seg_len = len(seg.timestamps)
            timestamps.extend(seg.timestamps)
            t_meas.extend(seg.t_meas)
            valve_open.extend(seg.valve_open)
            uncontrolled_open.extend(seg.uncontrolled_open)
            hp_heat_w.extend(seg.hp_heat_w)
            t_out.extend(seg.t_out)
            q_sol_base.extend(seg.q_sol_base)
            ghi_eff.extend(seg.ghi_eff)
            q_int.extend(seg.q_int)
            valid_step.extend(seg.valid_step)
            if seg.zone_loss_mask is not None:
                zone_loss_mask.extend(seg.zone_loss_mask)
            else:
                zone_loss_mask.extend([[True] * n_zones for _ in range(seg_len)])
            if seg.air_track_zones is not None:
                air_track_zones.extend(seg.air_track_zones)
            else:
                air_track_zones.extend([[False] * n_zones for _ in range(seg_len)])
            if seg.q_int_rad is not None:
                q_int_rad.extend(seg.q_int_rad)
            else:
                q_int_rad.extend([[0.0] * n_zones for _ in range(seg_len)])
            if t_amb_merged is not None:
                if seg.t_amb is not None:
                    t_amb_merged.extend(seg.t_amb)
                else:
                    t_amb_merged.extend([fallback_t_amb] * seg_len)

            prev_end_ts = seg_end

        merged = CalibrationDataset(
            dt_s=dt_s,
            timestamps=timestamps,
            t_meas=t_meas,
            valve_open=valve_open,
            uncontrolled_open=uncontrolled_open,
            hp_heat_w=hp_heat_w,
            t_out=t_out,
            q_sol_base=q_sol_base,
            ghi_eff=ghi_eff,
            q_int=q_int,
            valid_step=valid_step,
            has_heat_output_sensor=has_heat_output_sensor,
            cooling_excluded_steps=(
                base_dataset.cooling_excluded_steps if base_dataset is not None else 0
            ),
            gain_excluded_steps=(
                base_dataset.gain_excluded_steps if base_dataset is not None else 0
            ),
            gain_excluded_names=(
                list(base_dataset.gain_excluded_names) if base_dataset is not None else []
            ),
            loss_mask=None,
            zone_loss_mask=zone_loss_mask,
            air_track_zones=air_track_zones,
            q_int_rad=q_int_rad,
            t_amb=t_amb_merged,
        )
        ep_hours = sum(ep.n_steps * ep.dt_s / 3600.0 for ep in compat)
        return merged, len(compat), round(ep_hours, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "last_harvest_ts": self.last_harvest_ts,
            "episodes": [ep.to_dict() for ep in self.episodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GoldenEpisodeLibrary:
        if not isinstance(data, dict):
            return cls()
        episodes: list[GoldenEpisode] = []
        for raw in data.get("episodes", []):
            try:
                episodes.append(GoldenEpisode.from_dict(raw))
            except (KeyError, TypeError, ValueError):
                continue
        last_ts = data.get("last_harvest_ts")
        return cls(
            episodes=episodes,
            last_harvest_ts=float(last_ts) if last_ts is not None else None,
        )
