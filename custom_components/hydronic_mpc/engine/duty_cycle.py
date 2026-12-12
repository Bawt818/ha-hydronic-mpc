"""Online learning of outdoor-temperature-dependent effective heating delivery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .comfort import clamp
from .heat_source import HEAT_SOURCE_GSHP_FIXED, HEAT_SOURCE_PROFILES, HeatSourceProfile

DUTY_BIN_CENTERS_C: tuple[float, ...] = (-10.0, -3.0, 2.0, 7.0, 13.0)
DUTY_MIN = 0.20
DUTY_MAX = 0.95
PRIOR_WEIGHT_HOURS = 8.0
MAX_BIN_WEIGHT_HOURS = 72.0
DT_REF_DEFAULT_K = 5.0
DT_REF_MIN_K = 2.0
DT_REF_MAX_K = 15.0
DEMAND_MIN_OPEN_FRAC = 0.50
DEMAND_MIN_DEFICIT_FIXED_C = 0.25
DEMAND_MIN_DEFICIT_MODULATING_C = 0.35


def _default_bin_means(source_type: str) -> list[float]:
    profile = HEAT_SOURCE_PROFILES.get(source_type)
    if profile is not None:
        return list(profile.duty_bin_priors)
    return [0.55] * len(DUTY_BIN_CENTERS_C)


def _bin_weights(t_out_c: float) -> list[tuple[int, float]]:
    """Return linear-interpolation bin indices and weights for an outdoor temperature."""
    n = len(DUTY_BIN_CENTERS_C)
    if t_out_c <= DUTY_BIN_CENTERS_C[0]:
        return [(0, 1.0)]
    if t_out_c >= DUTY_BIN_CENTERS_C[-1]:
        return [(n - 1, 1.0)]
    for idx in range(n - 1):
        lo = DUTY_BIN_CENTERS_C[idx]
        hi = DUTY_BIN_CENTERS_C[idx + 1]
        if lo <= t_out_c <= hi:
            frac = (t_out_c - lo) / (hi - lo)
            if frac <= 0.0:
                return [(idx, 1.0)]
            if frac >= 1.0:
                return [(idx + 1, 1.0)]
            return [(idx, 1.0 - frac), (idx + 1, frac)]
    return [(n - 1, 1.0)]


@dataclass
class DutyCycleLearner:
    """Learns effective sustained heating delivery fraction d(T_out) during demand windows."""

    source_type: str = HEAT_SOURCE_GSHP_FIXED
    bin_means: list[float] = field(default_factory=list)
    bin_hours: list[float] = field(default_factory=list)
    total_hours: float = 0.0
    dt_ref_k: float = DT_REF_DEFAULT_K
    dt_ref_samples: int = 0
    last_tier: str = "prior"

    def __post_init__(self) -> None:
        n = len(DUTY_BIN_CENTERS_C)
        if len(self.bin_means) != n:
            self.bin_means = _default_bin_means(self.source_type)
        if len(self.bin_hours) != n:
            self.bin_hours = [0.0] * n

    def reset(self, source_type: str | None = None) -> None:
        """Reset learned bins and dT reference back to profile priors."""
        if source_type is not None:
            self.source_type = source_type
        self.bin_means = _default_bin_means(self.source_type)
        self.bin_hours = [0.0] * len(DUTY_BIN_CENTERS_C)
        self.total_hours = 0.0
        self.dt_ref_k = DT_REF_DEFAULT_K
        self.dt_ref_samples = 0
        self.last_tier = "prior"

    def observe_instantaneous_delivery(
        self,
        profile: HeatSourceProfile,
        nominal_hp_power_w: float,
        *,
        is_heating_now: bool,
        is_dhw_now: bool,
        hp_heat_output_w: float | None,
        flow_in_temp: float | None,
        flow_out_temp: float | None,
        has_active_entity: bool,
        has_status_entity: bool,
        update_dt_ref: bool = True,
        live_heat_output_w: float | None = None,
    ) -> tuple[float | None, str]:
        """Observe instantaneous heating delivery fraction via 4-tier telemetry hierarchy."""
        eff_heat_w = hp_heat_output_w if hp_heat_output_w is not None else live_heat_output_w
        if eff_heat_w is not None:
            if is_heating_now and not is_dhw_now:
                denom = max(500.0, float(nominal_hp_power_w))
                val = clamp(max(0.0, float(eff_heat_w)) / denom, 0.0, 1.0)
                return (val, "heat_output")
            return (0.0, "heat_output")

        if (
            flow_in_temp is not None
            and flow_out_temp is not None
            and (has_active_entity or has_status_entity or profile.allows_flow_delta_detection)
        ):
            if not is_heating_now or is_dhw_now:
                return (0.0, "flow_delta")
            if not profile.is_modulating:
                return (1.0, "flow_delta")
            dt = max(0.0, float(flow_in_temp) - float(flow_out_temp))
            if update_dt_ref and dt >= 1.0:
                if dt > self.dt_ref_k:
                    self.dt_ref_k = min(
                        DT_REF_MAX_K, self.dt_ref_k + 0.25 * (dt - self.dt_ref_k)
                    )
                else:
                    self.dt_ref_k = max(
                        DT_REF_MIN_K, self.dt_ref_k - 0.002 * (self.dt_ref_k - dt)
                    )
                self.dt_ref_samples += 1
            denom = max(DT_REF_MIN_K, self.dt_ref_k)
            return (clamp(dt / denom, 0.0, 1.0), "flow_delta")

        if has_active_entity or has_status_entity:
            if not is_heating_now or is_dhw_now:
                return (0.0, "binary")
            return (profile.binary_modulation_prior, "binary")

        return (None, "prior")

    def update(
        self,
        t_out_c: float,
        dt_s: float,
        profile: HeatSourceProfile,
        nominal_hp_power_w: float,
        *,
        is_heating_now: bool,
        is_dhw_now: bool,
        cooling_active: bool,
        open_ctrl_weight: float,
        total_ctrl_heat_weight: float,
        mean_op_deficit_c: float,
        in_setback_ramp: bool,
        hp_heat_output_w: float | None,
        flow_in_temp: float | None,
        flow_out_temp: float | None,
        has_active_entity: bool,
        has_status_entity: bool,
        live_heat_output_w: float | None = None,
    ) -> bool:
        """Update outdoor-temperature bins when inside a genuine heating demand window."""
        if self.source_type != profile.source_type:
            self.reset(profile.source_type)

        sample, tier = self.observe_instantaneous_delivery(
            profile,
            nominal_hp_power_w,
            is_heating_now=is_heating_now,
            is_dhw_now=is_dhw_now,
            hp_heat_output_w=hp_heat_output_w,
            flow_in_temp=flow_in_temp,
            flow_out_temp=flow_out_temp,
            has_active_entity=has_active_entity,
            has_status_entity=has_status_entity,
            live_heat_output_w=live_heat_output_w,
        )
        self.last_tier = tier

        dt_h = dt_s / 3600.0
        if (
            cooling_active
            or sample is None
            or dt_h <= 0.0
            or dt_h > 0.5
            or total_ctrl_heat_weight <= 0.0
        ):
            return False

        open_frac = open_ctrl_weight / total_ctrl_heat_weight
        min_def = (
            DEMAND_MIN_DEFICIT_MODULATING_C
            if profile.is_modulating
            else DEMAND_MIN_DEFICIT_FIXED_C
        )
        if open_frac < DEMAND_MIN_OPEN_FRAC or (
            not in_setback_ramp and mean_op_deficit_c < min_def
        ):
            return False

        for b, frac in _bin_weights(t_out_c):
            w_b = dt_h * frac
            eff_h = min(self.bin_hours[b], MAX_BIN_WEIGHT_HOURS)
            self.bin_means[b] = (self.bin_means[b] * eff_h + sample * w_b) / (eff_h + w_b)
            self.bin_hours[b] = min(MAX_BIN_WEIGHT_HOURS, eff_h + w_b)

        self.total_hours += dt_h
        return True

    def bin_effective_values(
        self,
        profile: HeatSourceProfile,
        *,
        cycle_trim_active_or_offset: bool = False,
    ) -> list[float]:
        """Return prior-shrunk effective delivery fraction for each outdoor-temp bin."""
        vals: list[float] = []
        for b in range(len(DUTY_BIN_CENTERS_C)):
            prior_b = profile.duty_bin_priors[b]
            if not profile.is_modulating and cycle_trim_active_or_offset:
                prior_b = max(DUTY_MIN, prior_b - 0.10)
            h = self.bin_hours[b]
            val_b = (prior_b * PRIOR_WEIGHT_HOURS + self.bin_means[b] * h) / (
                PRIOR_WEIGHT_HOURS + h
            )
            vals.append(clamp(val_b, DUTY_MIN, DUTY_MAX))
        return vals

    def effective_duty(
        self,
        t_out_c: float,
        profile: HeatSourceProfile,
        *,
        cycle_trim_active_or_offset: bool = False,
    ) -> float:
        """Evaluate interpolated effective sustained delivery fraction at t_out_c."""
        vals = self.bin_effective_values(
            profile, cycle_trim_active_or_offset=cycle_trim_active_or_offset
        )
        interp = sum(vals[b] * w for b, w in _bin_weights(t_out_c))
        return clamp(interp, DUTY_MIN, DUTY_MAX)

    def summary(
        self,
        t_out_c: float,
        profile: HeatSourceProfile,
        *,
        cycle_trim_active_or_offset: bool = False,
    ) -> dict[str, Any]:
        """Return structured diagnostic summary for HA sensor and attributes."""
        vals = self.bin_effective_values(
            profile, cycle_trim_active_or_offset=cycle_trim_active_or_offset
        )
        eff = self.effective_duty(
            t_out_c,
            profile,
            cycle_trim_active_or_offset=cycle_trim_active_or_offset,
        )
        return {
            "effective_duty_pct": round(eff * 100.0, 1),
            "observation_tier": self.last_tier,
            "total_demand_hours": round(self.total_hours, 2),
            "dt_ref_k": round(self.dt_ref_k, 2),
            "source_type": self.source_type,
            "bins": {
                f"{int(c)}C": {
                    "duty_pct": round(vals[i] * 100.0, 1),
                    "hours": round(self.bin_hours[i], 2),
                }
                for i, c in enumerate(DUTY_BIN_CENTERS_C)
            },
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize learner state for .storage persistence."""
        return {
            "source_type": self.source_type,
            "bin_means": [round(float(x), 5) for x in self.bin_means],
            "bin_hours": [round(float(x), 4) for x in self.bin_hours],
            "total_hours": round(float(self.total_hours), 4),
            "dt_ref_k": round(float(self.dt_ref_k), 4),
            "dt_ref_samples": int(self.dt_ref_samples),
            "last_tier": self.last_tier,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        source_type: str,
    ) -> DutyCycleLearner:
        """Restore learner state, resetting cleanly if data is missing or source_type changed."""
        if not isinstance(data, dict) or data.get("source_type") != source_type:
            return cls(source_type=source_type)

        n = len(DUTY_BIN_CENTERS_C)
        raw_means = data.get("bin_means")
        raw_hours = data.get("bin_hours")
        if (
            not isinstance(raw_means, list)
            or not isinstance(raw_hours, list)
            or len(raw_means) != n
            or len(raw_hours) != n
        ):
            return cls(source_type=source_type)

        try:
            means = [clamp(float(v), 0.0, 1.0) for v in raw_means]
            hours = [clamp(float(v), 0.0, MAX_BIN_WEIGHT_HOURS) for v in raw_hours]
            total_hours = max(0.0, float(data.get("total_hours", 0.0)))
            dt_ref_k = clamp(float(data.get("dt_ref_k", DT_REF_DEFAULT_K)), DT_REF_MIN_K, DT_REF_MAX_K)
            dt_ref_samples = max(0, int(data.get("dt_ref_samples", 0)))
            last_tier = str(data.get("last_tier", "prior"))
        except (TypeError, ValueError):
            return cls(source_type=source_type)

        return cls(
            source_type=source_type,
            bin_means=means,
            bin_hours=hours,
            total_hours=total_hours,
            dt_ref_k=dt_ref_k,
            dt_ref_samples=dt_ref_samples,
            last_tier=last_tier,
        )
