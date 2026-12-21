"""Diagnostic sensors for each zone and the central MPC hub."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import PERCENTAGE, EntityCategory, UnitOfPower, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .coordinator import HydronicMPCCoordinator, CoordinatorData
from .engine.gain_persistence import (
    blended_survival,
    effective_release_tau_s,
    effective_tau_h,
)
from .engine.models import ZoneConfig
from .engine.observer import (
    SOLAR_MULT_MAX,
    SOLAR_MULT_MIN,
    U_OUT_SCALE_MAX,
    U_OUT_SCALE_MIN,
)


@dataclass(frozen=True)
class _ZoneSensorSpec:
    """Declarative specification for a per-zone diagnostic sensor."""

    key: str
    name: str
    value_fn: Callable[[HydronicMPCCoordinator, CoordinatorData, str], float | str | None]
    device_class: SensorDeviceClass | None = None
    unit: str | None = None
    state_class: SensorStateClass | None = SensorStateClass.MEASUREMENT
    entity_category: EntityCategory | None = None
    suggested_display_precision: int | None = None
    attrs_fn: Callable[[HydronicMPCCoordinator, CoordinatorData, str], dict[str, Any]] | None = None


@dataclass(frozen=True)
class _HubSensorSpec:
    """Declarative specification for a system-wide hub diagnostic sensor."""

    key: str
    name: str
    value_fn: Callable[[HydronicMPCCoordinator, CoordinatorData], float | int | str | None]
    device_class: SensorDeviceClass | None = None
    unit: str | None = None
    state_class: SensorStateClass | None = SensorStateClass.MEASUREMENT
    entity_category: EntityCategory | None = None
    suggested_display_precision: int | None = None
    attrs_fn: Callable[[HydronicMPCCoordinator, CoordinatorData], dict[str, Any]] | None = None


def _zone_est_value(
    attr: str, ndigits: int
) -> Callable[[HydronicMPCCoordinator, CoordinatorData, str], float | None]:
    """Build a value extractor for a rounded attribute on a zone's observer estimate."""

    def _extract(
        _coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
    ) -> float | None:
        est = data.estimates.get(zone_id)
        if not est:
            return None
        return round(getattr(est, attr), ndigits)

    return _extract


def _zone_operative_temp_attrs(
    _coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
) -> dict[str, Any]:
    est = data.estimates.get(zone_id)
    if not est:
        return {}
    return {
        "air_temperature": round(est.t_air, 2),
        "envelope_radiant_offset_c": round(est.env_radiant_offset_c, 2),
    }


def _zone_mpc_forecast_value(
    _coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
) -> float | None:
    peak = data.decision.predicted_6h_peak_c.get(zone_id)
    if peak is not None:
        return round(peak, 2)
    est = data.estimates.get(zone_id)
    return round(est.t_operative, 2) if est else None


def _zone_mpc_forecast_attrs(
    _coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
) -> dict[str, Any]:
    est = data.estimates.get(zone_id)
    traj = data.decision.predicted_trajectory_c.get(zone_id) or []
    step_min = max(1, int(data.decision.trajectory_step_minutes))
    forecast = [
        {
            "datetime": (data.timestamp_utc + timedelta(minutes=idx * step_min)).isoformat(),
            "temperature": round(val, 2),
        }
        for idx, val in enumerate(traj)
    ]
    coast_peak = data.decision.coast_6h_peak_c.get(
        zone_id, est.t_operative if est else None
    )
    return {
        "forecast": forecast,
        "coast_6h_peak_c": round(coast_peak, 2) if coast_peak is not None else None,
    }


def _zone_decision_reason_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
) -> dict[str, Any]:
    est = data.estimates.get(zone_id)
    coast_peak = data.decision.coast_6h_peak_c.get(
        zone_id, est.t_operative if est else None
    )
    attrs: dict[str, Any] = {
        "recommended_valve": data.decision.recommended_valves.get(zone_id, False),
        "effective_lower_c": data.decision.effective_lower_target_c.get(zone_id),
        "effective_upper_c": data.decision.effective_upper_target_c.get(zone_id),
        "coast_6h_peak_c": round(coast_peak, 2) if coast_peak is not None else None,
        "schedule_phase": data.decision.schedule_phase,
        "schedule_source": coordinator.zone_schedule_sources.get(zone_id),
        "next_schedule_change": coordinator.zone_next_schedule_change.get(zone_id),
    }
    probe = getattr(coordinator, "zone_probes", {}).get(zone_id)
    if probe is not None:
        attrs["zone_probe"] = {
            "phase": probe.phase,
            "started_at": datetime.fromtimestamp(probe.started_ts, tz=timezone.utc).isoformat(),
            "expires_at": datetime.fromtimestamp(probe.expires_ts, tz=timezone.utc).isoformat(),
            "cycles_completed": probe.cycles_completed,
            "piggyback_only": probe.piggyback_only,
            "min_temp": probe.min_temp,
            "max_temp": probe.max_temp,
        }
    guided = getattr(coordinator, "guided_probe", None)
    if guided is not None and zone_id in guided.zone_ids:
        active_sub = guided.subsets[guided.subset_index % len(guided.subsets)]
        attrs["guided_probe"] = {
            "active_in_slot": zone_id in active_sub,
            "subset_index": guided.subset_index,
            "total_subsets": len(guided.subsets),
            "slots_completed": guided.slots_completed,
            "piggyback_only": guided.piggyback_only,
            "overnight_only": guided.overnight_only,
            "expires_at": datetime.fromtimestamp(guided.expires_ts, tz=timezone.utc).isoformat(),
        }
    return attrs


def _zone_u_out_scale_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
) -> dict[str, Any]:
    est = data.estimates.get(zone_id)
    zone_cfg = next(
        (z for z in coordinator.system_config.zones if z.id == zone_id), None
    )
    base_u = round(zone_cfg.u_out_wk, 2) if zone_cfg is not None else None
    scale = est.u_out_scale if est is not None else coordinator.observer.u_out_scale.get(zone_id, 1.0)
    return {
        "base_u_out_wk": base_u,
        "effective_u_out_wk": round(base_u * scale, 2) if base_u is not None else None,
        "bounds": [U_OUT_SCALE_MIN, U_OUT_SCALE_MAX],
        "adaptation_status": coordinator.observer.u_out_adapt_status.get(zone_id, "idle"),
        "d_bias_baseline_w": round(coordinator.observer.d_bias_base.get(zone_id, 0.0), 1),
    }


def _zone_solar_mult_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData, zone_id: str
) -> dict[str, Any]:
    est = data.estimates.get(zone_id)
    return {
        "bounds": [SOLAR_MULT_MIN, SOLAR_MULT_MAX],
        "adaptation_status": coordinator.observer.solar_adapt_status.get(zone_id, "idle"),
        "d_bias_baseline_w": round(coordinator.observer.d_bias_base.get(zone_id, 0.0), 1),
        "solar_gain_w": round(est.solar_gain_w, 1) if est is not None else None,
    }


def _zone_internal_gain_attrs(
    coordinator: HydronicMPCCoordinator, _data: CoordinatorData, zone_id: str
) -> dict[str, Any]:
    sources: dict[str, dict[str, Any]] = {}
    for gain in coordinator.system_config.gains:
        frac = max(0.0, min(1.0, gain.secondary_fraction))
        if gain.secondary_zone_id == zone_id:
            share = frac
        elif gain.zone_id == zone_id:
            share = (1.0 - frac) if gain.secondary_zone_id else 1.0
        else:
            continue
        if share <= 1e-6:
            continue
        live_total = float(coordinator._last_gain_watts.get(gain.id, 0.0))
        prof = coordinator.gain_profiles.get(gain.id)
        p_fallback = (
            max(0.0, gain.fixed_watts * gain.efficiency)
            if gain.gain_type == "state_step"
            else live_total
        )
        has_history = bool(
            prof is not None and prof.n_eff > 0.0 and prof.survival_probs
        )
        rel_tau_min = round(effective_release_tau_s(gain, prof) / 60.0, 1)
        if gain.thermal_lag_min is not None:
            rel_source = "manual"
        elif prof is not None and prof.learned_tau_release_s is not None:
            rel_source = "learned"
        else:
            rel_source = "default"
        sources[gain.id] = {
            "name": gain.name,
            "live_w": round(live_total * share, 1),
            "p_active_w": round(prof.p_active_w * share, 1)
            if (prof is not None and prof.p_active_w > 1e-6)
            else round(p_fallback * share, 1),
            "survival_2h": round(blended_survival(prof, 2.0, p_fallback), 3),
            "survival_4h": round(blended_survival(prof, 4.0, p_fallback), 3),
            "effective_tau_h": round(effective_tau_h(prof, p_fallback), 2),
            "release_tau_min": rel_tau_min,
            "release_tau_source": rel_source,
            "n_eff": round(prof.n_eff, 1) if prof is not None else 0.0,
            "predict_habitual": bool(gain.predict_habitual),
            "mode": "history+prior" if has_history else "prior_only",
        }
    return {"sources": sources}


def _hub_active_flow_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData
) -> dict[str, Any]:
    cfg = coordinator.system_config
    tuning = cfg.tuning
    dec = data.decision
    tel = data.telemetry
    total_w = (
        max(0.0, tuning.always_on_weight)
        + sum(z.hydraulic_weight for z in cfg.zones)
        + sum(u.hydraulic_weight for u in cfg.uncontrolled_zones)
    )
    return {
        "always_on_weight": round(max(0.0, tuning.always_on_weight), 2),
        "open_controlled_weight": round(dec.open_controlled_weight, 2),
        "open_uncontrolled_weight": round(dec.open_uncontrolled_weight, 2),
        "total_hydraulic_weight": round(total_w, 2),
        "min_safe_flow_weight": round(max(0.0, tuning.min_safe_flow_weight), 2),
        "min_safe_flow_mode": tuning.min_safe_flow_mode,
        "min_safe_flow_active": dec.min_safe_flow_active,
        "uncontrolled_zones_open": {
            u.id: bool(tel.uncontrolled_valve_open.get(u.id, False))
            for u in cfg.uncontrolled_zones
        },
    }


def _hub_rolling_mae_attrs(
    coordinator: HydronicMPCCoordinator, _data: CoordinatorData
) -> dict[str, Any]:
    obs = coordinator.observer
    return {
        "mae_30m_c": round(obs.horizon_mae_c.get("30m", 0.0), 3),
        "mae_1h_c": round(obs.horizon_mae_c.get("1h", 0.0), 3),
        "mae_2h_c": round(obs.horizon_mae_c.get("2h", 0.0), 3),
        "mae_4h_c": round(obs.horizon_mae_c.get("4h", 0.0), 3),
        "u_out_scale": {k: round(v, 3) for k, v in obs.u_out_scale.items()},
        "solar_mult": {k: round(v, 3) for k, v in obs.solar_mult.items()},
    }


def _hub_horizon_mae_spec(horizon: str) -> _HubSensorSpec:
    """Build a hub sensor spec for an open-loop prediction MAE horizon."""

    def _value(coordinator: HydronicMPCCoordinator, _data: CoordinatorData) -> float:
        return round(coordinator.observer.horizon_mae_c.get(horizon, 0.0), 3)

    def _attrs(coordinator: HydronicMPCCoordinator, _data: CoordinatorData) -> dict[str, Any]:
        z_map = coordinator.observer.zone_horizon_mae_c.get(horizon, {})
        return {
            "horizon": horizon,
            "zone_mae_c": {k: round(v, 3) for k, v in z_map.items()},
        }

    return _HubSensorSpec(
        key=f"mae_{horizon}",
        name=f"Open-Loop Prediction MAE ({horizon})",
        value_fn=_value,
        device_class=SensorDeviceClass.TEMPERATURE,
        unit=UnitOfTemperature.CELSIUS,
        suggested_display_precision=2,
        entity_category=EntityCategory.DIAGNOSTIC,
        attrs_fn=_attrs,
    )


def _hub_required_water_temp_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData
) -> dict[str, Any]:
    tel = data.telemetry
    dec = data.decision
    tuning = coordinator.system_config.tuning
    return {
        "raw_required_water_temp_c": dec.raw_required_water_temp_c,
        "heat_source_type": tuning.heat_source_type,
        "hp_modulation_type": tuning.hp_modulation_type,
        "hp_target_temp_ref": tuning.hp_target_temp_ref,
        "hp_control_reason": dec.hp_control_reason,
        "hp_target_temp_c": (
            round(tel.hp_target_temp, 1) if tel.hp_target_temp is not None else None
        ),
        "hp_offset_k": (
            round(tel.hp_offset_k, 2) if tel.hp_offset_k is not None else None
        ),
        "hp_base_offset_k": dec.hp_base_offset_k,
        "hp_pulse_offset_k": dec.hp_pulse_offset_k,
        "recommended_hp_offset_k": (
            round(dec.recommended_hp_offset_k, 2)
            if dec.recommended_hp_offset_k is not None
            else None
        ),
        "recommended_target_temp_c": dec.recommended_target_temp_c,
        "modulation_regime": dec.modulation_regime,
        "mod_regime_frac": round(dec.mod_regime_frac, 3),
        "effective_min_hp_power_w": round(dec.effective_min_hp_power_w, 1),
        "thermal_cost_factor_now": dec.thermal_cost_factor_now,
        "cycle_fatigue_min": tel.cycle_fatigue_min,
        "cycle_trim_active": dec.cycle_trim_active,
        "cycle_trim_offset_k": dec.cycle_trim_offset_k,
        "brine_in_temp_c": (
            round(tel.brine_in_temp, 2) if tel.brine_in_temp is not None else None
        ),
        "post_dhw_bonus_active": dec.post_dhw_bonus_active,
        "minutes_since_dhw_end": (
            round(tel.seconds_since_dhw_end / 60.0, 1)
            if tel.seconds_since_dhw_end is not None
            else None
        ),
    }


def _hub_weather_forecast_attrs(
    _coordinator: HydronicMPCCoordinator, data: CoordinatorData
) -> dict[str, Any]:
    w = data.weather
    return {
        "weather_entity": w.weather_entity,
        "forecast_type": w.forecast_type,
        "forecast_steps": w.forecast_steps,
        "current_condition": w.current_condition,
        "current_cloud_pct": (
            round(w.current_cloud_pct, 1) if w.current_cloud_pct is not None else None
        ),
        "cloud_source": w.cloud_source,
        "forecast_has_cloud_pct": w.forecast_has_cloud_pct,
        "current_ghi_wm2": round(w.current_ghi_wm2, 1),
        "outdoor_temp_c": round(w.outdoor_temp_c, 2),
        "outdoor_temp_valid": w.outdoor_temp_valid,
        "solar_override_entity": w.solar_override_entity,
        "solar_override_wm2": (
            round(w.solar_override_wm2, 1) if w.solar_override_wm2 is not None else None
        ),
        "forecast_cached": w.forecast_cached,
        "forecast_age_min": (
            round(w.forecast_age_s / 60.0, 1) if w.forecast_age_s is not None else None
        ),
        "last_error": w.last_error,
    }


def _hub_schedule_pv_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData
) -> dict[str, Any]:
    tuning = coordinator.system_config.tuning
    tel = data.telemetry
    return {
        "night_setback_enabled": coordinator.night_setback_enabled,
        "adaptive_cold_setback_enabled": coordinator.adaptive_cold_setback_enabled,
        "zone_schedule_sources": dict(coordinator.zone_schedule_sources),
        "zone_next_schedule_change": dict(coordinator.zone_next_schedule_change),
        "pv_power_w": round(tel.pv_power_w, 1) if tel.pv_power_w is not None else None,
        "grid_export_w": (
            round(tel.grid_export_w, 1) if tel.grid_export_w is not None else None
        ),
        "pv_surplus_w": round(data.decision.pv_surplus_w, 1),
        "pv_forecast_peak_w": round(data.decision.pv_forecast_peak_w, 1),
        "evening_start_hour": tuning.evening_start_hour,
        "night_start_hour": tuning.night_start_hour,
        "morning_end_hour": tuning.morning_end_hour,
        "pv_installed_kwp": tuning.pv_installed_kwp,
    }


def _hub_dynamic_pricing_attrs(
    coordinator: HydronicMPCCoordinator, data: CoordinatorData
) -> dict[str, Any]:
    tuning = coordinator.system_config.tuning
    d = data.decision
    return {
        "price_source": d.price_source,
        "price_current": round(d.price_current, 4) if d.price_current is not None else None,
        "price_horizon_mean": (
            round(d.price_horizon_mean, 4) if d.price_horizon_mean is not None else None
        ),
        "price_factor_now": d.price_factor_now,
        "price_forecast_slots": d.price_forecast_slots,
        "price_weight": tuning.price_weight,
        "price_precharge_max_c": tuning.price_precharge_max_c,
        "price_binary_mode": tuning.price_binary_mode,
    }


def _hub_effective_duty_attrs(
    _coordinator: HydronicMPCCoordinator, data: CoordinatorData
) -> dict[str, Any]:
    summary = data.duty_cycle_summary
    if not summary:
        return {}
    return {
        "observation_tier": summary.get("observation_tier"),
        "total_demand_hours": summary.get("total_demand_hours"),
        "dt_ref_k": summary.get("dt_ref_k"),
        "source_type": summary.get("source_type"),
        "bins": summary.get("bins"),
    }


def _hub_golden_episodes_attrs(
    coordinator: HydronicMPCCoordinator, _data: CoordinatorData
) -> dict[str, Any]:
    ep_sum = coordinator.episode_library_summary()
    drift = coordinator.drift_summary()
    last_ts = ep_sum.get("last_harvest_ts")
    last_iso = (
        datetime.fromtimestamp(float(last_ts), tz=timezone.utc).isoformat()
        if last_ts is not None
        else None
    )
    return {
        "compatible_episodes": ep_sum.get("compatible_episodes", 0),
        "total_episodes": ep_sum.get("total_episodes", 0),
        "total_hours": ep_sum.get("total_hours", 0.0),
        "buckets": ep_sum.get("buckets", {}),
        "ready_for_calibration": ep_sum.get("ready_for_calibration", False),
        "last_harvest_utc": last_iso,
        "topology_hash": ep_sum.get("topology_hash"),
        "drift_status": drift.get("status"),
        "drift_days": drift.get("drift_days", 0),
        "drift_reasons": drift.get("reasons", []),
        "recalibration_recommended": drift.get("recalibration_recommended", False),
    }


ZONE_SENSOR_SPECS: dict[str, _ZoneSensorSpec] = {
    spec.key: spec
    for spec in (
        _ZoneSensorSpec(
            key="slab_temp",
            name="Slab Temperature",
            value_fn=_zone_est_value("t_slab", 2),
            device_class=SensorDeviceClass.TEMPERATURE,
            unit=UnitOfTemperature.CELSIUS,
        ),
        _ZoneSensorSpec(
            key="operative_temp",
            name="Operative Temperature",
            value_fn=_zone_est_value("t_operative", 2),
            device_class=SensorDeviceClass.TEMPERATURE,
            unit=UnitOfTemperature.CELSIUS,
            attrs_fn=_zone_operative_temp_attrs,
        ),
        _ZoneSensorSpec(
            key="mpc_forecast",
            name="MPC Forecast",
            value_fn=_zone_mpc_forecast_value,
            device_class=SensorDeviceClass.TEMPERATURE,
            unit=UnitOfTemperature.CELSIUS,
            entity_category=EntityCategory.DIAGNOSTIC,
            suggested_display_precision=2,
            attrs_fn=_zone_mpc_forecast_attrs,
        ),
        _ZoneSensorSpec(
            key="solar_gain_w",
            name="Solar Gain",
            value_fn=_zone_est_value("solar_gain_w", 1),
            device_class=SensorDeviceClass.POWER,
            unit=UnitOfPower.WATT,
        ),
        _ZoneSensorSpec(
            key="ufh_power_w",
            name="UFH Power",
            value_fn=_zone_est_value("ufh_power_w", 1),
            device_class=SensorDeviceClass.POWER,
            unit=UnitOfPower.WATT,
        ),
        _ZoneSensorSpec(
            key="internal_gain_w",
            name="Internal Gain",
            value_fn=_zone_est_value("internal_gain_w", 1),
            device_class=SensorDeviceClass.POWER,
            unit=UnitOfPower.WATT,
            attrs_fn=_zone_internal_gain_attrs,
        ),
        _ZoneSensorSpec(
            key="disturbance_bias_w",
            name="Disturbance Bias",
            value_fn=_zone_est_value("d_bias_w", 1),
            device_class=SensorDeviceClass.POWER,
            unit=UnitOfPower.WATT,
        ),
        _ZoneSensorSpec(
            key="decision_reason",
            name="Decision Reason",
            value_fn=lambda _c, d, zid: d.decision.zone_reasons.get(zid, "unknown"),
            state_class=None,
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_zone_decision_reason_attrs,
        ),
        _ZoneSensorSpec(
            key="u_out_scale",
            name="Envelope Loss Scale",
            value_fn=_zone_est_value("u_out_scale", 3),
            entity_category=EntityCategory.DIAGNOSTIC,
            suggested_display_precision=3,
            attrs_fn=_zone_u_out_scale_attrs,
        ),
        _ZoneSensorSpec(
            key="solar_mult",
            name="Solar Gain Multiplier",
            value_fn=_zone_est_value("solar_mult", 3),
            entity_category=EntityCategory.DIAGNOSTIC,
            suggested_display_precision=3,
            attrs_fn=_zone_solar_mult_attrs,
        ),
    )
}


HUB_SENSOR_SPECS: dict[str, _HubSensorSpec] = {
    spec.key: spec
    for spec in (
        _HubSensorSpec(
            key="active_flow_fraction",
            name="Active Hydraulic Flow Fraction",
            value_fn=lambda _c, d: round(d.decision.active_flow_fraction * 100.0, 1),
            unit=PERCENTAGE,
            attrs_fn=_hub_active_flow_attrs,
        ),
        _HubSensorSpec(
            key="rolling_mae",
            name="Observer Rolling Prediction MAE",
            value_fn=lambda c, _d: round(c.observer.rolling_mae_c, 3),
            device_class=SensorDeviceClass.TEMPERATURE,
            unit=UnitOfTemperature.CELSIUS,
            suggested_display_precision=2,
            attrs_fn=_hub_rolling_mae_attrs,
        ),
        *(_hub_horizon_mae_spec(h) for h in ("30m", "1h", "2h", "4h")),
        _HubSensorSpec(
            key="required_water_temp",
            name="Required Water Temperature",
            value_fn=lambda _c, d: (
                round(d.decision.required_water_temp_c, 1)
                if d.decision.required_water_temp_c is not None
                else None
            ),
            device_class=SensorDeviceClass.TEMPERATURE,
            unit=UnitOfTemperature.CELSIUS,
            suggested_display_precision=1,
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_hub_required_water_temp_attrs,
        ),
        _HubSensorSpec(
            key="hp_writes_today",
            name="Heat Pump Curve Writes Last 24h",
            value_fn=lambda _c, d: d.hp_writes_today,
        ),
        _HubSensorSpec(
            key="weather_forecast_status",
            name="Weather Forecast Status",
            value_fn=lambda _c, d: d.weather.status,
            state_class=None,
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_hub_weather_forecast_attrs,
        ),
        _HubSensorSpec(
            key="schedule_pv_status",
            name="Schedule & PV Status",
            value_fn=lambda c, d: (
                "disabled" if not c.night_setback_enabled else d.decision.schedule_phase
            ),
            state_class=None,
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_hub_schedule_pv_attrs,
        ),
        _HubSensorSpec(
            key="dynamic_pricing_status",
            name="Dynamic Pricing Status",
            value_fn=lambda _c, d: d.decision.price_tier,
            state_class=None,
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_hub_dynamic_pricing_attrs,
        ),
        _HubSensorSpec(
            key="effective_heating_duty",
            name="Effective Heating Duty",
            value_fn=lambda _c, d: d.duty_cycle_summary.get("effective_duty_pct"),
            unit=PERCENTAGE,
            suggested_display_precision=1,
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_hub_effective_duty_attrs,
        ),
        _HubSensorSpec(
            key="golden_episodes",
            name="Calibration Library",
            value_fn=lambda c, _d: c.episode_library_summary().get("compatible_episodes", 0),
            unit="episodes",
            entity_category=EntityCategory.DIAGNOSTIC,
            attrs_fn=_hub_golden_episodes_attrs,
        ),
    )
}


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up zone and hub diagnostic sensors."""
    coordinator: HydronicMPCCoordinator = entry.runtime_data
    entities: list[SensorEntity] = [
        ZoneDiagnosticSensor(coordinator, entry, z, metric)
        for z in coordinator.system_config.zones
        for metric in ZONE_SENSOR_SPECS
    ]
    entities.extend(
        HubDiagnosticSensor(coordinator, entry, metric) for metric in HUB_SENSOR_SPECS
    )
    async_add_entities(entities)


class ZoneDiagnosticSensor(CoordinatorEntity[HydronicMPCCoordinator], SensorEntity):
    """Per-zone observer & MPC diagnostic sensor."""

    _attr_has_entity_name = True
    _unrecorded_attributes = frozenset({"forecast"})

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        zone: ZoneConfig,
        metric: str,
    ) -> None:
        super().__init__(coordinator)
        spec = ZONE_SENSOR_SPECS[metric]
        self._spec = spec
        self._zone_id = zone.id
        self._metric = metric
        self._attr_unique_id = f"{entry.entry_id}_{zone.id}_{metric}"
        self._attr_device_info = coordinator.zone_device_info(zone)
        self._attr_name = spec.name
        self._attr_state_class = spec.state_class
        if spec.device_class is not None:
            self._attr_device_class = spec.device_class
        if spec.unit is not None:
            self._attr_native_unit_of_measurement = spec.unit
        if spec.entity_category is not None:
            self._attr_entity_category = spec.entity_category
        if spec.suggested_display_precision is not None:
            self._attr_suggested_display_precision = spec.suggested_display_precision

    @property
    def native_value(self) -> float | str | None:
        data = self.coordinator.data
        if not data:
            return None
        return self._spec.value_fn(self.coordinator, data, self._zone_id)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data or self._spec.attrs_fn is None:
            return {}
        return self._spec.attrs_fn(self.coordinator, data, self._zone_id)


class HubDiagnosticSensor(CoordinatorEntity[HydronicMPCCoordinator], SensorEntity):
    """System-wide hydraulic and observer diagnostic sensor."""

    _attr_has_entity_name = True
    _unrecorded_attributes = frozenset({"forecast"})

    def __init__(
        self,
        coordinator: HydronicMPCCoordinator,
        entry: ConfigEntry,
        metric: str,
    ) -> None:
        super().__init__(coordinator)
        spec = HUB_SENSOR_SPECS[metric]
        self._spec = spec
        self._metric = metric
        self._attr_unique_id = f"{entry.entry_id}_hub_{metric}"
        self._attr_device_info = coordinator.hub_device_info()
        self._attr_name = spec.name
        self._attr_state_class = spec.state_class
        if spec.device_class is not None:
            self._attr_device_class = spec.device_class
        if spec.unit is not None:
            self._attr_native_unit_of_measurement = spec.unit
        if spec.suggested_display_precision is not None:
            self._attr_suggested_display_precision = spec.suggested_display_precision
        if spec.entity_category is not None:
            self._attr_entity_category = spec.entity_category
        if spec.suggested_display_precision is not None:
            self._attr_suggested_display_precision = spec.suggested_display_precision

    @property
    def native_value(self) -> float | int | str | None:
        data = self.coordinator.data
        if not data:
            return None
        return self._spec.value_fn(self.coordinator, data)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        data = self.coordinator.data
        if not data or self._spec.attrs_fn is None:
            return {}
        return self._spec.attrs_fn(self.coordinator, data)
