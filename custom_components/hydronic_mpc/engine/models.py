"""Dataclasses and serialization helpers for the Hydronic Coupled MPC engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from .heat_source import (
    HeatSourceProfile,
    get_heat_source_profile,
    normalize_heat_source_type,
)


@dataclass
class WindowConfig:
    """Physical window specification for orientation-aware solar gain."""

    id: str
    zone_id: str
    name: str
    height_cm: float
    width_cm: float
    azimuth_deg: float  # 0=N, 90=E (115 rotated), 180=S (205), 270=W (295)
    tilt_deg: float = 90.0  # 90=vertical, 35=attic roof window
    shgc: float = 0.50
    shading_factor: float = 1.0  # <1.0 for fixed external shading
    overhang_cutoff_deg: float = 90.0  # Sun elevation above which overhang blocks direct beam (90 = none)
    azimuth_min_deg: float = 0.0  # Clockwise azimuth where side-wall/building shadow clears (0 = none)
    azimuth_max_deg: float = 360.0  # Clockwise azimuth where side-wall/building shadow begins (360 = none)
    shutter_entity: str | None = None
    shutter_attenuation: float = 0.90  # Fraction of solar gain blocked when shutter closed
    daytime_expected_closure: float = 0.0  # Used at night when forecasting daytime sun

    @property
    def area_m2(self) -> float:
        return max(0.0, (self.height_cm * self.width_cm) / 10000.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WindowConfig:
        return cls(
            id=str(data["id"]),
            zone_id=str(data["zone_id"]),
            name=str(data["name"]),
            height_cm=float(data["height_cm"]),
            width_cm=float(data["width_cm"]),
            azimuth_deg=float(data["azimuth_deg"]),
            tilt_deg=float(data.get("tilt_deg", 90.0)),
            shgc=float(data.get("shgc", 0.50)),
            shading_factor=float(data.get("shading_factor", 1.0)),
            overhang_cutoff_deg=float(data.get("overhang_cutoff_deg", 90.0)),
            azimuth_min_deg=float(data.get("azimuth_min_deg", 0.0)),
            azimuth_max_deg=float(data.get("azimuth_max_deg", 360.0)),
            shutter_entity=data.get("shutter_entity") or None,
            shutter_attenuation=float(data.get("shutter_attenuation", 0.90)),
            daytime_expected_closure=float(data.get("daytime_expected_closure", 0.0)),
        )


@dataclass
class GainConfig:
    """Explicit internal heat gain mapping (power sensor or state step)."""

    id: str
    name: str
    zone_id: str
    entity_id: str
    gain_type: str = "power_sensor"  # "power_sensor" | "state_step"
    efficiency: float = 1.0
    active_states: list[str] = field(
        default_factory=lambda: ["on", "run", "running", "preheating", "heating"]
    )
    fixed_watts: float = 0.0
    secondary_zone_id: str | None = None
    secondary_fraction: float = 0.0
    predict_habitual: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GainConfig:
        raw_states = data.get("active_states", ["on", "run", "running", "preheating", "heating"])
        if isinstance(raw_states, str):
            active_states = [s.strip() for s in raw_states.split(",") if s.strip()]
        else:
            active_states = [str(s).strip() for s in raw_states if str(s).strip()]
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            zone_id=str(data["zone_id"]),
            entity_id=str(data["entity_id"]),
            gain_type=str(data.get("gain_type", "power_sensor")),
            efficiency=float(data.get("efficiency", 1.0)),
            active_states=active_states,
            fixed_watts=float(data.get("fixed_watts", 0.0)),
            secondary_zone_id=data.get("secondary_zone_id") or None,
            secondary_fraction=float(data.get("secondary_fraction", 0.0)),
            predict_habitual=bool(data.get("predict_habitual", False)),
        )


@dataclass
class CouplingConfig:
    """Inter-room thermal conductance edge G_ij (W/K >= 0)."""

    id: str
    zone_a: str
    zone_b: str
    conductance_wk: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CouplingConfig:
        return cls(
            id=str(data["id"]),
            zone_a=str(data["zone_a"]),
            zone_b=str(data["zone_b"]),
            conductance_wk=max(0.0, float(data["conductance_wk"])),
        )


@dataclass
class PassThroughLink:
    """Transit pipe heat gain in a zone triggered by flow to a specific downstream source."""

    source: str  # "__aoz__", controlled zone id, uncontrolled zone id, or "__any__"
    weight: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PassThroughLink:
        return cls(
            source=str(data.get("source", "")).strip(),
            weight=max(0.0, float(data.get("weight", 0.0))),
        )


@dataclass
class ZoneConfig:
    """Thermal and hydraulic parameters for one controlled UFH zone."""

    id: str
    name: str
    temp_entity: str
    valve_entities: list[str]
    humidity_entity: str | None = None
    normally_closed: bool = True
    hydraulic_weight: float = 2.0
    pass_through_weight: float = 0.0
    pass_through_links: list[PassThroughLink] = field(default_factory=list)
    c_slab_mj_k: float = 7.5
    c_air_mj_k: float = 1.2
    g_sa_wk: float = 190.0
    u_out_wk: float = 15.0
    base_gain_w: float = 30.0
    fallback_solar_area_m2: float = 0.0
    operative_alpha: float = 0.72
    target_heat_c: float = 21.5
    target_cool_c: float = 23.5
    cooling_priority_offset_c: float = 0.0
    night_setback_c: float = 0.0
    pv_precharge_max_c: float = 0.35
    envelope_loss_factor: float = 1.0
    hvac_mode: str = "heat"  # "heat" | "cool" | "off"
    schedule_entity: str | None = None
    eco_heat_c: float | None = None
    eco_cool_c: float | None = None
    adaptive_cold_setback: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZoneConfig:
        valves = data.get("valve_entities", [])
        if isinstance(valves, str):
            valves = [v.strip() for v in valves.split(",") if v.strip()]
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            temp_entity=str(data["temp_entity"]),
            valve_entities=[str(v) for v in valves],
            humidity_entity=data.get("humidity_entity") or None,
            normally_closed=bool(data.get("normally_closed", True)),
            hydraulic_weight=max(0.05, float(data.get("hydraulic_weight", 2.0))),
            pass_through_weight=max(0.0, float(data.get("pass_through_weight", 0.0))),
            pass_through_links=[
                link
                for link in (
                    PassThroughLink.from_dict(item)
                    for item in (data.get("pass_through_links") or [])
                    if isinstance(item, dict)
                )
                if link.source and link.weight > 0.0
            ],
            c_slab_mj_k=max(0.5, float(data.get("c_slab_mj_k", 7.5))),
            c_air_mj_k=max(0.1, float(data.get("c_air_mj_k", 1.2))),
            g_sa_wk=max(10.0, float(data.get("g_sa_wk", 190.0))),
            u_out_wk=max(1.0, float(data.get("u_out_wk", 15.0))),
            base_gain_w=float(data.get("base_gain_w", 30.0)),
            fallback_solar_area_m2=min(
                20.0, max(0.0, float(data.get("fallback_solar_area_m2", 0.0)))
            ),
            operative_alpha=min(0.95, max(0.3, float(data.get("operative_alpha", 0.72)))),
            target_heat_c=float(data.get("target_heat_c", 21.5)),
            target_cool_c=float(data.get("target_cool_c", 23.5)),
            cooling_priority_offset_c=float(data.get("cooling_priority_offset_c", 0.0)),
            night_setback_c=min(4.0, max(0.0, float(data.get("night_setback_c", 0.0)))),
            pv_precharge_max_c=min(2.0, max(0.0, float(data.get("pv_precharge_max_c", 0.35)))),
            envelope_loss_factor=min(2.5, max(0.5, float(data.get("envelope_loss_factor", 1.0)))),
            hvac_mode=str(data.get("hvac_mode", "heat")),
            schedule_entity=data.get("schedule_entity") or None,
            eco_heat_c=float(data["eco_heat_c"]) if data.get("eco_heat_c") is not None else None,
            eco_cool_c=float(data["eco_cool_c"]) if data.get("eco_cool_c") is not None else None,
            adaptive_cold_setback=bool(data.get("adaptive_cold_setback", True)),
        )


@dataclass
class UncontrolledZoneConfig:
    """Externally managed UFH zone (not AOZ, not actuated by MPC) tracked for hydraulics."""

    id: str
    name: str
    state_entities: list[str]
    hydraulic_weight: float = 2.0
    normally_closed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UncontrolledZoneConfig:
        entities = data.get("state_entities", [])
        if isinstance(entities, str):
            entities = [e.strip() for e in entities.split(",") if e.strip()]
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            state_entities=[str(e) for e in entities if str(e).strip()],
            hydraulic_weight=max(0.05, float(data.get("hydraulic_weight", 2.0))),
            normally_closed=bool(data.get("normally_closed", True)),
        )


@dataclass
class TuningConfig:
    """MPC cost weights, safety bounds, and hydraulic limits."""

    always_on_weight: float = 6.0
    nominal_hp_power_w: float = 10500.0
    horizon_hours: int = 8
    step_minutes: int = 30
    overheat_weight: float = 4.0
    underheat_weight: float = 1.0
    deadband_c: float = 0.15
    cold_keep_open_bonus: float = 0.22
    cold_outdoor_thresh_c: float = 8.0
    low_solar_thresh_wm2: float = 120.0
    min_active_flow_weight: float = 2.5
    min_flow_penalty: float = 0.02
    min_safe_flow_weight: float = 0.0
    min_safe_flow_mode: str = "always"  # "always" | "when_active"
    min_dwell_minutes: int = 25
    switch_penalty: float = 0.015
    mid_cycle_close_penalty: float = 0.0
    mid_cycle_open_penalty: float = 0.5
    hard_overheat_c: float = 0.8
    dew_point_guard_enabled: bool = False
    dew_point_margin_c: float = 1.5
    dew_point_margin_overridden: bool = False
    cool_solar_lead_c_per_kw: float = 0.4
    heat_source_type: str = "gshp_fixed"
    hp_modulation_type: str = "fixed_speed"  # "fixed_speed" | "inverter" (derived from heat_source_type)
    hp_target_temp_ref: str = "return"  # "return" | "flow"
    min_hp_power_w: float | None = None
    hp_max_writes_per_day: int = 6
    hp_write_cooldown_hours: float = 3.0
    hp_suppress_offset_k: float = -2.0
    hp_boost_offset_k: float = 0.5
    hp_water_temp_margin_k: float = 0.0
    evening_start_hour: float = 17.5
    night_start_hour: float = 23.5
    morning_end_hour: float = 9.0
    solar_morning_forgiveness_c: float = 0.25
    pv_installed_kwp: float = 0.0
    pv_hp_elec_power_w: float = 2000.0
    pv_baseload_w: float = 400.0
    pv_self_consumption_bonus: float = 0.22
    rh_comfort_coeff: float = 0.01
    envelope_radiant_coeff: float = 1.0
    cycle_trim_enabled: bool = False
    cycle_fatigue_half_life_minutes: int = 45
    cycle_soft_trim_minutes: int = 60
    cycle_soft_trim_offset_k: float = -2.0
    cycle_hard_trim_minutes: int = 75
    cycle_hard_trim_offset_k: float = -3.0
    cycle_trim_hold_minutes: int = 25
    post_dhw_bonus_enabled: bool = True
    post_dhw_delay_minutes: int = 10
    post_dhw_window_end_minutes: int = 40
    post_dhw_bonus: float = 0.06

    def __post_init__(self) -> None:
        if (
            self.heat_source_type == "gshp_fixed"
            and self.hp_modulation_type == "inverter"
        ):
            self.heat_source_type = "gshp_inverter"
        profile = get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)
        self.heat_source_type = profile.source_type
        self.hp_modulation_type = profile.modulation_type

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def heat_source_profile(self) -> HeatSourceProfile:
        """Return the resolved HeatSourceProfile for this configuration."""
        return get_heat_source_profile(self.heat_source_type, self.hp_modulation_type)

    def effective_min_hp_power_w(self, profile: HeatSourceProfile | None = None) -> float:
        """Return minimum modulating thermal output (W), falling back to profile ratio."""
        if self.min_hp_power_w is not None and self.min_hp_power_w >= 0.0:
            return float(self.min_hp_power_w)
        prof = profile or self.heat_source_profile
        return float(self.nominal_hp_power_w) * float(prof.default_min_power_ratio)

    def effective_dew_point_margin_c(self, profile: HeatSourceProfile | None = None) -> float:
        """Return dew-point safety margin (°C), defaulting to profile value unless overridden."""
        if self.dew_point_margin_overridden:
            return float(self.dew_point_margin_c)
        prof = profile or self.heat_source_profile
        if abs(float(self.dew_point_margin_c) - 1.5) < 1e-6:
            return float(prof.default_dew_point_margin_c)
        return float(self.dew_point_margin_c)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TuningConfig:
        if not data:
            return cls()
        migrated = dict(data)
        legacy_map = (
            ("max_luxtronik_writes_per_day", "hp_max_writes_per_day"),
            ("luxtronik_cooldown_hours", "hp_write_cooldown_hours"),
            ("luxtronik_suppress_offset_k", "hp_suppress_offset_k"),
            ("luxtronik_boost_offset_k", "hp_boost_offset_k"),
            ("brine_cycle_trim_enabled", "cycle_trim_enabled"),
            ("brine_trim_min_minutes", "cycle_hard_trim_minutes"),
            ("brine_trim_max_offset_k", "cycle_hard_trim_offset_k"),
            ("brine_trim_hold_minutes", "cycle_trim_hold_minutes"),
        )
        for old_k, new_k in legacy_map:
            if new_k not in migrated and old_k in migrated:
                migrated[new_k] = migrated[old_k]

        defaults = cls()
        kwargs: dict[str, Any] = {}
        for field_name, default_val in asdict(defaults).items():
            raw = migrated.get(field_name, default_val)
            if isinstance(default_val, bool):
                kwargs[field_name] = bool(raw)
            elif isinstance(default_val, int):
                kwargs[field_name] = int(raw)
            elif isinstance(default_val, str):
                kwargs[field_name] = str(raw) if raw is not None else default_val
            elif raw is None:
                kwargs[field_name] = None
            else:
                kwargs[field_name] = float(raw)
        kwargs["always_on_weight"] = max(0.0, float(kwargs["always_on_weight"]))
        kwargs["min_safe_flow_weight"] = max(0.0, float(kwargs["min_safe_flow_weight"]))
        if kwargs["min_safe_flow_mode"] not in ("always", "when_active"):
            kwargs["min_safe_flow_mode"] = "always"
        resolved_source = normalize_heat_source_type(
            migrated.get("heat_source_type"),
            migrated.get("hp_modulation_type"),
        )
        kwargs["heat_source_type"] = resolved_source
        kwargs["hp_modulation_type"] = get_heat_source_profile(resolved_source).modulation_type
        if kwargs["hp_target_temp_ref"] not in ("return", "flow"):
            kwargs["hp_target_temp_ref"] = "return"
        kwargs["hp_max_writes_per_day"] = max(0, int(kwargs["hp_max_writes_per_day"]))
        kwargs["hp_write_cooldown_hours"] = max(0.0, float(kwargs["hp_write_cooldown_hours"]))
        kwargs["hp_water_temp_margin_k"] = max(
            -3.0, min(3.0, float(kwargs["hp_water_temp_margin_k"]))
        )
        kwargs["cycle_fatigue_half_life_minutes"] = max(
            5, int(kwargs["cycle_fatigue_half_life_minutes"])
        )
        kwargs["cycle_soft_trim_minutes"] = min(
            int(kwargs["cycle_soft_trim_minutes"]),
            int(kwargs["cycle_hard_trim_minutes"]),
        )
        kwargs["cycle_hard_trim_offset_k"] = min(
            float(kwargs["cycle_hard_trim_offset_k"]),
            float(kwargs["cycle_soft_trim_offset_k"]),
        )
        return cls(**kwargs)


@dataclass
class SystemConfig:
    """Complete topology and tuning specification."""

    latitude: float
    longitude: float
    zones: list[ZoneConfig]
    uncontrolled_zones: list[UncontrolledZoneConfig] = field(default_factory=list)
    windows: list[WindowConfig] = field(default_factory=list)
    gains: list[GainConfig] = field(default_factory=list)
    couplings: list[CouplingConfig] = field(default_factory=list)
    tuning: TuningConfig = field(default_factory=TuningConfig)

    def zone_index(self) -> dict[str, int]:
        return {z.id: idx for idx, z in enumerate(self.zones)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "zones": [z.to_dict() for z in self.zones],
            "uncontrolled_zones": [u.to_dict() for u in self.uncontrolled_zones],
            "windows": [w.to_dict() for w in self.windows],
            "gains": [g.to_dict() for g in self.gains],
            "couplings": [c.to_dict() for c in self.couplings],
            "tuning": self.tuning.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SystemConfig:
        return cls(
            latitude=float(data.get("latitude", 52.23)),
            longitude=float(data.get("longitude", 21.01)),
            zones=[ZoneConfig.from_dict(z) for z in data.get("zones", [])],
            uncontrolled_zones=[
                UncontrolledZoneConfig.from_dict(u)
                for u in data.get("uncontrolled_zones", [])
            ],
            windows=[WindowConfig.from_dict(w) for w in data.get("windows", [])],
            gains=[GainConfig.from_dict(g) for g in data.get("gains", [])],
            couplings=[CouplingConfig.from_dict(c) for c in data.get("couplings", [])],
            tuning=TuningConfig.from_dict(data.get("tuning")),
        )


@dataclass
class TelemetrySnapshot:
    """Instantaneous measurements read from Home Assistant."""

    timestamp_utc: datetime
    zone_temps: dict[str, float | None]
    zone_humidities: dict[str, float | None]
    valve_open: dict[str, bool]
    compressor_on: bool
    hp_status: str  # normalized lowercase: "heating", "hot_water", "cooling", "no_request", etc.
    hp_heat_output_w: float | None
    flow_in_temp: float | None
    flow_out_temp: float | None
    outdoor_temp: float
    cooling_active: bool = False
    shutter_closures: dict[str, float] = field(default_factory=dict)  # cover entity -> [0..1]
    cloud_coverage_pct: float | None = None
    weather_condition: str | None = None
    hp_offset_k: float | None = None
    heating_cycle_age_s: float | None = None
    compressor_cycle_age_s: float | None = None
    cycle_fatigue_min: float | None = None
    pv_power_w: float | None = None
    grid_export_w: float | None = None
    pv_forecast_next_hour_w: float | None = None
    brine_in_temp: float | None = None
    hp_target_temp: float | None = None
    hp_target_temp_unavailable: bool = False
    seconds_since_dhw_end: float | None = None
    uncontrolled_valve_open: dict[str, bool] = field(default_factory=dict)
    solar_override_wm2: float | None = None
    has_active_entity: bool = True
    has_status_entity: bool = True
    hp_defrost_on: bool = False
    hp_elec_power_w: float | None = None
    hp_flow_rate_l_min: float | None = None
    hp_modulation_pct: float | None = None
    has_defrost_entity: bool = False


@dataclass
class ForecastStep:
    """Single future weather step over the MPC horizon."""

    timestamp_utc: datetime
    outdoor_temp: float
    cloud_coverage_pct: float | None = None
    weather_condition: str | None = None


@dataclass
class ZoneEstimate:
    """Observer state & diagnostic estimate for one zone."""

    zone_id: str
    t_air: float
    t_slab: float
    d_bias_w: float
    t_operative: float
    solar_gain_w: float
    ufh_power_w: float
    internal_gain_w: float
    u_out_scale: float
    solar_mult: float
    dew_point_c: float | None = None
    sensor_healthy: bool = True
    env_radiant_offset_c: float = 0.0


@dataclass
class ControlDecision:
    """Output of the centralized optimizer at one decision tick."""

    season_mode: str  # "heating" | "cooling" | "off"
    recommended_valves: dict[str, bool]
    dew_point_locked: dict[str, bool]
    predicted_6h_peak_c: dict[str, float]
    active_flow_fraction: float
    recommended_hp_offset_k: float | None = None
    reason: str = ""
    solve_time_ms: float = 0.0
    schedule_phase: str = "off"
    pv_surplus_w: float = 0.0
    pv_forecast_peak_w: float = 0.0
    effective_lower_target_c: dict[str, float] = field(default_factory=dict)
    effective_upper_target_c: dict[str, float] = field(default_factory=dict)
    required_water_temp_c: float | None = None
    raw_required_water_temp_c: float | None = None
    cycle_trim_active: bool = False
    cycle_trim_offset_k: float | None = None
    hp_control_reason: str = "disabled"
    hp_base_offset_k: float | None = None
    hp_pulse_offset_k: float | None = None
    post_dhw_bonus_active: bool = False
    coast_6h_peak_c: dict[str, float] = field(default_factory=dict)
    zone_reasons: dict[str, str] = field(default_factory=dict)
    thermal_demand: bool = False
    min_safe_flow_active: bool = False
    open_controlled_weight: float = 0.0
    open_uncontrolled_weight: float = 0.0
