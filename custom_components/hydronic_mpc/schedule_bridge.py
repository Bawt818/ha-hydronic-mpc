"""Home Assistant Scheduler Card and native schedule.* discovery bridge."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Any
from zoneinfo import ZoneInfo

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .const import DOMAIN, PRESET_COMFORT
from .engine.models import SystemConfig, ZoneConfig
from .engine.schedule import (
    ZoneScheduleStep,
    build_zone_schedule_horizon,
    evaluate_ha_schedule_at,
    make_scheduler_card_evaluator,
)

_LOGGER = logging.getLogger(__name__)


@dataclass
class ScheduleHorizonResult:
    """Resolved per-(step, zone) schedule horizon plus human-readable diagnostics."""

    horizon: list[list[ZoneScheduleStep]] | None
    zone_schedule_sources: dict[str, str]
    zone_next_schedule_change: dict[str, str | None]


def resolve_zone_climate_entity_ids(
    hass: HomeAssistant,
    entry_id: str,
    zones: Sequence[ZoneConfig],
) -> dict[str, str]:
    """Map each zone id to its HA climate entity_id for Scheduler Card auto-discovery."""
    resolved: dict[str, str] = {}
    try:
        ent_reg = er.async_get(hass)
    except Exception:
        ent_reg = None
    for z in zones:
        eid = None
        if ent_reg is not None and hasattr(ent_reg, "async_get_entity_id"):
            eid = ent_reg.async_get_entity_id(
                "climate", DOMAIN, f"{entry_id}_{z.id}_climate"
            )
        resolved[z.id] = eid or f"climate.hydronic_coupled_mpc_{z.id}"
    return resolved


def _make_ha_schedule_evaluator(
    week_blocks: dict[str, Any],
    comfort_c: float,
    eco_c: float,
) -> Callable[[datetime], tuple[float, str]]:
    """Build a local-datetime evaluator for a native HA schedule.* block map."""

    def _eval(dt_local: datetime) -> tuple[float, str]:
        return evaluate_ha_schedule_at(week_blocks, dt_local, comfort_c, eco_c)

    return _eval


def _discover_scheduler_cards(
    hass: HomeAssistant,
    zones: Sequence[ZoneConfig],
    climate_ids: dict[str, str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
    """Discover enabled Scheduler Card switches targeting our zone climate entities."""
    scheduler_cards_by_zone: dict[str, list[dict[str, Any]]] = {z.id: [] for z in zones}
    scheduler_card_eids: dict[str, list[str]] = {z.id: [] for z in zones}
    states_obj = getattr(hass, "states", None)
    all_switches = (
        states_obj.async_all("switch")
        if states_obj is not None and hasattr(states_obj, "async_all")
        else []
    )
    for st in all_switches:
        eid = getattr(st, "entity_id", "")
        if not eid.startswith("switch.schedule_") or str(
            getattr(st, "state", "")
        ).lower() not in ("on", "triggered"):
            continue
        attrs = getattr(st, "attributes", None) or {}
        targets = attrs.get("entities") or []
        if isinstance(targets, str):
            targets = [targets]
        target_set = {str(t) for t in targets}
        for z in zones:
            if climate_ids[z.id] in target_set:
                scheduler_cards_by_zone[z.id].append(attrs)
                scheduler_card_eids[z.id].append(eid)
    return scheduler_cards_by_zone, scheduler_card_eids


async def async_build_zone_schedule_horizon(
    hass: HomeAssistant,
    entry_id: str,
    system_config: SystemConfig,
    *,
    hub_schedule_entity: str | None,
    night_setback_enabled: bool,
    zone_targets_heat: dict[str, float],
    zone_eco_targets_heat: dict[str, float],
    zone_preset_modes: dict[str, str],
    last_sched_mode: dict[str, str],
    now_utc: datetime,
) -> ScheduleHorizonResult:
    """Build per-(step, zone) schedule lookahead from Scheduler Card & HA schedules.

    Updates ``zone_preset_modes`` and ``last_sched_mode`` in place on schedule mode
    transitions when ``night_setback_enabled`` is True.
    """
    zones = system_config.zones
    zone_schedule_sources: dict[str, str] = {}
    zone_next_schedule_change: dict[str, str | None] = {}
    if not zones:
        return ScheduleHorizonResult(None, zone_schedule_sources, zone_next_schedule_change)

    tuning = system_config.tuning
    step_min = max(10, tuning.step_minutes)
    n_steps = max(2, int((tuning.horizon_hours * 60) // step_min))
    dt_s = step_min * 60.0

    tz_name = getattr(hass.config, "time_zone", None)
    try:
        local_tz: Any = ZoneInfo(tz_name) if tz_name else timezone.utc
    except Exception:
        local_tz = timezone.utc

    base_tz = now_utc.tzinfo or timezone.utc
    step_dts_local = [
        (
            now_utc
            if k == 0
            else datetime.fromtimestamp(now_utc.timestamp() + (k + 0.5) * dt_s, tz=base_tz)
        ).astimezone(local_tz)
        for k in range(n_steps)
    ]

    # 1. Discover enabled Scheduler Card switches targeting our zone climate entities
    climate_ids = resolve_zone_climate_entity_ids(hass, entry_id, zones)
    scheduler_cards_by_zone, scheduler_card_eids = _discover_scheduler_cards(
        hass, zones, climate_ids
    )

    # 2. Fetch any linked native HA schedule.* blocks once per tick
    ha_sched_entities: list[str] = []
    for z in zones:
        if scheduler_cards_by_zone[z.id]:
            continue
        sched_ent = z.schedule_entity or hub_schedule_entity
        if sched_ent and sched_ent not in ha_sched_entities:
            ha_sched_entities.append(sched_ent)

    ha_schedules: dict[str, dict[str, Any]] = {}
    if (
        ha_sched_entities
        and hasattr(hass, "services")
        and hasattr(hass.services, "async_call")
    ):
        try:
            resp = await hass.services.async_call(
                "schedule",
                "get_schedule",
                {"entity_id": ha_sched_entities},
                blocking=True,
                return_response=True,
            )
            if isinstance(resp, dict):
                ha_schedules = resp
        except Exception as err:
            _LOGGER.debug(
                "Failed reading HA schedule helpers (%s): %s", ha_sched_entities, err
            )

    # Preserve legacy 3-phase fallback when no external schedules exist and night_setback_c > 0
    any_external = any(scheduler_cards_by_zone.values()) or bool(ha_sched_entities)
    any_legacy_sb = any(z.night_setback_c > 0.0 for z in zones)
    if (
        not any_external
        and any_legacy_sb
        and all(zone_preset_modes.get(z.id, PRESET_COMFORT) == PRESET_COMFORT for z in zones)
    ):
        for z in zones:
            zone_schedule_sources[z.id] = (
                "legacy_hours" if z.night_setback_c > 0.0 else "none (24/7 preset)"
            )
            zone_next_schedule_change[z.id] = None
        return ScheduleHorizonResult(None, zone_schedule_sources, zone_next_schedule_change)

    # 3. Build per-zone horizon column, then transpose to [step][zone]
    per_zone_steps: list[list[ZoneScheduleStep]] = []
    now_local = step_dts_local[0]
    for z in zones:
        comfort_c = zone_targets_heat.get(z.id, z.target_heat_c)
        eco_c = zone_eco_targets_heat.get(
            z.id, round(max(15.0, comfort_c - z.night_setback_c), 1)
        )

        eval_fn: Callable[[datetime], tuple[float, str]] | None = None
        sc_list = scheduler_cards_by_zone.get(z.id) or []
        if sc_list:
            zone_schedule_sources[z.id] = (
                f"scheduler_card ({', '.join(scheduler_card_eids[z.id])})"
            )
            eval_fn = make_scheduler_card_evaluator(sc_list, comfort_c, eco_c)
        else:
            sched_ent = z.schedule_entity or hub_schedule_entity
            week_blocks = ha_schedules.get(sched_ent) if sched_ent else None
            if isinstance(week_blocks, dict):
                zone_schedule_sources[z.id] = f"ha_schedule ({sched_ent})"
                eval_fn = _make_ha_schedule_evaluator(week_blocks, comfort_c, eco_c)
            elif sched_ent:
                zone_schedule_sources[z.id] = f"ha_schedule_unavailable ({sched_ent})"
            else:
                zone_schedule_sources[z.id] = "none (24/7 preset)"

        if eval_fn is not None and night_setback_enabled:
            _, sched_mode0 = eval_fn(now_local)
            if last_sched_mode.get(z.id) != sched_mode0:
                last_sched_mode[z.id] = sched_mode0
                zone_preset_modes[z.id] = sched_mode0

        cur_preset = zone_preset_modes.get(z.id, PRESET_COMFORT)
        z_steps = build_zone_schedule_horizon(
            step_dts_local,
            eval_fn,
            comfort_c,
            eco_c,
            cur_preset,
            step_minutes=step_min,
        )
        s0 = z_steps[0]
        if s0.next_change_dt is not None and s0.next_change_mode is not None:
            hrs = max(0.0, (s0.next_change_dt - now_local).total_seconds() / 3600.0)
            suffix = ", comfort == eco" if s0.next_change_is_flat else ""
            zone_next_schedule_change[z.id] = (
                f"{s0.next_change_dt.strftime('%H:%M')} (in {hrs:.1f}h -> {s0.next_change_mode}{suffix})"
            )
        else:
            zone_next_schedule_change[z.id] = None
        per_zone_steps.append(z_steps)

    horizon = [[per_zone_steps[i][k] for i in range(len(zones))] for k in range(n_steps)]
    return ScheduleHorizonResult(horizon, zone_schedule_sources, zone_next_schedule_change)
