"""Home Assistant integration setup for Hydronic Coupled MPC."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import voluptuous as vol

from homeassistant import core as ha_core
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er

try:
    from homeassistant.exceptions import HomeAssistantError
except ImportError:  # pragma: no cover - lightweight test stubs
    class HomeAssistantError(Exception):  # type: ignore[no-redef]
        pass

if TYPE_CHECKING:
    from homeassistant.core import ServiceCall

from .calibration import (
    async_apply_calibration,
    async_revert_calibration,
    async_run_calibration,
)
from .const import DOMAIN, PLATFORMS
from .coordinator import HydronicMPCCoordinator
from .engine.calibration import CalibrationOptions

_LOGGER = logging.getLogger(__name__)

_HA_PLATFORMS = [Platform(p) for p in PLATFORMS]
SERVICE_CALIBRATE_MODEL = "calibrate_model"
SERVICE_REVERT_CALIBRATION = "revert_calibration"
SERVICE_RESET_ONLINE_ADAPTATION = "reset_online_adaptation"

def _build_calibrate_schema() -> Any:
    if hasattr(vol, "All") and hasattr(vol, "Coerce") and hasattr(vol, "Range"):
        days_validator = vol.All(vol.Coerce(int), vol.Range(min=3, max=30))
    else:
        days_validator = int
    return vol.Schema(
        {
            vol.Optional("entry_id"): str,
            vol.Optional("days", default=10): days_validator,
            vol.Optional("fit_hydraulic_weights", default=True): bool,
            vol.Optional("fit_thermal_mass", default=False): bool,
            vol.Optional("fit_couplings", default=True): bool,
            vol.Optional("fit_pass_through", default=True): bool,
            vol.Optional("fit_solar", default=True): bool,
            vol.Optional("exclude_high_watt_gains", default=True): bool,
            vol.Optional("apply", default=False): bool,
            vol.Optional("force", default=False): bool,
        }
    )


def _build_revert_schema() -> Any:
    return vol.Schema({vol.Optional("entry_id"): str})


def _build_reset_adaptation_schema() -> Any:
    zone_ids_validator: Any = vol.Any([str], str) if hasattr(vol, "Any") else list
    return vol.Schema(
        {
            vol.Optional("entry_id"): str,
            vol.Optional("zone_ids"): zone_ids_validator,
            vol.Optional("reset_u_out_scale", default=True): bool,
            vol.Optional("reset_solar_mult", default=True): bool,
            vol.Optional("reset_duty_cycle", default=True): bool,
        }
    )


def _resolve_target_entry(hass: HomeAssistant, entry_id: str | None) -> ConfigEntry:
    entries = hass.config_entries.async_entries(DOMAIN)
    if not entries:
        raise HomeAssistantError("No Hydronic Coupled MPC config entries are loaded.")
    if entry_id:
        for entry in entries:
            if entry.entry_id == entry_id:
                return entry
        raise HomeAssistantError(f"Unknown Hydronic Coupled MPC entry_id '{entry_id}'.")
    if len(entries) > 1:
        raise HomeAssistantError(
            "Multiple Hydronic Coupled MPC hubs exist; please specify entry_id."
        )
    return entries[0]


def _async_register_services(hass: HomeAssistant) -> None:
    if not hasattr(hass.services, "async_register"):
        return
    if not hasattr(hass, "data") or not isinstance(hass.data, dict):
        return
    domain_data = hass.data.setdefault(DOMAIN, {})
    if domain_data.get("services_registered"):
        return

    async def _handle_calibrate(call: ServiceCall) -> dict[str, Any]:
        data = dict(call.data)
        entry = _resolve_target_entry(hass, data.get("entry_id"))
        coordinator = getattr(entry, "runtime_data", None)
        if coordinator is None:
            raise HomeAssistantError("Target config entry coordinator is not ready.")

        opts = CalibrationOptions(
            fit_hydraulic_weights=bool(data.get("fit_hydraulic_weights", True)),
            fit_thermal_mass=bool(data.get("fit_thermal_mass", False)),
            fit_couplings=bool(data.get("fit_couplings", True)),
            fit_pass_through=bool(data.get("fit_pass_through", True)),
            fit_solar=bool(data.get("fit_solar", True)),
            exclude_high_watt_gains=bool(data.get("exclude_high_watt_gains", True)),
        )
        result = await async_run_calibration(
            hass,
            coordinator,
            days=int(data.get("days", 10)),
            options=opts,
        )
        applied = False
        if data.get("apply", False):
            await async_apply_calibration(
                hass,
                entry,
                coordinator,
                result,
                force=bool(data.get("force", False)),
                update_entry=True,
            )
            applied = True
        payload = result.to_dict()
        payload["applied"] = applied
        return payload

    async def _handle_revert(call: ServiceCall) -> dict[str, Any]:
        entry = _resolve_target_entry(hass, call.data.get("entry_id"))
        coordinator = getattr(entry, "runtime_data", None)
        if coordinator is None:
            raise HomeAssistantError("Target config entry coordinator is not ready.")
        await async_revert_calibration(hass, entry, coordinator, update_entry=True)
        return {"reverted": True, "entry_id": entry.entry_id}

    async def _handle_reset_adaptation(call: ServiceCall) -> dict[str, Any]:
        data = dict(call.data)
        entry = _resolve_target_entry(hass, data.get("entry_id"))
        coordinator = getattr(entry, "runtime_data", None)
        if coordinator is None:
            raise HomeAssistantError("Target config entry coordinator is not ready.")
        raw_zids = data.get("zone_ids")
        zone_ids: list[str] | None
        if raw_zids is None:
            zone_ids = None
        elif isinstance(raw_zids, str):
            parsed = [part.strip() for part in raw_zids.split(",") if part.strip()]
            zone_ids = parsed or None
        else:
            parsed = [str(part).strip() for part in raw_zids if str(part).strip()]
            zone_ids = parsed or None

        reset_u_out = bool(data.get("reset_u_out_scale", True))
        reset_solar = bool(data.get("reset_solar_mult", True))
        reset_duty = bool(data.get("reset_duty_cycle", True))
        try:
            summary = coordinator.observer.reset_online_adaptation(
                reset_u_out=reset_u_out,
                reset_solar=reset_solar,
                zone_ids=zone_ids,
            )
        except ValueError as err:
            raise HomeAssistantError(str(err)) from err

        if reset_duty and hasattr(coordinator, "duty_learner"):
            coordinator.duty_learner.reset(
                coordinator.system_config.tuning.heat_source_profile.source_type
            )

        await coordinator.async_save_storage()
        if hasattr(coordinator, "async_request_refresh"):
            await coordinator.async_request_refresh()
        return {
            "entry_id": entry.entry_id,
            "reset_u_out_scale": reset_u_out,
            "reset_solar_mult": reset_solar,
            "duty_cycle_reset": reset_duty,
            **summary,
        }

    supports_opt = getattr(ha_core, "SupportsResponse", None)
    kwargs_cal: dict[str, Any] = {"schema": _build_calibrate_schema()}
    kwargs_rev: dict[str, Any] = {"schema": _build_revert_schema()}
    kwargs_rst: dict[str, Any] = {"schema": _build_reset_adaptation_schema()}
    if supports_opt is not None and hasattr(supports_opt, "OPTIONAL"):
        kwargs_cal["supports_response"] = supports_opt.OPTIONAL
        kwargs_rev["supports_response"] = supports_opt.OPTIONAL
        kwargs_rst["supports_response"] = supports_opt.OPTIONAL

    for name, handler, kw in (
        (SERVICE_CALIBRATE_MODEL, _handle_calibrate, kwargs_cal),
        (SERVICE_REVERT_CALIBRATION, _handle_revert, kwargs_rev),
        (SERVICE_RESET_ONLINE_ADAPTATION, _handle_reset_adaptation, kwargs_rst),
    ):
        try:
            hass.services.async_register(DOMAIN, name, handler, **kw)
        except TypeError:
            hass.services.async_register(DOMAIN, name, handler)

    domain_data["services_registered"] = True


def _async_unregister_services_if_unused(hass: HomeAssistant, unloading_entry_id: str) -> None:
    if not hasattr(hass, "data") or not isinstance(hass.data, dict):
        return
    domain_data = hass.data.get(DOMAIN)
    if not isinstance(domain_data, dict) or not domain_data.get("services_registered"):
        return
    if not hasattr(hass, "config_entries") or not hasattr(hass.config_entries, "async_entries"):
        return
    remaining = [
        e for e in hass.config_entries.async_entries(DOMAIN) if e.entry_id != unloading_entry_id
    ]
    if remaining:
        return
    if hasattr(hass.services, "async_remove"):
        hass.services.async_remove(DOMAIN, SERVICE_CALIBRATE_MODEL)
        hass.services.async_remove(DOMAIN, SERVICE_REVERT_CALIBRATION)
        hass.services.async_remove(DOMAIN, SERVICE_RESET_ONLINE_ADAPTATION)
    domain_data["services_registered"] = False


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Hydronic Coupled MPC from a config entry."""
    _async_register_services(hass)
    coordinator = HydronicMPCCoordinator(hass, entry)
    await coordinator.async_load_storage()
    await coordinator.async_config_entry_first_refresh()

    entry.runtime_data = coordinator
    coordinator.async_setup_listeners()

    dev_reg = dr.async_get(hass)
    hub_device = dev_reg.async_get_or_create(
        config_entry_id=entry.entry_id,
        identifiers={(DOMAIN, entry.entry_id)},
        name=coordinator.hub_name,
        manufacturer="Hydronic Coupled MPC",
        model="Centralized MPC Hub",
        entry_type=dr.DeviceEntryType.SERVICE,
    )
    coordinator.hub_device_id = hub_device.id

    _async_migrate_legacy_unique_ids(hass, entry)
    await hass.config_entries.async_forward_entry_setups(entry, _HA_PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry and persist state."""
    coordinator: HydronicMPCCoordinator | None = getattr(entry, "runtime_data", None)
    if coordinator is not None:
        coordinator.async_teardown_listeners()
        await coordinator.async_save_storage()

    unloaded = await hass.config_entries.async_unload_platforms(entry, _HA_PLATFORMS)
    if unloaded:
        _async_unregister_services_if_unused(hass, entry.entry_id)
    return unloaded


async def _async_reload_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload config entry when options are updated."""
    await hass.config_entries.async_reload(entry.entry_id)


def _async_migrate_legacy_unique_ids(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Migrate renamed hub entity unique_ids in the HA entity registry."""
    if not hasattr(er, "async_get"):
        return
    ent_reg = er.async_get(hass)
    if ent_reg is None or not hasattr(ent_reg, "async_get_entity_id"):
        return
    migrations = (
        ("sensor", f"{entry.entry_id}_hub_required_return_temp", f"{entry.entry_id}_hub_required_water_temp"),
        ("sensor", f"{entry.entry_id}_hub_luxtronik_writes_today", f"{entry.entry_id}_hub_hp_writes_today"),
        ("switch", f"{entry.entry_id}_luxtronik_nudge_enabled", f"{entry.entry_id}_hp_curve_control_enabled"),
    )
    for platform, old_uid, new_uid in migrations:
        if ent_reg.async_get_entity_id(platform, DOMAIN, new_uid) is not None:
            continue
        old_entity_id = ent_reg.async_get_entity_id(platform, DOMAIN, old_uid)
        if old_entity_id is not None:
            ent_reg.async_update_entity(old_entity_id, new_unique_id=new_uid)
