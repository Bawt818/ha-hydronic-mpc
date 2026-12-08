"""Home Assistant integration setup for Hydronic Coupled MPC."""
from __future__ import annotations

import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr, entity_registry as er

from .const import DOMAIN, PLATFORMS
from .coordinator import HydronicMPCCoordinator

_LOGGER = logging.getLogger(__name__)

_HA_PLATFORMS = [Platform(p) for p in PLATFORMS]


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Hydronic Coupled MPC from a config entry."""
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

    return await hass.config_entries.async_unload_platforms(entry, _HA_PLATFORMS)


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
