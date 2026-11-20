"""Integration validation, JSON/syntax checks, and mocked HA coordinator tests."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import py_compile
import sys
import types
from unittest.mock import AsyncMock

COMP_DIR = Path(__file__).resolve().parents[1] / "custom_components" / "hydronic_mpc"


def test_json_manifests_and_syntax():
    manifest = json.loads((COMP_DIR / "manifest.json").read_text())
    assert manifest["domain"] == "hydronic_mpc"
    assert manifest["requirements"] == []
    assert manifest["config_flow"] is True

    strings = json.loads((COMP_DIR / "strings.json").read_text())
    en = json.loads((COMP_DIR / "translations" / "en.json").read_text())
    assert strings == en
    assert "user" in strings["config"]["step"]
    assert "add_zone" in strings["config"]["step"]
    for step_key in [
        "init",
        "manage_zones",
        "zone_add",
        "zone_edit",
        "zone_edit_form",
        "zone_remove",
        "manage_windows",
        "window_add",
        "window_edit",
        "window_edit_form",
        "window_remove",
        "manage_gains",
        "gain_add",
        "gain_edit",
        "gain_edit_form",
        "gain_remove",
        "manage_couplings",
        "coupling_add",
        "coupling_remove",
        "tuning",
    ]:
        assert step_key in strings["options"]["step"]

    # Compile every Python file
    for py_file in COMP_DIR.rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)

    # Verify HA 2026 OptionsFlow safety: no self.config_entry = assignment
    cf_text = (COMP_DIR / "config_flow.py").read_text()
    assert "self.config_entry =" not in cf_text

    # Verify EntitySelector keys never receive empty-string defaults
    assert 'default=d.get("shutter_entity") or ""' not in cf_text
    assert 'default=d.get("humidity_entity") or ""' not in cf_text
    assert 'default=d.get("temp_entity", "")' not in cf_text
    assert 'default=d.get("entity_id", "")' not in cf_text


def _install_ha_mocks(monkeypatch_states: dict[str, tuple[str, dict]]):
    """Install lightweight Home Assistant stubs into sys.modules for unit testing."""
    ha = types.ModuleType("homeassistant")
    ha_ce = types.ModuleType("homeassistant.config_entries")
    ha_comp = types.ModuleType("homeassistant.components")
    ha_comp_climate = types.ModuleType("homeassistant.components.climate")
    ha_comp_sensor = types.ModuleType("homeassistant.components.sensor")
    ha_comp_binary = types.ModuleType("homeassistant.components.binary_sensor")
    ha_comp_switch = types.ModuleType("homeassistant.components.switch")
    ha_comp_select = types.ModuleType("homeassistant.components.select")
    ha_const = types.ModuleType("homeassistant.const")
    ha_core = types.ModuleType("homeassistant.core")
    ha_helpers = types.ModuleType("homeassistant.helpers")
    ha_dr = types.ModuleType("homeassistant.helpers.device_registry")
    ha_ep = types.ModuleType("homeassistant.helpers.entity_platform")
    ha_event = types.ModuleType("homeassistant.helpers.event")
    ha_sel = types.ModuleType("homeassistant.helpers.selector")
    ha_storage = types.ModuleType("homeassistant.helpers.storage")
    ha_uc = types.ModuleType("homeassistant.helpers.update_coordinator")

    vol = types.ModuleType("voluptuous")
    vol.Schema = lambda s: s
    vol.Required = lambda k, **kw: k
    vol.Optional = lambda k, **kw: k

    class ConfigEntry:
        def __init__(self, entry_id, data, options=None):
            self.entry_id = entry_id
            self.data = data
            self.options = options or {}
            self.runtime_data = None

    class ConfigFlow:
        def __init_subclass__(cls, **kwargs):
            pass

    class OptionsFlow:
        pass

    class Platform:
        def __init__(self, val):
            self.value = val

    class StateObj:
        def __init__(self, state, attributes=None):
            self.state = state
            self.attributes = attributes or {}

    class StatesRegistry:
        def __init__(self, mapping):
            self._m = mapping

        def get(self, eid):
            if eid not in self._m:
                return None
            st, attrs = self._m[eid]
            return StateObj(st, attrs)

    class ServicesRegistry:
        def __init__(self):
            self.calls = []

        async def async_call(self, domain, service, data, blocking=False, return_response=False):
            self.calls.append((domain, service, dict(data)))
            if domain == "weather" and service == "get_forecasts":
                return {data["entity_id"]: {"forecast": []}}
            return {}

    class HomeAssistant:
        def __init__(self, states_map):
            self.states = StatesRegistry(states_map)
            self.services = ServicesRegistry()
            self.config = types.SimpleNamespace(latitude=52.23, longitude=21.01)
            self.loop = asyncio.get_event_loop()

        def async_create_task(self, coro):
            return self.loop.create_task(coro)

    class Store:
        _MEM = {}

        def __init__(self, hass, version, key):
            self.key = key

        async def async_load(self):
            return self._MEM.get(self.key)

        async def async_save(self, data):
            self._MEM[self.key] = data

    class DataUpdateCoordinator:
        def __class_getitem__(cls, item):
            return cls

        def __init__(self, hass, logger, name, update_interval):
            self.hass = hass
            self.logger = logger
            self.name = name
            self.update_interval = update_interval
            self.data = None

        async def async_config_entry_first_refresh(self):
            self.data = await self._async_update_data()

        async def async_request_refresh(self):
            self.data = await self._async_update_data()

    class CoordinatorEntity:
        def __class_getitem__(cls, item):
            return cls

        def __init__(self, coordinator):
            self.coordinator = coordinator

    class DeviceEntryType:
        SERVICE = "service"

    def DeviceInfo(**kwargs):
        return dict(kwargs)

    class FakeDeviceRegistry:
        def __init__(self):
            self.devices = {}
            self.removed = []

        def add_device(self, dev_id, identifiers):
            dev = types.SimpleNamespace(id=dev_id, identifiers=set(identifiers))
            self.devices[frozenset(identifiers)] = dev
            return dev

        def async_get_device(self, identifiers=None):
            if not identifiers:
                return None
            return self.devices.get(frozenset(identifiers))

        def async_remove_device(self, dev_id):
            self.removed.append(dev_id)

    _DEV_REGS = {}

    def _dr_async_get(hass):
        key = id(hass)
        if key not in _DEV_REGS:
            _DEV_REGS[key] = FakeDeviceRegistry()
        return _DEV_REGS[key]

    ha_dr.DeviceEntryType = DeviceEntryType
    ha_dr.DeviceInfo = DeviceInfo
    ha_dr.async_get = _dr_async_get

    ha_comp_climate.ClimateEntity = type("ClimateEntity", (), {})
    ha_comp_climate.ClimateEntityFeature = types.SimpleNamespace(
        TARGET_TEMPERATURE=1, TURN_ON=2, TURN_OFF=4
    )
    ha_comp_climate.HVACAction = types.SimpleNamespace(
        OFF="off", IDLE="idle", HEATING="heating", COOLING="cooling"
    )
    ha_comp_climate.HVACMode = types.SimpleNamespace(HEAT="heat", COOL="cool", OFF="off")

    ha_comp_sensor.SensorDeviceClass = types.SimpleNamespace(POWER="power", TEMPERATURE="temperature")
    ha_comp_sensor.SensorEntity = type("SensorEntity", (), {})
    ha_comp_sensor.SensorStateClass = types.SimpleNamespace(MEASUREMENT="measurement")

    ha_comp_binary.BinarySensorDeviceClass = types.SimpleNamespace(OPENING="opening", PROBLEM="problem")
    ha_comp_binary.BinarySensorEntity = type("BinarySensorEntity", (), {})

    ha_comp_switch.SwitchEntity = type("SwitchEntity", (), {})
    ha_comp_select.SelectEntity = type("SelectEntity", (), {})

    ha_ep.AddEntitiesCallback = object
    ha_sel.BooleanSelector = lambda *a, **kw: ("boolean", kw)
    ha_sel.EntitySelector = lambda *a, **kw: ("entity", a, kw)
    ha_sel.EntitySelectorConfig = lambda **kw: kw
    ha_sel.NumberSelector = lambda *a, **kw: ("number", a, kw)
    ha_sel.NumberSelectorConfig = lambda **kw: kw
    ha_sel.NumberSelectorMode = types.SimpleNamespace(BOX="box")
    ha_sel.SelectSelector = lambda *a, **kw: ("select", a, kw)
    ha_sel.SelectSelectorConfig = lambda **kw: kw
    ha_sel.SelectSelectorMode = types.SimpleNamespace(DROPDOWN="dropdown")
    ha_sel.TextSelector = lambda *a, **kw: ("text", kw)

    ha_ce.ConfigEntry = ConfigEntry
    ha_ce.ConfigFlow = ConfigFlow
    ha_ce.OptionsFlow = OptionsFlow
    ha_const.Platform = Platform
    ha_const.ATTR_TEMPERATURE = "temperature"
    ha_const.PERCENTAGE = "%"
    ha_const.UnitOfPower = types.SimpleNamespace(WATT="W")
    ha_const.UnitOfTemperature = types.SimpleNamespace(CELSIUS="°C")
    ha_core.Event = object
    ha_core.HomeAssistant = HomeAssistant
    ha_core.callback = lambda fn: fn
    ha_helpers.device_registry = ha_dr
    ha_event.async_track_state_change_event = lambda hass, ents, cb: (lambda: None)
    ha_storage.Store = Store
    ha_uc.CoordinatorEntity = CoordinatorEntity
    ha_uc.DataUpdateCoordinator = DataUpdateCoordinator

    for name, mod in [
        ("voluptuous", vol),
        ("homeassistant", ha),
        ("homeassistant.components", ha_comp),
        ("homeassistant.components.climate", ha_comp_climate),
        ("homeassistant.components.sensor", ha_comp_sensor),
        ("homeassistant.components.binary_sensor", ha_comp_binary),
        ("homeassistant.components.switch", ha_comp_switch),
        ("homeassistant.components.select", ha_comp_select),
        ("homeassistant.config_entries", ha_ce),
        ("homeassistant.const", ha_const),
        ("homeassistant.core", ha_core),
        ("homeassistant.helpers", ha_helpers),
        ("homeassistant.helpers.device_registry", ha_dr),
        ("homeassistant.helpers.entity_platform", ha_ep),
        ("homeassistant.helpers.event", ha_event),
        ("homeassistant.helpers.selector", ha_sel),
        ("homeassistant.helpers.storage", ha_storage),
        ("homeassistant.helpers.update_coordinator", ha_uc),
    ]:
        sys.modules[name] = mod

    comp_root = str(COMP_DIR.parent.parent)
    if comp_root not in sys.path:
        sys.path.insert(0, comp_root)
    return HomeAssistant, ConfigEntry


def test_coordinator_shadow_live_atomic_relays_and_unavailable():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.hp_out": ("0.0", {}),
        "sensor.flow_in": ("22.0", {}),
        "sensor.flow_out": ("22.0", {}),
        "sensor.t_out": ("-1.0", {}),
        "number.lux_corr": ("0.0", {}),
        "weather.home": ("cloudy", {"cloud_coverage": 95}),
        "sensor.t_liv": ("21.4", {}),
        "sensor.t_bed": ("unavailable", {}),  # unavailable sensor test!
        "switch.liv_1": ("off", {}),
        "switch.liv_2": ("off", {}),
        "switch.liv_3": ("off", {}),
        "switch.bed_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "test_entry_1",
            {
                "hub_name": "Test Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "hp_heat_output_entity": "sensor.hp_out",
                "flow_in_entity": "sensor.flow_in",
                "flow_out_entity": "sensor.flow_out",
                "outdoor_temp_entity": "sensor.t_out",
                "luxtronik_correction_entity": "number.lux_corr",
                "weather_entity": "weather.home",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1", "switch.liv_2", "switch.liv_3"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.5,
                    },
                    {
                        "id": "bedroom",
                        "name": "Bedroom",
                        "temp_entity": "sensor.t_bed",
                        "valve_entities": ["switch.bed_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 2.0,
                        "target_heat_c": 20.0,
                    },
                ],
                "tuning": {"min_active_flow_weight": 4.5},
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        assert coord.shadow_mode is True
        await coord.async_config_entry_first_refresh()

        # Shadow Mode must NEVER call switch.turn_on/off or number.set_value
        switch_calls = [c for c in hass.services.calls if c[0] in ("switch", "number")]
        assert switch_calls == []
        assert coord.data.estimates["bedroom"].t_air == coord.data.estimates["bedroom"].t_air

        # Turn off Shadow Mode -> Live Mode must toggle all 3 Living relays atomically!
        coord.shadow_mode = False
        await coord.async_request_refresh()
        liv_calls = [
            c for c in hass.services.calls
            if c[0] == "switch" and c[1] == "turn_on"
        ]
        toggled_entities = {c[2]["entity_id"] for c in liv_calls}
        assert {"switch.liv_1", "switch.liv_2", "switch.liv_3"}.issubset(toggled_entities)
        # Luxtronik nudge remains disabled by default
        assert [c for c in hass.services.calls if c[0] == "number"] == []

        # Persistence round-trip
        await coord.async_save_storage()
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2.shadow_mode is False
        assert coord2.observer.t_air == coord.observer.t_air

    asyncio.run(_run())


def test_device_grouping_precision_and_zone_edit_recompute():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("22.0", {}),
        "switch.liv_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        const_mod = importlib.import_module("custom_components.hydronic_mpc.const")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        binary_mod = importlib.import_module("custom_components.hydronic_mpc.binary_sensor")
        switch_mod = importlib.import_module("custom_components.hydronic_mpc.switch")
        select_mod = importlib.import_module("custom_components.hydronic_mpc.select")
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_dev_test",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living_room",
                        "name": "Living Room",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.1,
                    }
                ],
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord.async_config_entry_first_refresh()
        entry.runtime_data = coord

        added = []
        await climate_mod.async_setup_entry(hass, entry, added.extend)
        await sensor_mod.async_setup_entry(hass, entry, added.extend)
        await binary_mod.async_setup_entry(hass, entry, added.extend)
        await switch_mod.async_setup_entry(hass, entry, added.extend)
        await select_mod.async_setup_entry(hass, entry, added.extend)

        by_uid = {e._attr_unique_id: e for e in added}
        hub_id = (const_mod.DOMAIN, "entry_dev_test")
        zone_id = (const_mod.DOMAIN, "entry_dev_test_living_room")

        # Climate & zone diagnostics on zone child device with via_device -> hub
        clim = by_uid["entry_dev_test_living_room_climate"]
        assert clim._attr_device_info["identifiers"] == {zone_id}
        assert clim._attr_device_info["via_device"] == hub_id
        assert clim._attr_name is None

        slab = by_uid["entry_dev_test_living_room_slab_temp"]
        assert slab._attr_device_info["identifiers"] == {zone_id}
        assert slab._attr_name == "Slab Temperature"

        valv = by_uid["entry_dev_test_living_room_recommended_valve"]
        assert valv._attr_device_info["identifiers"] == {zone_id}
        assert valv._attr_name == "Recommended Valve"

        # Hub diagnostics & controls on Hub device + rolling MAE 2-decimal precision
        mae = by_uid["entry_dev_test_hub_rolling_mae"]
        assert mae._attr_device_info["identifiers"] == {hub_id}
        assert mae._attr_suggested_display_precision == 2
        assert by_uid["entry_dev_test_shadow_mode"]._attr_device_info["identifiers"] == {hub_id}
        assert by_uid["entry_dev_test_season_mode"]._attr_device_info["identifiers"] == {hub_id}

        # Area/finish thermal params always recompute when editing a zone
        existing_zone = {
            "id": "living_room",
            "name": "Living Room",
            "thermal_mass": "large",
            "c_slab_mj_k": 15.0,
            "c_air_mj_k": 2.0,
            "g_sa_wk": 380.0,
            "u_out_wk": 28.0,
            "base_gain_w": 150.0,
            "operative_alpha": 0.72,
            "hvac_mode": "heat",
        }
        updated = cf_mod._zone_payload_from_input(
            "living_room",
            {
                "name": "Living Room",
                "temp_entity": "sensor.t_liv",
                "humidity_entity": None,
                "valve_entities": ["switch.liv_1"],
                "normally_closed": True,
                "hydraulic_weight": 9.1,
                "pass_through_weight": 0.0,
                "floor_area_m2": 84.0,
                "floor_type": "mixed",
                "covered_floor_pct": 0.0,
                "target_heat_c": 22.6,
                "target_cool_c": 23.5,
                "cooling_priority_offset_c": 0.0,
            },
            existing=existing_zone,
        )
        assert updated["c_slab_mj_k"] == 35.28
        assert updated["c_air_mj_k"] == 11.76
        assert updated["g_sa_wk"] == 756.0
        assert updated["u_out_wk"] == 30.9
        assert "thermal_mass" not in updated
        assert updated["base_gain_w"] == 150.0

        # Verify zone removal cleans up the child device from HA device registry
        dev_reg = sys.modules["homeassistant.helpers.device_registry"].async_get(hass)
        dev = dev_reg.add_device("dev_uuid_lr", {zone_id})
        flow = cf_mod.HydronicMPCOptionsFlow()
        flow.hass = hass
        flow.config_entry = entry
        flow.async_create_entry = lambda title, data: {"title": title, "data": data}
        res = await flow.async_step_zone_remove({"target_id": "living_room"})
        assert res["data"]["zones"] == []
        assert "dev_uuid_lr" in dev_reg.removed
        assert dev.id in dev_reg.removed

    asyncio.run(_run())
