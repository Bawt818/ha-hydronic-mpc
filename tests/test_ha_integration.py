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

    strings_path = COMP_DIR / "strings.json"
    en_path = COMP_DIR / "translations" / "en.json"
    assert not en_path.is_symlink(), "translations/en.json must be a regular file for HACS"
    strings_text = strings_path.read_text(encoding="utf-8")
    en_text = en_path.read_text(encoding="utf-8")
    strings = json.loads(strings_text)
    en = json.loads(en_text)
    assert strings_text == en_text, (
        "translations/en.json is out of sync with strings.json; "
        "run `python3 tools/sync_translations.py`"
    )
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
        "manage_uncontrolled_zones",
        "uncontrolled_zone_add",
        "uncontrolled_zone_edit",
        "uncontrolled_zone_edit_form",
        "uncontrolled_zone_remove",
        "manage_windows",
        "window_add",
        "window_edit",
        "window_edit_form",
        "window_remove",
        "manage_gains",
        "gain_add",
        "gain_add_details",
        "gain_edit",
        "gain_edit_form",
        "gain_remove",
        "manage_couplings",
        "coupling_add",
        "coupling_edit",
        "coupling_edit_form",
        "coupling_remove",
        "hub_settings",
        "schedule_pv",
        "tuning",
        "calibrate_model",
        "calibrate_run",
        "calibrate_review",
        "calibrate_revert",
    ]:
        assert step_key in strings["options"]["step"]
    assert "calibrate_model" in strings["options"]["step"]["init"]["menu_options"]
    assert (COMP_DIR / "services.yaml").exists()
    tuning_secs = strings["options"]["step"]["tuning"]["sections"]
    assert "switch_penalty" in tuning_secs["expert_weights"]["data"]
    assert "hp_suppress_offset_k" in tuning_secs["hp_curve_control"]["data"]
    assert "cycle_trim_enabled" in tuning_secs["cycle_trim"]["data"]
    assert "post_dhw_bonus_enabled" in tuning_secs["post_dhw"]["data"]
    hub_secs = strings["options"]["step"]["hub_settings"]["sections"]
    assert "brine_in_entity" in hub_secs["optional_hp_sensors"]["data"]
    assert "hp_target_temp_entity" in hub_secs["optional_hp_sensors"]["data"]
    assert "schedule_entity" in strings["options"]["step"]["zone_edit_form"]["sections"]["schedule_cooling_pv"]["data"]
    assert "schedule_entity" in strings["options"]["step"]["schedule_pv"]["data"]
    assert "morning_end_hour" in strings["options"]["step"]["schedule_pv"]["data"]
    assert "finish" in strings["options"]["step"]["init"]["menu_options"]
    assert "pv_power_entity" in strings["options"]["step"]["schedule_pv"]["sections"]["pv_settings"]["data"]
    assert "heat_source_type" in strings["selector"]
    assert "floor_type" in strings["selector"]
    assert "gain_type" in strings["selector"]
    assert "glazing_preset" in strings["selector"]
    assert "min_safe_flow_mode" in strings["selector"]
    for hub_step in ("hub_hp", "hub_boiler", "hub_shared"):
        assert hub_step in strings["config"]["step"]
        assert "min_flow_safety" in strings["config"]["step"][hub_step]["sections"]
    assert "missing_heating_telemetry" in strings["config"]["error"]
    for err_key in (
        "invalid_dhw_window",
        "invalid_azimuth_range",
        "same_coupling_zones",
        "missing_state_entities",
        "missing_heating_telemetry",
        "calibration_failed",
        "calibration_no_backup",
    ):
        assert err_key in strings["options"]["error"]
    assert "data_description" in strings["config"]["step"]["hub_hp"]
    assert "luxtronik" not in (COMP_DIR / "strings.json").read_text().lower().replace("luxtronik_", "")
    assert "Luxtronik" not in (COMP_DIR / "strings.json").read_text()
    assert "Luxtronik" not in (COMP_DIR / "switch.py").read_text().split('"""', 2)[2]
    assert "Luxtronik" not in (COMP_DIR / "sensor.py").read_text()

    # Compile every Python file
    for py_file in COMP_DIR.rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)

    # Verify HA 2026 OptionsFlow safety: no self.config_entry = assignment
    cf_text = (COMP_DIR / "config_flow.py").read_text()
    assert "self.config_entry =" not in cf_text

    # Verify EntitySelector keys never receive empty-string defaults
    cs_text = (COMP_DIR / "config_schemas.py").read_text()
    for text in (cf_text, cs_text):
        assert 'default=d.get("shutter_entity") or ""' not in text
        assert 'default=d.get("humidity_entity") or ""' not in text
        assert 'default=d.get("temp_entity", "")' not in text
        assert 'default=d.get("entity_id", "")' not in text

    # Verify HA 2026.11 ClimateEntity & DeviceInfo API (no deprecated names)
    climate_text = (COMP_DIR / "climate.py").read_text()
    assert "_attr_temperature_unit" not in climate_text
    assert "def current_temperature(" not in climate_text
    assert "def target_temperature(" not in climate_text
    assert "_attr_native_temperature_unit" in climate_text
    assert "def native_current_temperature(" in climate_text
    assert "def native_target_temperature(" in climate_text

    coord_text = (COMP_DIR / "coordinator.py").read_text()
    assert "via_device=" not in coord_text
    assert "via_device_id" in coord_text


def _install_ha_mocks(monkeypatch_states: dict[str, tuple[str, dict]]):
    """Install lightweight Home Assistant stubs into sys.modules for unit testing."""
    ha = types.ModuleType("homeassistant")
    ha_ce = types.ModuleType("homeassistant.config_entries")
    ha_comp = types.ModuleType("homeassistant.components")
    ha_comp_climate = types.ModuleType("homeassistant.components.climate")
    ha_comp_number = types.ModuleType("homeassistant.components.number")
    ha_comp_sensor = types.ModuleType("homeassistant.components.sensor")
    ha_comp_binary = types.ModuleType("homeassistant.components.binary_sensor")
    ha_comp_switch = types.ModuleType("homeassistant.components.switch")
    ha_comp_select = types.ModuleType("homeassistant.components.select")
    ha_const = types.ModuleType("homeassistant.const")
    ha_core = types.ModuleType("homeassistant.core")
    ha_def = types.ModuleType("homeassistant.data_entry_flow")
    ha_helpers = types.ModuleType("homeassistant.helpers")
    ha_dr = types.ModuleType("homeassistant.helpers.device_registry")
    ha_er = types.ModuleType("homeassistant.helpers.entity_registry")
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
        def __init__(self, state, attributes=None, entity_id=None):
            self.entity_id = entity_id or ""
            self.state = state
            self.attributes = attributes or {}

    class StatesRegistry:
        def __init__(self, mapping):
            self._m = mapping

        def get(self, eid):
            if eid not in self._m:
                return None
            st, attrs = self._m[eid]
            return StateObj(st, attrs, entity_id=eid)

        def async_all(self, domain=None):
            out = []
            for eid, (st, attrs) in self._m.items():
                if domain is None or eid.startswith(f"{domain}."):
                    out.append(StateObj(st, attrs, entity_id=eid))
            return out

    class ServicesRegistry:
        def __init__(self):
            self.calls = []

        async def async_call(self, domain, service, data, blocking=False, return_response=False):
            self.calls.append((domain, service, dict(data)))
            if domain == "weather" and service == "get_forecasts":
                return {data["entity_id"]: {"forecast": []}}
            return {}

    class CoreState:
        not_running = "NOT_RUNNING"
        starting = "STARTING"
        running = "RUNNING"
        stopping = "STOPPING"
        final_write = "FINAL_WRITE"

    class FakeBus:
        def __init__(self):
            self._listeners = {}

        def async_listen_once(self, event_type, cb):
            self._listeners.setdefault(event_type, []).append(cb)

            def _unsub():
                lst = self._listeners.get(event_type, [])
                if cb in lst:
                    lst.remove(cb)

            return _unsub

        async def async_fire(self, event_type, event_data=None):
            cbs = list(self._listeners.pop(event_type, []))
            ev = types.SimpleNamespace(event_type=event_type, data=event_data or {})
            for cb in cbs:
                res = cb(ev)
                if asyncio.iscoroutine(res):
                    await res

    class HomeAssistant:
        def __init__(self, states_map):
            self.states = StatesRegistry(states_map)
            self.services = ServicesRegistry()
            self.config = types.SimpleNamespace(latitude=52.23, longitude=21.01)
            self.loop = asyncio.get_event_loop()
            self.state = CoreState.running
            self.bus = FakeBus()

        def async_create_task(self, coro):
            return self.loop.create_task(coro)

        async def async_add_executor_job(self, fn, *args):
            return fn(*args)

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

        def async_get_or_create(self, *, config_entry_id, identifiers, **kwargs):
            key = frozenset(identifiers)
            if key not in self.devices:
                dev_id = f"dev_{len(self.devices) + 1}_{config_entry_id}"
                self.devices[key] = types.SimpleNamespace(id=dev_id, identifiers=set(identifiers))
            return self.devices[key]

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

    ha_er.async_get = lambda hass: types.SimpleNamespace(
        async_get_entity_id=lambda domain, platform, unique_id: None
    )

    ha_comp_climate.ClimateEntity = type("ClimateEntity", (), {})
    ha_comp_climate.ClimateEntityFeature = types.SimpleNamespace(
        TARGET_TEMPERATURE=1, PRESET_MODE=16, TURN_ON=2, TURN_OFF=4
    )
    ha_comp_climate.HVACAction = types.SimpleNamespace(
        OFF="off", IDLE="idle", HEATING="heating", COOLING="cooling"
    )
    ha_comp_climate.HVACMode = types.SimpleNamespace(HEAT="heat", COOL="cool", OFF="off")

    ha_comp_number.NumberDeviceClass = types.SimpleNamespace(TEMPERATURE="temperature")
    ha_comp_number.NumberEntity = type("NumberEntity", (), {})
    ha_comp_number.NumberMode = types.SimpleNamespace(BOX="box")

    ha_comp_sensor.SensorDeviceClass = types.SimpleNamespace(POWER="power", TEMPERATURE="temperature")
    ha_comp_sensor.SensorEntity = type("SensorEntity", (), {})
    ha_comp_sensor.SensorStateClass = types.SimpleNamespace(MEASUREMENT="measurement")

    ha_comp_binary.BinarySensorDeviceClass = types.SimpleNamespace(
        OPENING="opening", PROBLEM="problem", RUNNING="running"
    )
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
    ha_sel.TimeSelector = lambda *a, **kw: ("time", kw)
    ha_def.section = lambda schema, options=None: {"schema": schema, "options": options}

    ha_ce.ConfigEntry = ConfigEntry
    ha_ce.ConfigFlow = ConfigFlow
    ha_ce.OptionsFlow = OptionsFlow
    ha_const.Platform = Platform
    ha_const.ATTR_TEMPERATURE = "temperature"
    ha_const.EVENT_HOMEASSISTANT_STARTED = "homeassistant_started"
    ha_const.EVENT_HOMEASSISTANT_STOP = "homeassistant_stop"
    ha_const.EntityCategory = types.SimpleNamespace(DIAGNOSTIC="diagnostic")
    ha_const.PERCENTAGE = "%"
    ha_const.UnitOfPower = types.SimpleNamespace(WATT="W")
    ha_const.UnitOfTemperature = types.SimpleNamespace(CELSIUS="°C")
    ha_core.CoreState = CoreState
    ha_core.Event = object
    ha_core.HomeAssistant = HomeAssistant
    ha_core.callback = lambda fn: fn
    ha_helpers.device_registry = ha_dr
    ha_helpers.entity_registry = ha_er
    ha_event.async_track_state_change_event = lambda hass, ents, cb: (lambda: None)
    ha_storage.Store = Store
    ha_uc.CoordinatorEntity = CoordinatorEntity
    ha_uc.DataUpdateCoordinator = DataUpdateCoordinator

    for name, mod in [
        ("voluptuous", vol),
        ("homeassistant", ha),
        ("homeassistant.components", ha_comp),
        ("homeassistant.components.climate", ha_comp_climate),
        ("homeassistant.components.number", ha_comp_number),
        ("homeassistant.components.sensor", ha_comp_sensor),
        ("homeassistant.components.binary_sensor", ha_comp_binary),
        ("homeassistant.components.switch", ha_comp_switch),
        ("homeassistant.components.select", ha_comp_select),
        ("homeassistant.config_entries", ha_ce),
        ("homeassistant.const", ha_const),
        ("homeassistant.core", ha_core),
        ("homeassistant.data_entry_flow", ha_def),
        ("homeassistant.helpers", ha_helpers),
        ("homeassistant.helpers.device_registry", ha_dr),
        ("homeassistant.helpers.entity_registry", ha_er),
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
                "hp_offset_entity": "number.lux_corr",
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
        assert coord.night_setback_enabled is False
        await coord.async_config_entry_first_refresh()

        # Shadow Mode must NEVER call switch.turn_on/off or number.set_value
        switch_calls = [c for c in hass.services.calls if c[0] in ("switch", "number")]
        assert switch_calls == []
        assert coord.data.estimates["bedroom"].t_air == coord.data.estimates["bedroom"].t_air

        # Turn off Shadow Mode & toggle Night Setback ON -> Persistence round-trip
        coord.shadow_mode = False
        coord.night_setback_enabled = True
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
        assert coord2.night_setback_enabled is True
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

        dev_reg = sys.modules["homeassistant.helpers.device_registry"].async_get(hass)
        hub_id = (const_mod.DOMAIN, "entry_dev_test")
        hub_dev = dev_reg.async_get_or_create(
            config_entry_id=entry.entry_id,
            identifiers={hub_id},
            name=coord.hub_name,
        )
        coord.hub_device_id = hub_dev.id

        added = []
        await climate_mod.async_setup_entry(hass, entry, added.extend)
        await sensor_mod.async_setup_entry(hass, entry, added.extend)
        await binary_mod.async_setup_entry(hass, entry, added.extend)
        await switch_mod.async_setup_entry(hass, entry, added.extend)
        await select_mod.async_setup_entry(hass, entry, added.extend)

        by_uid = {e._attr_unique_id: e for e in added}
        zone_id = (const_mod.DOMAIN, "entry_dev_test_living_room")

        # Climate & zone diagnostics on zone child device with via_device_id -> hub
        clim = by_uid["entry_dev_test_living_room_climate"]
        assert clim._attr_device_info["identifiers"] == {zone_id}
        assert clim._attr_device_info["via_device_id"] == hub_dev.id
        assert "via_device" not in clim._attr_device_info
        assert clim._attr_name is None
        assert clim._attr_native_temperature_unit == "°C"
        assert clim.native_current_temperature is not None
        assert clim.native_target_temperature == 21.5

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
        assert by_uid["entry_dev_test_night_setback_enabled"]._attr_device_info["identifiers"] == {hub_id}
        assert by_uid["entry_dev_test_night_setback_enabled"].is_on is False
        assert by_uid["entry_dev_test_season_mode"]._attr_device_info["identifiers"] == {hub_id}

        sched_diag = by_uid["entry_dev_test_hub_schedule_pv_status"]
        assert sched_diag._attr_device_info["identifiers"] == {hub_id}
        assert sched_diag._attr_entity_category == "diagnostic"
        assert sched_diag._attr_state_class is None
        assert sched_diag.native_value == "disabled"
        assert sched_diag.extra_state_attributes["night_setback_enabled"] is False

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
        flow.async_show_menu = lambda **kw: kw
        flow.async_show_menu = lambda **kw: {"type": "menu", **kw}
        flow.async_create_entry = lambda title, data: {"title": title, "data": data}
        menu = await flow.async_step_zone_remove({"target_id": "living_room"})
        assert menu["type"] == "menu" and menu["step_id"] == "manage_zones"
        res = await flow.async_step_finish()
        assert res["data"]["zones"] == []
        assert "dev_uuid_lr" in dev_reg.removed
        assert dev.id in dev_reg.removed

        # Weather diagnostic sensor is on Hub with DIAGNOSTIC category
        w_diag = by_uid["entry_dev_test_hub_weather_forecast_status"]
        assert w_diag._attr_device_info["identifiers"] == {hub_id}
        assert w_diag._attr_entity_category == "diagnostic"
        assert w_diag._attr_state_class is None
        assert w_diag.native_value == "not_configured"
        assert w_diag.extra_state_attributes["forecast_type"] == "none"

    asyncio.run(_run())


def test_weather_diagnostics_fallback_cloud_override_and_shadow_dwell():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("2.0", {}),
        "weather.custom": ("partlycloudy", {}),
        "sensor.cloud_pct": ("35", {}),
        "sensor.solar_wm2": ("420", {}),
        "sensor.t_liv": ("21.4", {}),
        "switch.liv_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")

        hass = HomeAssistant(states_map)

        async def _custom_call(domain, service, data, blocking=False, return_response=False):
            hass.services.calls.append((domain, service, dict(data)))
            if domain == "weather" and service == "get_forecasts":
                if data.get("type") == "hourly":
                    return {data["entity_id"]: {"forecast": []}}
                if data.get("type") == "daily":
                    return {
                        data["entity_id"]: {
                            "forecast": [
                                {
                                    "datetime": "2026-11-20T12:00:00Z",
                                    "temperature": 4.0,
                                    "condition": "sunny",
                                }
                            ]
                        }
                    }
            return {}

        hass.services.async_call = _custom_call
        entry = ConfigEntry(
            "entry_weather_test",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "weather_entity": "weather.custom",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.5,
                    }
                ],
            },
            options={
                "hub": {
                    "cloud_coverage_entity": "sensor.cloud_pct",
                    "solar_irradiance_entity": "sensor.solar_wm2",
                }
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord.async_config_entry_first_refresh()
        entry.runtime_data = coord

        w = coord.data.weather
        assert w.status == "ok_daily"
        assert w.forecast_type == "daily"
        assert w.forecast_steps == 1
        assert w.cloud_source == "override_entity"
        assert w.current_cloud_pct == 35.0
        assert w.solar_override_wm2 == 420.0
        assert w.current_ghi_wm2 == 420.0

        diag = sensor_mod.HubDiagnosticSensor(coord, entry, "weather_forecast_status")
        assert diag.native_value == "ok_daily"
        assert diag.extra_state_attributes["cloud_source"] == "override_entity"

        # Shadow mode tracks its own simulated valve state & transition timestamps independently
        assert coord._shadow_valves == {"living": True}
        assert "living" in coord._shadow_last_change_ts

    asyncio.run(_run())


def test_brine_baseline_stagnant_guard_shadow_safety_and_new_sensors():
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("21.8", {}),
        "switch.liv_1": ("on", {}),
        "sensor.brine_in": ("8.0", {}),
        "sensor.hp_target_temp": ("26.5", {}),
        "number.lux_corr": ("0.0", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")

        # 1. Config flow helper scales u_out_wk with envelope_loss_factor
        p1 = cf_mod._zone_payload_from_input(
            "z_norm",
            {
                "name": "Normal",
                "temp_entity": "sensor.t1",
                "valve_entities": ["switch.v1"],
                "hydraulic_weight": 2.0,
                "floor_area_m2": 20.0,
                "floor_type": "tile",
                "covered_floor_pct": 0.0,
                "envelope_loss_factor": 1.0,
                "target_heat_c": 22.0,
                "target_cool_c": 24.0,
            },
        )
        p2 = cf_mod._zone_payload_from_input(
            "z_attic",
            {
                "name": "Attic",
                "temp_entity": "sensor.t2",
                "valve_entities": ["switch.v2"],
                "hydraulic_weight": 2.0,
                "floor_area_m2": 20.0,
                "floor_type": "tile",
                "covered_floor_pct": 0.0,
                "envelope_loss_factor": 1.6,
                "target_heat_c": 22.0,
                "target_cool_c": 24.0,
            },
        )
        assert p2["envelope_loss_factor"] == 1.6
        assert p2["u_out_wk"] == round(p1["u_out_wk"] * 1.6, 1)
        assert p1["operative_alpha"] == 0.70
        p_hw_rug = cf_mod._zone_payload_from_input(
            "z_hw",
            {
                "name": "Office",
                "temp_entity": "sensor.t3",
                "valve_entities": ["switch.v3"],
                "hydraulic_weight": 1.0,
                "floor_area_m2": 15.0,
                "floor_type": "hardwood",
                "covered_floor_pct": 50.0,
                "target_heat_c": 22.0,
                "target_cool_c": 24.0,
            },
        )
        p_carpet = cf_mod._zone_payload_from_input(
            "z_cp",
            {
                "name": "Carpet",
                "temp_entity": "sensor.t4",
                "valve_entities": ["switch.v4"],
                "hydraulic_weight": 1.0,
                "floor_area_m2": 15.0,
                "floor_type": "carpet",
                "covered_floor_pct": 0.0,
                "target_heat_c": 22.0,
                "target_cool_c": 24.0,
            },
        )
        assert p_hw_rug["operative_alpha"] == 0.78
        assert p_carpet["operative_alpha"] == 0.80

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_brine_test",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_offset_entity": "number.lux_corr",
                "brine_in_entity": "sensor.brine_in",
                "hp_target_temp_entity": "sensor.hp_target_temp",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
                "tuning": {
                    "cycle_trim_enabled": True,
                    "cycle_trim_mild_minutes": 45,
                    "cycle_trim_heavy_minutes": 75,
                    "cycle_trim_drop_k": -2.0,
                    "cycle_trim_hold_minutes": 60,
                },
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.shadow_mode = True
        coord.hp_curve_control_enabled = True
        entry.runtime_data = coord

        # 2. First tick: compressor starts, fatigue=0.0
        d0 = await coord._async_update_data()
        assert d0.telemetry.cycle_fatigue_min == 0.0

        # 3. Simulate 30 min of heating -> fatigue accumulates
        coord._comp_started_ts -= 1800.0
        coord._heating_started_ts -= 1800.0
        coord._fatigue_last_ts -= 1800.0
        states_map["sensor.brine_in"] = ("7.0", {})
        d1 = await coord._async_update_data()
        assert d1.telemetry.cycle_fatigue_min == 30.0

        # 3b. Switch to hot_water (DHW) while compressor stays ON -> compressor timer & fatigue preserved!
        saved_comp_ts = coord._comp_started_ts
        states_map["sensor.hp_status"] = ("hot_water", {})
        coord._fatigue_last_ts -= 900.0
        d_dhw = await coord._async_update_data()
        assert coord._comp_started_ts == saved_comp_ts
        assert coord._heating_started_ts is None
        assert d_dhw.telemetry.cycle_fatigue_min == 45.0

        # Switch back to heating and accumulate past 75 min -> triggers hard cycle trim in decision, not written in shadow mode
        states_map["sensor.hp_status"] = ("heating", {})
        coord._comp_started_ts -= 2400.0
        coord._fatigue_last_ts -= 2400.0
        d2 = await coord._async_update_data()
        assert d2.telemetry.compressor_cycle_age_s >= 4200.0
        assert d2.telemetry.cycle_fatigue_min >= 75.0
        assert d2.decision.cycle_trim_active is True
        assert coord._cycle_trim_active is False
        assert not [c for c in hass.services.calls if c[0] == "number"]

        # 5. When compressor stops, fatigue decays and comp_stopped_ts is recorded
        states_map["binary_sensor.comp"] = ("off", {})
        states_map["sensor.hp_status"] = ("no_request", {})
        coord._fatigue_last_ts -= 2700.0  # 45 min half-life
        d3 = await coord._async_update_data()
        assert d3.telemetry.cycle_fatigue_min < d2.telemetry.cycle_fatigue_min
        assert coord._comp_stopped_ts is not None

        # 6. Instantiate new Hub diagnostic sensors & enriched rolling_mae attributes
        coord.data = d3
        for metric in ("mae_30m", "mae_1h", "mae_2h", "mae_4h"):
            s = sensor_mod.HubDiagnosticSensor(coord, entry, metric)
            assert s.native_value == 0.0
            assert s.extra_state_attributes["horizon"] == metric.removeprefix("mae_")
        req_s = sensor_mod.HubDiagnosticSensor(coord, entry, "required_water_temp")
        assert req_s.native_value is not None
        assert req_s.extra_state_attributes["hp_target_temp_c"] == 26.5
        mae_s = sensor_mod.HubDiagnosticSensor(coord, entry, "rolling_mae")
        assert "mae_4h_c" in mae_s.extra_state_attributes
        assert "u_out_scale" in mae_s.extra_state_attributes

    asyncio.run(_run())


def test_internal_gains_split_power_burst_vs_state_step():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("21.8", {}),
        "switch.liv_1": ("off", {}),
        "sensor.oven": ("3579", {}),
        "sensor.kuba_pc": ("200", {}),
        "binary_sensor.fireplace": ("on", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_gains_split",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    },
                    {
                        "id": "kuba",
                        "name": "Kuba",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 3.0,
                        "target_heat_c": 21.0,
                    },
                ],
                "gains": [
                    {
                        "id": "oven",
                        "name": "Oven",
                        "zone_id": "living",
                        "entity_id": "sensor.oven",
                        "gain_type": "power_sensor",
                        "efficiency": 1.0,
                        "fixed_watts": 0.0,
                        "active_states": [],
                    },
                    {
                        "id": "kuba_pc",
                        "name": "Kuba PC",
                        "zone_id": "kuba",
                        "entity_id": "sensor.kuba_pc",
                        "gain_type": "power_sensor",
                        "efficiency": 1.0,
                        "fixed_watts": 0.0,
                        "active_states": [],
                    },
                    {
                        "id": "fireplace",
                        "name": "Fireplace",
                        "zone_id": "living",
                        "entity_id": "binary_sensor.fireplace",
                        "gain_type": "state_step",
                        "efficiency": 1.0,
                        "fixed_watts": 3200.0,
                        "active_states": ["on"],
                    },
                ],
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        # First tick: steady <=300 W PC starts immediately, while >300 W oven spike is damped
        q_total, q_burst = coord._read_internal_gains_split(300.0)
        assert q_total["living"] == 300.0 + 3200.0
        assert q_burst["living"] == 0.0
        assert q_total["kuba"] == 200.0
        assert q_burst["kuba"] == 0.0

        # Second tick (5 min later): EMA rises smoothly and excess >300 W is tagged as burst
        q_total_2, q_burst_2 = coord._read_internal_gains_split(300.0)
        assert 950.0 < (q_total_2["living"] - 3200.0) < 1100.0
        assert abs(q_burst_2["living"] - ((q_total_2["living"] - 3200.0) - 300.0)) < 1e-6

        # When oven turns off, EMA decays smoothly while remaining >300 W stays tagged as burst
        states_map["sensor.oven"] = ("0.0", {})
        q_total_3, q_burst_3 = coord._read_internal_gains_split(300.0)
        oven_3 = q_total_3["living"] - 3200.0
        assert 700.0 < oven_3 < (q_total_2["living"] - 3200.0)
        assert abs(q_burst_3["living"] - (oven_3 - 300.0)) < 1e-6

    asyncio.run(_run())


def test_power_sensor_ema_conserves_energy_and_damps_oven_spike():
    """A 10-min 2.5 kW oven preheat from 0 W is damped <1 kW and conserves total Wh."""
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("21.8", {}),
        "switch.liv_1": ("off", {}),
        "sensor.oven": ("0.0", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_oven_ema",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
                "gains": [
                    {
                        "id": "oven",
                        "name": "Oven",
                        "zone_id": "living",
                        "entity_id": "sensor.oven",
                        "gain_type": "power_sensor",
                        "efficiency": 1.0,
                        "fixed_watts": 0.0,
                        "active_states": [],
                    }
                ],
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        q0, b0 = coord._read_internal_gains_split(300.0)
        assert q0["living"] == 0.0
        assert b0["living"] == 0.0

        # Two 5-min ticks at 2500 W (10 min total = 416.67 Wh)
        states_map["sensor.oven"] = ("2500.0", {})
        q1, _ = coord._read_internal_gains_split(300.0)
        q2, b2 = coord._read_internal_gains_split(300.0)
        assert q2["living"] < 1000.0
        assert abs(b2["living"] - (q2["living"] - 300.0)) < 1e-6

        # Oven off: decay out for 48 ticks (4h) and check Wh conservation
        states_map["sensor.oven"] = ("0.0", {})
        total_wh = (q1["living"] + q2["living"]) * (300.0 / 3600.0)
        for _ in range(48):
            qt, _ = coord._read_internal_gains_split(300.0)
            total_wh += qt["living"] * (300.0 / 3600.0)
        assert abs(total_wh - 2500.0 * (600.0 / 3600.0)) < 0.5

    asyncio.run(_run())


def test_coordinator_dhw_end_tracking_persistence_and_heating_reset():
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("hot_water", {}),
        "sensor.t_out": ("8.0", {}),
        "sensor.t_liv": ("21.95", {}),
        "switch.liv_1": ("off", {}),
        "sensor.hp_target_temp": ("26.5", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_dhw_track",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_target_temp_entity": "sensor.hp_target_temp",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 8.0,
                        "target_heat_c": 22.0,
                    }
                ],
                "tuning": {
                    "post_dhw_bonus_enabled": True,
                    "post_dhw_delay_minutes": 10,
                    "post_dhw_window_end_minutes": 40,
                    "post_dhw_bonus": 0.06,
                },
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)

        # 1. During DHW: active flag set, _dhw_ended_ts is None
        d_dhw = await coord._async_update_data()
        assert coord._was_dhw_active is True
        assert coord._dhw_ended_ts is None
        assert d_dhw.telemetry.seconds_since_dhw_end is None

        # 2. DHW ends (no_request): latches _dhw_ended_ts and starts elapsed timer
        states_map["binary_sensor.comp"] = ("off", {})
        states_map["sensor.hp_status"] = ("no_request", {})
        d_end = await coord._async_update_data()
        assert coord._was_dhw_active is False
        assert coord._dhw_ended_ts is not None
        assert d_end.telemetry.seconds_since_dhw_end is not None
        assert d_end.telemetry.seconds_since_dhw_end < 5.0

        # 3. 15 min after DHW end: bonus becomes active and sensor exposes attributes
        coord._dhw_ended_ts -= 900.0
        d_15m = await coord._async_update_data()
        assert 895.0 <= d_15m.telemetry.seconds_since_dhw_end <= 910.0
        assert d_15m.decision.post_dhw_bonus_active is True
        coord.data = d_15m
        req_s = sensor_mod.HubDiagnosticSensor(coord, entry, "required_water_temp")
        assert req_s.extra_state_attributes["post_dhw_bonus_active"] is True
        assert req_s.extra_state_attributes["minutes_since_dhw_end"] >= 15.0

        # 4. Persistence across save/load restores _dhw_ended_ts
        saved_ts = coord._dhw_ended_ts
        await coord.async_save_storage()
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2._dhw_ended_ts == saved_ts

        # 5. Sustained heating run (>= 180s) clears _dhw_ended_ts so it won't re-trigger later
        states_map["binary_sensor.comp"] = ("on", {})
        states_map["sensor.hp_status"] = ("heating", {})
        d_heat0 = await coord._async_update_data()
        assert d_heat0.telemetry.heating_cycle_age_s == 0.0
        coord._heating_started_ts -= 200.0
        d_heat1 = await coord._async_update_data()
        assert coord._dhw_ended_ts is None
        assert d_heat1.telemetry.seconds_since_dhw_end is None
        assert d_heat1.decision.post_dhw_bonus_active is False

    asyncio.run(_run())


def test_luxtronik_write_persisted_immediately_to_storage():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("8.0", {}),
        "sensor.t_liv": ("21.85", {}),
        "switch.liv_1": ("on", {}),
        "sensor.hp_target_temp": ("28.5", {}),
        "number.lux_corr": ("0.0", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_lux_persist",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_offset_entity": "number.lux_corr",
                "hp_target_temp_entity": "sensor.hp_target_temp",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 8.0,
                        "c_slab_mj_k": 20.0,
                        "c_air_mj_k": 3.0,
                        "g_sa_wk": 500.0,
                        "u_out_wk": 28.0,
                        "target_heat_c": 22.0,
                    }
                ],
                "tuning": {
                    "min_active_flow_weight": 4.5,
                    "hp_suppress_offset_k": -1.5,
                    "hp_write_cooldown_hours": 1.0,
                    "hp_max_writes_per_day": 6,
                },
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.shadow_mode = False
        coord.hp_curve_control_enabled = True

        # Tick 1 alone (_tick_count == 1, NOT a multiple of 6): triggers Luxtronik write and saves immediately
        await coord._async_update_data()
        num_calls = [c for c in hass.services.calls if c[0] == "number" and c[1] == "set_value"]
        assert len(num_calls) == 1
        assert len(coord.hp_write_history) == 1
        saved_ts = coord.hp_write_history[0]

        # Simulate integration reload right after the write -> cooldown & history preserved!
        states_map["number.lux_corr"] = (str(num_calls[0][2]["value"]), {})
        states_map["sensor.hp_target_temp"] = ("27.0", {})
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert len(coord2.hp_write_history) == 1
        assert coord2.hp_write_history[0] == saved_ts

        # Immediately afterward with no open zones -> cooldown blocks flipping back right away
        states_map["switch.liv_1"] = ("off", {})
        states_map["sensor.t_liv"] = ("22.6", {})
        await coord2._async_update_data()
        assert len([c for c in hass.services.calls if c[0] == "number"]) == 1

    asyncio.run(_run())


def test_decision_reason_sensor_and_attributes():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("14.0", {}),
        "sensor.t_liv": ("22.50", {}),
        "switch.liv_1": ("off", {}),
        "sensor.t_off": ("21.25", {}),
        "switch.off_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_reason_sensor",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 8.0,
                        "c_slab_mj_k": 20.0,
                        "c_air_mj_k": 3.0,
                        "g_sa_wk": 500.0,
                        "u_out_wk": 28.0,
                        "target_heat_c": 22.0,
                    },
                    {
                        "id": "office",
                        "name": "Office",
                        "temp_entity": "sensor.t_off",
                        "valve_entities": ["switch.off_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 1.0,
                        "c_slab_mj_k": 14.0,
                        "u_out_wk": 8.0,
                        "target_heat_c": 21.5,
                    },
                ],
                "tuning": {"min_active_flow_weight": 4.5},
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        data = await coord._async_update_data()
        coord.data = data
        z_liv = coord.system_config.zones[0]
        z_off = coord.system_config.zones[1]
        s_liv = sensor_mod.ZoneDiagnosticSensor(coord, entry, z_liv, "decision_reason")
        s_off = sensor_mod.ZoneDiagnosticSensor(coord, entry, z_off, "decision_reason")
        assert s_liv.native_value == "overheat_guard"
        assert s_off.native_value == data.decision.zone_reasons["office"]
        assert s_off.native_value == "min_flow_blocked"
        assert s_off._attr_state_class is None
        assert s_off._attr_entity_category == "diagnostic"
        attrs = s_off.extra_state_attributes
        assert attrs["recommended_valve"] is False
        assert attrs["effective_lower_c"] == 21.35
        assert attrs["effective_upper_c"] == 21.65
        assert isinstance(attrs["coast_6h_peak_c"], float)
        assert attrs["schedule_phase"] == "off"

    asyncio.run(_run())


def test_unavailable_entities_preserve_dwell_timers_brine_trim_and_luxtronik():
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "sensor.t_out": ("-2.5", {}),
        "sensor.t_liv": ("21.4", {}),
        "switch.liv_1": ("on", {}),
        "sensor.brine_in": ("8.0", {}),
        "sensor.hp_target_temp": ("28.0", {}),
        "number.lux_corr": ("0.0", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_unavail_test",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_offset_entity": "number.lux_corr",
                "brine_in_entity": "sensor.brine_in",
                "hp_target_temp_entity": "sensor.hp_target_temp",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
                "tuning": {
                    "cycle_trim_enabled": True,
                    "cycle_trim_mild_minutes": 45,
                    "cycle_trim_heavy_minutes": 75,
                    "cycle_trim_drop_k": -2.0,
                    "cycle_trim_hold_minutes": 60,
                },
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.shadow_mode = False
        coord.hp_curve_control_enabled = True

        # 1. Establish valid live heating + brine trim + outdoor temp
        d0 = await coord._async_update_data()
        assert d0.telemetry.outdoor_temp == -2.5
        coord._comp_started_ts -= 5000.0
        coord._heating_started_ts -= 5000.0
        coord._cycle_trim_active = True
        coord._cycle_trim_offset_k = -2.0
        coord.last_valve_change_ts["living"] = 1000.0
        saved_comp_ts = coord._comp_started_ts
        saved_heat_ts = coord._heating_started_ts
        num_before = len([c for c in hass.services.calls if c[0] == "number"])
        sw_before = len([c for c in hass.services.calls if c[0] == "switch"])

        # 2. Switch valve, compressor, hp_status, lux_corr, hp_target_temp, t_out to unavailable
        states_map["switch.liv_1"] = ("unavailable", {})
        states_map["binary_sensor.comp"] = ("unavailable", {})
        states_map["sensor.hp_status"] = ("unknown", {})
        states_map["number.lux_corr"] = ("unavailable", {})
        states_map["sensor.hp_target_temp"] = ("unavailable", {})
        states_map["sensor.t_out"] = ("unavailable", {})

        # Listener ignores transitions to unavailable
        fake_evt = type(
            "Evt",
            (),
            {"data": {"new_state": type("St", (), {"state": "unavailable"})()}},
        )()
        coord._handle_important_state_change(fake_evt)
        assert coord._debounce_handle is None

        d1 = await coord._async_update_data()
        # Outdoor temp & valve state retained; zero switch/number calls; timers & brine trim preserved!
        assert d1.telemetry.outdoor_temp == -2.5
        assert d1.telemetry.valve_open["living"] is True
        assert coord.last_valve_change_ts["living"] == 1000.0
        assert coord._comp_started_ts == saved_comp_ts
        assert coord._heating_started_ts == saved_heat_ts
        assert coord._comp_stopped_ts is None
        assert coord._dhw_ended_ts is None
        assert coord._cycle_trim_active is True
        assert coord._cycle_trim_offset_k == -2.0
        assert len([c for c in hass.services.calls if c[0] == "switch"]) == sw_before
        assert len([c for c in hass.services.calls if c[0] == "number"]) == num_before

        # 3. During DHW: transient unavailable status must not falsely mark DHW as ended
        states_map["binary_sensor.comp"] = ("on", {})
        states_map["sensor.hp_status"] = ("hot_water", {})
        await coord._async_update_data()
        assert coord._was_dhw_active is True
        states_map["binary_sensor.comp"] = ("unavailable", {})
        states_map["sensor.hp_status"] = ("unknown", {})
        await coord._async_update_data()
        assert coord._was_dhw_active is True
        assert coord._dhw_ended_ts is None

    asyncio.run(_run())


def test_refactored_config_and_options_flow():
    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")

        hass = HomeAssistant({})
        updated_titles = []
        hass.config_entries = types.SimpleNamespace(
            async_update_entry=lambda entry, title=None: (
                setattr(entry, "title", title),
                updated_titles.append(title),
            )
        )

        # 1. Initial flow Step 1 selects heat_source_type, Step 2 (hub_hp) flattens sections
        flow = cf_mod.HydronicMPCConfigFlow()
        flow.async_show_form = lambda **kw: {"type": "form", **kw}
        flow.async_create_entry = lambda title, data: {"type": "create_entry", "title": title, "data": data}
        select_form = await flow.async_step_user()
        assert select_form["step_id"] == "user"
        assert "heat_source_type" in select_form["data_schema"]

        user_form = await flow.async_step_user({"heat_source_type": "gshp_fixed"})
        assert user_form["step_id"] == "hub_hp"
        assert "optional_hp_sensors" in user_form["data_schema"]
        assert user_form["data_schema"]["optional_hp_sensors"]["options"] == {"collapsed": True}
        assert "pv_power_entity" not in user_form["data_schema"]

        zone_step = await flow.async_step_hub_hp(
            {
                "hub_name": "My Hydronic",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "always_on_weight": 6.0,
                "nominal_hp_power_w": 10500.0,
                "optional_hp_sensors": {"brine_in_entity": None},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        assert zone_step["step_id"] == "add_zone"
        assert "target_heat_c" not in zone_step["data_schema"]
        assert "target_cool_c" not in zone_step["data_schema"]

        created = await flow.async_step_add_zone(
            {
                "name": "Living",
                "temp_entity": "sensor.t_liv",
                "valve_entities": ["switch.v_liv"],
                "floor_area_m2": 40.0,
                "floor_type": "tile",
                "hydraulic_weight": 4.0,
                "thermal_hydraulic": {"normally_closed": True, "envelope_loss_factor": 1.1},
                "schedule_cooling_pv": {"night_setback_c": 0.4},
                "add_another": False,
            }
        )
        assert created["title"] == "My Hydronic"
        assert created["data"]["zones"][0]["target_heat_c"] == 21.5
        assert created["data"]["zones"][0]["target_cool_c"] == 23.5

        entry = ConfigEntry("entry_cf_1", created["data"])
        entry.title = "My Hydronic"

        def _make_opt_flow():
            opt = cf_mod.HydronicMPCOptionsFlow()
            opt.hass = hass
            opt.config_entry = entry
            opt.async_show_form = lambda **kw: {"type": "form", **kw}
            opt.async_show_menu = lambda **kw: {"type": "menu", **kw}
            opt.async_create_entry = lambda title="", data=None: {"type": "create_entry", "title": title, "data": data}
            return opt

        # 2. VTherm-style multi-zone add returns to manage_zones submenu until Save & Finish
        opt = _make_opt_flow()
        res_m1 = await opt.async_step_zone_add(
            {
                "name": "Office",
                "temp_entity": "sensor.t_off",
                "valve_entities": ["switch.v_off"],
                "floor_area_m2": 12.0,
                "floor_type": "hardwood",
                "hydraulic_weight": 1.0,
            }
        )
        assert res_m1["type"] == "menu" and res_m1["step_id"] == "manage_zones"
        res_m2 = await opt.async_step_zone_add(
            {
                "name": "Bedroom",
                "temp_entity": "sensor.t_bed",
                "valve_entities": ["switch.v_bed"],
                "floor_area_m2": 18.0,
                "floor_type": "carpet",
                "hydraulic_weight": 2.0,
            }
        )
        assert res_m2["type"] == "menu" and res_m2["step_id"] == "manage_zones"
        res_done = await opt.async_step_finish()
        assert res_done["type"] == "create_entry"
        assert [z["id"] for z in res_done["data"]["zones"]] == ["living", "office", "bedroom"]
        entry.options = res_done["data"]

        # Preserve custom target_heat_c when editing Living
        entry.options["zones"][0]["target_heat_c"] = 22.8
        opt_edit = _make_opt_flow()
        opt_edit._selected_id = "living"
        res_zm = await opt_edit.async_step_zone_edit_form(
            {
                "name": "Living",
                "temp_entity": "sensor.t_liv",
                "valve_entities": ["switch.v_liv"],
                "floor_area_m2": 42.0,
                "floor_type": "tile",
                "hydraulic_weight": 4.0,
            }
        )
        assert res_zm["type"] == "menu" and res_zm["step_id"] == "manage_zones"
        res_zedit = await opt_edit.async_step_finish()
        assert res_zedit["data"]["zones"][0]["target_heat_c"] == 22.8
        entry.options = res_zedit["data"]

        # 3. Window default azimuth=180, glazing preset, and azimuth validation
        opt_w = _make_opt_flow()
        w_form = await opt_w.async_step_window_add()
        assert w_form["data_schema"]["azimuth_deg"] is not None
        assert any(
            getattr(k, "schema", k) == "azimuth_deg" and True
            for k in w_form["data_schema"]
        )
        w_err = await opt_w.async_step_window_add(
            {
                "name": "South",
                "zone_id": "living",
                "width_cm": 200.0,
                "height_cm": 150.0,
                "azimuth_deg": 180.0,
                "tilt_deg": 90.0,
                "glazing_shading": {
                    "glazing_preset": "double",
                    "shgc": 0.50,
                    "azimuth_min_deg": 200.0,
                    "azimuth_max_deg": 100.0,
                },
                "shutters": {},
            }
        )
        assert w_err["type"] == "form" and w_err["errors"] == {"base": "invalid_azimuth_range"}

        w_menu = await opt_w.async_step_window_add(
            {
                "name": "South",
                "zone_id": "living",
                "width_cm": 200.0,
                "height_cm": 150.0,
                "azimuth_deg": 180.0,
                "tilt_deg": 90.0,
                "glazing_shading": {"glazing_preset": "double", "shgc": 0.50},
                "shutters": {},
            }
        )
        assert w_menu["type"] == "menu" and w_menu["step_id"] == "manage_windows"
        w_ok = await opt_w.async_step_finish()
        assert w_ok["data"]["windows"][0]["shgc"] == 0.60
        assert "glazing_preset" not in w_ok["data"]["windows"][0]
        entry.options = w_ok["data"]

        # 4. 2-step gain_add hides state_step fields for power_sensor
        opt_g = _make_opt_flow()
        g_step1 = await opt_g.async_step_gain_add()
        assert g_step1["step_id"] == "gain_add"
        g_step2 = await opt_g.async_step_gain_add({"gain_type": "power_sensor"})
        assert g_step2["step_id"] == "gain_add_details"
        assert "fixed_watts" not in g_step2["data_schema"]
        assert "active_states" not in g_step2["data_schema"]
        g_step2_state = await opt_g.async_step_gain_add({"gain_type": "state_step"})
        assert "fixed_watts" in g_step2_state["data_schema"]
        assert "active_states" in g_step2_state["data_schema"]

        # 5. Couplings: same-zone validation + edit flow returning to submenu
        opt_c = _make_opt_flow()
        c_err = await opt_c.async_step_coupling_add(
            {"zone_a": "living", "zone_b": "living", "conductance_wk": 15.0}
        )
        assert c_err["errors"] == {"base": "same_coupling_zones"}
        c_m1 = await opt_c.async_step_coupling_add(
            {"zone_a": "living", "zone_b": "office", "conductance_wk": 15.0}
        )
        assert c_m1["type"] == "menu" and c_m1["step_id"] == "manage_couplings"
        opt_c._selected_id = opt_c._draft["couplings"][0]["id"]
        c_m2 = await opt_c.async_step_coupling_edit_form(
            {"zone_a": "living", "zone_b": "bedroom", "conductance_wk": 25.0}
        )
        assert c_m2["type"] == "menu" and c_m2["step_id"] == "manage_couplings"
        c_edited = await opt_c.async_step_finish()
        assert c_edited["data"]["couplings"][0]["zone_b"] == "bedroom"
        assert c_edited["data"]["couplings"][0]["conductance_wk"] == 25.0
        entry.options = c_edited["data"]

        # 6 & 7. Batch Schedule/PV + Hub Settings before final Save & Finish
        opt_all = _make_opt_flow()
        spv_menu = await opt_all.async_step_schedule_pv(
            {
                "schedule_entity": "schedule.house_heating",
                "morning_end_hour": 10.5,
                "solar_morning_forgiveness_c": 0.20,
                "pv_settings": {
                    "pv_power_entity": "sensor.pv_now",
                    "grid_export_entity": "sensor.grid_exp",
                    "pv_forecast_entities": ["sensor.solcast_1h"],
                    "pv_installed_kwp": 8.0,
                },
            }
        )
        assert spv_menu["type"] == "menu" and spv_menu["step_id"] == "init"
        hub_menu = await opt_all.async_step_hub_settings(
            {
                "hub_name": "Main Floor MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        assert hub_menu["type"] == "menu" and hub_menu["step_id"] == "init"
        all_saved = await opt_all.async_step_finish()
        assert updated_titles[-1] == "Main Floor MPC"
        assert all_saved["data"]["hub"]["schedule_entity"] == "schedule.house_heating"
        assert all_saved["data"]["hub"]["pv_power_entity"] == "sensor.pv_now"
        assert all_saved["data"]["tuning"]["morning_end_hour"] == 10.5
        entry.options = all_saved["data"]

        # 8. Tuning conditional sections + post_dhw validation
        opt_t = _make_opt_flow()
        t_form_hidden = await opt_t.async_step_tuning()
        assert "hp_curve_control" not in t_form_hidden["data_schema"]
        assert "cycle_trim" not in t_form_hidden["data_schema"]
        assert "cooling_safety" not in t_form_hidden["data_schema"]
        assert "expert_weights" in t_form_hidden["data_schema"]

        # Enable prerequisites and confirm conditional sections appear
        entry.options["hub"]["hp_offset_entity"] = "number.hp_corr"
        entry.options["hub"]["brine_in_entity"] = "sensor.brine_in"
        entry.options["hub"]["cooling_active_entity"] = "binary_sensor.cooling"
        t_form_shown = await _make_opt_flow().async_step_tuning()
        assert "hp_curve_control" in t_form_shown["data_schema"]
        assert "cycle_trim" in t_form_shown["data_schema"]
        assert "cooling_safety" in t_form_shown["data_schema"]

        t_err = await _make_opt_flow().async_step_tuning(
            {
                "always_on_weight": 6.0,
                "nominal_hp_power_w": 10500.0,
                "min_active_flow_weight": 4.5,
                "min_dwell_minutes": 25,
                "post_dhw": {
                    "post_dhw_bonus_enabled": True,
                    "post_dhw_delay_minutes": 40,
                    "post_dhw_window_end_minutes": 40,
                    "post_dhw_bonus": 0.06,
                },
            }
        )
        assert t_err["errors"] == {"base": "invalid_dhw_window"}

    asyncio.run(_run())


def test_phase2_presets_numbers_cooling_and_scheduler_card():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("1.0", {}),
        "sensor.t_liv": ("21.4", {}),
        "switch.liv_1": ("off", {}),
        "switch.hp_cooling_mode": ("off", {}),
        "climate.hp_cooling": ("off", {}),
        "switch.schedule_living": (
            "on",
            {
                "weekdays": ["daily"],
                "timeslots": ["00:00:00 - 00:00:00"],
                "actions": [{"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}}],
                "entities": ["climate.mpc_living"],
            },
        ),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        number_mod = importlib.import_module("custom_components.hydronic_mpc.number")
        climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        switch_mod = importlib.import_module("custom_components.hydronic_mpc.switch")

        hass = HomeAssistant(states_map)
        # 1. Without cooling_active_entity -> only heat Comfort & Eco number entities
        entry_no_cool = ConfigEntry(
            "entry_p2_heat",
            {
                "hub_name": "P2 Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 6.0,
                        "target_heat_c": 22.5,
                        "eco_heat_c": 21.0,
                    }
                ],
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry_no_cool)
        coord.night_setback_enabled = True
        await coord.async_config_entry_first_refresh()
        entry_no_cool.runtime_data = coord

        nums_heat_only = []
        await number_mod.async_setup_entry(hass, entry_no_cool, nums_heat_only.extend)
        assert [n._attr_name for n in nums_heat_only] == ["Comfort", "Eco"]
        assert [n._attr_icon for n in nums_heat_only] == ["mdi:sofa", "mdi:leaf"]

        # 2. Switch climate preset to Eco, update slider -> edits Eco number without altering Comfort!
        clims = []
        await climate_mod.async_setup_entry(hass, entry_no_cool, clims.extend)
        clim = clims[0]
        assert clim.preset_mode == "eco"  # auto-synced from active switch.schedule_living!
        assert clim.extra_state_attributes["schedule_source"] == "scheduler_card (switch.schedule_living)"
        await clim.async_set_temperature(temperature=20.8)
        assert coord.zone_eco_targets_heat["living"] == 20.8
        assert coord.zone_targets_heat["living"] == 22.5
        assert nums_heat_only[0].native_value == 22.5
        assert nums_heat_only[1].native_value == 20.8

        # Editing Comfort number while in Eco keeps active target at Eco
        await nums_heat_only[0].async_set_native_value(23.0)
        assert coord.zone_targets_heat["living"] == 23.0
        assert clim.native_target_temperature == 20.8

        # Schedule visibility attributes also exposed on Zone decision_reason & Hub schedule_pv_status
        sched_diag = sensor_mod.HubDiagnosticSensor(coord, entry_no_cool, "schedule_pv_status")
        assert sched_diag.extra_state_attributes["zone_schedule_sources"]["living"] == "scheduler_card (switch.schedule_living)"
        z_reason = sensor_mod.ZoneDiagnosticSensor(coord, entry_no_cool, coord.system_config.zones[0], "decision_reason")
        assert z_reason.extra_state_attributes["schedule_source"] == "scheduler_card (switch.schedule_living)"

        # 3. Hub switch exposes Adaptive Cold-Weather Setback
        switches = []
        await switch_mod.async_setup_entry(hass, entry_no_cool, switches.extend)
        sw_names = [s._attr_name for s in switches]
        assert "Adaptive Cold-Weather Setback" in sw_names
        assert "Schedule & PV Optimization" in sw_names

        # 4. With switch/climate cooling_active_entity -> creates cooling number entities & detects active state
        entry_cool = ConfigEntry(
            "entry_p2_cool",
            {
                "hub_name": "P2 Cool Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "cooling_active_entity": "climate.hp_cooling",
                "zones": entry_no_cool.data["zones"],
            },
        )
        coord_c = coord_mod.HydronicMPCCoordinator(hass, entry_cool)
        entry_cool.runtime_data = coord_c
        assert coord_c._read_cooling_active_opt("switch.hp_cooling_mode") is False
        states_map["switch.hp_cooling_mode"] = ("on", {})
        assert coord_c._read_cooling_active_opt("switch.hp_cooling_mode") is True
        states_map["climate.hp_cooling"] = ("cool", {"hvac_action": "cooling"})
        assert coord_c._read_cooling_active_opt("climate.hp_cooling") is True

        nums_with_cool = []
        await number_mod.async_setup_entry(hass, entry_cool, nums_with_cool.extend)
        assert len(nums_with_cool) == 4
        assert [n._attr_name for n in nums_with_cool] == [
            "Comfort",
            "Eco",
            "Comfort Cooling",
            "Eco Cooling",
        ]
        assert [n._attr_icon for n in nums_with_cool] == [
            "mdi:sofa",
            "mdi:leaf",
            "mdi:snowflake",
            "mdi:snowflake-thermometer",
        ]

    asyncio.run(_run())


def test_coordinator_next_schedule_change_formatting():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("1.0", {}),
        "sensor.t_liv": ("22.1", {}),
        "sensor.t_bed": ("19.6", {}),
        "switch.liv_1": ("off", {}),
        "switch.bed_1": ("off", {}),
        "switch.schedule_0f08bb": (
            "on",
            {
                "weekdays": ["daily"],
                "timeslots": ["00:00:00 - 16:00:00", "16:00:00 - 23:30:00", "23:30:00 - 00:00:00"],
                "actions": [
                    {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
                    {"service": "climate.set_preset_mode", "data": {"preset_mode": "comfort"}},
                    {"service": "climate.set_preset_mode", "data": {"preset_mode": "eco"}},
                ],
                "entities": [
                    "climate.mpc_living_room",
                    "climate.mpc_bedroom",
                ],
            },
        ),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")

        hass = HomeAssistant(states_map)
        hass.config.time_zone = "Europe/Warsaw"
        entry = ConfigEntry(
            "entry_fmt",
            {
                "hub_name": "Fmt Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living_room",
                        "name": "Living Room",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 5.0,
                        "target_heat_c": 22.3,
                        "eco_heat_c": 22.3,
                    },
                    {
                        "id": "bedroom",
                        "name": "Bedroom",
                        "temp_entity": "sensor.t_bed",
                        "valve_entities": ["switch.bed_1"],
                        "hydraulic_weight": 3.0,
                        "target_heat_c": 20.0,
                        "eco_heat_c": 19.6,
                    },
                ],
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.night_setback_enabled = True
        now_utc = datetime(2026, 11, 28, 12, 52, 40, tzinfo=ZoneInfo("Europe/Warsaw")).astimezone(
            ZoneInfo("UTC")
        )
        await coord._build_zone_schedule_horizon(now_utc)
        assert coord.zone_next_schedule_change["bedroom"] == "16:00 (in 3.1h -> comfort)"
        assert (
            coord.zone_next_schedule_change["living_room"]
            == "16:00 (in 3.1h -> comfort, comfort == eco)"
        )

        # Scheduler Component transitions switch.schedule_* to "triggered" for 1 min at slot boundary
        _, sched_attrs = states_map["switch.schedule_0f08bb"]
        states_map["switch.schedule_0f08bb"] = ("triggered", sched_attrs)
        await coord._build_zone_schedule_horizon(now_utc)
        assert coord.zone_schedule_sources["bedroom"] == "scheduler_card (switch.schedule_0f08bb)"
        assert coord.zone_next_schedule_change["bedroom"] == "16:00 (in 3.1h -> comfort)"

    asyncio.run(_run())


def test_climate_operative_current_temp_and_brine_trim_persistence():
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "sensor.t_out": ("1.0", {}),
        "sensor.t_liv": ("21.4", {}),
        "switch.liv_1": ("on", {}),
        "sensor.brine_in": ("5.4", {}),
        "number.lux_corr": ("0.0", {}),
        "sensor.hp_target_temp": ("27.2", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_persist_test",
            {
                "hub_name": "Persist Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_offset_entity": "number.lux_corr",
                "brine_in_entity": "sensor.brine_in",
                "hp_target_temp_entity": "sensor.hp_target_temp",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
            },
        )
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord1.observer.t_slab = [23.0]
        d1 = await coord1._async_update_data()
        coord1.data = d1
        entry.runtime_data = coord1

        # 1. Climate native_current_temperature reports operative temp, while operative_temp sensor preserves t_air
        clims = []
        await climate_mod.async_setup_entry(hass, entry, clims.extend)
        clim = clims[0]
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        op_sensor = sensor_mod.ZoneDiagnosticSensor(
            coord1, entry, coord1.system_config.zones[0], "operative_temp"
        )
        est = d1.estimates["living"]
        assert round(est.t_operative, 2) != round(est.t_air, 2)
        assert clim.native_current_temperature == round(est.t_operative, 2)
        assert op_sensor.native_value == round(est.t_operative, 2)
        assert op_sensor.extra_state_attributes["air_temperature"] == round(est.t_air, 2)
        assert set(clim.extra_state_attributes.keys()) == {
            "effective_lower_target_c",
            "effective_upper_target_c",
            "schedule_source",
            "next_schedule_change",
            "sensor_healthy",
        }

        # 2. Accumulate fatigue, save, then reload into a fresh coordinator
        coord1._comp_started_ts -= 1800.0
        coord1._heating_started_ts -= 1800.0
        coord1._fatigue_last_ts -= 1800.0
        d_latch = await coord1._async_update_data()
        assert abs(d_latch.telemetry.cycle_fatigue_min - 30.0) < 0.05
        saved_comp_ts = coord1._comp_started_ts
        saved_heat_ts = coord1._heating_started_ts
        await coord1.async_save_storage()

        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2._comp_started_ts == saved_comp_ts
        assert coord2._heating_started_ts == saved_heat_ts
        assert abs(coord2._cycle_fatigue_min - 30.0) < 0.05

        coord2._fatigue_last_ts -= 1500.0
        d2 = await coord2._async_update_data()
        assert abs(d2.telemetry.cycle_fatigue_min - 55.0) < 0.05

        # 3. Activating cycle trim via _apply_decision immediately persists cycle_trim_active & offset
        states_map["sensor.t_liv"] = ("21.8", {})
        coord2.observer.t_air = [21.9]
        coord2.observer.t_slab = [22.4]
        coord2.shadow_mode = False
        coord2.hp_curve_control_enabled = True
        coord2.system_config.tuning.cycle_trim_enabled = True
        coord2.system_config.tuning.cycle_trim_heavy_minutes = 75
        coord2._comp_started_ts -= 5000.0
        coord2._heating_started_ts -= 5000.0
        coord2._fatigue_last_ts -= 1500.0
        d_trig = await coord2._async_update_data()
        assert coord2._cycle_trim_active is True
        assert coord2._cycle_trim_offset_k is not None
        assert d_trig.decision.cycle_trim_active is True

        coord3 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord3.async_load_storage()
        assert coord3._cycle_trim_active is True
        assert coord3._cycle_trim_offset_k == coord2._cycle_trim_offset_k

    asyncio.run(_run())


def test_zone_adaptive_cold_setback_config_roundtrip():
    _install_ha_mocks({})
    cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")
    models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")

    p_default = cf_mod._zone_payload_from_input(
        "living",
        {
            "name": "Living",
            "temp_entity": "sensor.t_liv",
            "valve_entities": ["switch.v_liv"],
            "hydraulic_weight": 5.0,
            "floor_area_m2": 30.0,
        },
    )
    assert p_default["adaptive_cold_setback"] is True
    assert models_mod.ZoneConfig.from_dict(p_default).adaptive_cold_setback is True

    p_bed = cf_mod._zone_payload_from_input(
        "bedroom",
        {
            "name": "Bedroom",
            "temp_entity": "sensor.t_bed",
            "valve_entities": ["switch.v_bed"],
            "hydraulic_weight": 2.0,
            "floor_area_m2": 16.0,
            "schedule_cooling_pv": {
                "adaptive_cold_setback": False,
                "pv_precharge_max_c": 0.25,
            },
        },
    )
    assert p_bed["adaptive_cold_setback"] is False
    assert models_mod.ZoneConfig.from_dict(p_bed).adaptive_cold_setback is False


def test_valve_change_persists_dwell_timestamp_immediately():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("1.0", {}),
        "sensor.t_liv": ("20.0", {}),
        "switch.liv_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_dwell_persist",
            {
                "hub_name": "Dwell Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
            },
        )
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord1.shadow_mode = False
        await coord1._async_update_data()
        assert "living" in coord1.last_valve_change_ts
        saved_ts = coord1.last_valve_change_ts["living"]

        # Reload into fresh coordinator (simulating HA restart before 30-min periodic save)
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2.last_valve_change_ts.get("living") == saved_ts

    asyncio.run(_run())


def test_envelope_radiant_climate_attr_and_tuning_default():
    models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
    assert models_mod.TuningConfig.from_dict({}).envelope_radiant_coeff == 1.0

    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("-6.4", {}),
        "sensor.t_liv": ("22.14", {}),
        "switch.liv_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_env_rad",
            {
                "hub_name": "Env Rad Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "normally_closed": True,
                        "hydraulic_weight": 9.0,
                        "c_slab_mj_k": 35.0,
                        "u_out_wk": 40.0,
                    }
                ],
                "windows": [
                    {
                        "id": "w_liv",
                        "zone_id": "living",
                        "name": "Living S",
                        "height_cm": 240,
                        "width_cm": 600,
                        "azimuth_deg": 180,
                    }
                ],
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord.async_config_entry_first_refresh()
        entry.runtime_data = coord

        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        op_sensor = sensor_mod.ZoneDiagnosticSensor(
            coord, entry, coord.system_config.zones[0], "operative_temp"
        )
        attrs = op_sensor.extra_state_attributes
        assert "envelope_radiant_offset_c" in attrs
        assert attrs["envelope_radiant_offset_c"] < -0.15
        assert op_sensor.native_value < attrs["air_temperature"]

    asyncio.run(_run())


def test_no_aoz_config_flow_uncontrolled_zones_and_hub_thermal_demand():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("4.0", {}),
        "sensor.t_liv": ("22.6", {}),
        "sensor.t_bed": ("21.8", {}),
        "switch.liv_1": ("off", {}),
        "switch.bed_1": ("off", {}),
        "switch.bath_no": ("off", {}),  # Normally Open -> OFF means OPEN!
        "binary_sensor.garage_valve": ("off", {}),
        "climate.guest_trv": ("heat", {"hvac_action": "heating"}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        binary_mod = importlib.import_module("custom_components.hydronic_mpc.binary_sensor")

        hass = HomeAssistant(states_map)

        # 1. Initial Config Flow supports always_on_weight = 0.0 + min_flow_safety section
        cf = cf_mod.HydronicMPCConfigFlow()
        cf.async_show_form = lambda **kw: {"type": "form", **kw}
        cf.async_create_entry = lambda **kw: {"type": "create_entry", **kw}
        step0 = await cf.async_step_user()
        assert step0["step_id"] == "user"
        step1 = await cf.async_step_user({"heat_source_type": "gshp_fixed"})
        assert step1["step_id"] == "hub_hp"
        assert "min_flow_safety" in step1["data_schema"]
        step2 = await cf.async_step_hub_hp(
            {
                "hub_name": "No-AOZ Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "always_on_weight": 0.0,
                "nominal_hp_power_w": 9000.0,
                "min_flow_safety": {
                    "min_safe_flow_weight": 4.0,
                    "min_safe_flow_mode": "always",
                },
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        assert step2["step_id"] == "add_zone"
        created = await cf.async_step_add_zone(
            {
                "name": "Living",
                "temp_entity": "sensor.t_liv",
                "valve_entities": ["switch.liv_1"],
                "floor_area_m2": 45.0,
                "floor_type": "hardwood",
                "hydraulic_weight": 5.0,
                "thermal_hydraulic": {},
                "schedule_cooling_pv": {},
                "add_another": False,
            }
        )
        assert created["type"] == "create_entry"
        assert created["data"]["tuning"]["always_on_weight"] == 0.0
        assert created["data"]["tuning"]["min_safe_flow_weight"] == 4.0
        assert created["data"]["tuning"]["min_safe_flow_mode"] == "always"
        assert created["data"]["uncontrolled_zones"] == []

        # 2. Options Flow CRUD for Uncontrolled Zones + validation + Tuning update
        entry = ConfigEntry("entry_no_aoz", created["data"])

        def _make_opt():
            opt = cf_mod.HydronicMPCOptionsFlow()
            opt.config_entry = entry
            opt.hass = hass
            opt.async_show_form = lambda **kw: {"type": "form", **kw}
            opt.async_show_menu = lambda **kw: {"type": "menu", **kw}
            opt.async_create_entry = lambda **kw: {"type": "create_entry", **kw}
            return opt

        opt = _make_opt()
        z_menu = await opt.async_step_manage_zones()
        assert "manage_uncontrolled_zones" in z_menu["menu_options"]

        # Reject empty state_entities
        uz_err = await opt.async_step_uncontrolled_zone_add(
            {
                "name": "Bath",
                "state_entities": [],
                "hydraulic_weight": 2.0,
                "normally_closed": False,
            }
        )
        assert uz_err["errors"] == {"base": "missing_state_entities"}

        # Add 3 uncontrolled zones: NO switch, NC binary_sensor, and climate TRV
        m1 = await opt.async_step_uncontrolled_zone_add(
            {
                "name": "Bath",
                "state_entities": ["switch.bath_no"],
                "hydraulic_weight": 2.0,
                "normally_closed": False,
            }
        )
        assert m1["type"] == "menu" and m1["step_id"] == "manage_uncontrolled_zones"
        await opt.async_step_uncontrolled_zone_add(
            {
                "name": "Garage",
                "state_entities": ["binary_sensor.garage_valve"],
                "hydraulic_weight": 3.0,
                "normally_closed": True,
            }
        )
        await opt.async_step_uncontrolled_zone_add(
            {
                "name": "Guest",
                "state_entities": ["climate.guest_trv"],
                "hydraulic_weight": 1.5,
                "normally_closed": True,
            }
        )
        # Edit Garage weight -> 2.5
        opt._selected_id = "garage"
        m_edit = await opt.async_step_uncontrolled_zone_edit_form(
            {
                "name": "Garage",
                "state_entities": ["binary_sensor.garage_valve"],
                "hydraulic_weight": 2.5,
                "normally_closed": True,
            }
        )
        assert m_edit["type"] == "menu" and m_edit["step_id"] == "manage_uncontrolled_zones"

        # Update tuning to when_active and verify persistence
        t_res = await opt.async_step_tuning(
            {
                "always_on_weight": 0.0,
                "nominal_hp_power_w": 9000.0,
                "min_safe_flow_weight": 4.0,
                "min_safe_flow_mode": "when_active",
                "min_active_flow_weight": 4.5,
                "min_dwell_minutes": 25,
                "post_dhw": {
                    "post_dhw_bonus_enabled": False,
                    "post_dhw_delay_minutes": 10,
                    "post_dhw_window_end_minutes": 40,
                    "post_dhw_bonus": 0.06,
                },
            }
        )
        assert t_res["type"] == "menu" and t_res["step_id"] == "init"
        saved = await opt.async_step_finish()
        entry.options = saved["data"]
        assert len(entry.options["uncontrolled_zones"]) == 3
        assert entry.options["uncontrolled_zones"][1]["hydraulic_weight"] == 2.5
        assert entry.options["tuning"]["min_safe_flow_mode"] == "when_active"

        # 3. Coordinator reads switch (NO), binary_sensor (NC), climate (hvac_action) & unavailable fallback
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord.async_config_entry_first_refresh()
        entry.runtime_data = coord

        assert coord.data.telemetry.uncontrolled_valve_open == {
            "bath": True,    # NO switch off -> open
            "garage": False, # NC binary_sensor off -> closed
            "guest": True,   # climate hvac_action == heating -> open
        }
        assert coord.data.decision.open_uncontrolled_weight == 3.5

        # No climate entities created for uncontrolled zones; Hub Thermal Demand binary sensor exists
        climates = []
        sensors = []
        binaries = []
        await climate_mod.async_setup_entry(hass, entry, climates.extend)
        await sensor_mod.async_setup_entry(hass, entry, sensors.extend)
        await binary_mod.async_setup_entry(hass, entry, binaries.extend)
        assert len(climates) == 1

        by_uid = {e._attr_unique_id: e for e in binaries + sensors}
        td = by_uid["entry_no_aoz_hub_thermal_demand"]
        assert td.is_on is True
        td_attrs = td.extra_state_attributes
        assert td_attrs["open_uncontrolled_zones"] == ["bath", "guest"]
        assert td_attrs["open_uncontrolled_weight"] == 3.5

        aff = by_uid["entry_no_aoz_hub_active_flow_fraction"]
        aff_attrs = aff.extra_state_attributes
        assert aff_attrs["always_on_weight"] == 0.0
        assert aff_attrs["open_uncontrolled_weight"] == 3.5
        assert aff_attrs["uncontrolled_zones_open"] == {
            "bath": True,
            "garage": False,
            "guest": True,
        }

        # Close all uncontrolled zones (climate idle, NO switch on) -> thermal_demand becomes False
        states_map["switch.bath_no"] = ("on", {})
        states_map["climate.guest_trv"] = ("heat", {"hvac_action": "idle"})
        await coord.async_request_refresh()
        assert coord.data.telemetry.uncontrolled_valve_open == {
            "bath": False,
            "garage": False,
            "guest": False,
        }
        assert td.is_on is False

        # Climate hvac_action == "preheating" is treated as open; unavailable retains last known state
        states_map["climate.guest_trv"] = ("heat", {"hvac_action": "preheating"})
        await coord.async_request_refresh()
        assert coord.data.telemetry.uncontrolled_valve_open["guest"] is True
        states_map["climate.guest_trv"] = ("unavailable", {})
        await coord.async_request_refresh()
        assert coord.data.telemetry.uncontrolled_valve_open["guest"] is True

        # Remove an uncontrolled zone via Options Flow
        opt_rm = _make_opt()
        rm_res = await opt_rm.async_step_uncontrolled_zone_remove({"target_id": "garage"})
        assert rm_res["type"] == "menu" and rm_res["step_id"] == "manage_uncontrolled_zones"
        saved_rm = await opt_rm.async_step_finish()
        assert [u["id"] for u in saved_rm["data"]["uncontrolled_zones"]] == ["bath", "guest"]

    asyncio.run(_run())







def test_clearing_optional_hub_entities_and_legacy_offset_in_options_flow():
    """Clearing optional hub entities (including legacy luxtronik_correction_entity) must not resurrect entry.data."""
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("4.0", {}),
        "sensor.t_liv": ("21.5", {}),
        "switch.liv_1": ("off", {}),
        "number.lux_corr": ("0.0", {}),
        "sensor.brine_in": ("6.0", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")
        init_mod = importlib.import_module("custom_components.hydronic_mpc")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_clear_hub",
            {
                "hub_name": "Clear Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "luxtronik_correction_entity": "number.lux_corr",
                "brine_in_entity": "sensor.brine_in",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 4.0,
                        "target_heat_c": 21.5,
                    }
                ],
            },
        )

        # Before clearing: legacy luxtronik_correction_entity resolves via _hub_val
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        assert coord._hub_val("hp_offset_entity") == "number.lux_corr"
        assert coord._hub_val("brine_in_entity") == "sensor.brine_in"

        # Clear both optional entities in Options Flow -> hub_settings
        flow = cf_mod.HydronicMPCOptionsFlow()
        flow.hass = hass
        flow.config_entry = entry
        flow.async_show_menu = lambda **kw: kw
        await flow.async_step_hub_settings(
            {
                "hub_name": "Clear Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        merged = flow._merged_hub(flow._get_draft())
        assert merged.get("hp_offset_entity") is None
        assert merged.get("brine_in_entity") is None

        # Persist options to entry and verify coordinator respects cleared None
        entry.options = flow._get_draft()
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        assert coord2._hub_val("hp_offset_entity") is None
        assert coord2._hub_val("brine_in_entity") is None

        # Verify entity registry migration helper updates all 3 legacy unique_ids
        migrated: list[tuple[str, str]] = []

        class _FakeEntReg:
            def __init__(self) -> None:
                self.by_uid = {
                    ("sensor", "hydronic_mpc", "entry_clear_hub_hub_required_return_temp"): "sensor.req",
                    ("sensor", "hydronic_mpc", "entry_clear_hub_hub_luxtronik_writes_today"): "sensor.writes",
                    ("switch", "hydronic_mpc", "entry_clear_hub_luxtronik_nudge_enabled"): "switch.nudge",
                }

            def async_get_entity_id(self, platform: str, domain: str, uid: str):
                return self.by_uid.get((platform, domain, uid))

            def async_update_entity(self, entity_id: str, *, new_unique_id: str):
                migrated.append((entity_id, new_unique_id))

        fake_reg = _FakeEntReg()
        orig_er = init_mod.er
        init_mod.er = type("FakeERMod", (), {"async_get": staticmethod(lambda _h: fake_reg)})()
        try:
            init_mod._async_migrate_legacy_unique_ids(hass, entry)
        finally:
            init_mod.er = orig_er

        assert migrated == [
            ("sensor.req", "entry_clear_hub_hub_required_water_temp"),
            ("sensor.writes", "entry_clear_hub_hub_hp_writes_today"),
            ("switch.nudge", "entry_clear_hub_hp_curve_control_enabled"),
        ]

    asyncio.run(_run())


def test_shutter_and_envelope_presets_mapping_and_payload():
    from types import SimpleNamespace
    from custom_components.hydronic_mpc.config_flow import (
        HydronicMPCOptionsFlow,
        _zone_payload_from_input,
    )
    from custom_components.hydronic_mpc.const import (
        envelope_preset_from_factor,
        shutter_preset_from_attenuation,
    )

    assert envelope_preset_from_factor(0.8) == "interior"
    assert envelope_preset_from_factor(1.0) == "normal"
    assert envelope_preset_from_factor(1.25) == "exposed"
    assert envelope_preset_from_factor(1.7) == "poorly_insulated"

    assert shutter_preset_from_attenuation(0.50) == "interior_blinds"
    assert shutter_preset_from_attenuation(0.70) == "exterior_blinds"
    assert shutter_preset_from_attenuation(0.96) == "blackout_shutters"

    z_payload = _zone_payload_from_input(
        "attic",
        {
            "name": "Attic",
            "temp_entity": "sensor.t_attic",
            "valve_entities": ["switch.v_attic"],
            "floor_area_m2": 20.0,
            "floor_type": "hardwood",
            "hydraulic_weight": 2.0,
            "thermal_hydraulic": {"envelope_exposure": "exposed"},
        },
    )
    assert z_payload["envelope_loss_factor"] == 1.3
    assert "envelope_exposure" not in z_payload
    assert z_payload["u_out_wk"] == 13.5

    flow = HydronicMPCOptionsFlow()
    flow.async_show_form = lambda **kwargs: {"type": "form", **kwargs}
    flow.async_show_menu = lambda **kwargs: {"type": "menu", **kwargs}
    w_payload = flow._window_payload_from_input(
        "win_1",
        {
            "name": "West",
            "zone_id": "attic",
            "width_cm": 100.0,
            "height_cm": 120.0,
            "azimuth_deg": 270.0,
            "tilt_deg": 90.0,
            "shutter_type": "exterior_blinds",
        },
    )
    assert w_payload["shutter_attenuation"] == 0.75
    assert "shutter_type" not in w_payload


def test_options_flow_pass_through_add_edit_remove_and_cleanup():
    import asyncio
    from custom_components.hydronic_mpc.config_flow import HydronicMPCOptionsFlow
    from custom_components.hydronic_mpc.const import (
        CONF_TUNING,
        CONF_UNCONTROLLED_ZONES,
        CONF_ZONES,
        PASS_THROUGH_SOURCE_AOZ,
    )

    flow = HydronicMPCOptionsFlow()
    flow.async_show_form = lambda **kwargs: {"type": "form", **kwargs}
    flow.async_show_menu = lambda **kwargs: {"type": "menu", **kwargs}
    flow._draft = {
        CONF_ZONES: [
            {"id": "living", "name": "Living", "pass_through_links": [], "pass_through_weight": 0.4},
            {"id": "bedroom", "name": "Bedroom", "pass_through_links": [], "pass_through_weight": 0.0},
        ],
        CONF_UNCONTROLLED_ZONES: [
            {"id": "bath", "name": "Bath", "state_entities": ["switch.v_bath"], "hydraulic_weight": 1.5}
        ],
        CONF_TUNING: {},
        "windows": [],
        "gains": [],
        "couplings": [],
    }
    flow._removed_zone_ids = []

    async def _run():
        # Self-link rejected
        res_err = await flow.async_step_pass_through_add(
            {"zone_id": "living", "source": "living", "weight": 0.25}
        )
        assert res_err["errors"] == {"base": "same_pass_through_zone"}

        # Add link living <- bedroom (clears legacy pass_through_weight)
        await flow.async_step_pass_through_add(
            {"zone_id": "living", "source": "bedroom", "weight": 0.3}
        )
        await flow.async_step_pass_through_add(
            {"zone_id": "living", "source": PASS_THROUGH_SOURCE_AOZ, "weight": 0.1}
        )
        liv = flow._draft[CONF_ZONES][0]
        assert liv["pass_through_weight"] == 0.0
        assert len(liv["pass_through_links"]) == 2

        # Edit link weight
        await flow.async_step_pass_through_edit({"target_id": "living::bedroom"})
        await flow.async_step_pass_through_edit_form({"weight": 0.45})
        bed_link = next(l for l in liv["pass_through_links"] if l["source"] == "bedroom")
        assert bed_link["weight"] == 0.45

        # Removing bedroom cleans up living's pass_through_links
        await flow.async_step_zone_remove({"target_id": "bedroom"})
        assert [l["source"] for l in liv["pass_through_links"]] == [PASS_THROUGH_SOURCE_AOZ]

        # Remove remaining link
        await flow.async_step_pass_through_remove({"target_id": f"living::{PASS_THROUGH_SOURCE_AOZ}"})
        assert liv["pass_through_links"] == []

    asyncio.run(_run())


def test_hub_settings_merges_without_leaking_collections():
    from types import SimpleNamespace
    from custom_components.hydronic_mpc.config_flow import HydronicMPCOptionsFlow
    from custom_components.hydronic_mpc.const import CONF_HUB, CONF_TUNING, CONF_ZONES

    flow = HydronicMPCOptionsFlow()
    flow.async_show_form = lambda **kw: kw
    flow.async_show_menu = lambda **kw: kw
    flow.config_entry = SimpleNamespace(
        entry_id="entry_hub_merge",
        data={
            "hub_name": "My Hub",
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "outdoor_temp_entity": "sensor.t_out",
            "brine_in_entity": "sensor.brine_in",
            "always_on_weight": 6.0,
            "nominal_hp_power_w": 10500.0,
            "min_safe_flow_weight": 2.0,
            "min_safe_flow_mode": "always",
            CONF_ZONES: [{"id": "living", "name": "Living"}],
            CONF_TUNING: {"always_on_weight": 6.0},
        },
        options={
            CONF_HUB: {
                "pv_power_entity": "sensor.pv_power",
                "schedule_entity": "schedule.home",
            }
        },
    )

    async def _run():
        await flow.async_step_hub_settings(
            {
                "hub_name": "Updated Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        hub = flow._get_draft()[CONF_HUB]
        assert hub["hub_name"] == "Updated Hub"
        assert hub["brine_in_entity"] is None
        assert hub["pv_power_entity"] == "sensor.pv_power"
        assert hub["schedule_entity"] == "schedule.home"
        for excluded in (
            CONF_ZONES,
            CONF_TUNING,
            "always_on_weight",
            "nominal_hp_power_w",
            "min_safe_flow_weight",
            "min_safe_flow_mode",
        ):
            assert excluded not in hub

    asyncio.run(_run())


def test_weather_forecast_cache_live_overlay_preferred_type_and_backoff():
    states_map = {
        "weather.home": ("partlycloudy", {"cloud_coverage": 40}),
        "weather.backup": ("cloudy", {"cloud_coverage": 80}),
        "sensor.cloud_pct": ("25", {}),
    }

    async def _run():
        HomeAssistant, _ = _install_ha_mocks(states_map)
        weather_mod = importlib.import_module("custom_components.hydronic_mpc.weather")
        hass = HomeAssistant(states_map)

        mode = {"hourly_ok": False, "daily_ok": True, "raise_err": False}

        async def _call(domain, service, data, blocking=False, return_response=False):
            hass.services.calls.append((domain, service, dict(data)))
            if domain == "weather" and service == "get_forecasts":
                if mode["raise_err"]:
                    raise RuntimeError("weather API timeout")
                ftype = data.get("type")
                if ftype == "hourly" and mode["hourly_ok"]:
                    return {
                        data["entity_id"]: {
                            "forecast": [
                                {
                                    "datetime": "2026-11-20T13:00:00Z",
                                    "temperature": 6.5,
                                    "cloud_coverage": 15,
                                    "condition": "sunny",
                                }
                            ]
                        }
                    }
                if ftype == "daily" and mode["daily_ok"]:
                    return {
                        data["entity_id"]: {
                            "forecast": [
                                {
                                    "datetime": "2026-11-20T12:00:00Z",
                                    "temperature": 4.0,
                                    # No cloud_coverage or condition -> must overlay live values
                                }
                            ]
                        }
                    }
                return {data["entity_id"]: {"forecast": []}}
            return {}

        hass.services.async_call = _call
        fetcher = weather_mod.WeatherForecastFetcher(
            cache_ttl_s=900.0,
            failure_retry_s=60.0,
            stale_grace_s=3600.0,
            reprobe_hourly_s=3600.0,
        )

        # 1. Cold fetch: probes hourly -> twice_daily -> daily
        steps, cur_cloud, cur_cond, meta = await fetcher.async_fetch(
            hass, "weather.home", "sensor.cloud_pct", fallback_temp=2.0, now_ts=1000.0
        )
        assert [c[2]["type"] for c in hass.services.calls] == ["hourly", "twice_daily", "daily"]
        assert meta["status"] == "ok_daily"
        assert meta["forecast_cached"] is False
        assert meta["forecast_age_s"] == 0.0
        assert len(steps) == 1
        assert steps[0].cloud_coverage_pct == 25.0
        assert steps[0].weather_condition == "partlycloudy"

        # 2. Within TTL (5 min later): cache hit with zero service calls, but live cloud & cond overlay updates
        hass.services.calls.clear()
        states_map["sensor.cloud_pct"] = ("75", {})
        states_map["weather.home"] = ("rainy", {"cloud_coverage": 90})
        steps2, cur_cloud2, cur_cond2, meta2 = await fetcher.async_fetch(
            hass, "weather.home", "sensor.cloud_pct", fallback_temp=2.0, now_ts=1300.0
        )
        assert hass.services.calls == []
        assert meta2["forecast_cached"] is True
        assert meta2["forecast_age_s"] == 300.0
        assert cur_cloud2 == 75.0
        assert cur_cond2 == "rainy"
        assert steps2[0].cloud_coverage_pct == 75.0
        assert steps2[0].weather_condition == "rainy"

        # 3. After TTL (15 min): remembers 'daily' as preferred type -> single service call
        hass.services.calls.clear()
        steps3, _, _, meta3 = await fetcher.async_fetch(
            hass, "weather.home", "sensor.cloud_pct", fallback_temp=2.0, now_ts=1900.0
        )
        assert [c[2]["type"] for c in hass.services.calls] == ["daily"]
        assert meta3["forecast_cached"] is False
        assert meta3["forecast_type"] == "daily"
        assert len(steps3) == 1

        # 4. Transient API error after TTL: retains stale cached steps within grace window & backs off 60s
        hass.services.calls.clear()
        mode["raise_err"] = True
        steps4, _, _, meta4 = await fetcher.async_fetch(
            hass, "weather.home", "sensor.cloud_pct", fallback_temp=2.0, now_ts=2800.0
        )
        assert len(hass.services.calls) == 3  # tried daily, hourly, twice_daily
        assert meta4["status"] == "ok_daily"
        assert meta4["forecast_cached"] is True
        assert meta4["forecast_age_s"] == 900.0
        assert "weather API timeout" in (meta4["last_error"] or "")
        assert len(steps4) == 1

        # 10s later (inside 60s failure backoff): no service calls, still serves stale grace cache
        hass.services.calls.clear()
        steps4b, _, _, meta4b = await fetcher.async_fetch(
            hass, "weather.home", "sensor.cloud_pct", fallback_temp=2.0, now_ts=2810.0
        )
        assert hass.services.calls == []
        assert meta4b["forecast_cached"] is True
        assert len(steps4b) == 1

        # 5. After reprobe_hourly_s (1h since full probe at t=1000): re-probes hourly and upgrades
        hass.services.calls.clear()
        mode["raise_err"] = False
        mode["hourly_ok"] = True
        steps5, _, _, meta5 = await fetcher.async_fetch(
            hass, "weather.home", "sensor.cloud_pct", fallback_temp=2.0, now_ts=4650.0
        )
        assert [c[2]["type"] for c in hass.services.calls] == ["hourly"]
        assert meta5["status"] == "ok_hourly"
        assert meta5["forecast_cached"] is False
        assert steps5[0].outdoor_temp == 6.5
        assert steps5[0].cloud_coverage_pct == 15.0

        # 6. Changing weather_entity invalidates cache immediately
        hass.services.calls.clear()
        steps6, _, _, meta6 = await fetcher.async_fetch(
            hass, "weather.backup", None, fallback_temp=2.0, now_ts=4660.0
        )
        assert len(hass.services.calls) == 1
        assert hass.services.calls[0][2]["entity_id"] == "weather.backup"
        assert meta6["forecast_cached"] is False
        assert len(steps6) == 1

    asyncio.run(_run())


def test_zone_auto_hydraulic_weight_and_preserve_calibrated_params():
    async def _run():
        _install_ha_mocks({})
        cs_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")

        # 1. New zone without hydraulic_weight auto-estimates area / 10
        created = cs_mod.zone_payload_from_input(
            "office",
            {
                "name": "Office",
                "temp_entity": "sensor.t_off",
                "valve_entities": ["switch.v_off"],
                "floor_area_m2": 18.0,
                "floor_type": "hardwood",
                "thermal_hydraulic": {
                    "normally_closed": True,
                    "covered_floor_pct": 0.0,
                    "envelope_exposure": "normal",
                },
                "schedule_cooling_pv": {},
            },
        )
        assert created["hydraulic_weight"] == 1.8

        # 2. Simulate calibrated parameters, then edit name/temp without changing geometry -> preserved!
        created["c_slab_mj_k"] = 11.11
        created["c_air_mj_k"] = 3.33
        created["g_sa_wk"] = 222.2
        created["u_out_wk"] = 9.87
        created["base_gain_w"] = 77.5
        created["fallback_solar_area_m2"] = 0.85

        edited_same_geom = cs_mod.zone_payload_from_input(
            "office",
            {
                "name": "Study",
                "temp_entity": "sensor.t_study",
                "valve_entities": ["switch.v_off"],
                "floor_area_m2": 18.0,
                "floor_type": "hardwood",
                "thermal_hydraulic": {
                    "hydraulic_weight": 2.4,
                    "normally_closed": True,
                    "covered_floor_pct": 0.0,
                    "envelope_exposure": "normal",
                },
                "schedule_cooling_pv": {},
            },
            existing=created,
        )
        assert edited_same_geom["name"] == "Study"
        assert edited_same_geom["hydraulic_weight"] == 2.4
        assert edited_same_geom["c_slab_mj_k"] == 11.11
        assert edited_same_geom["u_out_wk"] == 9.87
        assert edited_same_geom["base_gain_w"] == 77.5
        assert edited_same_geom["fallback_solar_area_m2"] == 0.85

        # 3. Changing floor_area_m2 recomputes c_slab/u_out while keeping base_gain/fallback_solar
        edited_new_area = cs_mod.zone_payload_from_input(
            "office",
            {
                "name": "Study",
                "temp_entity": "sensor.t_study",
                "valve_entities": ["switch.v_off"],
                "floor_area_m2": 30.0,
                "floor_type": "hardwood",
                "thermal_hydraulic": {
                    "hydraulic_weight": 2.4,
                    "normally_closed": True,
                    "covered_floor_pct": 0.0,
                    "envelope_exposure": "normal",
                },
                "schedule_cooling_pv": {},
            },
            existing=edited_same_geom,
        )
        assert edited_new_area["c_slab_mj_k"] == 12.6
        assert edited_new_area["u_out_wk"] != 9.87
        assert edited_new_area["base_gain_w"] == 77.5
        assert edited_new_area["fallback_solar_area_m2"] == 0.85

    asyncio.run(_run())


def test_recorder_loader_and_calibration_wizard_and_services():
    from datetime import datetime, timedelta, timezone

    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.hp_out": ("0.0", {"unit_of_measurement": "kW"}),
        "sensor.t_out": ("3.0", {}),
        "sensor.t_liv": ("21.0", {}),
        "switch.v_liv": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        # Enhance HA mocks with Recorder, data, config_entries, and service registration
        ha_exc = types.ModuleType("homeassistant.exceptions")
        ha_exc.HomeAssistantError = RuntimeError
        sys.modules["homeassistant.exceptions"] = ha_exc

        ha_rec = types.ModuleType("homeassistant.components.recorder")
        ha_rec_hist = types.ModuleType("homeassistant.components.recorder.history")
        ha_rec_stats = types.ModuleType("homeassistant.components.recorder.statistics")

        now_utc = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        start_utc = now_utc - timedelta(days=3)

        def _make_state(eid, st, ts, attrs=None):
            return types.SimpleNamespace(
                entity_id=eid, state=str(st), last_updated=ts, last_changed=ts, attributes=attrs or {}
            )

        hist_map = {
            "sensor.t_out": [_make_state("sensor.t_out", 2.0, start_utc)],
            "sensor.t_liv": [
                _make_state("sensor.t_liv", 21.0, start_utc),
                _make_state("sensor.t_liv", 21.5, start_utc + timedelta(hours=12)),
            ],
            "switch.v_liv": [
                _make_state("switch.v_liv", "off", start_utc),
                _make_state("switch.v_liv", "on", start_utc + timedelta(hours=1)),
                _make_state("switch.v_liv", "off", start_utc + timedelta(hours=4)),
            ],
            "binary_sensor.comp": [
                _make_state("binary_sensor.comp", "off", start_utc),
                _make_state("binary_sensor.comp", "on", start_utc + timedelta(hours=1)),
                _make_state("binary_sensor.comp", "off", start_utc + timedelta(hours=6)),
            ],
            "sensor.hp_status": [
                _make_state("sensor.hp_status", "heating", start_utc),
                _make_state("sensor.hp_status", "hot_water", start_utc + timedelta(hours=3)),
                _make_state("sensor.hp_status", "cooling", start_utc + timedelta(hours=5)),
                _make_state("sensor.hp_status", "heating", start_utc + timedelta(hours=6)),
            ],
            "sensor.hp_out": [
                _make_state("sensor.hp_out", 8.5, start_utc, {"unit_of_measurement": "kW"}),
            ],
            "climate.hall": [
                _make_state("climate.hall", "heat", start_utc, {"hvac_action": "heating"}),
                _make_state("climate.hall", "heat", start_utc + timedelta(hours=2), {"hvac_action": "idle"}),
            ],
        }

        class _FakeRec:
            async def async_add_executor_job(self, fn, *args):
                return fn(*args)

        ha_rec.get_instance = lambda hass: _FakeRec()
        ha_rec_hist.get_significant_states = lambda hass, s, e, entity_ids=None, **kw: {
            eid: hist_map.get(eid, []) for eid in (entity_ids or [])
        }
        ha_rec_stats.statistics_during_period = lambda *a, **kw: {}

        sys.modules["homeassistant.components.recorder"] = ha_rec
        sys.modules["homeassistant.components.recorder.history"] = ha_rec_hist
        sys.modules["homeassistant.components.recorder.statistics"] = ha_rec_stats

        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
        eng_cal = importlib.import_module("custom_components.hydronic_mpc.engine.calibration")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")
        init_mod = importlib.import_module("custom_components.hydronic_mpc.__init__")

        hass = HomeAssistant(states_map)
        hass.data = {}
        hass.async_add_executor_job = lambda fn, *args: asyncio.sleep(0, result=fn(*args))
        reg_handlers = {}
        hass.services.async_register = lambda dom, srv, fn, **kw: reg_handlers.__setitem__(
            (dom, srv), fn
        )
        hass.services.async_remove = lambda dom, srv: reg_handlers.pop((dom, srv), None)

        entry_data = {
            "hub_name": "Test Hub",
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "hp_heat_output_entity": "sensor.hp_out",
            "outdoor_temp_entity": "sensor.t_out",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.v_liv"],
                    "normally_closed": True,
                    "hydraulic_weight": 5.0,
                    "floor_area_m2": 50.0,
                    "floor_type": "hardwood",
                    "u_out_wk": 20.0,
                }
            ],
            "uncontrolled_zones": [
                {
                    "id": "hall",
                    "name": "Hall",
                    "state_entities": ["climate.hall"],
                    "hydraulic_weight": 2.0,
                }
            ],
            "couplings": [],
        }
        entry = ConfigEntry("cal_entry_1", entry_data, options={})
        updated_entries = []
        hass.config_entries = types.SimpleNamespace(
            async_entries=lambda dom: [entry],
            async_update_entry=lambda e, options=None: (
                setattr(e, "options", options),
                updated_entries.append(options),
            ),
        )

        # 1. Verify Recorder loader handles kW->W, DHW=0W, cooling exclusion, uncontrolled climate
        sys_cfg = cal_mod.build_system_config_from_dict(hass, entry_data, entry_data)
        ds = await cal_mod.async_load_calibration_dataset(
            hass, sys_cfg, entry_data, days=3, now_utc=now_utc
        )
        # Heating at +1h (index 12): 8.5 kW -> 8500 W
        assert ds.hp_heat_w[12] == 8500.0
        # DHW at +3.5h (index 42): strictly 0 W
        assert ds.hp_heat_w[42] == 0.0
        # Cooling at +5.25h (index 63): excluded
        assert ds.valid_step[63] is False
        assert ds.cooling_excluded_steps >= 12
        # Uncontrolled climate heating at +1h -> True, idle at +2.5h -> False
        assert ds.uncontrolled_open[12][0] is True
        assert ds.uncontrolled_open[30][0] is False

        # 2. OptionsFlow Auto-Calibrate wizard + guarded apply + 1-click revert
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.observer.u_out_scale["living"] = 1.35
        entry.runtime_data = coord

        fake_result = eng_cal.CalibrationResult(
            success=True,
            improved=True,
            diagnostics=eng_cal.CalibrationDiagnostics(
                total_hours=240.0,
                usable_hours=235.0,
                heating_hours=40.0,
                cooling_excluded_hours=0.0,
                t_out_min_c=0.0,
                t_out_max_c=10.0,
                t_out_span_c=10.0,
            ),
            baseline_metrics=eng_cal.ValidationMetrics(0.45, 0.55, 1.20),
            calibrated_metrics=eng_cal.ValidationMetrics(0.18, 0.22, 0.42),
            fitted_zones=[
                models_mod.ZoneConfig(
                    id="living",
                    name="Living",
                    temp_entity="sensor.t_liv",
                    valve_entities=["switch.v_liv"],
                    hydraulic_weight=6.2,
                    u_out_wk=26.5,
                    base_gain_w=85.0,
                    fallback_solar_area_m2=1.1,
                )
            ],
            fitted_uncontrolled_zones=[
                models_mod.UncontrolledZoneConfig(
                    id="hall", name="Hall", state_entities=["climate.hall"], hydraulic_weight=2.4
                )
            ],
            fitted_couplings=[],
            fitted_solar_mults={"living": 1.0},
            param_diffs={
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "hydraulic_weight": [5.0, 6.2],
                        "u_out_wk": [27.0, 26.5],
                        "base_gain_w": [30.0, 85.0],
                        "fallback_solar_area_m2": [0.0, 1.1],
                    }
                ],
                "couplings": [],
            },
            iterations_run=50,
            elapsed_s=1.2,
        )

        orig_run = cf_mod.async_run_calibration
        cf_mod.async_run_calibration = AsyncMock(return_value=fake_result)
        try:
            flow = cf_mod.HydronicMPCOptionsFlow()
            flow.hass = hass
            flow.config_entry = entry
            flow.async_show_form = lambda **kw: {"type": "form", **kw}
            flow.async_show_menu = lambda **kw: {"type": "menu", **kw}
            flow.async_create_entry = lambda title="", data=None: {"type": "create_entry", "data": data}

            # No backup yet -> calibrate_model goes directly to calibrate_run form
            r_start = await flow.async_step_calibrate_model()
            assert r_start["step_id"] == "calibrate_run"

            r_rev = await flow.async_step_calibrate_run({"days": 10, "fit_hydraulic_weights": True})
            assert r_rev["step_id"] == "calibrate_review"
            assert "0.450" in r_rev["description_placeholders"]["summary"]

            r_done = await flow.async_step_calibrate_review({"apply_changes": True})
            assert r_done["type"] == "create_entry"
            entry.options = r_done["data"]
            assert entry.options["zones"][0]["u_out_wk"] == 26.5
            assert entry.options["zones"][0]["hydraulic_weight"] == 6.2
            assert entry.options["zones"][0]["fallback_solar_area_m2"] == 1.1
            assert entry.options["uncontrolled_zones"][0]["hydraulic_weight"] == 2.4
            assert coord.observer.u_out_scale["living"] == 1.0
            assert coord.calibration_backup is not None

            # Backup now exists -> calibrate_model shows menu with revert; test revert!
            flow2 = cf_mod.HydronicMPCOptionsFlow()
            flow2.hass = hass
            flow2.config_entry = entry
            flow2.async_show_form = lambda **kw: {"type": "form", **kw}
            flow2.async_show_menu = lambda **kw: {"type": "menu", **kw}
            flow2.async_create_entry = lambda title="", data=None: {"type": "create_entry", "data": data}
            r_menu = await flow2.async_step_calibrate_model()
            assert r_menu["type"] == "menu"
            assert "calibrate_revert" in r_menu["menu_options"]

            r_reverted = await flow2.async_step_calibrate_revert({"confirm_revert": True})
            entry.options = r_reverted["data"]
            assert entry.options["zones"][0]["u_out_wk"] == 20.0
            assert entry.options["zones"][0]["hydraulic_weight"] == 5.0
            assert coord.observer.u_out_scale["living"] == 1.35
            assert coord.calibration_backup is None
        finally:
            cf_mod.async_run_calibration = orig_run

        # 3. Services: dry-run, guarded refusal on non-improvement, forced apply, revert
        init_mod._async_register_services(hass)
        assert ("hydronic_mpc", "calibrate_model") in reg_handlers
        assert ("hydronic_mpc", "revert_calibration") in reg_handlers

        non_improved = eng_cal.CalibrationResult(
            success=True,
            improved=False,
            diagnostics=fake_result.diagnostics,
            baseline_metrics=eng_cal.ValidationMetrics(0.20, 0.25, 0.40),
            calibrated_metrics=eng_cal.ValidationMetrics(0.22, 0.26, 0.45),
            fitted_zones=fake_result.fitted_zones,
            fitted_uncontrolled_zones=fake_result.fitted_uncontrolled_zones,
            fitted_couplings=[],
            fitted_solar_mults={"living": 1.0},
            param_diffs=fake_result.param_diffs,
        )
        orig_init_run = init_mod.async_run_calibration
        init_mod.async_run_calibration = AsyncMock(return_value=non_improved)
        try:
            call_dry = types.SimpleNamespace(data={"days": 7, "apply": False})
            dry_resp = await reg_handlers[("hydronic_mpc", "calibrate_model")](call_dry)
            assert dry_resp["applied"] is False
            assert dry_resp["improved"] is False

            # apply=True without force=True must refuse!
            call_guarded = types.SimpleNamespace(data={"days": 7, "apply": True, "force": False})
            try:
                await reg_handlers[("hydronic_mpc", "calibrate_model")](call_guarded)
                raise AssertionError("Expected guarded refusal when improved=False and force=False")
            except (cal_mod.HomeAssistantError, RuntimeError) as exc:
                assert "force=true" in str(exc)

            # apply=True with force=True succeeds
            call_force = types.SimpleNamespace(data={"days": 7, "apply": True, "force": True})
            force_resp = await reg_handlers[("hydronic_mpc", "calibrate_model")](call_force)
            assert force_resp["applied"] is True
            assert entry.options["zones"][0]["u_out_wk"] == 26.5

            # revert_calibration service restores backup
            rev_resp = await reg_handlers[("hydronic_mpc", "revert_calibration")](
                types.SimpleNamespace(data={})
            )
            assert rev_resp["reverted"] is True
            assert entry.options["zones"][0]["u_out_wk"] == 20.0
        finally:
            init_mod.async_run_calibration = orig_init_run

    asyncio.run(_run())


def test_calibration_stats_fallback_kw_frozen_observer_and_merge_revert():
    from datetime import datetime, timedelta, timezone

    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.hp_out": ("0.0", {}),
        "sensor.t_out": ("3.0", {}),
        "sensor.t_liv": ("21.0", {}),
        "sensor.t_bed": ("unavailable", {}),
        "switch.v_liv": ("off", {}),
        "switch.v_bed": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        ha_exc = types.ModuleType("homeassistant.exceptions")
        ha_exc.HomeAssistantError = RuntimeError
        sys.modules["homeassistant.exceptions"] = ha_exc

        ha_rec = types.ModuleType("homeassistant.components.recorder")
        ha_rec_hist = types.ModuleType("homeassistant.components.recorder.history")
        ha_rec_stats = types.ModuleType("homeassistant.components.recorder.statistics")

        now_utc = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        start_utc = now_utc - timedelta(days=14)
        purge_cutoff = now_utc - timedelta(days=10)

        def _make_state(eid, st, ts, attrs=None):
            return types.SimpleNamespace(
                entity_id=eid, state=str(st), last_updated=ts, last_changed=ts, attributes=attrs or {}
            )

        # Simulate purge_keep_days=10: hundreds of raw states in recent 10 days, None in first 4 days!
        recent_out = [
            _make_state("sensor.t_out", 4.0, purge_cutoff + timedelta(hours=h))
            for h in range(60)
        ]
        recent_hp_out = [
            _make_state("sensor.hp_out", 8.2, purge_cutoff + timedelta(hours=h))
            for h in range(60)
        ]
        hist_map = {
            "sensor.t_out": recent_out,
            "sensor.hp_out": recent_hp_out,
            "binary_sensor.comp": [_make_state("binary_sensor.comp", "on", start_utc)],
            "sensor.hp_status": [_make_state("sensor.hp_status", "heating", start_utc)],
            "sensor.t_liv": [_make_state("sensor.t_liv", 21.0, start_utc)],
            "switch.v_liv": [_make_state("switch.v_liv", "on", start_utc)],
        }
        # Hourly statistics cover the older 4 days; rows omit unit_of_measurement (like real HA stats)
        stats_calls = []

        def _fake_stats(hass, s, e, eids, period, units, types_arg):
            stats_calls.append(set(eids))
            out = {}
            if "sensor.t_out" in eids:
                out["sensor.t_out"] = [
                    {"start": start_utc + timedelta(hours=h), "mean": 1.5}
                    for h in range(24 * 4 + 2)
                ]
            if "sensor.hp_out" in eids:
                out["sensor.hp_out"] = [
                    {"start": start_utc + timedelta(hours=h), "mean": 7.5}
                    for h in range(24 * 4 + 2)
                ]
            return out

        class _FakeRec:
            async def async_add_executor_job(self, fn, *args):
                return fn(*args)

        ha_rec.get_instance = lambda hass: _FakeRec()
        ha_rec_hist.get_significant_states = lambda hass, s, e, entity_ids=None, **kw: {
            eid: hist_map.get(eid, []) for eid in (entity_ids or [])
        }
        ha_rec_stats.statistics_during_period = _fake_stats

        sys.modules["homeassistant.components.recorder"] = ha_rec
        sys.modules["homeassistant.components.recorder.history"] = ha_rec_hist
        sys.modules["homeassistant.components.recorder.statistics"] = ha_rec_stats

        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
        eng_cal = importlib.import_module("custom_components.hydronic_mpc.engine.calibration")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")

        hass = HomeAssistant(states_map)
        entry_data = {
            "hub_name": "Test Hub",
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "hp_heat_output_entity": "sensor.hp_out",
            "outdoor_temp_entity": "sensor.t_out",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.v_liv"],
                    "hydraulic_weight": 5.0,
                    "u_out_wk": 20.0,
                },
                {
                    "id": "bedroom",
                    "name": "Bedroom",
                    "temp_entity": "sensor.t_bed",
                    "valve_entities": ["switch.v_bed"],
                    "hydraulic_weight": 2.0,
                    "u_out_wk": 12.0,
                },
            ],
            "uncontrolled_zones": [],
            "couplings": [],
        }
        entry = ConfigEntry("cal_entry_2", entry_data, options={})
        hass.config_entries = types.SimpleNamespace(
            async_entries=lambda dom: [entry],
            async_update_entry=lambda e, options=None: setattr(e, "options", options),
        )

        # 1. Verify statistics fallback triggered despite 60 raw points, and 7.5 kW -> 7500 W
        sys_cfg = cal_mod.build_system_config_from_dict(hass, entry_data, entry_data)
        ds = await cal_mod.async_load_calibration_dataset(
            hass, sys_cfg, entry_data, days=14, now_utc=now_utc
        )
        assert stats_calls and {"sensor.t_out", "sensor.hp_out"}.issubset(stats_calls[0])
        assert ds.valid_step[12] is True
        assert ds.t_out[12] == 1.5
        assert ds.hp_heat_w[12] == 7500.0

        # 2. Frozen zone preserves its online u_out_scale & solar_mult when applying calibration
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.observer.u_out_scale["living"] = 1.30
        coord.observer.u_out_scale["bedroom"] = 1.42
        coord.observer.solar_mult["bedroom"] = 0.78

        diag = eng_cal.CalibrationDiagnostics(
            total_hours=336.0,
            usable_hours=336.0,
            heating_hours=80.0,
            cooling_excluded_hours=0.0,
            t_out_min_c=0.0,
            t_out_max_c=10.0,
            t_out_span_c=10.0,
            zone_stats=[
                eng_cal.ZoneDataStats("living", "Living", 1.0, 0.5, 10, False),
                eng_cal.ZoneDataStats("bedroom", "Bedroom", 0.05, 0.0, 0, True),
            ],
        )
        res = eng_cal.CalibrationResult(
            success=True,
            improved=True,
            diagnostics=diag,
            baseline_metrics=eng_cal.ValidationMetrics(0.4, 0.5, 1.0),
            calibrated_metrics=eng_cal.ValidationMetrics(0.2, 0.25, 0.4),
            fitted_zones=[
                models_mod.ZoneConfig(
                    id="living",
                    name="Living",
                    temp_entity="sensor.t_liv",
                    valve_entities=["switch.v_liv"],
                    hydraulic_weight=6.0,
                    u_out_wk=25.0,
                ),
                models_mod.ZoneConfig(
                    id="bedroom",
                    name="Bedroom",
                    temp_entity="sensor.t_bed",
                    valve_entities=["switch.v_bed"],
                    hydraulic_weight=2.0,
                    u_out_wk=12.0,
                ),
            ],
            fitted_uncontrolled_zones=[],
            fitted_couplings=[],
            fitted_solar_mults={"living": 1.15, "bedroom": 1.0},
            param_diffs={"zones": [], "couplings": []},
        )
        await cal_mod.async_apply_calibration(hass, entry, coord, res, update_entry=True)
        assert coord.observer.u_out_scale["living"] == 1.0
        assert coord.observer.solar_mult["living"] == 1.15
        assert coord.observer.u_out_scale["bedroom"] == 1.42
        assert coord.observer.solar_mult["bedroom"] == 0.78

        # 3. Adding a new zone after calibration, then reverting, preserves the new zone via ID merge
        entry.options["zones"].append(
            {
                "id": "office",
                "name": "Office",
                "temp_entity": "sensor.t_off",
                "valve_entities": ["switch.v_off"],
                "hydraulic_weight": 1.5,
                "u_out_wk": 9.0,
            }
        )
        await cal_mod.async_revert_calibration(hass, entry, coord, update_entry=True)
        z_ids = [z["id"] for z in entry.options["zones"]]
        assert z_ids == ["living", "bedroom", "office"]
        assert entry.options["zones"][0]["u_out_wk"] == 20.0
        assert entry.options["zones"][0]["hydraulic_weight"] == 5.0
        assert entry.options["zones"][2]["u_out_wk"] == 9.0
        assert coord.observer.u_out_scale["living"] == 1.30

    asyncio.run(_run())


def test_calibration_excludes_high_watt_step_gain_cooldown_and_renders_full_summary():
    from datetime import datetime, timedelta, timezone

    now_utc = datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc)
    start_utc = now_utc - timedelta(days=4)

    class _FakeState:
        def __init__(self, state, dt, attrs=None):
            self.state = str(state)
            self.last_changed = dt
            self.last_updated = dt
            self.attributes = attrs or {}

    def _hist_fn(hass, start_dt, end_dt, entity_ids=None, **kwargs):
        # Fireplace ON from hour 10 to hour 12 (2h); oven ON at hour 30..31 (800W, below 1500W)
        return {
            "sensor.t_out": [_FakeState("2.0", start_dt)],
            "sensor.t_liv": [_FakeState("21.5", start_dt)],
            "switch.v_liv": [_FakeState("on", start_dt)],
            "binary_sensor.comp": [_FakeState("on", start_dt)],
            "sensor.hp_status": [_FakeState("heating", start_dt)],
            "binary_sensor.fireplace": [
                _FakeState("off", start_dt),
                _FakeState("on", start_utc + timedelta(hours=10)),
                _FakeState("off", start_utc + timedelta(hours=12)),
            ],
            "sensor.oven": [
                _FakeState("off", start_dt),
                _FakeState("on", start_utc + timedelta(hours=30)),
                _FakeState("off", start_utc + timedelta(hours=31)),
            ],
        }

    async def _run():
        HomeAssistant, _ = _install_ha_mocks({})
        rec_mod = types.ModuleType("homeassistant.components.recorder")
        rec_hist = types.ModuleType("homeassistant.components.recorder.history")
        rec_stats = types.ModuleType("homeassistant.components.recorder.statistics")

        class _FakeRec:
            async def async_add_executor_job(self, fn, *args):
                return fn(*args)

        rec_mod.get_instance = lambda hass: _FakeRec()
        rec_hist.get_significant_states = _hist_fn
        rec_stats.statistics_during_period = lambda *a, **kw: {}
        sys.modules["homeassistant.components.recorder"] = rec_mod
        sys.modules["homeassistant.components.recorder.history"] = rec_hist
        sys.modules["homeassistant.components.recorder.statistics"] = rec_stats

        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
        eng_cal = importlib.import_module("custom_components.hydronic_mpc.engine.calibration")
        schemas_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")

        hass = HomeAssistant({})
        entry_data = {
            "hub_name": "Test Hub",
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "outdoor_temp_entity": "sensor.t_out",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.v_liv"],
                    "hydraulic_weight": 5.0,
                    "u_out_wk": 20.0,
                },
            ],
            "gains": [
                {
                    "id": "fp",
                    "name": "Fireplace",
                    "zone_id": "living",
                    "entity_id": "binary_sensor.fireplace",
                    "gain_type": "state_step",
                    "fixed_watts": 2400.0,
                    "efficiency": 1.0,
                    "active_states": ["on"],
                },
                {
                    "id": "oven",
                    "name": "Oven",
                    "zone_id": "living",
                    "entity_id": "sensor.oven",
                    "gain_type": "state_step",
                    "fixed_watts": 800.0,
                    "efficiency": 1.0,
                    "active_states": ["on"],
                },
            ],
        }
        sys_cfg = cal_mod.build_system_config_from_dict(hass, entry_data, entry_data)

        # 1. Default exclude_high_watt_gains=True masks fireplace (10h..12h) + 6h cooldown (..18h)
        # in loss_mask while keeping valid_step continuous and tracking air only during active burn
        ds_masked = await cal_mod.async_load_calibration_dataset(
            hass,
            sys_cfg,
            entry_data,
            days=4,
            now_utc=now_utc,
            exclude_high_watt_gains=True,
            high_watt_gain_cooldown_hours=6.0,
        )
        assert ds_masked.gain_excluded_names == ["Fireplace"]
        assert ds_masked.gain_excluded_steps == 8 * 12  # 2h active + 6h cooldown
        assert ds_masked.valid_step[10 * 12] is True  # rollout stays continuous!
        assert ds_masked.zone_loss_mask is not None
        assert ds_masked.zone_loss_mask[10 * 12][0] is False  # active start excluded from loss
        assert ds_masked.zone_loss_mask[17 * 12][0] is False  # inside 6h cooldown excluded from loss
        assert ds_masked.zone_loss_mask[18 * 12][0] is True   # after 6h cooldown scored again
        assert ds_masked.zone_loss_mask[30 * 12][0] is True   # 800W oven is NOT excluded
        assert ds_masked.air_track_zones is not None
        assert ds_masked.air_track_zones[10 * 12][0] is True   # active burn tracks air
        assert ds_masked.air_track_zones[13 * 12][0] is False  # cooldown is pure open-loop

        # 2. Disabling exclude_high_watt_gains keeps all steps unmasked
        ds_unmasked = await cal_mod.async_load_calibration_dataset(
            hass, sys_cfg, entry_data, days=4, now_utc=now_utc, exclude_high_watt_gains=False
        )
        assert ds_unmasked.gain_excluded_steps == 0
        assert ds_unmasked.loss_mask is None
        assert ds_unmasked.air_track_zones is None

        # 3. Options schema includes exclude_high_watt_gains when has_high_watt_gains=True
        s_with = schemas_mod.calibration_settings_schema(
            has_couplings=False, has_pass_through=False, has_high_watt_gains=True
        )
        s_without = schemas_mod.calibration_settings_schema(
            has_couplings=False, has_pass_through=False, has_high_watt_gains=False
        )
        s_with_keys = getattr(s_with, "schema", s_with)
        s_without_keys = getattr(s_without, "schema", s_without)
        assert any(getattr(k, "schema", k) == "exclude_high_watt_gains" for k in s_with_keys)
        assert not any(getattr(k, "schema", k) == "exclude_high_watt_gains" for k in s_without_keys)

        # 4. Summary markdown renders thermal mass, pass-through links, and uncontrolled zones
        res = eng_cal.CalibrationResult(
            success=True,
            improved=True,
            diagnostics=eng_cal.CalibrationDiagnostics(
                total_hours=96.0,
                usable_hours=88.0,
                heating_hours=20.0,
                cooling_excluded_hours=0.0,
                t_out_min_c=0.0,
                t_out_max_c=6.0,
                t_out_span_c=6.0,
            ),
            param_diffs={
                "zones": [
                    {
                        "id": "bedroom",
                        "name": "Bedroom",
                        "hydraulic_weight": [2.0, 1.8],
                        "u_out_wk": [13.0, 12.2],
                        "base_gain_w": [30.0, 18.0],
                        "c_slab_mj_k": [5.0, 5.4],
                        "c_air_mj_k": [1.0, 1.1],
                        "g_sa_wk": [120.0, 128.0],
                        "pass_through_links": [{"source": "__aoz__", "before": 0.3, "after": 0.42}],
                    }
                ],
                "uncontrolled_zones": [
                    {"id": "bath", "name": "Bathroom", "hydraulic_weight": [1.5, 1.7]}
                ],
                "couplings": [],
            },
        )
        md = cal_mod.format_calibration_summary_markdown(res)
        assert "| Zone | w | U_out (W/K) | Base (W) | Solar |" in md
        assert "**Thermal Mass:**" in md
        assert "| **Bedroom** | 5.0 → 5.4 | 1.0 → 1.1 | 120.0 → 128.0 |" in md
        assert "**Pass-Through Links:**" in md
        assert "| **Bedroom** | `__aoz__` | 0.3 → 0.42 |" in md
        assert "**Uncontrolled Zones:**" in md

    asyncio.run(_run())


def test_adaptation_diagnostic_sensors_and_reset_service():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("21.2", {}),
        "sensor.t_bed": ("20.1", {}),
        "switch.v_liv": ("off", {}),
        "switch.v_bed": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        ha_exc = types.ModuleType("homeassistant.exceptions")
        ha_exc.HomeAssistantError = RuntimeError
        sys.modules["homeassistant.exceptions"] = ha_exc

        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        init_mod = importlib.import_module("custom_components.hydronic_mpc.__init__")
        obs_mod = importlib.import_module("custom_components.hydronic_mpc.engine.observer")

        hass = HomeAssistant(states_map)
        hass.data = {}
        reg_handlers = {}
        hass.services.async_register = lambda dom, srv, fn, **kw: reg_handlers.__setitem__(
            (dom, srv), fn
        )
        hass.services.async_remove = lambda dom, srv: reg_handlers.pop((dom, srv), None)

        entry_data = {
            "hub_name": "Hydronic Coupled MPC",
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "outdoor_temp_entity": "sensor.t_out",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.v_liv"],
                    "u_out_wk": 20.0,
                },
                {
                    "id": "bedroom",
                    "name": "Bedroom",
                    "temp_entity": "sensor.t_bed",
                    "valve_entities": ["switch.v_bed"],
                    "u_out_wk": 12.0,
                },
            ],
        }
        entry = ConfigEntry("entry_adapt", entry_data)
        hass.config_entries = types.SimpleNamespace(
            async_entries=lambda dom: [entry],
            async_update_entry=lambda *a, **kw: None,
        )

        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        entry.runtime_data = coord
        coord.observer.u_out_scale["living"] = 1.25
        coord.observer.solar_mult["living"] = 0.85
        coord.observer.u_out_scale["bedroom"] = 1.15
        coord.observer.solar_mult["bedroom"] = 0.90
        coord.observer.d_bias_base["living"] = -42.5
        coord.observer.u_out_adapt_status["living"] = "deadband"
        coord.observer.solar_adapt_status["living"] = "cloudy_sky"

        save_calls = 0
        refresh_calls = 0

        async def _fake_save():
            nonlocal save_calls
            save_calls += 1

        async def _fake_refresh():
            nonlocal refresh_calls
            refresh_calls += 1

        coord.async_save_storage = _fake_save
        coord.async_request_refresh = _fake_refresh
        coord.data = await coord._async_update_data()

        z_liv = coord.system_config.zones[0]
        s_u = sensor_mod.ZoneDiagnosticSensor(coord, entry, z_liv, "u_out_scale")
        s_s = sensor_mod.ZoneDiagnosticSensor(coord, entry, z_liv, "solar_mult")

        assert s_u._attr_entity_category == "diagnostic"
        assert s_s._attr_entity_category == "diagnostic"
        assert s_u._attr_suggested_display_precision == 3
        assert s_s._attr_suggested_display_precision == 3
        assert s_u.native_value == round(coord.observer.u_out_scale["living"], 3)
        assert s_s.native_value == round(coord.observer.solar_mult["living"], 3)

        u_attrs = s_u.extra_state_attributes
        assert u_attrs["base_u_out_wk"] == 20.0
        assert u_attrs["bounds"] == [obs_mod.U_OUT_SCALE_MIN, obs_mod.U_OUT_SCALE_MAX]
        assert "adaptation_status" in u_attrs
        assert "d_bias_baseline_w" in u_attrs

        s_attrs = s_s.extra_state_attributes
        assert s_attrs["bounds"] == [obs_mod.SOLAR_MULT_MIN, obs_mod.SOLAR_MULT_MAX]
        assert "adaptation_status" in s_attrs
        assert "solar_gain_w" in s_attrs

        # Register services and test selective + full reset + error handling + unregister
        init_mod._async_register_services(hass)
        assert ("hydronic_mpc", "reset_online_adaptation") in reg_handlers
        handler = reg_handlers[("hydronic_mpc", "reset_online_adaptation")]

        # 1) Selective reset: only living u_out_scale
        resp_sel = await handler(
            types.SimpleNamespace(
                data={
                    "zone_ids": "living",
                    "reset_u_out_scale": True,
                    "reset_solar_mult": False,
                }
            )
        )
        assert resp_sel["zones"] == ["living"]
        assert coord.observer.u_out_scale["living"] == 1.0
        assert coord.observer.solar_mult["living"] == 0.85
        assert coord.observer.u_out_scale["bedroom"] == 1.15
        assert save_calls == 1
        assert refresh_calls == 1

        # 2) Unknown zone raises HomeAssistantError / RuntimeError
        try:
            await handler(types.SimpleNamespace(data={"zone_ids": ["nonexistent"]}))
            raise AssertionError("Expected error for unknown zone_id")
        except (init_mod.HomeAssistantError, RuntimeError) as exc:
            assert "nonexistent" in str(exc)

        # 3) Full reset across all zones
        resp_all = await handler(types.SimpleNamespace(data={}))
        assert resp_all["zones"] == ["living", "bedroom"]
        assert coord.observer.u_out_scale == {"living": 1.0, "bedroom": 1.0}
        assert coord.observer.solar_mult == {"living": 1.0, "bedroom": 1.0}
        assert save_calls == 2
        assert refresh_calls == 2

        # 4) Unloading last entry removes reset_online_adaptation service
        init_mod._async_unregister_services_if_unused(hass, "entry_adapt")
        assert ("hydronic_mpc", "reset_online_adaptation") not in reg_handlers

    asyncio.run(_run())


def test_req_water_temp_ema_persistence_and_raw_attribute():
    """Coordinator persists req_water_temp_ema and hub sensor exposes raw_required_water_temp_c."""
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("21.8", {}),
        "switch.liv_1": ("on", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_req_ema",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
            },
        )
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        d1 = await coord1._async_update_data()
        assert d1.decision.raw_required_water_temp_c is not None
        assert d1.decision.required_water_temp_c == d1.decision.raw_required_water_temp_c
        assert coord1._req_water_temp_ema == d1.decision.required_water_temp_c

        # Persist EMA state and restore into a new coordinator instance
        coord1._req_water_temp_ema = 25.0
        await coord1.async_save_storage()

        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2._req_water_temp_ema == 25.0

        # Cold shift causes raw > 25.0 while EMA steps smoothly toward raw
        states_map["sensor.t_out"] = ("-8.0", {})
        d2 = await coord2._async_update_data()
        coord2.data = d2
        assert d2.decision.raw_required_water_temp_c is not None
        assert d2.decision.required_water_temp_c is not None
        assert 25.0 < d2.decision.required_water_temp_c < d2.decision.raw_required_water_temp_c

        ent = sensor_mod.HubDiagnosticSensor(coord2, entry, "required_water_temp")
        assert ent.native_value == round(d2.decision.required_water_temp_c, 1)
        assert ent.extra_state_attributes["raw_required_water_temp_c"] == d2.decision.raw_required_water_temp_c

    asyncio.run(_run())


def test_cycle_fatigue_floors_at_elapsed_compressor_age_after_reload():
    """Reloading mid-cycle with stale lower cycle_fatigue_min floors fatigue at compressor_cycle_age_s/60."""
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("22.0", {}),
        "switch.liv_1": ("on", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_fatigue_floor",
            {
                "hub_name": "Hydronic Coupled MPC",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 9.0,
                        "target_heat_c": 22.0,
                    }
                ],
            },
        )
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord1._async_update_data()
        # Simulate stale storage save: _comp_started_ts is 65 min ago, but _cycle_fatigue_min only saved 30 min
        coord1._comp_started_ts -= 3900.0
        coord1._cycle_fatigue_min = 30.0
        await coord1.async_save_storage()

        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        coord2._fatigue_last_ts = None  # reload resets dt_min on first tick or elapsed is tiny
        d_reload = await coord2._async_update_data()
        assert d_reload.telemetry.compressor_cycle_age_s is not None
        assert d_reload.telemetry.compressor_cycle_age_s >= 3890.0
        assert d_reload.telemetry.cycle_fatigue_min is not None
        assert d_reload.telemetry.cycle_fatigue_min >= 65.0

    asyncio.run(_run())


def test_boiler_and_shared_config_flow_validation_and_defaults():
    async def _run():
        _install_ha_mocks({})
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")

        # 1. Boiler: missing both active entity and flow/return pair triggers validation error
        cf_boiler = cf_mod.HydronicMPCConfigFlow()
        cf_boiler.async_show_form = lambda **kw: {"type": "form", **kw}
        cf_boiler.async_create_entry = lambda **kw: {"type": "create_entry", **kw}
        hub_form = await cf_boiler.async_step_user({"heat_source_type": "boiler"})
        assert hub_form["step_id"] == "hub_boiler"
        assert "brine_in_entity" not in hub_form["data_schema"]["optional_hp_sensors"]["schema"]

        err_form = await cf_boiler.async_step_hub_boiler(
            {
                "hub_name": "Gas Boiler",
                "outdoor_temp_entity": "sensor.t_out",
                "always_on_weight": 2.0,
                "nominal_hp_power_w": 18000.0,
                "min_flow_safety": {"min_safe_flow_weight": 0.0, "min_safe_flow_mode": "when_active"},
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        assert err_form["errors"] == {"base": "missing_heating_telemetry"}

        # Providing flow_in + flow_out passes validation and seeds boiler defaults
        zone_form = await cf_boiler.async_step_hub_boiler(
            {
                "hub_name": "Gas Boiler",
                "outdoor_temp_entity": "sensor.t_out",
                "flow_in_entity": "sensor.flow_in",
                "flow_out_entity": "sensor.flow_out",
                "always_on_weight": 2.0,
                "nominal_hp_power_w": 18000.0,
                "min_flow_safety": {"min_safe_flow_weight": 0.0, "min_safe_flow_mode": "when_active"},
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        assert zone_form["step_id"] == "add_zone"
        created_boiler = await cf_boiler.async_step_add_zone(
            {
                "name": "Living",
                "temp_entity": "sensor.t_liv",
                "valve_entities": ["switch.v_liv"],
                "floor_area_m2": 30.0,
                "floor_type": "hardwood",
                "add_another": False,
            }
        )
        assert created_boiler["data"]["heat_source_type"] == "boiler"
        assert created_boiler["data"]["tuning"]["heat_source_type"] == "boiler"
        assert created_boiler["data"]["tuning"]["hp_modulation_type"] == "inverter"
        assert created_boiler["data"]["tuning"]["hp_target_temp_ref"] == "flow"
        assert created_boiler["data"]["tuning"]["min_safe_flow_mode"] == "when_active"
        assert created_boiler["data"]["tuning"]["post_dhw_bonus_enabled"] is False

        # 2. District / Shared: omits hp_status_entity and hp_curve_control
        cf_shared = cf_mod.HydronicMPCConfigFlow()
        cf_shared.async_show_form = lambda **kw: {"type": "form", **kw}
        cf_shared.async_create_entry = lambda **kw: {"type": "create_entry", **kw}
        shared_form = await cf_shared.async_step_user({"heat_source_type": "district_shared"})
        assert shared_form["step_id"] == "hub_shared"
        assert "hp_status_entity" not in shared_form["data_schema"]
        assert "hp_curve_control" not in shared_form["data_schema"]

    asyncio.run(_run())


def test_options_flow_heat_source_switching_and_tailored_tuning():
    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")
        hass = HomeAssistant({})
        entry = ConfigEntry(
            "entry_opt_hs",
            {
                "hub_name": "Test Hub",
                "heat_source_type": "gshp_fixed",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_offset_entity": "number.hp_offset",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.v_liv"],
                    }
                ],
                "tuning": {"heat_source_type": "gshp_fixed", "hp_modulation_type": "fixed_speed"},
            },
        )
        opt = cf_mod.HydronicMPCOptionsFlow()
        opt.config_entry = entry
        opt.hass = hass
        opt.async_show_form = lambda **kw: {"type": "form", **kw}
        opt.async_show_menu = lambda **kw: {"type": "menu", **kw}
        opt.async_create_entry = lambda title="", data=None: {"type": "create_entry", "title": title, "data": data}

        # Tuning schema removes hp_modulation_type
        tuning_form = await opt.async_step_tuning()
        hp_curve_fields = tuning_form["data_schema"]["hp_curve_control"]["schema"]
        assert "hp_modulation_type" not in hp_curve_fields
        assert "cycle_trim" in tuning_form["data_schema"]

        # Switching heat_source_type in hub_settings immediately re-renders hub_settings_shared
        hub_form = await opt.async_step_hub_settings()
        assert hub_form["step_id"] == "hub_settings"
        rerendered = await opt.async_step_hub_settings(
            {
                "heat_source_type": "district_shared",
                "hub_name": "Test Hub",
                "compressor_entity": "binary_sensor.comp",
                "outdoor_temp_entity": "sensor.t_out",
                "optional_hp_sensors": {},
                "weather_overrides": {},
                "hp_curve_control": {},
            }
        )
        assert rerendered["step_id"] == "hub_settings_shared"
        assert "hp_curve_control" not in rerendered["data_schema"]

        # Tuning for district_shared hides hp_curve_control, cycle_trim, post_dhw, cooling_safety
        tuning_shared = await opt.async_step_tuning()
        assert "hp_curve_control" not in tuning_shared["data_schema"]
        assert "cycle_trim" not in tuning_shared["data_schema"]
        assert "post_dhw" not in tuning_shared["data_schema"]
        assert "cooling_safety" not in tuning_shared["data_schema"]

    asyncio.run(_run())


def test_legacy_entry_heat_source_migration_in_coordinator():
    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(
            {
                "binary_sensor.comp": ("off", {}),
                "sensor.hp_status": ("no_request", {}),
                "sensor.t_out": ("5.0", {}),
                "sensor.t_liv": ("21.0", {}),
                "switch.liv_1": ("off", {}),
            }
        )
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(
            {
                "binary_sensor.comp": ("off", {}),
                "sensor.hp_status": ("no_request", {}),
                "sensor.t_out": ("5.0", {}),
                "sensor.t_liv": ("21.0", {}),
                "switch.liv_1": ("off", {}),
            }
        )
        legacy_fixed = ConfigEntry(
            "legacy_fixed",
            {
                "hub_name": "Legacy Fixed",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                    }
                ],
                "tuning": {"hp_modulation_type": "fixed_speed"},
            },
        )
        coord_fixed = coord_mod.HydronicMPCCoordinator(hass, legacy_fixed)
        assert coord_fixed.system_config.tuning.heat_source_type == "gshp_fixed"

        legacy_inv = ConfigEntry(
            "legacy_inv",
            {
                "hub_name": "Legacy Inverter",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": legacy_fixed.data["zones"],
                "tuning": {"hp_modulation_type": "inverter"},
            },
        )
        coord_inv = coord_mod.HydronicMPCCoordinator(hass, legacy_inv)
        assert coord_inv.system_config.tuning.heat_source_type == "gshp_inverter"

    asyncio.run(_run())


def test_calibration_flow_delta_heating_detection():
    async def _run():
        from datetime import datetime, timedelta, timezone

        HomeAssistant, _ = _install_ha_mocks({})
        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")

        t_end = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
        t_start = t_end - timedelta(hours=2)

        class _FakeState:
            def __init__(self, state, dt):
                self.state = str(state)
                self.last_changed = dt
                self.last_updated = dt
                self.attributes = {}

        class _FakeRecorder:
            async def async_add_executor_job(self, fn, *args):
                return fn(*args)

        history_map = {
            "sensor.t_out": [_FakeState("2.0", t_start)],
            "sensor.t_liv": [_FakeState("21.0", t_start)],
            "switch.v_liv": [_FakeState("on", t_start)],
            "sensor.flow_in": [
                _FakeState("34.0", t_start),
                _FakeState("23.0", t_start + timedelta(hours=1)),
            ],
            "sensor.flow_out": [
                _FakeState("30.0", t_start),
                _FakeState("22.5", t_start + timedelta(hours=1)),
            ],
        }

        rec_mod = sys.modules["homeassistant.components.recorder"]
        rec_mod.get_instance = lambda _hass: _FakeRecorder()
        hist_mod = sys.modules["homeassistant.components.recorder.history"]
        hist_mod.get_significant_states = lambda _hass, _s, _e, entity_ids=None, **_kw: {
            eid: history_map.get(eid, []) for eid in (entity_ids or [])
        }

        hass = HomeAssistant({})
        hub_data = {
            "heat_source_type": "district_shared",
            "outdoor_temp_entity": "sensor.t_out",
            "flow_in_entity": "sensor.flow_in",
            "flow_out_entity": "sensor.flow_out",
            "nominal_hp_power_w": 7500.0,
        }
        raw = {
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.v_liv"],
                    "hydraulic_weight": 2.0,
                }
            ],
            "tuning": {"heat_source_type": "district_shared", "nominal_hp_power_w": 7500.0},
        }
        cfg = cal_mod.build_system_config_from_dict(hass, raw, hub_data)
        dataset = await cal_mod.async_load_calibration_dataset(
            hass,
            cfg,
            hub_data,
            days=1,
            now_utc=t_end,
        )
        # First hour has flow_in=34, flow_out=30 (dT=4K >= 1.5K) -> heating active (7500 W)
        # Second hour has flow_in=23 < 25C -> idle (0 W)
        assert max(dataset.hp_heat_w) == 7500.0
        assert min(dataset.hp_heat_w) == 0.0

    asyncio.run(_run())


def test_duty_cycle_coordinator_persistence_reset_and_sensor():
    """Coordinator learns duty cycle during demand, persists it, resets on source change or service, and updates hub sensor."""
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "sensor.hp_heat": ("8000", {"unit_of_measurement": "W"}),
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("20.5", {}),
        "switch.liv_1": ("on", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        init_mod = importlib.import_module("custom_components.hydronic_mpc")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")

        reg_handlers = {}
        hass = HomeAssistant(states_map)
        hass.data = {}
        hass.services.async_register = lambda domain, service, handler, **_kw: reg_handlers.__setitem__(
            (domain, service), handler
        )
        hass.services.async_remove = lambda domain, service: reg_handlers.pop((domain, service), None)

        base_data = {
            "hub_name": "Hydronic Coupled MPC",
            "heat_source_type": "ashp_inverter",
            "nominal_hp_power_w": 10000.0,
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "hp_heat_output_entity": "sensor.hp_heat",
            "outdoor_temp_entity": "sensor.t_out",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.liv_1"],
                    "hydraulic_weight": 9.0,
                    "target_heat_c": 22.0,
                }
            ],
        }
        entry = ConfigEntry("entry_duty", dict(base_data))
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        d1 = await coord1._async_update_data()
        coord1.data = d1
        assert coord1.duty_learner.total_hours > 0.0
        assert d1.duty_cycle_summary["observation_tier"] == "heat_output"

        ent = sensor_mod.HubDiagnosticSensor(coord1, entry, "effective_heating_duty")
        assert ent.native_value == d1.duty_cycle_summary["effective_duty_pct"]
        attrs = ent.extra_state_attributes
        assert attrs["observation_tier"] == "heat_output"
        assert attrs["source_type"] == "ashp_inverter"
        assert "2C" in attrs["bins"]

        # Persist and reload with same heat_source_type -> preserved
        await coord1.async_save_storage()
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert abs(coord2.duty_learner.total_hours - coord1.duty_learner.total_hours) < 1e-4

        # Reload with different heat_source_type -> auto-reset
        entry_changed = ConfigEntry("entry_duty", {**base_data, "heat_source_type": "gshp_fixed"})
        coord3 = coord_mod.HydronicMPCCoordinator(hass, entry_changed)
        await coord3.async_load_storage()
        assert coord3.duty_learner.source_type == "gshp_fixed"
        assert coord3.duty_learner.total_hours == 0.0

        # Service reset_online_adaptation respects reset_duty_cycle flag
        entry.runtime_data = coord1
        hass.config_entries = types.SimpleNamespace(async_entries=lambda _d: [entry])
        async def _noop_refresh():
            return None
        coord1.async_request_refresh = _noop_refresh
        init_mod._async_register_services(hass)
        handler = reg_handlers[("hydronic_mpc", "reset_online_adaptation")]

        resp_keep = await handler(types.SimpleNamespace(data={"reset_duty_cycle": False}))
        assert resp_keep["duty_cycle_reset"] is False
        assert coord1.duty_learner.total_hours > 0.0

        resp_reset = await handler(types.SimpleNamespace(data={"reset_duty_cycle": True}))
        assert resp_reset["duty_cycle_reset"] is True
        assert coord1.duty_learner.total_hours == 0.0

    asyncio.run(_run())


def test_ashp_inverter_telemetry_units_and_profile_schemas():
    states_map = {
        "sensor.flow_lh": ("900", {"unit_of_measurement": "L/h"}),
        "sensor.flow_m3h": ("1.2", {"unit_of_measurement": "m³/h"}),
        "sensor.comp_hz": ("45.0", {"unit_of_measurement": "Hz"}),
        "sensor.comp_hz_zero": ("0", {"unit_of_measurement": "Hz"}),
    }

    async def _run():
        HomeAssistant, _ = _install_ha_mocks(states_map)
        tel_mod = importlib.import_module("custom_components.hydronic_mpc.telemetry")
        cs_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
        hs_mod = importlib.import_module("custom_components.hydronic_mpc.engine.heat_source")

        hass = HomeAssistant(states_map)
        assert abs(tel_mod.read_flow_rate_l_min_opt(hass, "sensor.flow_lh") - 15.0) < 1e-4
        assert abs(tel_mod.read_flow_rate_l_min_opt(hass, "sensor.flow_m3h") - 20.0) < 1e-4
        assert tel_mod.read_active_state_opt(hass, "sensor.comp_hz") is True
        assert tel_mod.read_active_state_opt(hass, "sensor.comp_hz_zero") is False

        ashp_keys = cs_mod.visible_optional_hub_keys(hs_mod.get_heat_source_profile("ashp_inverter"))
        gshp_keys = cs_mod.visible_optional_hub_keys(hs_mod.get_heat_source_profile("gshp_fixed"))
        assert "hp_defrost_entity" in ashp_keys
        assert "hp_modulation_entity" in ashp_keys
        assert "hp_elec_power_entity" in ashp_keys
        assert "hp_flow_rate_entity" in ashp_keys
        assert "brine_in_entity" not in ashp_keys
        assert "hp_defrost_entity" not in gshp_keys
        assert "hp_modulation_entity" not in gshp_keys

    asyncio.run(_run())


def test_coordinator_preserves_cycle_timers_across_defrost():
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "binary_sensor.defrost": ("off", {}),
        "sensor.t_out": ("1.0", {}),
        "sensor.t_liv": ("20.5", {}),
        "switch.liv_1": ("on", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "entry_defrost",
            {
                "hub_name": "Test",
                "heat_source_type": "ashp_inverter",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "hp_defrost_entity": "binary_sensor.defrost",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 3.0,
                    }
                ],
                "tuning": {"heat_source_type": "ashp_inverter"},
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        t0 = 1_700_000_000.0
        h_age_0, c_age_0, _, _ = coord._update_hp_cycle_state(t0, True, "heating", hp_defrost_on=False)
        assert h_age_0 == 0.0 and c_age_0 == 0.0

        # 20 min later: defrost starts -> cycle timers preserved, not reset
        h_age_1, c_age_1, _, _ = coord._update_hp_cycle_state(t0 + 1200.0, True, "defrost", hp_defrost_on=True)
        assert abs(h_age_1 - 1200.0) < 1e-4
        assert abs(c_age_1 - 1200.0) < 1e-4

        # 5 min later: heating resumes -> cycle age continues from t0 (1500s)
        h_age_2, c_age_2, _, _ = coord._update_hp_cycle_state(t0 + 1500.0, True, "heating", hp_defrost_on=False)
        assert abs(h_age_2 - 1500.0) < 1e-4
        assert abs(c_age_2 - 1500.0) < 1e-4

        # Derived comp_on from hp_modulation_entity holds _last_comp_on when sensor goes unavailable
        entry_mod = ConfigEntry(
            "entry_mod_unavail",
            {
                "hub_name": "Test",
                "heat_source_type": "ashp_inverter",
                "hp_status_entity": "sensor.hp_status",
                "hp_modulation_entity": "sensor.hp_mod",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 3.0,
                    }
                ],
                "tuning": {"heat_source_type": "ashp_inverter"},
            },
        )
        from datetime import datetime, timezone
        states_map["sensor.hp_mod"] = ("45", {"unit_of_measurement": "%"})
        coord_mod_inst = coord_mod.HydronicMPCCoordinator(hass, entry_mod)
        snap1 = coord_mod_inst._build_telemetry_snapshot(
            datetime.fromtimestamp(t0, tz=timezone.utc), t0, 1.0, 50.0, "cloudy"
        )
        assert snap1.compressor_on is True
        states_map["sensor.hp_mod"] = ("unavailable", {})
        snap2 = coord_mod_inst._build_telemetry_snapshot(
            datetime.fromtimestamp(t0 + 300.0, tz=timezone.utc), t0 + 300.0, 1.0, 50.0, "cloudy"
        )
        assert snap2.compressor_on is True

    asyncio.run(_run())


def test_radiant_state_step_ema_and_zone_aggregation():
    states_map = {
        "binary_sensor.fireplace": ("off", {}),
        "sensor.pc_power": ("200.0", {}),
    }

    async def _run():
        HomeAssistant, _ = _install_ha_mocks(states_map)
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
        tel_mod = importlib.import_module("custom_components.hydronic_mpc.telemetry")

        hass = HomeAssistant(states_map)
        zones = [
            models_mod.ZoneConfig(
                id="living",
                name="Living",
                temp_entity="sensor.t_liv",
                valve_entities=["switch.v_liv"],
            ),
            models_mod.ZoneConfig(
                id="hall",
                name="Hall",
                temp_entity="sensor.t_hall",
                valve_entities=["switch.v_hall"],
            ),
        ]
        gains = [
            models_mod.GainConfig(
                id="g_fire",
                name="Fireplace",
                zone_id="living",
                entity_id="binary_sensor.fireplace",
                gain_type="state_step",
                fixed_watts=3000.0,
                active_states=["on"],
                secondary_zone_id="hall",
                secondary_fraction=0.2,
                is_radiant=True,
            ),
            models_mod.GainConfig(
                id="g_pc",
                name="PC",
                zone_id="hall",
                entity_id="sensor.pc_power",
                gain_type="power_sensor",
                is_radiant=False,
            ),
        ]
        ema_state = {}
        # Step 1: cold start with fireplace off -> 0 W
        q1, per1 = tel_mod.read_internal_gains_per_source(
            hass, zones, gains, ema_state=ema_state, dt_s=300.0
        )
        assert per1["g_fire"] == 0.0
        assert q1["living"] == 0.0

        # Step 2: fireplace turns on -> 45-min EMA ramps smoothly (not instant 3000 W)
        states_map["binary_sensor.fireplace"] = ("on", {})
        q2, per2 = tel_mod.read_internal_gains_per_source(
            hass, zones, gains, ema_state=ema_state, dt_s=300.0
        )
        assert 200.0 < per2["g_fire"] < 500.0

        # Step 3: fireplace turns off -> ember tail decays gradually instead of dropping to 0
        states_map["binary_sensor.fireplace"] = ("off", {})
        q3, per3 = tel_mod.read_internal_gains_per_source(
            hass, zones, gains, ema_state=ema_state, dt_s=300.0
        )
        assert 150.0 < per3["g_fire"] < per2["g_fire"]

        # Radiant aggregation includes only g_fire with secondary bleed, excluding g_pc
        q_rad = tel_mod.compute_radiant_zone_gains(zones, gains, per3)
        assert abs(q_rad["living"] - per3["g_fire"] * 0.8) < 1e-6
        assert abs(q_rad["hall"] - per3["g_fire"] * 0.2) < 1e-6
        assert q3["hall"] > q_rad["hall"] + 150.0

    asyncio.run(_run())


def test_config_entry_diagnostics_json_serializable_and_redacted():
    states_map = {
        "binary_sensor.comp": ("off", {}),
        "sensor.hp_status": ("no_request", {}),
        "sensor.hp_out": ("0.0", {}),
        "sensor.flow_in": ("22.0", {}),
        "sensor.flow_out": ("22.0", {}),
        "sensor.t_out": ("3.5", {}),
        "weather.home": ("cloudy", {"cloud_coverage": 80}),
        "sensor.t_liv": ("21.2", {}),
        "switch.liv_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        diag_mod = importlib.import_module("custom_components.hydronic_mpc.diagnostics")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            "diag_entry_1",
            {
                "hub_name": "Diag Hub",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "hp_heat_output_entity": "sensor.hp_out",
                "flow_in_entity": "sensor.flow_in",
                "flow_out_entity": "sensor.flow_out",
                "outdoor_temp_entity": "sensor.t_out",
                "weather_entity": "weather.home",
                "latitude": 52.1234,
                "longitude": 21.5678,
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                        "hydraulic_weight": 5.0,
                        "target_heat_c": 21.5,
                    }
                ],
            },
            options={
                "hub": {"latitude": 52.1234, "longitude": 21.5678},
            },
        )

        # Before coordinator is attached
        unready = await diag_mod.async_get_config_entry_diagnostics(hass, entry)
        assert unready["coordinator_ready"] is False
        assert unready["entry"]["data"]["latitude"] == "**REDACTED**"
        assert unready["entry"]["options"]["hub"]["longitude"] == "**REDACTED**"

        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        entry.runtime_data = coord

        # Before first refresh (coordinator.data is None)
        pre_refresh = await diag_mod.async_get_config_entry_diagnostics(hass, entry)
        assert pre_refresh["coordinator_ready"] is True
        assert pre_refresh["latest_snapshot"] is None
        json.dumps(pre_refresh)

        # After first refresh
        await coord.async_config_entry_first_refresh()
        payload = await diag_mod.async_get_config_entry_diagnostics(hass, entry)
        dumped = json.dumps(payload)
        assert len(dumped) > 100
        assert payload["coordinator_ready"] is True
        assert payload["entry"]["data"]["latitude"] == "**REDACTED**"
        assert payload["entry"]["data"]["longitude"] == "**REDACTED**"
        assert payload["entry"]["options"]["hub"]["latitude"] == "**REDACTED**"
        assert payload["runtime_state"]["shadow_mode"] is True
        assert "heat_source_profile" in payload
        assert "observer" in payload
        assert "duty_cycle_learner" in payload
        assert payload["latest_snapshot"] is not None
        assert "living" in payload["latest_snapshot"]["estimates"]
        assert "decision" in payload["latest_snapshot"]

    asyncio.run(_run())


def test_history_start_schema_and_calibration_cutoff_and_zone_selection():
    schemas = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
    cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
    models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
    eng_cal = importlib.import_module("custom_components.hydronic_mpc.engine.calibration")
    coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")

    # 1. Zone schema round-trip & validation for history_start
    payload = schemas.zone_payload_from_input(
        "gym",
        {
            "name": "Gym",
            "temp_entity": "sensor.t_gym",
            "valve_entities": ["switch.v_gym"],
            "floor_area_m2": 18.0,
            "floor_type": "hardwood",
            "thermal_hydraulic": {
                "history_start": "2026-12-10T12:00:00+00:00",
            },
        },
    )
    assert payload["history_start"] == "2026-12-10T12:00:00+00:00"
    assert models_mod.ZoneConfig.from_dict(payload).history_start == "2026-12-10T12:00:00+00:00"

    try:
        schemas.zone_payload_from_input(
            "gym",
            {
                "name": "Gym",
                "temp_entity": "sensor.t_gym",
                "valve_entities": ["switch.v_gym"],
                "floor_area_m2": 18.0,
                "floor_type": "hardwood",
                "thermal_hydraulic": {"history_start": "not-a-date"},
            },
        )
        assert False, "Expected invalid_history_start"
    except Exception as err:
        assert "invalid_history_start" in str(err)

    async def _run() -> None:
        from datetime import datetime, timedelta, timezone

        now_utc = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
        start_utc = now_utc - timedelta(days=2)
        cutoff_utc = now_utc - timedelta(days=1)

        rec_mod = sys.modules["homeassistant.components.recorder"]
        rec_mod.get_instance = lambda h: types.SimpleNamespace(
            async_add_executor_job=lambda fn: asyncio.sleep(0, result=fn())
        )
        hist_mod = sys.modules["homeassistant.components.recorder.history"]
        hist_mod.get_significant_states = lambda h, s, e, entity_ids, **kw: {
            eid: [
                types.SimpleNamespace(
                    state=("12.0" if eid == "sensor.t_gym" else "21.0" if eid == "sensor.t_liv" else "2.0" if eid == "sensor.out" else "off"),
                    last_updated=start_utc,
                    last_changed=start_utc,
                    attributes={},
                ),
                types.SimpleNamespace(
                    state=("19.0" if eid == "sensor.t_gym" else "21.2" if eid == "sensor.t_liv" else "2.5" if eid == "sensor.out" else "off"),
                    last_updated=cutoff_utc,
                    last_changed=cutoff_utc,
                    attributes={},
                ),
            ]
            for eid in entity_ids
        }
        stats_mod = sys.modules["homeassistant.components.recorder.statistics"]
        stats_mod.statistics_during_period = lambda *a, **kw: {}

        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        hass = HomeAssistant({})
        entry_data = {
            "hub": {"outdoor_temp_entity": "sensor.out", "latitude": 52.2, "longitude": 21.0},
            "zones": [
                {"id": "living", "name": "Living", "temp_entity": "sensor.t_liv", "valve_entities": ["switch.v_liv"], "u_out_wk": 20.0},
                {"id": "gym", "name": "Gym", "temp_entity": "sensor.t_gym", "valve_entities": ["switch.v_gym"], "u_out_wk": 15.0, "history_start": cutoff_utc.isoformat()},
            ],
            "uncontrolled_zones": [],
            "couplings": [],
        }
        sys_cfg = cal_mod.build_system_config_from_dict(hass, entry_data, entry_data)
        ds = await cal_mod.async_load_calibration_dataset(
            hass,
            sys_cfg,
            entry_data["hub"],
            start_time=start_utc.isoformat(),
            end_time=now_utc.isoformat(),
        )
        # Before cutoff: living has temp, gym is masked to None
        assert ds.t_meas[1][0] == 21.0
        assert ds.t_meas[1][1] is None
        # At/after cutoff: gym is unmasked
        assert ds.t_meas[-1][1] == 19.0

        # Selected-zone apply only resets selected zone's u_out_scale/solar_mult
        entry = ConfigEntry("cal_sel", entry_data, options={})
        hass.config_entries = types.SimpleNamespace(
            async_entries=lambda dom: [entry],
            async_update_entry=lambda e, options=None: setattr(e, "options", options),
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.observer.u_out_scale["living"] = 1.33
        coord.observer.solar_mult["living"] = 0.88
        coord.observer.u_out_scale["gym"] = 1.44
        coord.observer.solar_mult["gym"] = 0.77
        entry.runtime_data = coord

        res = eng_cal.CalibrationResult(
            success=True,
            improved=True,
            target_zones=("gym",),
            diagnostics=eng_cal.CalibrationDiagnostics(
                total_hours=48.0,
                usable_hours=48.0,
                heating_hours=20.0,
                cooling_excluded_hours=0.0,
                t_out_min_c=0.0,
                t_out_max_c=5.0,
                t_out_span_c=5.0,
                zone_stats=[
                    eng_cal.ZoneDataStats("living", "Living", 1.0, 0.5, 4, frozen_by_selection=True),
                    eng_cal.ZoneDataStats("gym", "Gym", 1.0, 0.5, 4, frozen_by_selection=False),
                ],
            ),
            fitted_zones=[
                models_mod.ZoneConfig(id="living", name="Living", temp_entity="sensor.t_liv", valve_entities=["switch.v_liv"], u_out_wk=20.0),
                models_mod.ZoneConfig(id="gym", name="Gym", temp_entity="sensor.t_gym", valve_entities=["switch.v_gym"], u_out_wk=11.0),
            ],
            fitted_solar_mults={"living": 1.0, "gym": 1.12},
        )
        await cal_mod.async_apply_calibration(hass, entry, coord, res, update_entry=True)
        assert coord.observer.u_out_scale["living"] == 1.33
        assert coord.observer.solar_mult["living"] == 0.88
        assert coord.observer.u_out_scale["gym"] == 1.0
        assert coord.observer.solar_mult["gym"] == 1.12

        await cal_mod.async_revert_calibration(hass, entry, coord, update_entry=True)
        assert coord.observer.u_out_scale["gym"] == 1.44
        assert coord.observer.solar_mult["gym"] == 0.77

    asyncio.run(_run())


def test_zone_probe_services_persistence_autocancel_and_diagnostics():
    init_mod = importlib.import_module("custom_components.hydronic_mpc.__init__")
    coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
    sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
    diag_mod = importlib.import_module("custom_components.hydronic_mpc.diagnostics")

    async def _run() -> None:
        states_map = {
            "sensor.t_liv": ("21.0", {}),
            "sensor.t_gym": ("18.0", {}),
            "sensor.out": ("2.0", {}),
            "switch.v_liv": ("off", {}),
            "switch.v_gym": ("off", {}),
        }
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        hass = HomeAssistant(states_map)
        entry_data = {
            "hub": {"outdoor_temp_entity": "sensor.out", "latitude": 52.2, "longitude": 21.0},
            "zones": [
                {"id": "living", "name": "Living", "temp_entity": "sensor.t_liv", "valve_entities": ["switch.v_liv"]},
                {"id": "gym", "name": "Gym", "temp_entity": "sensor.t_gym", "valve_entities": ["switch.v_gym"]},
            ],
            "uncontrolled_zones": [],
            "couplings": [],
        }
        entry = ConfigEntry("probe_entry", entry_data, options={})
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        entry.runtime_data = coord

        registered = {}
        hass.data = {}
        hass.services = types.SimpleNamespace(
            async_register=lambda dom, name, fn, **kw: registered.__setitem__(name, fn)
        )
        hass.config_entries = types.SimpleNamespace(async_entries=lambda dom: [entry])
        init_mod._async_register_services(hass)
        assert init_mod.SERVICE_START_ZONE_PROBE in registered
        assert init_mod.SERVICE_STOP_ZONE_PROBE in registered

        # Start probe via service
        res = await registered[init_mod.SERVICE_START_ZONE_PROBE](
            types.SimpleNamespace(data={"zone_id": "gym", "duration_hours": 48.0, "min_temp": 18.5, "max_temp": 21.5})
        )
        assert res["zone_id"] == "gym"
        assert res["phase"] == "heat"
        assert "gym" in coord.zone_probes

        # Refresh tick applies probe_heat and exposes sensor attrs + diagnostics
        await coord.async_config_entry_first_refresh()
        assert coord.data.decision.zone_reasons["gym"] == "probe_heat"
        attrs = sensor_mod._zone_decision_reason_attrs(coord, coord.data, "gym")
        assert attrs["zone_probe"]["phase"] == "heat"
        diag = await diag_mod.async_get_config_entry_diagnostics(hass, entry)
        assert "gym" in diag["runtime_state"]["zone_probes"]

        # Reload storage into a fresh coordinator preserves probe
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord2._store = coord._store
        await coord2.async_load_storage()
        assert "gym" in coord2.zone_probes

        # Setting hvac_mode to off auto-cancels the probe
        await coord2.async_set_zone_hvac_mode("gym", "off")
        assert "gym" not in coord2.zone_probes

        # Stop service works cleanly
        await coord.async_start_zone_probe("gym")
        stop_res = await registered[init_mod.SERVICE_STOP_ZONE_PROBE](
            types.SimpleNamespace(data={"zone_id": "gym"})
        )
        assert stop_res["stopped_zones"] == ["gym"]
        assert "gym" not in coord.zone_probes

    asyncio.run(_run())


def test_config_and_options_flow_catch_invalid_history_start():
    cf_mod = importlib.import_module("custom_components.hydronic_mpc.config_flow")

    async def _run() -> None:
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        entry = ConfigEntry(
            "cf_hs_1",
            {
                "hub": {"outdoor_temp_entity": "sensor.out", "latitude": 52.2, "longitude": 21.0},
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.v_liv"],
                        "floor_area_m2": 20.0,
                        "floor_type": "hardwood",
                    }
                ],
            },
            options={},
        )
        flow = cf_mod.HydronicMPCOptionsFlow()
        flow.config_entry = entry
        flow.hass = HomeAssistant({})
        forms: list[dict[str, Any]] = []
        flow.async_show_form = lambda **kw: (forms.append(kw) or kw)

        bad_input = {
            "name": "Gym",
            "temp_entity": "sensor.t_gym",
            "valve_entities": ["switch.v_gym"],
            "floor_area_m2": 18.0,
            "floor_type": "hardwood",
            "thermal_hydraulic": {"history_start": "not-a-valid-date"},
        }
        res_add = await flow.async_step_zone_add(bad_input)
        assert res_add["errors"] == {"base": "invalid_history_start"}
        assert res_add["step_id"] == "zone_add"

        flow._selected_id = "living"
        res_edit = await flow.async_step_zone_edit_form(bad_input)
        assert res_edit["errors"] == {"base": "invalid_history_start"}
        assert res_edit["step_id"] == "zone_edit_form"

    asyncio.run(_run())


def test_power_gain_ema_persistence_and_per_source_tau():
    """Coordinator persists _power_gain_ema and applies per-source learned_tau_release_s."""
    states_map = {
        "sensor.t_out": ("2.0", {}),
        "sensor.t_liv": ("21.5", {}),
        "switch.liv_1": ("off", {}),
        "sensor.coffee_w": ("0.0", {"unit_of_measurement": "W"}),
        "binary_sensor.pc_on": ("on", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        gp_mod = importlib.import_module("custom_components.hydronic_mpc.engine.gain_persistence")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")

        hass = HomeAssistant(states_map)
        hass.data = {}
        entry = ConfigEntry(
            "entry_gain_ema",
            {
                "hub_name": "Hydronic Coupled MPC",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.liv_1"],
                    }
                ],
                "gains": [
                    {
                        "id": "coffee",
                        "name": "Coffee",
                        "zone_id": "living",
                        "entity_id": "sensor.coffee_w",
                        "gain_type": "power_sensor",
                    },
                    {
                        "id": "pc",
                        "name": "PC",
                        "zone_id": "living",
                        "entity_id": "binary_sensor.pc_on",
                        "gain_type": "state_step",
                        "fixed_watts": 200.0,
                        "active_states": ["on"],
                    },
                ],
            },
        )
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord1.gain_profiles["coffee"] = gp_mod.GainPersistenceProfile(
            gain_id="coffee",
            entity_id="sensor.coffee_w",
            active_threshold_w=20.0,
            p_active_w=1200.0,
            n_eff=10.0,
            days_observed=10.0,
            duty_cycle=0.05,
            learned_tau_release_s=5400.0,
            tau_release_n_events=6,
        )
        coord1._power_gain_ema["coffee"] = 600.0

        q_int, per_gain = coord1._read_internal_gains_per_source(dt_s=300.0)
        # 600 * exp(-300/5400) ≈ 567.6 W for coffee; 200 W instant for state_step PC
        assert 560.0 < per_gain["coffee"] < 575.0
        assert per_gain["pc"] == 200.0
        assert 760.0 < q_int["living"] < 775.0

        await coord1.async_save_storage()
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert abs(coord2._power_gain_ema["coffee"] - per_gain["coffee"]) < 0.05

        coord2._last_gain_watts = per_gain
        attrs = sensor_mod._zone_internal_gain_attrs(coord2, None, "living")
        assert attrs["sources"]["coffee"]["release_tau_min"] == 90.0
        assert attrs["sources"]["coffee"]["release_tau_source"] == "learned"
        assert attrs["sources"]["pc"]["release_tau_min"] == 0.0
        assert attrs["sources"]["pc"]["release_tau_source"] == "default"

    asyncio.run(_run())


def test_dynamic_pricing_options_coordinator_and_sensor():
    async def _run():
        from datetime import datetime, timezone
        from custom_components.hydronic_mpc import (
            config_flow as cf_mod,
            coordinator as coord_mod,
            sensor as sensor_mod,
        )
        from custom_components.hydronic_mpc.const import (
            CONF_PRICE_ENTITY,
            CONF_ZONES,
        )
        from custom_components.hydronic_mpc.engine.models import ControlDecision

        states_map = {
            "sensor.t_living": ("21.5", {}),
            "switch.v_living": ("off", {}),
            "binary_sensor.comp": ("off", {}),
            "sensor.hp_status": ("no_request", {}),
            "sensor.t_out": ("5.0", {}),
        }
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        hass = HomeAssistant(states_map)
        hass.data = {}

        entry = ConfigEntry(
            "entry_price_test",
            {
                CONF_ZONES: [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_living",
                        "valve_entities": ["switch.v_living"],
                    }
                ],
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "outdoor_temp_entity": "sensor.t_out",
            },
        )

        # 1. Options flow: set dynamic_pricing, then clear price_entity
        opt = cf_mod.HydronicMPCOptionsFlow()
        opt.config_entry = entry
        opt.hass = hass
        opt.async_show_form = lambda **kw: {"type": "form", **kw}
        opt.async_show_menu = lambda **kw: {"type": "menu", **kw}
        opt.async_create_entry = lambda title="", data=None: {"type": "create_entry", "title": title, "data": data}
        await opt.async_step_init()
        res_set = await opt.async_step_schedule_pv(
            {
                "schedule_entity": "",
                "morning_end_hour": 9.0,
                "solar_morning_forgiveness_c": 0.25,
                "pv_settings": {},
                "dynamic_pricing": {
                    "price_entity": "sensor.nordpool_kwh",
                    "price_weight": 0.14,
                    "price_precharge_max_c": 0.5,
                    "price_binary_mode": "peak_is_on",
                },
            }
        )
        assert res_set["type"] == "menu"
        draft = opt._get_draft()
        assert draft["hub"][CONF_PRICE_ENTITY] == "sensor.nordpool_kwh"
        assert draft["tuning"]["price_weight"] == 0.14
        assert draft["tuning"]["price_precharge_max_c"] == 0.5
        assert draft["tuning"]["price_binary_mode"] == "peak_is_on"

        res_clear = await opt.async_step_schedule_pv(
            {
                "schedule_entity": "",
                "morning_end_hour": 9.0,
                "solar_morning_forgiveness_c": 0.25,
                "pv_settings": {},
                "dynamic_pricing": {
                    "price_entity": "",
                    "price_weight": 0.08,
                    "price_precharge_max_c": 0.4,
                    "price_binary_mode": "off_peak_is_on",
                },
            }
        )
        assert res_clear["type"] == "menu"
        assert opt._get_draft()["hub"][CONF_PRICE_ENTITY] is None

        # 2. Coordinator telemetry ingestion: Nordpool-style sensor.*
        now_utc = datetime(2026, 1, 15, 10, 0, tzinfo=timezone.utc)
        states_map["sensor.nordpool_kwh"] = (
            "0.12",
            {
                "raw_today": [
                    {
                        "start": "2026-01-15T10:00:00+00:00",
                        "end": "2026-01-15T11:00:00+00:00",
                        "value": 0.12,
                    },
                    {
                        "start": "2026-01-15T11:00:00+00:00",
                        "end": "2026-01-15T12:00:00+00:00",
                        "value": 0.36,
                    },
                ]
            },
        )
        entry.options = {
            "hub": {CONF_PRICE_ENTITY: "sensor.nordpool_kwh"},
            "tuning": {"price_weight": 0.10, "price_precharge_max_c": 0.4},
        }
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        tel_fc = coord._build_telemetry_snapshot(now_utc, 300.0, 5.0, None, None)
        assert tel_fc.price_source == "forecast"
        assert tel_fc.price_current == 0.12
        assert len(tel_fc.price_forecast) == 2

        # 3. Coordinator telemetry ingestion: binary_sensor.* (both polarities)
        states_map["binary_sensor.off_peak"] = ("on", {})
        entry.options = {
            "hub": {CONF_PRICE_ENTITY: "binary_sensor.off_peak"},
            "tuning": {"price_binary_mode": "off_peak_is_on"},
        }
        coord_bin1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        tel_b1 = coord_bin1._build_telemetry_snapshot(now_utc, 300.0, 5.0, None, None)
        assert tel_b1.price_source == "binary"
        assert tel_b1.price_binary_is_cheap is True

        entry.options = {
            "hub": {CONF_PRICE_ENTITY: "binary_sensor.off_peak"},
            "tuning": {"price_binary_mode": "peak_is_on"},
        }
        coord_bin2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        tel_b2 = coord_bin2._build_telemetry_snapshot(now_utc, 300.0, 5.0, None, None)
        assert tel_b2.price_source == "binary"
        assert tel_b2.price_binary_is_cheap is False

        # 4. Hub diagnostic sensor: Dynamic Pricing Status
        dec = ControlDecision(
            season_mode="heating",
            recommended_valves={"living": True},
            dew_point_locked={"living": False},
            predicted_6h_peak_c={"living": 21.6},
            active_flow_fraction=1.0,
            price_tier="cheap",
            price_factor_now=0.55,
            price_current=0.12,
            price_horizon_mean=0.22,
            price_source="forecast",
            price_forecast_slots=24,
        )
        coord.data = coord_mod.CoordinatorData(
            timestamp_utc=now_utc,
            decision=dec,
            estimates={},
            telemetry=tel_fc,
            weather=None,
            hp_writes_today=0,
        )
        dp_sensor = sensor_mod.HubDiagnosticSensor(coord, entry, "dynamic_pricing_status")
        assert dp_sensor.native_value == "cheap"
        dp_attrs = dp_sensor.extra_state_attributes
        assert dp_attrs["price_source"] == "forecast"
        assert dp_attrs["price_current"] == 0.12
        assert dp_attrs["price_horizon_mean"] == 0.22
        assert dp_attrs["price_factor_now"] == 0.55
        assert dp_attrs["price_forecast_slots"] == 24

    asyncio.run(_run())


def test_slab_and_envelope_mass_presets_selective_recalculation():
    """Changing slab_type or envelope_mass only updates C_slab/C_air and preserves calibrated U_out/G_sa."""
    HomeAssistant, ConfigEntry = _install_ha_mocks({})
    schemas_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")

    existing_zone = {
        "id": "attic",
        "name": "Attic",
        "temp_entity": "sensor.t_attic",
        "valve_entities": ["switch.v_attic"],
        "floor_area_m2": 20.0,
        "floor_type": "hardwood",
        "covered_floor_pct": 0.0,
        "envelope_loss_factor": 1.3,
        "slab_type": "standard_screed",
        "envelope_mass": "standard",
        "c_slab_mj_k": 8.4,
        "c_air_mj_k": 2.8,
        "g_sa_wk": 175.5,
        "u_out_wk": 11.2,
        "operative_alpha": 0.74,
        "hydraulic_weight": 2.1,
    }
    schema = schemas_mod.zone_form_schema(existing_zone)
    assert schema is not None

    # Change ONLY slab_type -> dry_timber and envelope_mass -> lightweight_attic
    user_input = {
        "name": "Attic",
        "temp_entity": "sensor.t_attic",
        "valve_entities": ["switch.v_attic"],
        "floor_area_m2": 20.0,
        "floor_type": "hardwood",
        "thermal_hydraulic": {
            "hydraulic_weight": 2.1,
            "normally_closed": True,
            "covered_floor_pct": 0.0,
            "envelope_exposure": "exposed",
            "slab_type": "dry_timber",
            "envelope_mass": "lightweight_attic",
        },
        "schedule_cooling_pv": {},
    }
    updated = schemas_mod.zone_payload_from_input("attic", user_input, existing=existing_zone)
    assert updated["slab_type"] == "dry_timber"
    assert updated["envelope_mass"] == "lightweight_attic"
    assert updated["c_slab_mj_k"] == 2.4   # 20 * 0.12
    assert updated["c_air_mj_k"] == 1.6    # 20 * 0.08
    # Calibrated U_out and G_sa are preserved!
    assert updated["u_out_wk"] == 11.2
    assert updated["g_sa_wk"] == 175.5

    # Small 3 m^2 room: heavy presets must be >= standard presets (no floor inversion)
    const_mod = importlib.import_module("custom_components.hydronic_mpc.const")
    std_small = const_mod.compute_zone_thermal_params(3.0, slab_type="standard_screed", envelope_mass="standard")
    hvy_small = const_mod.compute_zone_thermal_params(3.0, slab_type="heavy_screed", envelope_mass="heavy_masonry")
    assert hvy_small["c_slab_mj_k"] >= std_small["c_slab_mj_k"]
    assert hvy_small["c_air_mj_k"] >= std_small["c_air_mj_k"]


def test_guided_probe_service_start_persist_and_stop():
    """Coordinator starts, persists, and stops multi-zone guided probes cleanly."""
    states_map = {
        "sensor.t_out": ("3.0", {}),
        "sensor.t_liv": ("21.0", {}),
        "sensor.t_bed": ("20.0", {}),
        "switch.v_liv": ("off", {}),
        "switch.v_bed": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        init_mod = importlib.import_module("custom_components.hydronic_mpc")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        diag_mod = importlib.import_module("custom_components.hydronic_mpc.diagnostics")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        hass = HomeAssistant(states_map)
        hass.data = {}
        entry = ConfigEntry(
            "entry_guided",
            data={
                "hub_name": "Test Hub",
                "outdoor_temp_entity": "sensor.t_out",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.v_liv"],
                        "hydraulic_weight": 3.0,
                    },
                    {
                        "id": "bedroom",
                        "name": "Bedroom",
                        "temp_entity": "sensor.t_bed",
                        "valve_entities": ["switch.v_bed"],
                        "hydraulic_weight": 2.0,
                    },
                ],
                "tuning": {"always_on_weight": 0.0, "min_safe_flow_weight": 2.5},
            },
            options={},
        )
        hass.config_entries = type(
            "_CfgEntries",
            (),
            {"async_entries": staticmethod(lambda _dom: [entry])},
        )()
        async def _noop() -> None:
            return None

        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.async_request_refresh = _noop
        entry.runtime_data = coord

        # Register services and invoke start_guided_probe handler
        registered: dict[tuple[str, str], Any] = {}
        hass.services.async_register = lambda dom, name, fn, **_kw: registered.__setitem__((dom, name), fn)
        init_mod._async_register_services(hass)
        gp_handler = registered[(init_mod.DOMAIN, init_mod.SERVICE_START_GUIDED_PROBE)]
        res = await gp_handler(
            type("_Call", (), {"data": {"duration_hours": 72.0, "slot_hours": 2.0, "comfort_band_c": 0.5, "piggyback_only": True}})()
        )
        assert res["zone_ids"] == ["living", "bedroom"]
        assert res["subsets"] == [["living", "bedroom"]]
        assert coord.guided_probe is not None

        # Diagnostics & zone sensor attributes expose guided_probe
        diag_payload = await diag_mod.async_get_config_entry_diagnostics(hass, entry)
        assert diag_payload["runtime_state"]["guided_probe"] is not None
        assert diag_payload["runtime_state"]["guided_probe"]["zone_ids"] == ["living", "bedroom"]
        from datetime import datetime, timezone

        gp_attrs = sensor_mod._zone_decision_reason_attrs(
            coord,
            coord_mod.CoordinatorData(
                timestamp_utc=datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc),
                decision=type("_Dec", (), {"recommended_valves": {"living": True}, "effective_lower_target_c": {}, "effective_upper_target_c": {}, "coast_6h_peak_c": {}, "schedule_phase": "day"})(),
                estimates={},
                telemetry=None,
                weather=None,
                hp_writes_today=0,
            ),
            "living",
        )
        assert "guided_probe" in gp_attrs
        assert gp_attrs["guided_probe"]["active_in_slot"] is True

        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2.guided_probe is not None
        assert coord2.guided_probe.zone_ids == ("living", "bedroom")

        stopped = await coord2.async_stop_zone_probe(None)
        assert set(stopped) == {"living", "bedroom"}
        assert coord2.guided_probe is None

        # Unregister removes all probe services when last entry unloads
        removed: list[str] = []
        hass.services.async_remove = lambda _dom, name: removed.append(name)
        init_mod._async_unregister_services_if_unused(hass, entry.entry_id)
        assert init_mod.SERVICE_START_ZONE_PROBE in removed
        assert init_mod.SERVICE_START_GUIDED_PROBE in removed
        assert init_mod.SERVICE_STOP_ZONE_PROBE in removed

    asyncio.run(_run())


def _make_clean_ha_dataset(
    config: Any, *, hours: int = 48, start_ts: float = 1_700_000_000.0
) -> Any:
    from custom_components.hydronic_mpc.engine.calibration import CalibrationDataset
    from custom_components.hydronic_mpc.engine.thermal import step_thermal_model

    dt_s = 300.0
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
        timestamps.append(start_ts + step * dt_s)
        vo = [step % 36 < 12, (step + 12) % 36 < 12][:n]
        if len(vo) < n:
            vo.extend([False] * (n - len(vo)))
        hp_w = 4500.0 if any(vo) else 0.0
        t_out = 2.0
        t_meas.append([round(v, 3) for v in ta])
        valve_open.append(vo)
        uncontrolled_open.append([])
        hp_heat_w.append(hp_w)
        t_out_list.append(t_out)
        q_sol_base.append([0.0] * n)
        ghi_eff.append(0.0)
        q_int_list.append([0.0] * n)
        valid_step.append(True)
        q_hyd = [0.0] * n
        open_w = sum(z.hydraulic_weight for i, z in enumerate(config.zones) if vo[i])
        if open_w > 0.0 and hp_w > 0.0:
            for i, z in enumerate(config.zones):
                if vo[i]:
                    q_hyd[i] = hp_w * (z.hydraulic_weight / open_w)
        ta, ts, _ = step_thermal_model(
            config, ta, ts, [0.0] * n, dt_s, q_hyd, [0.0] * n, [0.0] * n, t_out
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


def test_golden_episodes_harvest_persist_clear_and_unregister(monkeypatch: Any) -> None:
    from datetime import datetime, timezone

    async def _run() -> None:
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        init_mod = importlib.import_module("custom_components.hydronic_mpc")
        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        diag_mod = importlib.import_module("custom_components.hydronic_mpc.diagnostics")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")

        hass = HomeAssistant({})
        hass.data = {}

        def _update_entry(ent, *, options=None):
            if options is not None:
                ent.options = options

        hass.config_entries = type(
            "_CE", (), {"async_update_entry": staticmethod(_update_entry)}
        )()
        async def _exec(fn: Any, *args: Any) -> Any:
            return fn(*args)

        hass.async_add_executor_job = _exec
        entry = ConfigEntry(
            "entry_golden_1",
            data={
                "hub_name": "Test Hub",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_heat_output_entity": "sensor.hp_heat",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.living_t",
                        "valve_entities": ["switch.living_v"],
                        "hydraulic_weight": 3.0,
                    },
                    {
                        "id": "bedroom",
                        "name": "Bedroom",
                        "temp_entity": "sensor.bedroom_t",
                        "valve_entities": ["switch.bedroom_v"],
                        "hydraulic_weight": 2.0,
                    },
                ],
            },
            options={},
        )
        hass.config_entries = type(
            "_CE",
            (),
            {"async_entries": staticmethod(lambda _dom: [entry])},
        )()
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        entry.runtime_data = coord

        async def _fake_load(_hass: Any, cfg: Any, _hub: Any, **_kw: Any) -> Any:
            return _make_clean_ha_dataset(cfg, hours=48)

        monkeypatch.setattr(cal_mod, "async_load_calibration_dataset", _fake_load)

        registered: dict[tuple[str, str], Any] = {}
        hass.services.async_register = lambda dom, name, fn, **_kw: registered.__setitem__((dom, name), fn)
        init_mod._async_register_services(hass)
        harvest_handler = registered[(init_mod.DOMAIN, init_mod.SERVICE_HARVEST_GOLDEN_EPISODES)]

        res = await harvest_handler(type("_Call", (), {"data": {"days": 10}})())
        assert res["admitted"] >= 1
        assert res["total_compatible"] >= 1

        # Reload into a fresh coordinator via separate episodes Store
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        ep_sum = coord2.episode_library_summary()
        assert ep_sum["compatible_episodes"] == res["total_compatible"]

        # Hub Calibration Library sensor & diagnostics expose library + drift
        spec = sensor_mod.HUB_SENSOR_SPECS["golden_episodes"]
        dummy_data = coord_mod.CoordinatorData(
            timestamp_utc=datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc),
            decision=type("_Dec", (), {})(),
            estimates={},
            telemetry=None,
            weather=None,
            hp_writes_today=0,
        )
        assert spec.value_fn(coord2, dummy_data) == res["total_compatible"]
        attrs = spec.attrs_fn(coord2, dummy_data)
        assert attrs["compatible_episodes"] == res["total_compatible"]
        assert "drift_status" in attrs

        diag = await diag_mod.async_get_config_entry_diagnostics(hass, entry)
        assert diag["calibration"]["golden_episodes"]["compatible_episodes"] == res["total_compatible"]
        assert "drift" in diag["calibration"]

        # Clear library
        clr = await harvest_handler(type("_Call", (), {"data": {"clear": True}})())
        assert clr["cleared"] == res["total_compatible"]
        assert coord.episode_library_summary()["compatible_episodes"] == 0

        # Unregister removes harvest_golden_episodes
        removed: list[str] = []
        hass.services.async_remove = lambda _dom, name: removed.append(name)
        init_mod._async_unregister_services_if_unused(hass, entry.entry_id)
        assert init_mod.SERVICE_HARVEST_GOLDEN_EPISODES in removed

    asyncio.run(_run())


def test_calibrate_model_data_source_golden_auto_and_recorder(monkeypatch: Any) -> None:
    async def _run() -> None:
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        init_mod = importlib.import_module("custom_components.hydronic_mpc")
        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        ep_mod = importlib.import_module("custom_components.hydronic_mpc.engine.episodes")
        extract_candidate_episodes = ep_mod.extract_candidate_episodes

        hass = HomeAssistant({})
        hass.data = {}

        def _update_entry(ent, *, options=None):
            if options is not None:
                ent.options = options

        hass.config_entries = type(
            "_CE", (), {"async_update_entry": staticmethod(_update_entry)}
        )()
        async def _exec(fn: Any, *args: Any) -> Any:
            return fn(*args)

        hass.async_add_executor_job = _exec
        entry = ConfigEntry(
            "entry_golden_2",
            data={
                "hub_name": "Test Hub",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_heat_output_entity": "sensor.hp_heat",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.living_t",
                        "valve_entities": ["switch.living_v"],
                        "hydraulic_weight": 3.0,
                    },
                    {
                        "id": "bedroom",
                        "name": "Bedroom",
                        "temp_entity": "sensor.bedroom_t",
                        "valve_entities": ["switch.bedroom_v"],
                        "hydraulic_weight": 2.0,
                    },
                ],
            },
            options={},
        )
        hass.config_entries = type(
            "_CE",
            (),
            {"async_entries": staticmethod(lambda _dom: [entry])},
        )()
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        entry.runtime_data = coord

        # Populate 2 disjoint 24h Golden Episodes (48h total)
        ds1 = _make_clean_ha_dataset(coord.system_config, hours=24, start_ts=1_700_000_000.0)
        ds2 = _make_clean_ha_dataset(coord.system_config, hours=24, start_ts=1_700_200_000.0)
        for ds_i in (ds1, ds2):
            cands = extract_candidate_episodes(ds_i, coord.system_config, pre_quiet_hours=0)
            assert len(cands) == 1
            coord.episode_library.admit(cands, cands[0].topology_hash)

        # Recorder returns a recent non-overlapping 48h trace
        async def _fake_load(_hass: Any, cfg: Any, _hub: Any, **_kw: Any) -> Any:
            return _make_clean_ha_dataset(cfg, hours=48, start_ts=1_700_500_000.0)

        monkeypatch.setattr(cal_mod, "async_load_calibration_dataset", _fake_load)

        registered: dict[tuple[str, str], Any] = {}
        hass.services.async_register = lambda dom, name, fn, **_kw: registered.__setitem__((dom, name), fn)
        init_mod._async_register_services(hass)
        cal_handler = registered[(init_mod.DOMAIN, init_mod.SERVICE_CALIBRATE_MODEL)]

        res_golden = await cal_handler(
            type("_Call", (), {"data": {"data_source": "golden", "fit_couplings": False, "fit_pass_through": False}})()
        )
        assert res_golden["diagnostics"]["golden_episodes_used"] == 2
        assert res_golden["diagnostics"]["golden_episodes_hours"] == 48.0

        res_rec = await cal_handler(
            type("_Call", (), {"data": {"data_source": "recorder", "fit_couplings": False, "fit_pass_through": False}})()
        )
        assert res_rec["diagnostics"]["golden_episodes_used"] == 0

        res_auto = await cal_handler(
            type("_Call", (), {"data": {"data_source": "auto", "fit_couplings": False, "fit_pass_through": False}})()
        )
        assert res_auto["diagnostics"]["golden_episodes_used"] == 2

    asyncio.run(_run())


def test_drift_tracker_increments_and_resets() -> None:
    async def _run() -> None:
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        ep_mod = importlib.import_module("custom_components.hydronic_mpc.engine.episodes")
        extract_candidate_episodes = ep_mod.extract_candidate_episodes

        hass = HomeAssistant({})
        hass.data = {}

        def _update_entry(ent, *, options=None):
            if options is not None:
                ent.options = options

        hass.config_entries = type(
            "_CE", (), {"async_update_entry": staticmethod(_update_entry)}
        )()
        entry = ConfigEntry(
            "entry_drift_1",
            data={
                "hub_name": "Test Hub",
                "outdoor_temp_entity": "sensor.t_out",
                "hp_heat_output_entity": "sensor.hp_heat",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.living_t",
                        "valve_entities": ["switch.living_v"],
                        "hydraulic_weight": 3.0,
                    }
                ],
            },
            options={},
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)

        ds1 = _make_clean_ha_dataset(coord.system_config, hours=48, start_ts=1_700_000_000.0)
        cands = extract_candidate_episodes(ds1, coord.system_config, stride_hours=24, pre_quiet_hours=0)
        coord.episode_library.admit(cands, cands[0].topology_hash)
        assert coord.episode_library_summary()["ready_for_calibration"] is True

        coord.observer.horizon_mae_c["4h"] = 0.65
        base_ts = 1_700_500_000.0
        for day in range(3):
            coord._update_drift_tracker(base_ts + day * 86400.0, cooling_active=False)

        d_sum = coord.drift_summary()
        assert d_sum["status"] == "drift_detected"
        assert d_sum["drift_days"] == 3
        assert d_sum["recalibration_recommended"] is True

        # Recover MAE -> resets drift_days
        coord.observer.horizon_mae_c["4h"] = 0.20
        coord._update_drift_tracker(base_ts + 3 * 86400.0, cooling_active=False)
        d_ok = coord.drift_summary()
        assert d_ok["status"] == "ok"
        assert d_ok["drift_days"] == 0
        assert d_ok["recalibration_recommended"] is False

    asyncio.run(_run())


def test_ambient_coupling_schema_and_coordinator_fallback():
    HomeAssistant, ConfigEntry = _install_ha_mocks(
        {
            "sensor.out": "2.0",
            "sensor.mvhr_extract": "20.7",
            "sensor.gym_temp": "18.5",
        }
    )
    schemas_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
    const_mod = importlib.import_module("custom_components.hydronic_mpc.const")
    coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
    hub_form_schema = schemas_mod.hub_form_schema
    zone_form_schema = schemas_mod.zone_form_schema
    zone_payload_from_input = schemas_mod.zone_payload_from_input
    CONF_AMBIENT_TEMP_C = const_mod.CONF_AMBIENT_TEMP_C
    CONF_AMBIENT_TEMP_ENTITY = const_mod.CONF_AMBIENT_TEMP_ENTITY

    # Hub schema includes ambient_temp_entity and ambient_temp_c
    h_schema = hub_form_schema(
        {
            "hub_name": "Test Hub",
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.status",
            "outdoor_temp_entity": "sensor.out",
            CONF_AMBIENT_TEMP_ENTITY: "sensor.mvhr_extract",
            CONF_AMBIENT_TEMP_C: 20.5,
            "weather_entity": "weather.home",
        },
        include_initial_sizing=False,
    )
    h_keys = {getattr(k, "schema", k) for k in h_schema}
    assert CONF_AMBIENT_TEMP_ENTITY in h_keys
    assert CONF_AMBIENT_TEMP_C in h_keys

    # Zone schema & payload round-trip ambient_coupling_wk
    z_schema = zone_form_schema({"name": "Gym", "ambient_coupling_wk": 42.0})
    assert "ambient_coupling_wk" in {
        getattr(k, "schema", k) for k in z_schema["thermal_hydraulic"]["schema"]
    }
    z_payload = zone_payload_from_input(
        "gym",
        {
            "name": "Gym",
            "temp_entity": "sensor.gym_temp",
            "valve_entities": ["switch.gym_valve"],
            "floor_area_m2": 18,
            "floor_type": "hardwood",
            "thermal_hydraulic": {
                "hydraulic_weight": 2.1,
                "normally_closed": True,
                "covered_floor_pct": 0.0,
                "envelope_exposure": "exposed",
                "slab_type": "standard_screed",
                "envelope_mass": "lightweight_attic",
                "ambient_coupling_wk": 42.0,
            },
            "schedule_cooling_pv": {},
        },
    )
    assert z_payload["ambient_coupling_wk"] == 42.0

    # Coordinator _read_ambient_temp reads sensor, falls back to last valid, then ambient_temp_c
    async def _run() -> None:
        hass = HomeAssistant(
            {
                "sensor.out": ("2.0", {}),
                "sensor.mvhr_extract": ("20.7", {}),
                "sensor.gym_temp": ("18.5", {}),
            }
        )
        hass.data = {}
        entry = ConfigEntry(
            "entry_ambient_1",
            data={
                "hub_name": "Test Hub",
                "outdoor_temp_entity": "sensor.out",
                CONF_AMBIENT_TEMP_ENTITY: "sensor.mvhr_extract",
                CONF_AMBIENT_TEMP_C: 21.0,
                "zones": [z_payload],
            },
            options={},
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        assert coord._read_ambient_temp() == 20.7
        hass.states._m["sensor.mvhr_extract"] = ("unavailable", {})
        assert coord._read_ambient_temp() == 20.7
        coord._last_valid_ambient_temp = None
        assert coord._read_ambient_temp() == 21.0

    asyncio.run(_run())


def test_calibration_apply_revert_and_summary_ambient_coupling():
    async def _run() -> None:
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        cal_mod = importlib.import_module("custom_components.hydronic_mpc.calibration")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        cal_eng = importlib.import_module("custom_components.hydronic_mpc.engine.calibration")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")

        ZoneConfig = models_mod.ZoneConfig
        CalibrationResult = cal_eng.CalibrationResult

        zone_prior = {
            "id": "gym",
            "name": "Gym",
            "temp_entity": "sensor.gym_t",
            "valve_entities": ["switch.gym_v"],
            "hydraulic_weight": 2.1,
            "u_out_wk": 12.0,
            "ambient_coupling_wk": 35.0,
            "base_gain_w": 0.0,
        }
        hass = HomeAssistant({})
        hass.data = {}

        def _update_entry(ent, *, options=None):
            if options is not None:
                ent.options = options

        hass.config_entries = type(
            "_CE", (), {"async_update_entry": staticmethod(_update_entry)}
        )()
        entry = ConfigEntry(
            "entry_cal_amb_1",
            data={"hub_name": "Test Hub", "outdoor_temp_entity": "sensor.out", "zones": [zone_prior]},
            options={},
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)

        fz = ZoneConfig.from_dict({**zone_prior, "ambient_coupling_wk": 68.5, "u_out_wk": 10.2})
        diag = cal_eng.CalibrationDiagnostics(
            total_hours=24.0,
            usable_hours=24.0,
            heating_hours=8.0,
            cooling_excluded_hours=0.0,
            t_out_min_c=0.0,
            t_out_max_c=5.0,
            t_out_span_c=5.0,
        )
        res = CalibrationResult(
            success=True,
            improved=True,
            diagnostics=diag,
            fitted_zones=[fz],
            fitted_uncontrolled_zones=[],
            fitted_couplings=[],
            fitted_solar_mults={},
            param_diffs={
                "zones": [
                    {
                        "id": "gym",
                        "name": "Gym",
                        "hydraulic_weight": [2.1, 2.1],
                        "u_out_wk": [12.0, 10.2],
                        "ambient_coupling_wk": [35.0, 68.5],
                        "base_gain_w": [0.0, 0.0],
                    }
                ],
                "uncontrolled_zones": [],
                "couplings": [],
            },
        )
        # Summary markdown includes G_amb when non-zero
        md = cal_mod.format_calibration_summary_markdown(res)
        assert "House-Core Coupling" in md
        assert "35.0 → 68.5" in md

        # Apply updates ambient_coupling_wk in merged options
        merged_opts = cal_mod.build_calibrated_options(entry.data, entry.options, res)
        assert merged_opts["zones"][0]["ambient_coupling_wk"] == 68.5

        # Revert restores ambient_coupling_wk from backup
        coord.calibration_backup = {
            "zones": [dict(zone_prior)],
            "uncontrolled_zones": [],
            "couplings": [],
            "tuning": {},
        }
        entry.options = merged_opts
        await cal_mod.async_revert_calibration(hass, entry, coord)
        assert entry.options["zones"][0]["ambient_coupling_wk"] == 35.0

    asyncio.run(_run())


def test_gain_history_power_normalization_skips_kw_guessing():
    """gain_history must not apply the 0.1..50 kW heuristic to room gain sensors."""
    _install_ha_mocks({})
    gh_mod = importlib.import_module("custom_components.hydronic_mpc.gain_history")

    t0 = 1700000000.0
    grid_ts = [t0, t0 + 1800.0, t0 + 3600.0]

    # Empty unit (as returned by no_attributes=True) with 40.0 W must stay 40.0 W
    pts_w = [(t0, "40.0", {}), (t0 + 1800.0, "5.5", {})]
    bins_w = gh_mod._bin_power_points(pts_w, grid_ts, convert_kw=True, assume_kw=False)
    assert bins_w == [40.0, 5.5, 5.5]

    # Hourly statistics rows with empty unit and 40.0 W mean must stay 40.0 W
    bins_stat = [None, None, None]
    gh_mod._overlay_hourly_statistics(
        bins_stat,
        [{"start": t0, "mean": 40.0}],
        t0,
        convert_kw=True,
        assume_kw=False,
    )
    assert bins_stat == [40.0, 40.0, None]

    # When sensor is explicitly kW (assume_kw=True), 0.25 -> 250.0 W
    pts_kw = [(t0, "0.25", {})]
    bins_kw = gh_mod._bin_power_points(pts_kw, grid_ts, convert_kw=True, assume_kw=True)
    assert bins_kw == [250.0, 250.0, 250.0]

    bins_stat_kw = [None, None, None]
    gh_mod._overlay_hourly_statistics(
        bins_stat_kw,
        [{"start": t0, "mean": 0.25}],
        t0,
        convert_kw=True,
        assume_kw=True,
    )
    assert bins_stat_kw == [250.0, 250.0, None]


def test_coordinator_discards_legacy_v1_gain_profiles_on_load():
    """async_load_storage drops unversioned (v1) gain profiles and keeps v2 profiles."""
    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks({})
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        gp_mod = importlib.import_module("custom_components.hydronic_mpc.engine.gain_persistence")
        hass = HomeAssistant({})
        entry = ConfigEntry(
            "entry_gp_v2",
            data={
                "hub_name": "Test Hub",
                "outdoor_temp_entity": "sensor.t_out",
                "zones": [{"id": "living", "name": "Living", "temp_entity": "sensor.t_liv", "valve_entities": ["switch.v_liv"]}],
                "gains": [
                    {"id": "pc_old", "name": "PC Old", "zone_id": "living", "entity_id": "sensor.pc_old"},
                    {"id": "pc_new", "name": "PC New", "zone_id": "living", "entity_id": "sensor.pc_new"},
                ],
            },
        )
        coord1 = coord_mod.HydronicMPCCoordinator(hass, entry)
        prof_old = gp_mod.GainPersistenceProfile(
            gain_id="pc_old",
            entity_id="sensor.pc_old",
            active_threshold_w=20.0,
            p_active_w=200.0,
            n_eff=10.0,
            days_observed=14.0,
            duty_cycle=0.3,
        ).to_dict()
        prof_old.pop("schema_version")  # Simulate legacy unversioned (v1) cache
        prof_new = gp_mod.GainPersistenceProfile(
            gain_id="pc_new",
            entity_id="sensor.pc_new",
            active_threshold_w=20.0,
            p_active_w=200.0,
            n_eff=10.0,
            days_observed=14.0,
            duty_cycle=0.3,
        ).to_dict()

        await coord1._store.async_save({"gain_profiles": {"pc_old": prof_old, "pc_new": prof_new}})
        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert "pc_old" not in coord2.gain_profiles
        assert "pc_new" in coord2.gain_profiles
        assert coord2.gain_profiles["pc_new"].schema_version == gp_mod.GAIN_PROFILE_SCHEMA_VERSION

    asyncio.run(_run())


def test_direct_target_water_temp_config_actuation_and_sensor_attrs():
    """Direct target water-temp entity validates bounds, actuates with min/max clamping, takes precedence over offset, and exposes hub sensor attrs."""
    states_map = {
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("heating", {}),
        "sensor.hp_heat": ("5000", {"unit_of_measurement": "W"}),
        "sensor.t_out": ("0.0", {}),
        "sensor.t_liv": ("20.2", {}),
        "switch.liv_1": ("on", {}),
        "number.hp_target": ("30.0", {"min": 25.0, "max": 33.5}),
        "number.hp_offset": ("0.0", {"min": -5.0, "max": 5.0}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        cs_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")

        # 1) Tuning validation catches min >= max
        assert (
            cs_mod.validate_tuning_input(
                {
                    "post_dhw_delay_minutes": 10,
                    "post_dhw_window_end_minutes": 40,
                    "cycle_trim_mild_minutes": 45,
                    "cycle_trim_heavy_minutes": 90,
                    "cycle_trim_drop_k": -2.5,
                    "hp_min_water_temp_c": 35.0,
                    "hp_max_water_temp_c": 30.0,
                }
            )
            == "invalid_water_temp_bounds"
        )
        assert (
            cs_mod.validate_tuning_input(
                {
                    "post_dhw_delay_minutes": 10,
                    "post_dhw_window_end_minutes": 40,
                    "cycle_trim_mild_minutes": 95,
                    "cycle_trim_heavy_minutes": 90,
                    "cycle_trim_drop_k": -2.5,
                    "hp_min_water_temp_c": 22.0,
                    "hp_max_water_temp_c": 40.0,
                }
            )
            == "invalid_cycle_trim"
        )

        # 2) Direct target write entity actuates clamped to entity max (33.5) and beats hp_offset_entity
        calls = []
        hass = HomeAssistant(states_map)
        hass.data = {}

        async def _fake_call(domain, service, data, blocking=False):
            calls.append((domain, service, data))

        hass.services.async_call = _fake_call
        base_data = {
            "hub_name": "ASHP Hub",
            "heat_source_type": "ashp_inverter",
            "nominal_hp_power_w": 10000.0,
            "compressor_entity": "binary_sensor.comp",
            "hp_status_entity": "sensor.hp_status",
            "hp_heat_output_entity": "sensor.hp_heat",
            "outdoor_temp_entity": "sensor.t_out",
            "hp_target_write_entity": "number.hp_target",
            "hp_offset_entity": "number.hp_offset",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.liv_1"],
                    "hydraulic_weight": 4.0,
                    "u_out_wk": 150.0,
                    "target_heat_c": 21.5,
                }
            ],
            "tuning": {
                "heat_source_type": "ashp_inverter",
                "nominal_hp_power_w": 10000.0,
                "min_hp_power_w": 2500.0,
                "always_on_weight": 0.0,
                "hp_min_water_temp_c": 22.0,
                "hp_max_water_temp_c": 40.0,
                "hp_write_cooldown_hours": 0.0,
                "hp_max_writes_per_day": 0,
            },
        }
        entry = ConfigEntry("entry_direct", dict(base_data))
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.shadow_mode = False
        coord.hp_curve_control_enabled = True

        data = await coord._async_update_data()
        coord.data = data
        # Fallback: hp_target_temp picks up hp_target_write_temp_c when read-only sensor unset
        assert data.telemetry.hp_target_temp == 30.0
        assert data.telemetry.hp_target_write_temp_c == 30.0

        # Actuate explicit decision above entity max=33.5 to verify clamping + precedence over offset
        calls.clear()
        dec = models_mod.ControlDecision(
            season_mode="heating",
            recommended_valves={"living": True},
            dew_point_locked={"living": False},
            predicted_6h_peak_c={"living": 21.2},
            active_flow_fraction=1.0,
            recommended_hp_offset_k=1.5,
            recommended_target_temp_c=36.0,
            modulation_regime="modulating",
            mod_regime_frac=1.0,
            effective_min_hp_power_w=2450.0,
            thermal_cost_factor_now=0.92,
        )
        await coord._apply_decision(dec, data.telemetry, 1000.0)
        num_calls = [c for c in calls if c[0] == "number" and c[1] == "set_value"]
        assert len(num_calls) == 1
        assert num_calls[0][2]["entity_id"] == "number.hp_target"
        assert num_calls[0][2]["value"] == 33.5

        # Clamped no-op at entity min (25.0) skips service call and does not burn write budget
        calls.clear()
        states_map["number.hp_target"] = ("25.0", {"min": 25.0, "max": 33.5})
        data_at_min = await coord._async_update_data()
        calls.clear()
        writes_before = len(coord.hp_write_history)
        dec_low = models_mod.ControlDecision(
            season_mode="heating",
            recommended_valves={"living": True},
            dew_point_locked={"living": False},
            predicted_6h_peak_c={"living": 21.2},
            active_flow_fraction=1.0,
            recommended_target_temp_c=22.0,
        )
        await coord._apply_decision(dec_low, data_at_min.telemetry, 1100.0)
        assert [c for c in calls if c[0] == "number" and c[1] == "set_value"] == []
        assert len(coord.hp_write_history) == writes_before

        # 3) Hub sensor attributes expose new diagnostic fields
        coord.data = coord_mod.CoordinatorData(
            estimates=data.estimates,
            decision=dec,
            telemetry=data.telemetry,
            timestamp_utc=data.timestamp_utc,
            hp_writes_today=1,
            weather=data.weather,
            duty_cycle_summary=data.duty_cycle_summary,
        )
        ent = sensor_mod.HubDiagnosticSensor(coord, entry, "required_water_temp")
        attrs = ent.extra_state_attributes
        assert attrs["recommended_target_temp_c"] == 36.0
        assert attrs["modulation_regime"] == "modulating"
        assert attrs["mod_regime_frac"] == 1.0
        assert attrs["effective_min_hp_power_w"] == 2450.0
        assert attrs["thermal_cost_factor_now"] == 0.92

    asyncio.run(_run())


def test_tuning_fallback_safety_schema_and_coordinator_graceful_degradation():
    states_map = {
        "sensor.t_out": ("4.0", {}),
        "sensor.t_liv": ("20.5", {}),
        "sensor.t_off": ("unavailable", {}),
        "switch.liv_1": ("off", {}),
        "switch.off_1": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        cs_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        bs_mod = importlib.import_module("custom_components.hydronic_mpc.binary_sensor")

        # 1) Tuning schema includes fallback_safety section and TuningConfig clamps values
        t_dict = models_mod.TuningConfig.from_dict(
            {"sensor_unavailable_timeout_minutes": 15, "fallback_hysteresis_c": 0.4}
        ).to_dict()
        assert t_dict["sensor_unavailable_timeout_minutes"] == 15
        assert t_dict["fallback_hysteresis_c"] == 0.4
        assert "fallback_safety" in cs_mod.TUNING_SECTION_KEYS
        schema = cs_mod.tuning_schema(
            t_dict,
            has_curve_ctrl=False,
            has_cooling=False,
            heat_source_type="gshp_fixed",
        )
        schema_dict = getattr(schema, "schema", schema)
        assert any(
            getattr(k, "schema", k) == "fallback_safety" for k in schema_dict
        )

        # 2) Coordinator graceful degradation: sensor loss, off-zone ignoring, solver error, notifications
        calls = []
        hass = HomeAssistant(states_map)
        hass.data = {}

        async def _fake_call(domain, service, data, blocking=False):
            calls.append((domain, service, data))

        hass.services.async_call = _fake_call
        base_data = {
            "hub_name": "Fallback Hub",
            "outdoor_temp_entity": "sensor.t_out",
            "zones": [
                {
                    "id": "living",
                    "name": "Living",
                    "temp_entity": "sensor.t_liv",
                    "valve_entities": ["switch.liv_1"],
                    "hydraulic_weight": 3.0,
                    "u_out_wk": 120.0,
                    "target_heat_c": 21.5,
                    "hvac_mode": "heat",
                },
                {
                    "id": "office",
                    "name": "Office",
                    "temp_entity": "sensor.t_off",
                    "valve_entities": ["switch.off_1"],
                    "hydraulic_weight": 2.0,
                    "u_out_wk": 80.0,
                    "target_heat_c": 21.0,
                    "hvac_mode": "off",
                },
            ],
            "tuning": {
                "always_on_weight": 0.0,
                "min_safe_flow_weight": 0.0,
                "sensor_unavailable_timeout_minutes": 15,
                "fallback_hysteresis_c": 0.3,
            },
        }
        entry = ConfigEntry("entry_fb", dict(base_data))
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.shadow_mode = False
        coord.season_mode = "heat"
        fb_sensor = bs_mod.HubFallbackProblemBinarySensor(coord, entry)

        # Office sensor unavailable > 15 min, but office is hvac_mode="off" -> ignored!
        coord.observer._last_seen_temp_ts["office"] = 0.0
        d_ok = await coord._async_update_data()
        coord.data = d_ok
        assert d_ok.fallback_active is False
        assert d_ok.fallback_reason == "ok"
        assert d_ok.degraded_zones == []
        assert fb_sensor.is_on is False
        assert [c for c in calls if c[0] == "persistent_notification"] == []

        # Zone in hvac_mode="cool" with stale sensor during season_mode="heat" -> ignored!
        coord.zone_hvac_modes["office"] = "cool"
        d_cool_ignored = await coord._async_update_data()
        coord.data = d_cool_ignored
        assert d_cool_ignored.fallback_active is False
        assert d_cool_ignored.fallback_reason == "ok"
        assert d_cool_ignored.degraded_zones == []
        assert fb_sensor.is_on is False
        assert [c for c in calls if c[0] == "persistent_notification"] == []
        coord.zone_hvac_modes["office"] = "off"

        # Living sensor goes unavailable past 15 min -> fallback ON + notification created
        calls.clear()
        states_map["sensor.t_liv"] = ("unavailable", {})
        coord.observer._last_seen_temp_ts["living"] = 0.0
        d_deg = await coord._async_update_data()
        coord.data = d_deg
        assert d_deg.fallback_active is True
        assert d_deg.fallback_reason == "sensor_unavailable"
        assert d_deg.degraded_zones == ["living"]
        assert fb_sensor.is_on is True
        assert fb_sensor.extra_state_attributes["degraded_zone_names"] == ["Living"]
        pn_create = [c for c in calls if c[0] == "persistent_notification" and c[1] == "create"]
        assert len(pn_create) == 1

        # Second identical tick -> NO duplicate notification spam
        calls.clear()
        d_deg2 = await coord._async_update_data()
        coord.data = d_deg2
        assert [c for c in calls if c[0] == "persistent_notification"] == []

        # Sensor returns -> fallback OFF + auto-dismiss notification
        calls.clear()
        states_map["sensor.t_liv"] = ("20.5", {})
        d_rec = await coord._async_update_data()
        coord.data = d_rec
        assert d_rec.fallback_active is False
        assert fb_sensor.is_on is False
        pn_dismiss = [c for c in calls if c[0] == "persistent_notification" and c[1] == "dismiss"]
        assert len(pn_dismiss) == 1

        # Inject optimizer exception -> must NOT raise, runs hysteresis fallback, opens living valve
        calls.clear()
        coord.last_valve_change_ts.clear()
        orig_decide = coord.optimizer.decide

        def _boom_decide(*args, **kwargs):
            raise RuntimeError("solver exploded")

        coord.optimizer.decide = _boom_decide
        d_err = await coord._async_update_data()
        coord.data = d_err
        assert d_err.fallback_active is True
        assert d_err.fallback_reason == "solver_error"
        assert d_err.consecutive_solver_errors == 1
        assert "solver exploded" in (d_err.solver_error or "")
        assert d_err.decision.recommended_valves["living"] is True
        assert d_err.decision.recommended_hp_offset_k is None
        assert d_err.decision.recommended_target_temp_c is None
        assert fb_sensor.is_on is True
        # Actuated valve switch turn_on despite solver error
        sw_on = [c for c in calls if c[0] == "switch" and c[1] == "turn_on"]
        assert any(c[2]["entity_id"] == "switch.liv_1" for c in sw_on)
        assert len([c for c in calls if c[0] == "persistent_notification" and c[1] == "create"]) == 1

        # Solver error while heating zone is in "eco" preset uses eco target without AttributeError
        calls.clear()
        coord.zone_preset_modes["living"] = "eco"
        coord.zone_eco_targets_heat["living"] = 19.0
        coord.last_valve_change_ts.clear()
        # Live temp is 20.5°C, above eco 19.0 + 0.3 => closes valve
        d_eco_err = await coord._async_update_data()
        coord.data = d_eco_err
        assert d_eco_err.fallback_active is True
        assert d_eco_err.fallback_reason == "solver_error"
        assert d_eco_err.decision.recommended_valves["living"] is False
        coord.zone_preset_modes["living"] = "comfort"

        # Inject observer exception -> also caught gracefully
        calls.clear()
        coord.optimizer.decide = orig_decide
        orig_obs = coord.observer.predict_and_update

        def _boom_obs(*args, **kwargs):
            raise ValueError("singular matrix")

        coord.observer.predict_and_update = _boom_obs
        d_obs_err = await coord._async_update_data()
        coord.data = d_obs_err
        assert d_obs_err.fallback_active is True
        assert d_obs_err.consecutive_solver_errors == 3
        assert "singular matrix" in (d_obs_err.solver_error or "")

        # Recover cleanly
        calls.clear()
        coord.observer.predict_and_update = orig_obs
        d_back = await coord._async_update_data()
        coord.data = d_back
        assert d_back.fallback_active is False
        assert d_back.consecutive_solver_errors == 0
        assert fb_sensor.is_on is False
        assert len([c for c in calls if c[0] == "persistent_notification" and c[1] == "dismiss"]) == 1

    asyncio.run(_run())


def test_default_hub_name_is_mpc():
    _install_ha_mocks({})
    const_mod = importlib.import_module("custom_components.hydronic_mpc.const")
    schemas_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")

    assert const_mod.DEFAULT_HUB_NAME == "MPC"
    captured = {}
    orig_req = schemas_mod.vol.Required

    def _capture_req(key, **kw):
        captured[key] = kw.get("default")
        return orig_req(key, **kw)

    schemas_mod.vol.Required = _capture_req
    try:
        schemas_mod.hub_form_schema({})
    finally:
        schemas_mod.vol.Required = orig_req
    assert captured.get(const_mod.CONF_HUB_NAME) == "MPC"


def test_climate_forecast_attribute():
    _install_ha_mocks({})
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")
    sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
    binary_mod = importlib.import_module("custom_components.hydronic_mpc.binary_sensor")
    models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")

    t0 = datetime(2026, 2, 10, 8, 0, tzinfo=timezone.utc)
    zone = models_mod.ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        target_heat_c=21.0,
    )
    est = models_mod.ZoneEstimate(
        zone_id="living",
        t_air=20.5,
        t_slab=22.0,
        d_bias_w=0.0,
        t_operative=20.7,
        solar_gain_w=0.0,
        ufh_power_w=0.0,
        internal_gain_w=0.0,
        u_out_scale=1.0,
        solar_mult=1.0,
        dew_point_c=11.34,
    )
    decision = models_mod.ControlDecision(
        season_mode="heating",
        recommended_valves={"living": True},
        dew_point_locked={"living": False},
        predicted_6h_peak_c={"living": 21.1},
        coast_6h_peak_c={"living": 20.9},
        active_flow_fraction=1.0,
        predicted_trajectory_c={"living": [20.7, 20.85, 21.0]},
        trajectory_step_minutes=30,
    )
    coord = SimpleNamespace(
        entry=SimpleNamespace(entry_id="e1"),
        data=SimpleNamespace(
            timestamp_utc=t0,
            estimates={"living": est},
            decision=decision,
        ),
        shadow_mode=False,
        zone_device_info=lambda z: {},
        zone_preset_modes={"living": "comfort"},
        zone_hvac_modes={"living": "heat"},
        zone_schedule_sources={},
        zone_next_schedule_change={},
        get_zone_preset_temp=lambda zid, mode, preset: 19.0,
        has_cooling_capability=False,
    )
    entry = SimpleNamespace(entry_id="e1")
    clim = climate_mod.HydronicZoneClimate(coord, entry, zone)
    assert set(clim.extra_state_attributes.keys()) == {
        "effective_lower_target_c",
        "effective_upper_target_c",
        "schedule_source",
        "next_schedule_change",
        "sensor_healthy",
    }

    fc_sensor = sensor_mod.ZoneDiagnosticSensor(coord, entry, zone, "mpc_forecast")
    assert fc_sensor.native_value == 21.1
    attrs = fc_sensor.extra_state_attributes
    assert attrs["coast_6h_peak_c"] == 20.9
    assert len(attrs["forecast"]) == 3
    assert attrs["forecast"][0] == {"datetime": t0.isoformat(), "temperature": 20.7}
    assert attrs["forecast"][1] == {
        "datetime": (t0 + timedelta(minutes=30)).isoformat(),
        "temperature": 20.85,
    }
    assert attrs["forecast"][2] == {
        "datetime": (t0 + timedelta(minutes=60)).isoformat(),
        "temperature": 21.0,
    }

    # Dew-point attribute moved to dew_point_guard_active binary sensor
    dp_bs = binary_mod.ZoneValveBinarySensor(coord, entry, zone, "dew_point_guard_active")
    assert dp_bs.extra_state_attributes == {"dew_point_c": 11.34}
    rv_bs = binary_mod.ZoneValveBinarySensor(coord, entry, zone, "recommended_valve")
    assert rv_bs.extra_state_attributes == {}

    # Empty when no heating trajectory is present
    coord.data.decision = models_mod.ControlDecision(
        season_mode="off",
        recommended_valves={"living": False},
        dew_point_locked={"living": False},
        predicted_6h_peak_c={"living": 20.7},
        active_flow_fraction=0.0,
    )
    assert fc_sensor.extra_state_attributes["forecast"] == []


def test_valve_exercise_tuning_schema_and_climate_idle():
    _install_ha_mocks({})
    from datetime import datetime, timezone
    from types import SimpleNamespace

    climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")
    models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
    schemas_mod = importlib.import_module("custom_components.hydronic_mpc.config_schemas")

    assert "valve_exercise" in schemas_mod.TUNING_SECTION_KEYS
    tuning = models_mod.TuningConfig.from_dict(
        {
            "valve_exercise_enabled": False,
            "valve_exercise_interval_days": 99,
            "valve_exercise_duration_minutes": 1,
        }
    )
    assert tuning.valve_exercise_enabled is False
    assert tuning.valve_exercise_interval_days == 30
    assert tuning.valve_exercise_duration_minutes == 5

    defaults = models_mod.TuningConfig().to_dict()
    schema = schemas_mod.tuning_schema(defaults, has_curve_ctrl=False, has_cooling=False)
    assert "valve_exercise" in schema

    # Climate entity reports IDLE during an anti-seize valve exercise pulse
    zone = models_mod.ZoneConfig(
        id="living",
        name="Living",
        temp_entity="sensor.t_liv",
        valve_entities=["switch.v_liv"],
        target_heat_c=21.0,
    )
    decision = models_mod.ControlDecision(
        season_mode="off",
        recommended_valves={"living": True},
        dew_point_locked={"living": False},
        predicted_6h_peak_c={"living": 22.0},
        active_flow_fraction=0.0,
        reason="valve_exercise",
        zone_reasons={"living": "valve_exercise"},
    )
    tel = models_mod.TelemetrySnapshot(
        timestamp_utc=datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc),
        outdoor_temp=25.0,
        zone_temps={"living": 23.0},
        zone_humidities={},
        valve_open={"living": True},
        hp_heat_output_w=0.0,
        flow_in_temp=22.0,
        flow_out_temp=22.0,
        compressor_on=True,
        hp_status="heating",
    )
    coord = SimpleNamespace(
        entry=SimpleNamespace(entry_id="e1"),
        data=SimpleNamespace(decision=decision, telemetry=tel),
        shadow_mode=False,
        zone_device_info=lambda z: {},
        zone_preset_modes={"living": "comfort"},
        zone_hvac_modes={"living": "heat"},
        get_zone_preset_temp=lambda zid, mode, preset: 21.0,
        has_cooling_capability=False,
    )
    entity = climate_mod.HydronicZoneClimate(coord, SimpleNamespace(entry_id="e1"), zone)
    assert entity.hvac_action == climate_mod.HVACAction.IDLE


def test_valve_exercise_storage_and_no_dwell_lock():
    from datetime import datetime, timezone

    states_map = {
        "sensor.t_liv": ("22.0", {}),
        "switch.v_liv": ("off", {}),
    }

    async def _run():
        HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            entry_id="ve_test",
            data={
                "hub_name": "MPC",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "valve_entities": ["switch.v_liv"],
                        "normally_closed": True,
                    }
                ],
                "tuning": {},
            },
        )
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        coord.last_valve_change_ts = {"living": 100.0}
        coord.last_valve_open_ts = {"living": 200.0}
        await coord.async_save_storage()

        coord2 = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord2.async_load_storage()
        assert coord2.last_valve_open_ts == {"living": 200.0}

        # Exercising a valve switches the relay ON, updates last_valve_open_ts,
        # and does NOT overwrite last_valve_change_ts.
        decision = models_mod.ControlDecision(
            season_mode="off",
            recommended_valves={"living": True},
            dew_point_locked={"living": False},
            predicted_6h_peak_c={"living": 22.0},
            active_flow_fraction=0.0,
            reason="valve_exercise",
            zone_reasons={"living": "valve_exercise"},
        )
        tel = models_mod.TelemetrySnapshot(
            timestamp_utc=datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc),
            outdoor_temp=25.0,
            zone_temps={"living": 22.0},
            zone_humidities={},
            valve_open={"living": False},
            hp_heat_output_w=0.0,
            flow_in_temp=22.0,
            flow_out_temp=22.0,
            compressor_on=False,
            hp_status="idle",
        )
        now_ts = 500_000.0
        coord2.shadow_mode = False
        saved = await coord2._apply_decision(decision, tel, now_ts)
        assert saved is True
        assert coord2.last_valve_open_ts["living"] == now_ts
        assert coord2.last_valve_change_ts["living"] == 100.0

    asyncio.run(_run())


def test_startup_guard_stop_flush_humidity_persistence_and_climate_fixes():
    """Verify HA startup write-guard, stop flush, humidity fallback, pruning, rounding, climate, and harvest lookback."""
    from datetime import datetime, timezone
    from unittest.mock import patch

    states_map = {
        "sensor.t_out": ("5.0", {}),
        "sensor.t_liv": ("21.0", {}),
        "sensor.rh_liv": ("58.0", {}),
        "switch.v_liv": ("off", {}),
        "binary_sensor.comp": ("on", {}),
        "sensor.hp_status": ("idle", {}),
    }
    HomeAssistant, ConfigEntry = _install_ha_mocks(states_map)

    async def _run():
        coord_mod = importlib.import_module("custom_components.hydronic_mpc.coordinator")
        climate_mod = importlib.import_module("custom_components.hydronic_mpc.climate")
        models_mod = importlib.import_module("custom_components.hydronic_mpc.engine.models")
        ep_mod = importlib.import_module("custom_components.hydronic_mpc.engine.episodes")
        core_mod = importlib.import_module("homeassistant.core")
        Store = coord_mod.Store
        Store._MEM.clear()

        hass = HomeAssistant(states_map)
        entry = ConfigEntry(
            entry_id="resilience_test",
            data={
                "hub_name": "MPC",
                "outdoor_temp_entity": "sensor.t_out",
                "compressor_entity": "binary_sensor.comp",
                "hp_status_entity": "sensor.hp_status",
                "heat_source_type": "boiler",
                "zones": [
                    {
                        "id": "living",
                        "name": "Living",
                        "temp_entity": "sensor.t_liv",
                        "humidity_entity": "sensor.rh_liv",
                        "valve_entities": ["switch.v_liv"],
                        "normally_closed": True,
                        "target_heat_c": 21.0,
                        "eco_heat_c": 20.2,
                    }
                ],
                "tuning": {},
            },
        )
        # Seed storage with stale zone ID + float-noisy eco temp + persisted humidity
        Store._MEM[f"hydronic_mpc_state_{entry.entry_id}"] = {
            "last_valve_change_ts": {"living": 123.0, "removed_zone": 999.0},
            "last_valve_open_ts": {"living": 456.0, "removed_zone": 888.0},
            "zone_eco_targets_heat": {"living": 20.200000000000003},
            "last_valid_zone_humidities": {"living": 61.5, "removed_zone": 40.0},
        }
        coord = coord_mod.HydronicMPCCoordinator(hass, entry)
        await coord.async_load_storage()

        # Stale zone IDs pruned & preset temp rounded
        assert "removed_zone" not in coord.last_valve_change_ts
        assert "removed_zone" not in coord.last_valve_open_ts
        assert coord.get_zone_preset_temp("living", "heat", "eco") == 20.2
        assert repr(coord.get_zone_preset_temp("living", "heat", "eco")) == "20.2"
        assert coord._last_valid_zone_humidities == {"living": 61.5}

        # Humidity falls back to last valid reading when sensor is temporarily unavailable
        hass.states._m["sensor.rh_liv"] = ("unknown", {})
        tel = coord._build_telemetry_snapshot(
            datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc), 1000.0, 5.0, None, None
        )
        assert tel.zone_humidities["living"] == 61.5

        # Startup guard: defer actuator writes when CoreState is not running
        hass.state = core_mod.CoreState.starting
        coord.shadow_mode = False
        decision = models_mod.ControlDecision(
            season_mode="heating",
            recommended_valves={"living": True},
            dew_point_locked={"living": False},
            predicted_6h_peak_c={"living": 21.0},
            active_flow_fraction=1.0,
            reason="heating_demand",
            zone_reasons={"living": "heating_demand"},
        )
        saved_boot = await coord._apply_decision(decision, tel, 1000.0)
        assert saved_boot is False
        assert hass.services.calls == []

        # Listeners register EVENT_HOMEASSISTANT_STOP & EVENT_HOMEASSISTANT_STARTED separately
        # and clear each one-shot unsub when fired so teardown won't re-unsubscribe it.
        coord.async_setup_listeners()
        assert coord._unsub_ha_stop is not None
        assert coord._unsub_ha_started is not None
        coord._last_valid_zone_humidities["living"] = 63.0
        await hass.bus.async_fire("homeassistant_stop")
        assert coord._unsub_ha_stop is None
        assert Store._MEM[f"hydronic_mpc_state_{entry.entry_id}"]["last_valid_zone_humidities"]["living"] == 63.0
        await hass.bus.async_fire("homeassistant_started")
        assert coord._unsub_ha_started is None
        coord.async_teardown_listeners()
        assert coord._unsub_ha_stop is None
        assert coord._unsub_ha_started is None

        # Running state allows normal actuation
        hass.state = core_mod.CoreState.running
        saved_run = await coord._apply_decision(decision, tel, 1005.0)
        assert saved_run is True
        assert any(c[0] == "switch" and c[1] == "turn_on" for c in hass.services.calls)

        # Zone forecast sensor excludes forecast from recorder and climate uses is_heating_active for non-Luxtronik sources
        sensor_mod = importlib.import_module("custom_components.hydronic_mpc.sensor")
        assert sensor_mod.ZoneDiagnosticSensor._unrecorded_attributes == frozenset({"forecast"})
        cl = climate_mod.HydronicZoneClimate(coord, entry, coord.system_config.zones[0])
        # gas_boiler with compressor_on=True and hp_status="idle" -> still check is_heating_active:
        # idle status returns IDLE; empty status with active_on=True returns HEATING.
        tel_boiler = models_mod.TelemetrySnapshot(
            timestamp_utc=datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc),
            outdoor_temp=5.0,
            zone_temps={"living": 21.0},
            zone_humidities={"living": 63.0},
            valve_open={"living": True},
            hp_heat_output_w=0.0,
            flow_in_temp=40.0,
            flow_out_temp=35.0,
            compressor_on=True,
            hp_status="",
            has_active_entity=True,
            has_status_entity=False,
        )
        coord.data = coord_mod.CoordinatorData(
            estimates={},
            decision=decision,
            telemetry=tel_boiler,
            timestamp_utc=tel_boiler.timestamp_utc,
            hp_writes_today=0,
            weather=None,  # type: ignore[arg-type]
        )
        assert cl.hvac_action == "heating"

        # Executor offload called during _async_update_data
        exec_calls = []

        async def _tracking_exec(fn, *args):
            exec_calls.append(fn)
            return fn(*args)

        hass.async_add_executor_job = _tracking_exec
        await coord._async_update_data()
        assert len(exec_calls) == 1

        # Empty golden episode library retains 10-day harvest lookback; populated uses 3 days
        harvest_days = []

        async def _fake_harvest(_hass, _coord, *, days=10):
            harvest_days.append(days)

        coord._tick_count = 3
        coord.episode_library.last_harvest_ts = 100.0
        coord.episode_library.episodes = []
        with patch(
            "custom_components.hydronic_mpc.calibration.async_harvest_golden_episodes",
            side_effect=_fake_harvest,
        ):
            coord._maybe_schedule_harvest(100.0 + 90000.0, False)
            await asyncio.sleep(0)
            coord._harvest_in_progress = False
            coord.episode_library.episodes = [object()]  # type: ignore[list-item]
            coord._maybe_schedule_harvest(100.0 + 90000.0, False)
            await asyncio.sleep(0)
        assert harvest_days == [10, 3]

    asyncio.run(_run())


def test_gain_history_binning_carries_forward_mid_bin_transitions():
    """Mid-bin state transitions in _bin_state_step_points and _bin_power_points carry forward."""
    _install_ha_mocks({})
    gh_mod = importlib.import_module("custom_components.hydronic_mpc.gain_history")

    t0 = 1_700_000_000.0
    grid = [t0 + i * 1800.0 for i in range(4)]  # 4 x 30-min bins

    # First event occurs mid-bin 0 (t0 + 600s -> on), no further events in bins 1..3
    pts_step = [(t0 + 600.0, "on", {})]
    binned_step = gh_mod._bin_state_step_points(
        pts_step, grid, ["on"], 2800.0, bin_s=1800.0
    )
    # Bin 0: on for 1200/1200 valid_dur -> 2800.0; bins 1..3 must carry forward 2800.0
    assert binned_step == [2800.0, 2800.0, 2800.0, 2800.0]

    # Power sensor transitions mid-bin 1 from 0 W to 400 W
    pts_pow = [
        (t0, "0", {"unit_of_measurement": "W"}),
        (t0 + 1800.0 + 900.0, "400", {"unit_of_measurement": "W"}),
    ]
    binned_pow = gh_mod._bin_power_points(
        pts_pow, grid, convert_kw=True, assume_kw=False, bin_s=1800.0
    )
    assert binned_pow[0] == 0.0
    assert abs(binned_pow[1] - 200.0) < 1e-6
    assert binned_pow[2] == 400.0
    assert binned_pow[3] == 400.0













