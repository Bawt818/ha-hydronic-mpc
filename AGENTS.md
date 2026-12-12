# Hydronic Coupled MPC (`hydronic_mpc`)

## Context Hygiene
- Home Assistant custom integration for coupled hydronic UFH MPC.
- Avoid reading unrelated files or full large test files (`tests/test_optimizer.py` ~196 KB, `tests/test_ha_integration.py` ~155 KB); use targeted `grep` and line-range reads.

## Module Map
- `custom_components/hydronic_mpc/engine/`: `models.py` (configs/snapshots), `solar.py` (clear/cloudy irradiance + PV), `thermal.py` (2R2C zone physics), `observer.py` (coupled EKF, `d_bias`, online `u_out_scale`/`solar_mult` adaptation), `optimizer.py` + `mpc/` (rollout & valve/HP control), `calibration.py` (offline fitting), `comfort.py`, `schedule.py`, `gain_persistence.py`.
- `custom_components/hydronic_mpc/`: `coordinator.py` (HA loop + `.storage/hydronic_mpc_state_<entry_id>`), `config_flow.py` + `config_schemas.py`, `sensor.py` / `binary_sensor.py` / `climate.py` / `number.py` / `select.py` / `switch.py`, `__init__.py` + `services.yaml`, `weather.py`, `telemetry.py`.
- `docs/`: `getting-started.md`, `configuration.md`, `architecture.md`, `scheduling-and-pv.md`, `entities-and-dashboards.md`, `tuning-and-advanced.md`.

## Testing
- Run from repo root (`/home/kuba/Documents/antigravity/HomeAssistant/ha-hydronic-mpc`).
- Targeted tests importing HA/integration modules (`test_thermal_observer.py`, etc.) **must include `tests/test_ha_integration.py` first** so lightweight HA/`voluptuous` mocks are installed:
  `python3 -m pytest tests/test_ha_integration.py tests/test_<target>.py -q`
- Pure-engine tests (`test_solar.py`, `test_calibration.py`, `test_linalg.py`, `test_comfort.py`, `test_schedule.py`) can run directly.
- Full suite: `python3 -m pytest tests/ -q`.

## Workflow & Conventions
- Split changes into logical local git commits on `main`; do **not** push unless explicitly requested.
- Update relevant `docs/*.md` whenever user-facing behavior, entities, config options, or services change.
