# Hydronic Coupled MPC

[![HACS Custom](https://img.shields.io/badge/HACS-Custom-41BDF5.svg)](https://github.com/hacs/integration)
[![Version](https://img.shields.io/badge/version-v0.1.0-blue.svg)](https://github.com/Bawt818/ha-hydronic-mpc)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

> [!WARNING]
> **Early Development (`v0.1.0`):** This integration is under active development and has not yet been thoroughly field-tested across diverse installations. It has primarily been developed and validated on a single fixed-speed ground-source heat pump (Luxtronik) with hydronic underfloor heating and always-open bathroom/hallway loops. Configuration options, entity schemas, and controller behavior may still change. Always start in **Shadow Mode** (enabled by default) before allowing live valve or heat-pump control.

Centralized **Model Predictive Control (MPC)** custom integration for Home Assistant, designed for hydronic underfloor heating (UFH) and optional passive and active cooling.

Instead of letting each room thermostat toggle manifold actuators blindly, **Hydronic Coupled MPC** models the coupled thermal physics of all zones together, looks ahead over an 8-hour weather, solar, and PV horizon, and coordinates manifold valves—and optionally your heat pump's target curve offset—every 5 minutes.

> [!TIP]
> **Start Minimal, Auto-Calibrate Later:** The configuration menu has many options, which can look intimidating at first—but **most of them are completely optional**. To get started, you only need your core heat source sensors, an outdoor temperature & weather forecast entity, and each room's temperature sensor, valve switch, floor area, and floor finish (loop weights auto-estimate from area or can be entered from rotameters). After a few days of Recorder history—or immediately if history already exists—run **Configure → Auto-Calibrate Model from History** to fit hydraulic weights, heat loss, solar gain, and baseline gains automatically.

---

## How It Works

Every 5 minutes (plus event-driven refreshes on compressor/status changes), the integration runs a two-stage pipeline in pure Python with zero external runtime dependencies:

```mermaid
flowchart LR
    A["HA Telemetry & Forecasts<br/>(Temps, Valves, HP, Weather, PV)"] --> B["Coupled 3N EKF Observer<br/>(T_air, T_slab, d_bias + online adaptation)"]
    B --> C["8-Hour Horizon MPC Optimizer<br/>(30-min steps, solar & schedule lookahead)"]
    C --> D["Shadow Mode (Default)<br/>Recommended Valves & Diagnostics"]
    C -. "When Shadow Mode OFF" .-> E["Live Control<br/>Manifold Relays & Optional HP Curve Nudge"]
```

1. **Coupled 2-Node Extended Kalman Filter (EKF) Observer**
   - Tracks air temperature ($T_{\text{air}}$), concrete slab temperature ($T_{\text{slab}}$), and unmeasured heat disturbance bias ($d_{\text{bias}}$) for every zone.
   - Models inter-room thermal conductance, orientation-aware solar heat gain through windows (azimuth, tilt, overhangs, side-wall shading, and motorized shutter attenuation), and mapped internal gains.
   - Online adaptation learns each zone's effective envelope heat-loss factor (`u_out_scale`) and solar multiplier (`solar_mult`) while tracking multi-horizon open-loop prediction MAEs (`30m`, `1h`, `2h`, `4h`).

2. **8-Hour Horizon MPC Optimizer**
   - Evaluates feasible valve combinations over an 8-hour forecast (30-minute steps) using **operative temperature** (a comfort blend of air temperature, slab temperature, cold-wall/window radiant chill, and optional humidity).
   - Enforces minimum active hydraulic flow, minimum valve dwell times, and mid-cycle switching stability to protect compressor longevity and hydraulic balance.

---

## Key Features

- **Built-In Auto-Calibration from History:** Pure-Python reverse-mode adjoint system identification fits hydraulic weights, outdoor heat loss, baseline internal gains, solar gain (even before adding Windows), couplings, pass-through links, and regularized thermal mass from HA Recorder history—with held-out validation, dry-run inspection (`hydronic_mpc.calibrate_model`), and 1-click rollback.
- **Shadow Mode First:** Starts in read-only Shadow Mode, publishing recommended valves (`binary_sensor`), zone climates (`climate`), and full diagnostics without toggling any physical relays or heat-pump settings.
- **Unified Scheduling & Presets:** Auto-discovers enabled **HACS Scheduler Card** schedules targeting zone climates, supports native Home Assistant `schedule.*` helpers, and exposes per-zone `Comfort` / `Eco` temperature `number` entities.
- **Adaptive Cold-Weather Setback & Morning Solar Forgiveness:** Scales night/Eco setbacks in freezing weather (configurable per zone) and avoids unnecessary morning heating when solar gain is about to warm the room.
- **Daytime PV Pre-Charging & Dynamic Pricing:** Stores surplus PV energy or cheap off-peak/spot electricity in the concrete slab within configurable temperature caps, and coasts through expensive price peaks.
- **Optional Heat-Pump Curve Nudging:** Bounded adjustment of the heat pump's target curve offset for mild-weather overheat suppression, PV pre-charge boost, and brine-drop long-cycle trimming—protected by daily write budgets, cooldowns, and hysteresis.
- **Passive & Active Cooling + Dew-Point Guard:** Supports passive brine cooling and active ASHP cooling with optional per-zone dew-point condensation lockout and PV pre-cool bias.
- **Anti-Seize Valve Exercise:** Automatically pulses idle zone valves weekly during summer (5 min default) to prevent stuck manifold pins, while strictly skipping active cooling and defrost.
- **Radiant Heat Sources (Fireplace / Stove):** Optional radiant internal gains with slab/air split, 45-minute thermal-tail EMA, and operative-temperature MRT boost.
- **Built-In Diagnostics Export:** Native Home Assistant *Download diagnostics* JSON snapshot (with coordinates redacted) for fast troubleshooting.

---

## Current Status, Limitations & Roadmap

### What Works Today (`v0.1.0`)

- **Fixed-speed (On/Off) and inverter (modulating) heat pumps** (GSHP and ASHP—including two-regime inverter control with low-load batching fallback, Regime A hydraulic slew-rate smoothing & emitter-area COP penalty, temperature-scaled ASHP `P_min`, 4-tier live thermal-output estimation, ASHP defrost flow floor & frosting-aware boost capping, unified COP × dynamic-price thermal-cost shifting, optional direct target water-temp control, and active/passive cooling with dew-point guard) in **no-buffer (direct)** or **series return-buffer** hydraulic layouts.
- **Systems with Always-Open Zones (AOZ)** (recommended) as well as **0-AOZ installations** using software minimum-flow protection (`min_safe_flow_weight`, `always` / `when_active` modes), a Hub **`Thermal Demand`** binary sensor, and bounded bidirectional curve-offset tracking when `always_on_weight = 0`.
- **Mixed-control installations** via **Uncontrolled Zones**—externally managed rooms (wall thermostat / TRV with a `switch`, `binary_sensor`, or `climate` entity) whose live open/closed hydraulic weights are tracked for accurate EKF power sharing and soft small-zone batching without MPC actuating them.
- Initial thermal parameter estimation from floor area and finish, combined with **built-in historical Auto-Calibration** (`Configure → Auto-Calibrate Model from History` / `hydronic_mpc.calibrate_model`) and bounded online EKF adaptation (`u_out_scale`, `solar_mult`).
- Full UI config & options flows, Shadow Mode, scheduling, PV pre-charging, dynamic electricity pricing (forecast & binary tariffs), optional curve nudging, brine-drop trim, post-DHW alignment, and passive cooling + dew-point guard.

### Known Limitations & Planned Before Stable Release

> [!CAUTION]
> **0-AOZ Physical Safety Warning:** Running with zero always-open loops (`always_on_weight = 0`)—**especially with Normally Closed (NC) manifold actuators** and no parallel buffer or mechanical differential bypass valve—is **strongly discouraged**. Software in Home Assistant cannot act as a safety-rated hydraulic interlock during a power outage, HA restart, or relay fault. Always maintain a physical hydraulic safeguard (unvalved AOZ loops, Normally Open actuators on bypass loops, a calibrated differential bypass valve, or a parallel buffer).

> [!IMPORTANT]
> Please review these remaining roadmap items before deploying live control:

- **Unmonitored Externally Controlled Loops:** Uncontrolled Zones require at least one HA state entity (`switch`, `binary_sensor`, or `climate`) so Hydronic MPC knows when those loops are open. Loops driven by completely unmonitored dumb wall thermostats should be approximated inside `always_on_weight`.
- **Additional Heat Pump & Buffer Topologies (Planned):** Native support for **joint supply-temp-first MPC** and **parallel buffers / low-loss headers** (decoupled secondary-loop heat estimation) is planned—see [System Compatibility & Requirements](docs/getting-started.md#system-compatibility--requirements) for the full breakdown.

---

## Installation

### Option 1: HACS (Recommended)

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Bawt818&repository=ha-hydronic-mpc&category=integration)

1. Open **HACS → Integrations** in Home Assistant.
2. Click the **⋮** menu (top right) → **Custom repositories**.
3. Add `https://github.com/Bawt818/ha-hydronic-mpc` with category **Integration**.
4. Search for **Hydronic Coupled MPC**, click **Download**, and restart Home Assistant.
5. Go to **Settings → Devices & Services → Add Integration** and search for **Hydronic Coupled MPC**.

### Option 2: Manual Installation

1. Copy `custom_components/hydronic_mpc` into your Home Assistant `config/custom_components/hydronic_mpc` directory.
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration** and search for **Hydronic Coupled MPC**.

> [!NOTE]
> Requires **Home Assistant 2024.10.0** or newer. After installation, follow the [Getting Started & Shadow Mode Checklist](docs/getting-started.md) before disabling Shadow Mode.

---

## Dashboard Example (ApexCharts Card)

If you have the [ApexCharts Card](https://github.com/RomRider/apexcharts-card) installed via HACS, paste this card into a dashboard to plot **Operative Temp**, **Effective Lower/Upper Target**, **Simulated Slab Temp**, the 8-hour **MPC Forecast** (populated in heating mode), and **Valve State** on one timeline. Replace `living_room` with your zone slug.

```yaml
type: custom:apexcharts-card
header:
  show: true
  title: Living Room — Hydronic MPC
graph_span: 24h
span:
  end: hour
  offset: +8h
now:
  show: true
  label: Now
yaxis:
  - id: temp
    decimals: 1
    apex_config:
      title:
        text: °C
  - id: valve
    show: false
    min: 0
    max: 1
series:
  - entity: climate.mpc_living_room
    name: Operative Temp
    attribute: operative_temperature
    yaxis_id: temp
    extend_to: now
    stroke_width: 2
    color: "#3b82f6"
  - entity: climate.mpc_living_room
    name: Effective Upper Target
    attribute: effective_upper_target_c
    yaxis_id: temp
    curve: stepline
    extend_to: now
    stroke_width: 1.5
    stroke_dash: 3
    color: "#10b981"
  - entity: climate.mpc_living_room
    name: Effective Lower Target
    attribute: effective_lower_target_c
    yaxis_id: temp
    curve: stepline
    extend_to: now
    stroke_width: 1.5
    stroke_dash: 3
    color: "#14b8a6"
  - entity: sensor.mpc_living_room_slab_temperature
    name: Simulated Slab Temp
    yaxis_id: temp
    extend_to: now
    stroke_width: 2
    color: "#f59e0b"
  - entity: climate.mpc_living_room
    name: MPC Forecast
    yaxis_id: temp
    extend_to: false
    stroke_width: 2
    stroke_dash: 5
    color: "#8b5cf6"
    show:
      in_header: false
      legend_value: false
    data_generator: |
      const fc = entity.attributes.forecast || [];
      return fc.map((p) => [new Date(p.datetime).getTime(), p.temperature]);
  - entity: binary_sensor.mpc_living_room_recommended_valve
    name: Valve State
    yaxis_id: valve
    type: area
    curve: stepline
    extend_to: now
    stroke_width: 0
    opacity: 0.18
    color: "#ef4444"
    show:
      in_header: false
      legend_value: false
    transform: "return x === 'on' ? 1 : 0;"
```

---

## Documentation

| Guide | What It Covers |
| :--- | :--- |
| [**Getting Started**](docs/getting-started.md) | Hardware/topology compatibility matrix, minimal vs. optional sensors, initial setup wizard, and the 3–7 day Shadow Mode onboarding checklist. |
| [**Configuration Reference**](docs/configuration.md) | Complete UI reference for all 8 Options menus (Hub, Zones, Windows & Shutters, Internal Gains, Inter-Room Couplings, Schedule & PV, Optimizer & Safety Tuning, and Auto-Calibrate). |
| [**Scheduling & PV Pre-Charging**](docs/scheduling-and-pv.md) | Comfort/Eco presets, HACS Scheduler Card auto-discovery vs. HA `schedule.*` helpers, adaptive cold-weather setback, morning solar forgiveness, and daytime PV pre-charging. |
| [**Entities & Dashboards**](docs/entities-and-dashboards.md) | Complete catalog of Hub & Zone entities, attributes, all `decision_reason` codes, and copy-pasteable native HA + optional Scheduler Card dashboard YAML. |
| [**Tuning, Advanced Features & Troubleshooting**](docs/tuning-and-advanced.md) | Hydraulic protection, bounded HP curve nudging, brine-drop trim, post-DHW alignment, passive cooling & dew-point guard, expert weights, and FAQ. |
| [**Architecture & Thermal Physics**](docs/architecture.md) | Deep dive into the 5-minute control loop, coupled 2-node thermal model, operative temperature & radiant chill, 3N EKF observer, 8-hour MPC optimizer, and built-in historical auto-calibration. |

---

## Development & Testing

To run the unit and mocked Home Assistant integration test suite locally:

```bash
PYTHONPATH=. pytest -v tests
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
