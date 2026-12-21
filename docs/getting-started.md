# Getting Started

[← Back to README](../README.md) | [Next: Configuration Reference →](configuration.md)

This guide walks you through hardware compatibility, required vs. optional sensors, installation, initial setup, and safely validating the controller in **Shadow Mode** before enabling live valve control.

> [!TIP]
> **You do not need to configure everything on day one.** Most options in the integration (windows, shutters, internal gains, inter-room couplings, PV telemetry, curve nudging, brine trim, post-DHW alignment, expert weights) are **optional accuracy refinements**. Start with the minimal baseline below, run in Shadow Mode for a few days, and layer in optional features only if you want extra precision.

---

## System Compatibility & Requirements

### 0. Baseline (Required for Every System)

- **Required:**
  - **Per controlled zone:** room air temperature (`sensor.*`), one or more actuator relay switches (`switch.*`), rough floor area (m²), and floor finish (`tile`, `mixed`, `hardwood`, `carpet`). Relative hydraulic loop weight is optional (auto-estimated from floor area if omitted, or refine later with **Auto-Calibrate**).
  - **House / Hub:** outdoor temperature (`sensor.*`), hourly weather forecast (`weather.*`), heat pump compressor running indicator (`binary_sensor.*`), heat pump status sensor (`sensor.*`, to distinguish heating from domestic hot water), and supply/return temperatures (`sensor.*`).
- **Universal Optional Bonuses:**
  - Per-zone humidity (`sensor.*`) → relative-humidity comfort adjustment + passive cooling dew-point guard.
  - Windows + shutter `cover.*` → orientation-aware solar gain prediction + shutter radiant-chill reduction.
  - Internal heat gain entities (fireplace, oven, server/PC, etc.) → proactive overheat avoidance.
  - PV power / grid export / PV forecast → daytime PV pre-charging into concrete slabs.
  - Heat pump curve / target offset (`number.*`) → bounded overheat suppression & PV/underheat boost.
  - HACS Scheduler Card / Home Assistant `schedule.*` helpers → per-zone Comfort/Eco schedules.

### 1. Heat Source Types

During Step 1 of the setup wizard, you choose your primary heat source (`heat_source_type`), which tailors the required sensors, default settings, and available tuning sections:

| Heat Source | Key | Status | Required Telemetry | Optional / Heat-Source Features |
| :--- | :--- | :--- | :--- | :--- |
| **Fixed-Speed GSHP** | `gshp_fixed` | **Supported** *(primary test platform)* | `compressor_entity` (`binary_sensor`), `hp_status_entity`, `outdoor_temp_entity` | • Brine inlet temp → rolling-fatigue cycle shaper<br>• `cooling_active_entity` + `flow_in_temp` → passive cooling + `1.5 °C` default dew-point guard |
| **Inverter GSHP** | `gshp_inverter` | **Supported** | `compressor_entity` (`binary_sensor` or numeric Hz/RPM; optional if `hp_modulation_entity` or `hp_elec_power_entity` is set), `hp_status_entity`, `outdoor_temp_entity` | • `min_hp_power_w` modulation floor with power-aware hydraulic relaxation<br>• 4-tier live heat-output cascade (`hp_heat_output_w` → `flow_rate × ΔT` → `hp_elec_power_w × COP` → `modulation_pct × nominal`)<br>• Flow-referenced target temp (`flow`), modulating curve control, passive cooling + `1.5 °C` default dew-point guard |
| **Inverter / Fixed-Speed ASHP** | `ashp_inverter`, `ashp_fixed` | **Supported** | `compressor_entity` (`binary_sensor`, or numeric Hz/RPM / derived from modulation or electric power on `ashp_inverter`), `hp_status_entity`, `outdoor_temp_entity` | • Defrost handling (`hp_defrost_entity` or `hp_status` defrost → 0 W observer pause, cycle-timer preservation & valve flow-hold)<br>• Hourly outdoor-temp Carnot COP shifting (preferring warmer afternoon hours)<br>• Active cooling + `2.0 °C` default dew-point guard & PV pre-cool bias<br>• Inverter modulation floor & 4-tier heat-output cascade (`ashp_inverter`) |
| **Conventional Boiler** | `boiler` | **Groundwork** | Burner/heating active entity (`binary_sensor`/`switch`) **OR** `flow_in_entity` + `flow_out_entity` ($\Delta T \ge 1.5\text{ K}$ at $\ge 25\text{ °C}$), plus `outdoor_temp_entity` | • Optional status sensor (excludes DHW), boiler curve offset |
| **District / Shared Central Plant** | `district_shared` | **Groundwork** | Manifold circulation pump entity (`binary_sensor`/`switch`) **OR** `flow_in_entity` + `flow_out_entity` ($\Delta T \ge 1.5\text{ K}$ at $\ge 25\text{ °C}$), plus `outdoor_temp_entity` | • No curve control or cooling; defaults `min_safe_flow_mode` to `when_active` |

### 2. Compressor: Fixed-Speed (On/Off) vs. Inverter (Modulating)

| Compressor Type | Status | Required (beyond baseline) | Optional / Bonus Features |
| :--- | :--- | :--- | :--- |
| **Fixed-Speed (On/Off)** | **Supported** | • **`compressor_on`** (`binary_sensor.*`)<br>• **`hp_status`** (to exclude DHW from UFH heat)<br>• **`nominal_hp_power_w`** (static config value works fine if no live meter exists) | • **Live thermal output (`hp_heat_output_w`)** → more accurate as brine/flow temps drift<br>• **`flow_in` / `flow_out` + `hp_target_temp`** → required return temp & curve nudges |
| **Inverter (Modulating)** | **Supported** | • **Running state** (`compressor_entity` as `binary_sensor` or numeric Hz/RPM, or auto-derived from `hp_modulation_entity` / `hp_elec_power_entity`)<br>• **`hp_status`** (to exclude DHW & defrost)<br>• **`min_hp_power_w` & `nominal_hp_power_w`** so optimizer knows modulation floor<br>• **One live heat-output source:**<br>&nbsp;&nbsp;1. Direct **`hp_heat_output_w`** *(best)*<br>&nbsp;&nbsp;2. `flow_in` + `flow_out` + `hp_flow_rate_entity`<br>&nbsp;&nbsp;3. `hp_elec_power_entity` × Carnot COP<br>&nbsp;&nbsp;4. `hp_modulation_entity` × `nominal_hp_power_w` | • **`flow_in` + `flow_out`** → better COP estimation & curve control<br>• Hydraulic penalties (`min_active_flow_weight`, `mid_cycle_*`) automatically relax to `0` when open-zone capacity meets `min_hp_power_w` (ramping back smoothly below the modulation floor) |

### 3. Hydraulic Topology: No Buffer vs. Series vs. Parallel Buffer

| Topology | Status | Required (beyond baseline) | Optional / Bonus Features |
| :--- | :--- | :--- | :--- |
| **No Buffer (Direct)** | **Supported** | • **`always_on_weight`** + **`min_active_flow_weight`** (prevents HP high-pressure trips & short-cycling) | • `mid_cycle_open_penalty` / `mid_cycle_close_penalty` (mainly for fixed-speed) |
| **Series Buffer** *(on return line)* | **Supported** | • **Identical to No Buffer** — UFH flow still equals HP flow, and heat still enters slabs only when the HP heats | • Optional `buffer_volume_l` *(planned minor inertia tweak; concrete slabs already hold ~50× more energy than a 100–200 L tank)* |
| **Parallel Buffer / Low-Loss Header** *(decoupled secondary loop)* | **Planned** | Because UFH can draw heat from the tank while the compressor is **off** (and the HP can charge the tank with all valves **closed**), `compressor_on` alone cannot drive `q_ufh`. Planned support will require **one** of:<br>1. Secondary UFH `flow_in` + `flow_out` (+ secondary pump state or flow rate)<br>2. Secondary pump state + `buffer_temp` | • `min_active_flow_weight = 0` & `mid_cycle_* = 0` (valves switch freely without disturbing the HP)<br>• `buffer_temp` + curve offset → pre-charge buffer during PV surplus or warm ASHP hours |

### 4. Hydraulic Safety & Mixed-Control Notes

> [!CAUTION]
> **0 Always-Open Zones (AOZ) Warning:** While `always_on_weight = 0` is supported alongside a software **Hard Minimum Safe Flow** floor (`min_safe_flow_weight`), running with **zero unvalved always-open loops—especially with Normally Closed (NC) actuators and no parallel buffer or mechanical differential bypass valve—is strongly discouraged**. Software in Home Assistant cannot guarantee physical hydraulic safety during power loss, HA restarts, network/relay dropouts, or bugs (and thermal wax actuators take 2–4 minutes to reopen). Prefer at least one physical safeguard:
> - Leaving 1–2 loops unvalved (**Always-Open Zones**, e.g. bathrooms/hallways),
> - Using **Normally Open (NO)** actuators on minimum-flow loops (fail-safe open on power loss),
> - A properly calibrated mechanical **differential pressure bypass valve**, or
> - A **parallel buffer / low-loss header** (full secondary-loop support planned).

> [!NOTE]
> **Uncontrolled (Externally Managed) Zones:** Rooms controlled by a separate wall thermostat or TRV can be registered under **Configure → Manage Zones → Manage Uncontrolled Zones** using their `switch`, `binary_sensor`, or `climate` entity so the hydraulic power-sharing model accounts for their live loop weight. If a room has a completely unmonitored dumb thermostat with no Home Assistant entity, approximate its average flow inside `always_on_weight`.

---

## Installation

### Option 1: HACS (Recommended)

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Bawt818&repository=ha-hydronic-mpc&category=integration)

1. Open **HACS → Integrations** in Home Assistant.
2. Click the **⋮** menu (top right) → **Custom repositories**.
3. Enter `https://github.com/Bawt818/ha-hydronic-mpc` and choose **Integration**.
4. Click **Add**, find **Hydronic Coupled MPC**, click **Download**, and restart Home Assistant.

### Option 2: Manual Installation

1. Copy `custom_components/hydronic_mpc` into your Home Assistant `config/custom_components/hydronic_mpc` directory.
2. Restart Home Assistant.

---

## Initial Setup Wizard

Go to **Settings → Devices & Services → Add Integration** and search for **Hydronic Coupled MPC**.

### Step 1: Select Heat Source

Choose your primary heat source type (`gshp_fixed`, `gshp_inverter`, `ashp_inverter`, `ashp_fixed`, `boiler`, or `district_shared`).

### Step 2: Hydronic Coupled MPC Hub

Fill in the core hub fields (the form adapts labels and required fields to your selected heat source):

- **Hub Name:** Any friendly name (default: `Hydronic Coupled MPC`).
- **Active Heating Entity (`compressor_entity`):**
  - *Heat Pumps:* Required `binary_sensor.*` that is `on` when the compressor is running (for inverter heat pumps, `compressor_entity` also accepts a numeric Hz/RPM sensor or can be left blank to auto-derive running state from `hp_modulation_entity` or `hp_elec_power_entity`).
  - *Boilers / Shared Plants:* Optional `binary_sensor.*` or `switch.*` for burner/pump activity; if omitted, you must provide both **Supply** and **Return** temperature sensors (active heating is inferred when supply $\ge 25.0\text{ °C}$ and $\text{supply} - \text{return} \ge 1.5\text{ K}$).
- **Status Sensor (`hp_status_entity`):** Required `sensor.*` for heat pumps (excludes DHW), optional for boilers, and hidden for district/shared manifolds.
- **Outdoor Temperature Sensor:** `sensor.*` for live outdoor temperature (°C).
- **Weather Forecast Entity:** `weather.*` providing hourly forecasts (used for 8-hour outdoor temp & cloud-cover lookahead).
- **Supply / Return Temperature Sensors:** `sensor.*` for UFH supply (`flow_in`) and return (`flow_out`) temperatures.
- **Always-On Loops Hydraulic Weight:** Relative flow weight of all unvalved always-open loops combined. Only the **relative proportions** between this value and each zone's `Hydraulic Loop Weight` matter—if you know your manifold rotameters (L/min), enter their sum; otherwise leave the default if unsure and refine zone weights later with **Auto-Calibrate Model from History**. Set to `0` only if your installation has no always-open loops (see the caution above and expand **Minimum Flow Safety** if needed).
- **Nominal Heat Source Output (W):** Rated thermal output in watts (e.g., `8000` or `10500`). Used whenever no live thermal output sensor is configured.

> [!NOTE]
> The collapsible sections (**Minimum Flow Safety**, **Optional Sensors**, **Weather & Solar Overrides**, **Curve / Target Offset Control**) are tailored to your heat source capabilities and can be left at defaults or blank during initial setup and adjusted later via **Configure**.

### Step 3: Add Controlled Zones

Add each controlled room one by one (check **Add another zone after saving** until your last room):

- **Zone Name:** Room name (e.g., `Living Room`, `Bedroom`).
- **Room Temperature Sensor:** `sensor.*` inside the room.
- **Actuator Relay Switches:** One or more `switch.*` entities controlling the manifold loop(s) for this room.
- **Floor Area (m²):** Heated floor area of the room—a **rough estimate** is completely fine. Used to estimate initial slab/air thermal mass, heat-loss priors, and default hydraulic weight.
- **Floor Finish:** `Tile / Stone`, `Mixed (Tile & Wood)`, `Hardwood / Laminate`, or `Carpet / Heavy Rugs`.

Expand **Thermal & Hydraulic Fine-Tuning** only if:
- You can read your manifold **rotameters** (L/min) or loop counts and want to enter an explicit **Hydraulic Loop Weight** (optional — if left blank on creation, it auto-estimates as `floor_area / 10` and can be learned automatically from history).
- Your manifold actuators are **Normally Open** (`ON = Closed`) — uncheck **Normally Closed Actuators (ON = Open)**.
- Your floors have heavy rugs/furniture or unusual exterior wall exposure.

Once you finish adding your zones, click **Submit**. Your Hub device and one Device per Zone will appear immediately, with **Shadow Mode (Log Only)** turned **ON** by default.

### Step 4: Auto-Calibrate Model from History *(Recommended)*

Before relying on live control, open **Configure → Auto-Calibrate Model from History** (or call `hydronic_mpc.calibrate_model` in **Developer Tools → Actions**) to fit your hydraulic loop weights, outdoor heat loss (`u_out_wk`), baseline internal gains, solar gain (even before adding Windows), configured couplings, and pass-through links directly from Home Assistant Recorder history.

* **When to run:** If your temperature sensors, valve relays, and heat pump entities already have **7–14 days** of heating history in HA Recorder, you can calibrate right away on Day 1. Otherwise, let the integration sit in **Shadow Mode** for a week while your existing thermostats collect clean history first.
* **What makes good calibration data:** Model accuracy depends heavily on rich, well-excited history:
  * **Zones opening separately:** History where rooms open and close independently (for example, under existing wall thermostats or VTherm before enabling MPC valve batching) identifies per-room hydraulic weights much more cleanly than history where every valve opens together.
  * **Minimal unmodeled heat disturbances:** Avoid heavy fireplace/wood-stove use or long open-window periods during the calibration window. (If a fireplace is configured as a ≥ 1500 W `state_step` gain, Auto-Calibrate automatically excludes active burns plus an 18-hour per-zone cooldown, though lingering heat in masonry walls can still slightly soften results.)
  * **Varied outdoor temperatures & active heating:** A wider outdoor temperature swing helps separate outdoor heat loss (`u_out_wk`) from baseline internal gains.
  * **Calibrating in deep winter is fine:** Even if winter sun is weak (e.g., cloudy December), low-solar zones are automatically guarded against drift, overcast beam irradiance collapses smoothly to diffuse light, and the live EKF automatically pauses `solar_mult` learning during cloudy or low-sun periods until clear weather arrives.
* **Safety & Rollback:** Calibration splits history 70% train / 30% strictly held-out validation, previews before/after 4h/6h/open-loop RMSE and parameter tables, and saves a 1-click rollback snapshot (**Revert Last Calibration** / `hydronic_mpc.revert_calibration`) before applying. If you entered measured manifold rotameter flow rates, uncheck **Fit Hydraulic Loop Weights** so they remain fixed.

---

## Shadow Mode Onboarding Checklist (3–7 Days)

> [!WARNING]
> Leave **Shadow Mode (Log Only)** (`switch.<hub>_shadow_mode_log_only`) **ON** and **Allow Bounded Heat Pump Curve Nudge** **OFF** for at least **3 to 7 days** on a new setup.

In Shadow Mode, the integration runs the full EKF observer and 8-hour MPC optimizer every 5 minutes, updates all diagnostic sensors and `binary_sensor.<zone>_recommended_valve` entities, and logs decisions—**without ever toggling a physical relay or writing to your heat pump**.

During Shadow Mode, verify the following:

1. **Weather Forecast Health**
   - Check `sensor.<hub>_weather_forecast_status`. It should report an active hourly forecast (not an error or stale fallback).
2. **Actuator Polarity & Live Telemetry**
   - Compare each room's physical valve state against `climate.<zone>` and `sensor.<zone>_ufh_power`. When the compressor is heating and a room's valve is physically open, `UFH Power` should be positive; when closed (and `pass_through_weight == 0`), it should be `0 W`.
   - During a domestic hot water (DHW) cycle, `UFH Power` must drop to `0 W` across all zones.
3. **Observer Prediction Accuracy (`MAE`)**
   - Watch `sensor.<hub>_observer_rolling_prediction_mae`, the open-loop horizon sensors (`30m`, `1h`, `2h`, `4h`), and each room's diagnostic **Envelope Loss Scale** and **Solar Gain Multiplier** sensors.
   - After 2–3 days of online adaptation (`u_out_scale`, `solar_mult`), a healthy model typically settles around `~0.1–0.3 °C` at `1h` and `< 0.5 °C` at `4h`. (You can reset online multipliers anytime via `hydronic_mpc.reset_online_adaptation`.)
   - If a sunny room consistently drifts warm in the afternoon, add its windows under **Configure → Manage Windows & Shutters**. If a room with a PC/oven spikes, add an entry under **Configure → Manage Internal Heat Gains**.
4. **Disturbance Bias Sanity (`sensor.<zone>_disturbance_bias`)**
   - Under normal, quiet conditions, each room's disturbance bias should generally hover within roughly **±150 W**—**unless** an unaccounted heat gain or loss is genuinely expected (such as people/guests in the room, cooking/oven, a fireplace, or an open window).
   - Persistent bias well outside ±150 W during quiet periods usually points to missing windows, an unmapped internal heat source, or skewed hydraulic weights.
5. **Recommended Valves & Decision Reasons**
   - Inspect `binary_sensor.<zone>_recommended_valve` and `sensor.<zone>_decision_reason` against your intuition (see the [Decision Reason Reference](entities-and-dashboards.md#decision-reason-reference)).
   - Verify `sensor.<hub>_active_hydraulic_flow_fraction` stays healthy and rooms are not constantly stuck in `min_flow_blocked`.

---

## Going Live Safely

Once Shadow Mode predictions and valve recommendations look sensible:

1. **Disable conflicting automations or generic thermostats** that currently write to the same manifold relay `switch.*` entities (otherwise they will fight Hydronic Coupled MPC).
2. Keep **Allow Bounded Heat Pump Curve Nudge** **OFF** for now so you validate valve control first.
3. Turn **OFF** `switch.<hub>_shadow_mode_log_only`.
4. Watch the first 2–3 heating cycles: verify valves open/close cleanly, minimum dwell times are respected, and no rooms overheat or starve.
5. *(Optional)* After a week of clean live valve control, if you configured a writable heat pump offset entity, you can enable **Allow Bounded Heat Pump Curve Nudge**.

---

[← Back to README](../README.md) | [Next: Configuration Reference →](configuration.md)
