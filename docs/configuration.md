# Configuration Reference

[← Getting Started](getting-started.md) | [Back to README](../README.md) | [Next: Scheduling & PV →](scheduling-and-pv.md)

After initial setup, open **Settings → Devices & Services → Hydronic Coupled MPC → Configure** to access the Options menu. Changes are staged across menus and applied together when you choose **Save & Finish**.

> [!TIP]
> **Progressive Configuration:** Only **Hub & Heat Pump Entities** and **Manage Zones** are required. Every other menu (**Windows & Shutters**, **Internal Heat Gains**, **Inter-Room Couplings**, **Schedule & PV**, and **Optimizer & Safety Tuning**) is optional and can be added incrementally as you refine your model.

---

## 1. Hub & Heat Source Entities

Core telemetry for the heat source, outdoor weather, and optional curve control. You can switch **Heat Source Type** (`heat_source_type`) at any time here; saving a new type immediately reloads the form with matching fields and capabilities (`gshp_fixed`, `gshp_inverter`, `ashp_inverter`, `ashp_fixed`, `boiler`, `district_shared`).

### Core Fields

| Field | Key | Description |
| :--- | :--- | :--- |
| **Heat Source Type** | `heat_source_type` | Primary heat source (`gshp_fixed`, `gshp_inverter`, `ashp_inverter`, `ashp_fixed`, `boiler`, `district_shared`). Shown at top of Hub Settings in Options Flow. |
| **Hub Name** | `hub_name` | Friendly name for the central hub device. |
| **Active Heating Entity** | `compressor_entity` | `binary_sensor.*` (required for HPs) or `binary_sensor.*`/`switch.*` (optional for `boiler` and `district_shared` if Supply + Return sensors are configured). |
| **Status Sensor** | `hp_status_entity` | `sensor.*` reporting mode (`heating`, `hot_water`, `cooling`, `no_request`, etc.). Required for HPs, optional for `boiler`, omitted for `district_shared`. |
| **Outdoor Temperature Sensor** | `outdoor_temp_entity` | `sensor.*` for live outdoor temperature (°C). |
| **House Core / Ambient Temp Sensor** *(Optional)* | `ambient_temp_entity` | Optional `sensor.*` (e.g. MVHR extract air or central hallway) used as the reference temperature $T_{\text{amb}}$ for zones with `ambient_coupling_wk > 0`. |
| **House Core / Ambient Fallback Temp (°C)** | `ambient_temp_c` | `21.0` °C default used when `ambient_temp_entity` is unset or temporarily unavailable. |
| **Weather Forecast Entity** | `weather_entity` | `weather.*` providing hourly forecasts for the 8-hour MPC horizon. |
| **Supply Temperature Sensor** | `flow_in_entity` | `sensor.*` for UFH supply water temperature (°C). Required (with `flow_out_entity`) for `boiler`/`district_shared` if no active entity is set; also used for dew-point guard. |
| **Return Temperature Sensor** | `flow_out_entity` | `sensor.*` for UFH return water temperature (°C). |

### Optional Heat Pump Sensors

| Field | Key | When to Configure |
| :--- | :--- | :--- |
| **Thermal Output Sensor** | `hp_heat_output_entity` | Live thermal power (W or kW). Highest-priority live heat-output source in the 4-tier cascade (`hp_heat_output` → `flow_rate × ΔT` → `elec_power × COP` → `modulation% × nominal`). |
| **Defrost Active Sensor** | `hp_defrost_entity` | `binary_sensor.*` for ASHPs indicating active reverse-cycle defrost (also detected automatically from `hp_status`). Holds open valves for flow safety, injects `0 W` in the observer, and preserves cycle timers. |
| **Electrical Power Input Sensor** | `hp_elec_power_entity` | Live heat-pump electrical draw (W or kW). Used for Tier-3 thermal output estimation (`elec_power × Carnot COP`) and auto-deriving compressor running state when `compressor_entity` is unset. |
| **Hydronic Flow Rate Sensor** | `hp_flow_rate_entity` | Heating-loop flow rate (`L/min`, `L/h`, `m³/h`, `L/s`, or `GPM`). Used with `flow_in` / `flow_out` for Tier-2 thermal output calculation. |
| **Compressor / Burner Modulation Sensor (%)** | `hp_modulation_entity` | Modulating capacity percentage (`0–100%`) for inverter heat pumps and modulating boilers. Used for Tier-4 thermal output estimation and running-state fallback. |
| **Brine / Source Input Temperature** | `brine_in_entity` | Required only if you want **Brine-Drop Long-Cycle Curve Trim** (GSHP). |
| **Heat Pump Target Return Temperature** | `hp_target_temp_entity` | Current heat pump target return temp (°C) for diagnostics and curve-nudge context. |
| **Cooling Active Entity** | `cooling_active_entity` | `binary_sensor.*`, `switch.*`, `sensor.*`, or `climate.*` indicating active cooling (passive brine or active ASHP). Enables cooling mode & per-zone `Comfort Cooling` / `Eco Cooling` number entities. |

### Weather & Solar Overrides (Optional)

| Field | Key | Description |
| :--- | :--- | :--- |
| **Cloud Coverage Sensor (%)** | `cloud_coverage_entity` | Overrides the weather entity's current cloud percentage (`0–100%`) for step-0 solar estimation. |
| **Solar Irradiance Sensor (W/m²)** | `solar_irradiance_entity` | Direct pyranometer / weather-station GHI measurement (`W/m²`) for step-0 solar gain. |

### Heat Pump Curve / Target Temperature Control (Optional)

| Field | Key | Description |
| :--- | :--- | :--- |
| **Heat Pump Curve / Target Offset Entity** | `hp_offset_entity` | Writable `number.*` entity for parallel heating-curve shift in Kelvin (e.g., Luxtronik return-temp offset or generic HP offset). Only written when **Shadow Mode** is OFF **and** **Allow Bounded Heat Pump Curve Control** is ON. |
| **Heat Pump Direct Target Water Temperature Entity** | `hp_target_write_entity` | Optional writable `number.*` entity for absolute target flow/return temperature in °C. Takes precedence over `hp_offset_entity` when configured and available; clamped to `[hp_min_water_temp_c, hp_max_water_temp_c]` and the entity's own `min`/`max` attributes. |

---

## 2. Manage Zones

Add, edit, or remove controlled UFH zones, or open **Manage Uncontrolled Zones** to register externally controlled loops.

### Core Controlled Zone Fields (Required)

| Field | Key | Default | Guidance |
| :--- | :--- | :--- | :--- |
| **Zone Name** | `name` | — | Human-readable room name (becomes the zone's device & `climate` entity name). |
| **Room Temperature Sensor** | `temp_entity` | — | Primary `sensor.*` measuring room air temperature (°C). |
| **Actuator Relay Switches** | `valve_entities` | — | One or more `switch.*` entities controlling the room's manifold actuators. |
| **Floor Area (m²)** | `floor_area_m2` | — | Heated floor area (`3–300 m²`). A **rough estimate** is completely fine; used to derive initial thermal priors (see [Architecture](architecture.md#initial-thermal-priors-from-floor-area--finish)). |
| **Floor Finish** | `floor_type` | `hardwood` | Selects slab-to-air conductance (`g_sa`) and operative-temperature weighting (`operative_alpha`). |

> [!NOTE]
> Editing a zone's name, sensors, schedule, or hydraulic weight preserves any calibrated thermal parameters (`c_slab_mj_k`, `c_air_mj_k`, `g_sa_wk`, `u_out_wk`, `base_gain_w`, `fallback_solar_area_m2`) as long as `floor_area_m2`, `floor_type`, `covered_floor_pct`, and `envelope_exposure` are unchanged.

### Thermal & Hydraulic Fine-Tuning (Optional)

| Field | Key | Default | Description |
| :--- | :--- | :---: | :--- |
| **Hydraulic Loop Weight** | `hydraulic_weight` | `max(0.5, area / 10)` | Relative flow weight on the same scale as `always_on_weight`. If omitted on zone creation, it auto-estimates from floor area. If your manifold **rotameters** are readable, enter the sum of flow readings (L/min) for this room (and uncheck **Fit Hydraulic Loop Weights** when running Auto-Calibrate). |
| **Normally Closed Actuators (ON = Open)** | `normally_closed` | `true` | Uncheck if your thermal actuators are Normally Open (`ON` = closed). |
| **Pass-Through Pipes** *(Manage Zones → Manage Pass-Through Pipes)* | `pass_through_links` | `[]` | Configure transit pipe heat gain in a zone triggered by flow to a specific source (**Always-Open Zones**, another controlled zone, or an uncontrolled zone)—works even with `0` AOZ. |
| **Floor Covered by Rugs / Furniture (%)** | `covered_floor_pct` | `0` | `0–90%`. Reduces slab-to-air conductance and shifts operative temperature slightly more toward air temperature. |
| **Room Envelope Exposure** | `envelope_exposure` (`envelope_loss_factor`) | `normal` (`1.0`) | Preset for initial heat-loss prior: `interior` (`0.75`), `normal` (`1.0`), `exposed` (`1.3` — attic, skylight, 3+ exterior walls), or `poorly_insulated` (`1.6` — conservatory). |
| **Slab Construction** | `slab_type` | `standard_screed` (`0.42 MJ/K/m²`) | Sets initial slab thermal mass (`c_slab_mj_k`): `standard_screed` (5–7 cm), `heavy_screed` (`0.60`), `thin_screed` (`0.25`), or `dry_timber` (`0.12`). Changing this only updates `c_slab_mj_k` and preserves calibrated `u_out_wk` / `g_sa_wk`. |
| **Room Wall / Ceiling Mass** | `envelope_mass` | `standard` (`0.14 MJ/K/m²`) | Sets initial fast thermal mass (`c_air_mj_k`): `standard`, `heavy_masonry` (`0.22`), or `lightweight_attic` (`0.08` — drywall/attic). Changing this only updates `c_air_mj_k`. |
| **Unmodeled House-Core Coupling (W/K)** | `ambient_coupling_wk` | `0.0` | Optional conductance $G_{\text{amb}}$ (W/K) to unmodeled heated spaces (hallways, always-on bathrooms, core rooms without sensors) at $T_{\text{amb}}$. Leave `0.0` for normal heated rooms; set a non-zero prior (e.g. `15–40` W/K) for unheated or interior-dominated rooms so calibration does not misattribute house-core heat to outdoor loss or hydraulic weight. |
| **Calibration History Cutoff** | `history_start` | `null` | Optional ISO-8601 date/datetime (e.g., `2026-12-14` or `2026-12-14T18:00:00`). Offline calibration masks temperature samples before this timestamp for this zone only (useful when relocating a sensor from another room). |

### Schedule, Cooling & PV (Optional)

| Field | Key | Default | Description |
| :--- | :--- | :---: | :--- |
| **Room Humidity Sensor** | `humidity_entity` | *(none)* | Enables RH comfort offset in operative temperature and per-zone dew-point condensation guard in cooling mode. |
| **Zone Schedule Override** | `schedule_entity` | *(none)* | Optional HA `schedule.*` helper for this room. Leave empty to use auto-discovered HACS Scheduler Card or the hub default schedule. |
| **Cooling Priority Offset (°C)** | `cooling_priority_offset_c` | `0.0` | Biases passive cooling priority toward or away from this zone. |
| **Max PV Pre-Charge Overheat (°C)** | `pv_precharge_max_c` | `0.35` | Maximum °C above Comfort target allowed when storing daytime PV surplus in this room's slab (`0.0` disables PV pre-charging for this room). |
| **Reduce Eco Setback in Cold Weather** | `adaptive_cold_setback` | `true` | Shrinks Eco setback linearly from `+3 °C` to `-7 °C` (down to `max(35% × setback, 0.1 °C)`) using a 6 h smoothed outdoor temperature with a 25% forecast nudge. Turn **off** for bedrooms that should always cool fully to Eco. |

### Manage Uncontrolled Zones *(Optional)*

Register UFH loops that are **neither always-open nor controlled by Hydronic Coupled MPC** (e.g., a basement, garage, or bathroom managed by an external wall thermostat or TRV). Uncontrolled zones create no HA devices or `climate` entities—their live state is exposed in Hub diagnostic attributes and used for hydraulic power sharing, soft small-zone flow batching, `Thermal Demand`, and curve protection. For safety, uncontrolled zones are **never** counted toward the hard `min_safe_flow_weight` floor.

| Field | Key | Default | Description |
| :--- | :--- | :---: | :--- |
| **Zone Name** | `name` | — | Friendly label for the externally managed zone. |
| **Valve / Thermostat State Entities** | `state_entities` | *(required)* | One or more `switch.*`, `binary_sensor.*`, or `climate.*` entities indicating when this zone's loops are open (`climate` entities inspect `hvac_action`). At least one entity is required; unmonitored dumb thermostats should instead be approximated inside `always_on_weight`. |
| **Hydraulic Loop Weight** | `hydraulic_weight` | `2.0` | Relative flow weight on the same scale as controlled zones and `always_on_weight`. |
| **Normally Closed Actuators (ON = Open)** | `normally_closed` | `true` | Polarity for `switch` / `binary_sensor` entities (ignored for `climate` entities). |

---

## 3. Manage Windows & Shutters *(Optional)*

Adding south/east/west glazing lets the observer and 8-hour MPC predict solar heating hours in advance so valves close *before* the sun overheats the slab.

### Core Window Fields

| Field | Key | Default | Guidance |
| :--- | :--- | :---: | :--- |
| **Window Name** | `name` | — | Descriptive label (e.g., `Living South Slider`). |
| **Zone** | `zone_id` | — | Controlled zone containing this window. |
| **Width (cm)** / **Height (cm)** | `width_cm`, `height_cm` | — | Glazed opening dimensions in centimeters. |
| **Compass Azimuth (°)** | `azimuth_deg` | — | `0` = North, `90` = East, `180` = South, `270` = West. |
| **Glass Tilt (°)** | `tilt_deg` | `90.0` | `90` = vertical wall window; `~30–45` = sloped attic roof window. |

### Glazing & Shading (Optional)

| Field | Key | Default | Guidance |
| :--- | :--- | :---: | :--- |
| **Glazing Preset** | `glazing_preset` | `triple` | `double` (~0.60), `triple` (~0.50), `solar_control` (~0.35), or `custom`. |
| **Solar Heat Gain Coefficient (SHGC)** | `shgc` | `0.50` | Exact g-value / SHGC when using `custom`. |
| **Fixed Shading Factor (0–1)** | `shading_factor` | `1.0` | Permanent attenuation from trees, screens, or deep reveals (`1.0` = unshaded, `0.5` = 50% blocked). |
| **Overhang Sun Elevation Cutoff (°)** | `overhang_cutoff_deg` | `90.0` | Sun elevation angle above which eaves or a balcony block direct beam radiation (e.g., `55°`; `90°` = no overhang). |
| **Unobstructed Sun Azimuth Min / Max (°)** | `azimuth_min_deg`, `azimuth_max_deg` | `0.0` / `360.0` | Clockwise azimuth window where direct sun is not blocked by neighboring walls/buildings (`min` must be strictly less than `max`). |

### Shutters & Blinds (Optional)

| Field | Key | Default | Guidance |
| :--- | :--- | :---: | :--- |
| **Shutter Cover Entity** | `shutter_entity` | *(none)* | Motorized `cover.*` entity. Closed shutters both attenuate solar gain and reduce cold-window radiant chill by up to 30%. |
| **Shutter / Blind Type** | `shutter_type` (`shutter_attenuation`) | `blackout_shutters` (`0.90`) | Preset for solar gain blocked when closed: `interior_blinds` (`0.55`), `exterior_blinds` (`0.75`), or `blackout_shutters` (`0.90`). |
| **Expected Daytime Closure (0–1)** | `daytime_expected_closure` | `0.0` | Assumed daytime shutter closure when forecasting tomorrow's sun at night (e.g., `0.0` if shutters open every morning). |

---

## 4. Manage Internal Heat Gains *(Optional)*

Model known non-UFH heat sources (gaming PCs, server racks, ovens, dryers, wood stoves) so the EKF does not misattribute sudden temperature spikes to envelope/solar parameters.

| Field | Key | Default | Guidance |
| :--- | :--- | :---: | :--- |
| **Heat Source Type** | `gain_type` | `power_sensor` | `power_sensor` (reads live Watts from a `sensor.*`, smoothed with a 20-minute EMA to reflect cavity lag while preserving total Wh) or `state_step` (injects `fixed_watts` un-filtered whenever the entity is in `active_states`). In the MPC horizon, each source is forecast individually using an empirical survival curve learned daily from Recorder history blended with a power-law prior ($\tau_{\min}=0.35\text{ h}$ to $\tau_{\max}=4.0\text{ h}$), and power spikes above the source's typical active level relax back toward it over ~1 hour. |
| **Gain Name** | `name` | — | Label (e.g., `Office PC`, `Kitchen Oven`). |
| **Primary Zone** | `zone_id` | — | Zone where the heat is primarily released. |
| **Source Entity** | `entity_id` | — | Power `sensor.*` (for `power_sensor`) or state entity (for `state_step`). |
| **Room Heat Fraction** | `efficiency` | `1.0` | Fraction of electrical power that becomes room air heat (e.g., `1.0` for PC/heater, `0.6–0.8` for vented oven/dryer). |
| **Heat Output When Active (W)** | `fixed_watts` | `0.0` | Used for `state_step` (e.g., `1500` W for an active oven or `2500` W for a fireplace). |
| **Active States** | `active_states` | `on, run, running, preheating, heating` | Comma-separated states considered active for `state_step`. |
| **Predict Habitual Gains** | `predict_habitual` | `false` | Optional. When enabled and at least 7 days of Recorder history exist, anticipates predictable recurring weekday/weekend schedules (e.g., an evening PC) before the device is turned on. |
| **Radiant Heat Source (Fireplace / Stove)** | `is_radiant` | `false` | Optional. Enable for wood stoves, fireplaces, or radiant heaters. Routes `25%` of heat into thermal mass (`t_slab`), applies a 45-minute EMA for warm-up and ember cooldown, and adds a bounded radiant comfort boost to operative temperature. |
| **Secondary Bleed Zone / Fraction** | `secondary_zone_id`, `secondary_fraction` | *(none)* / `0.0` | Optional fraction (`0–1`) of heat that spills directly into an adjacent zone (e.g., kitchen oven bleeding `0.3` into an open living room). |

---

## 5. Manage Inter-Room Couplings *(Optional)*

Defines thermal conductance edges $G_{ij}$ (W/K) between adjacent rooms that exchange air/heat.

| Field | Key | Guidance |
| :--- | :--- | :--- |
| **Zone A / Zone B** | `zone_a`, `zone_b` | Two distinct controlled zones. |
| **Thermal Conductance (W/K)** | `conductance_wk` | Typical starting points: `5–15 W/K` for a closed interior wall/door, `25–60 W/K` for an open doorway, archway, or stairwell. |

---

## 6. Schedule, PV & Dynamic Pricing *(Optional)*

| Field | Key | Default | Description |
| :--- | :--- | :---: | :--- |
| **Default House Schedule Helper** | `schedule_entity` | *(none)* | Fallback HA `schedule.*` helper for zones without a zone override or HACS Scheduler Card. |
| **Daytime Opportunistic Pre-Heat Start Hour** | `morning_end_hour` | `9.0` | Local hour (`6.0–14.0`) after which Eco rooms with Comfort ahead within the horizon may co-open up to their Comfort target when another zone calls. |
| **Morning Solar Eco-Floor Forgiveness (°C)** | `solar_morning_forgiveness_c` | `0.25` | Relaxes the morning Eco floor slightly when incoming solar gain is expected to warm the room soon. |
| **Live PV Production Sensor** | `pv_power_entity` | *(none)* | Current PV generation power sensor (W or kW). |
| **Net Grid Export Power Sensor** | `grid_export_entity` | *(none)* | Net export power sensor (W or kW) used to detect real-time surplus. |
| **PV Next-Hour Forecast Sensors** | `pv_forecast_entities` | *(none)* | One or more PV forecast sensors (e.g., Solcast / Forecast.Solar) for upcoming surplus lookahead. |
| **Installed PV Array Size (kWp)** | `pv_installed_kwp` | `0.0` | Installed peak kW (used for forecast scaling when direct PV forecasts are absent). |
| **Heat Pump Electrical Draw (W)** | `pv_hp_elec_power_w` | `2000.0` | Typical electrical draw of the heat pump during heating (W). |
| **Expected House Baseload (W)** | `pv_baseload_w` | `400.0` | Typical non-HP household baseload (W). |
| **Daytime PV Pre-Charge Bonus Weight** | `pv_self_consumption_bonus` | `0.22` | MPC incentive weight to open eligible valves during PV surplus. |
| **Electricity Price / Tariff Sensor** | `price_entity` | *(none)* | Optional forecast `sensor.*` (Nordpool, ENTSO-E, Tibber, EPEX Spot, Amber, Octopus, etc.) or peak/off-peak `binary_sensor.*`. |
| **Electricity Price Cost Weight** | `price_weight` | `0.08` | Strength of price-aware energy weighting in the MPC objective (`0.0–0.5`; `0.0` disables). |
| **Cheap-Window Pre-Charge Cap (°C)** | `price_precharge_max_c` | `0.4` | Maximum extra operative temperature headroom (`0.0–1.5 °C`) allowed to pre-heat slabs during cheap hours ahead of a peak. |
| **Binary Tariff Polarity** | `price_binary_mode` | `off_peak_is_on` | Polarity when `price_entity` is a `binary_sensor`: `off_peak_is_on` (`on` = cheap) or `peak_is_on` (`on` = expensive). |

See [Scheduling & PV Pre-Charging](scheduling-and-pv.md) for full behavioral details.

---

## 7. Optimizer & Safety Tuning *(Optional)*

| Section | Field | Key | Default |
| :--- | :--- | :--- | :---: |
| **Core Hydraulics** | Always-On Loops Hydraulic Weight | `always_on_weight` | `6.0` |
| **Core Hydraulics** | Nominal Heat Pump Output (W) | `nominal_hp_power_w` | `10500.0` |
| **Core Hydraulics** | Minimum Modulating Output (W) | `min_hp_power_w` | `25%` of nominal (inverters) / `20%` (boilers) |
| **Core Hydraulics** | Hard Minimum Safe Flow Weight | `min_safe_flow_weight` | `0.0` |
| **Core Hydraulics** | Minimum Safe Flow Enforcement Mode | `min_safe_flow_mode` | `always` |
| **Core Hydraulics** | Soft Minimum Active Flow Weight (Small-Zone Batching) | `min_active_flow_weight` | `2.5` |
| **Core Hydraulics** | Minimum Valve Dwell Time (minutes) | `min_dwell_minutes` | `25` |
| **HP Curve Control** | Target Water Temperature Reference | `hp_target_temp_ref` | `return` (`gshp_fixed`) / `flow` (others) |
| **HP Curve Control** | Max Writes per 24h (0 = unlimited) | `hp_max_writes_per_day` | `6` (keep conservative on EEPROM HPs; RAM/Modbus inverters can use `24–48` or `0`) |
| **HP Curve Control** | Write Cooldown (hours, 0 = none) | `hp_write_cooldown_hours` | `3.0` (RAM/Modbus inverters can use `0.5–1.0`) |
| **HP Curve Control** | Overheat Suppress Offset (K) | `hp_suppress_offset_k` | `-2.0` |
| **HP Curve Control** | Underheat / PV Boost Offset (K) | `hp_boost_offset_k` | `0.5` |
| **HP Curve Control** | Required Water Temp Calibration Offset (K) | `hp_water_temp_margin_k` | `0.0` |
| **HP Curve Control** | Direct Target Min Water Temperature (°C) | `hp_min_water_temp_c` | `22.0` |
| **HP Curve Control** | Direct Target Max Water Temperature (°C) | `hp_max_water_temp_c` | `40.0` |
| **Fixed-Speed Cycle Shaper** | Enable Rolling-Fatigue Cycle Shaper | `cycle_trim_enabled` | `false` |
| **Fixed-Speed Cycle Shaper** | Compressor Fatigue Half-Life (minutes) | `cycle_fatigue_half_life_minutes` | `45` |
| **Fixed-Speed Cycle Shaper** | Soft Mild-Day Split Trigger (minutes) | `cycle_soft_trim_minutes` | `60` |
| **Fixed-Speed Cycle Shaper** | Soft Split Curve Offset (K) | `cycle_soft_trim_offset_k` | `-2.0` |
| **Fixed-Speed Cycle Shaper** | Hard Fatigue Trim Trigger (minutes) | `cycle_hard_trim_minutes` | `75` |
| **Fixed-Speed Cycle Shaper** | Hard Fatigue Trim Offset (K) | `cycle_hard_trim_offset_k` | `-3.0` |
| **Fixed-Speed Cycle Shaper** | Post-Stop Hold Duration (minutes) | `cycle_trim_hold_minutes` | `25` |
| **Post-DHW Alignment** | Enable Post-DHW Alignment Bonus | `post_dhw_bonus_enabled` | `true` |
| **Post-DHW Alignment** | Alignment Window Start Delay (minutes) | `post_dhw_delay_minutes` | `10` |
| **Post-DHW Alignment** | Alignment Window End (minutes) | `post_dhw_window_end_minutes` | `40` |
| **Post-DHW Alignment** | Alignment Bonus Weight | `post_dhw_bonus` | `0.06` |
| **Cooling Safety** | Enable Emergency Dew-Point Valve Shutoff | `dew_point_guard_enabled` | `false` |
| **Cooling Safety** | Cooling Dew-Point Safety Margin (°C) | `dew_point_margin_c` | `1.5` (passive GSHP) / `2.0` (active ASHP) |
| **Fallback & Sensor Safety** | Sensor Unavailable Timeout (minutes) | `sensor_unavailable_timeout_minutes` | `60` |
| **Fallback & Sensor Safety** | Fallback Hysteresis Half-Band (°C) | `fallback_hysteresis_c` | `0.3` |
| **Anti-Seize Valve Exercise** | Enable Valve Exercise (Anti-Seize) | `valve_exercise_enabled` | `true` |
| **Anti-Seize Valve Exercise** | Idle Interval Before Exercise (days) | `valve_exercise_interval_days` | `7` |
| **Anti-Seize Valve Exercise** | Exercise Pulse Duration (minutes) | `valve_exercise_duration_minutes` | `5` |
| **Expert Weights** | Cold/Cloudy Keep-Open Bonus | `cold_keep_open_bonus` | `0.22` |
| **Expert Weights** | Minimum Active Flow Penalty | `min_flow_penalty` | `0.02` |
| **Expert Weights** | Valve Switch Penalty | `switch_penalty` | `0.015` |
| **Expert Weights** | Mid-Cycle Valve Close Penalty | `mid_cycle_close_penalty` | `0.0` |
| **Expert Weights** | Mid-Cycle Valve Open Penalty | `mid_cycle_open_penalty` | `0.5` |

> [!NOTE]
> Once a heating cycle is mature (`>= 10 min`), `mid_cycle_open_penalty` remains enforced even if smaller zones close mid-cycle, preventing large cold loops from dumping chilled water near the end of a compressor run (except for emergency deficits `> 0.50 °C` below floor, hard safe-flow padding, or a one-time 10-minute warm-loop grace if the same zone closed mid-cycle).
| **Expert Weights** | Cold Wall/Window Radiant Factor | `envelope_radiant_coeff` | `1.0` |

See [Tuning, Advanced Features & Troubleshooting](tuning-and-advanced.md) for what each parameter does and when to adjust it.

---

## 8. Auto-Calibrate Model from History *(Built-In System Identification)*

Open **Configure → Auto-Calibrate Model from History** to fit your installation's thermal and hydraulic parameters directly from Home Assistant Recorder history in pure Python (no external packages required):

- **Settings:** Choose history window (`3–30` days, default `10`), and toggle which parameter groups to optimize (`fit_hydraulic_weights`, `fit_thermal_mass`, `fit_solar`, plus `fit_couplings`, `fit_pass_through`, and `exclude_high_watt_gains`). `fit_thermal_mass` (±25% fine-tuning of `C_slab`, `C_air`, and `G_sa`) is recommended and enabled by default. Uncheck **Fit Hydraulic Loop Weights** if you entered exact rotameter flow readings.
- **High-Wattage Step-Gain Exclusion:** When `exclude_high_watt_gains` is enabled (default), periods where fixed-wattage `state_step` gains ≥ 1500 W (such as a wood stove or fireplace) are active plus an 18-hour per-zone thermal cooldown tail are excluded from the loss without breaking multi-day slab continuity.
- **Windowless Solar Fallback:** Zones with configured **Windows & Shutters** fit `solar_mult`; zones without configured windows fit an effective GHI solar aperture (`fallback_solar_area_m2`) that is automatically superseded as soon as you add real windows later.
- **Validation & Guarded Apply:** Splits usable history 70% train / 30% held-out validation, reports Baseline vs. Calibrated 4h/6h/open-loop RMSE and a parameter diff, and defaults **Apply** to OFF if held-out 4h RMSE did not improve.
- **1-Click Revert:** Applying saves a pre-calibration snapshot (`zones`, `uncontrolled_zones`, `couplings`, `u_out_scale`, `solar_mult`) so **Configure → Auto-Calibrate Model → Revert Last Calibration** restores everything cleanly.

### Developer Tools Actions

- `hydronic_mpc.calibrate_model`: Supports `days`, `data_source` (`auto` merges stored Golden Episodes with Recorder history, `recorder` uses Recorder only, `golden` uses Golden Episodes only), optional `zones` (fit only selected zone(s) + touching couplings while keeping other zones frozen), `start_time` / `end_time` (ISO-8601 window overriding `days` and forcing `recorder`), fit toggles, `apply` (default `false` for safe dry-run comparisons), and `force` (default `false` to prevent applying non-improving fits). Returns full diagnostics, validation metrics, and parameter diffs as response data.
- `hydronic_mpc.harvest_golden_episodes`: Scans HA Recorder history (`days`, default `10`) for clean 24h episodes with a 24h pre-episode quiet margin (ignoring brief high-watt spikes under 30 min) and banks them into the persistent Calibration Library (`clear: true` empties the library).
- `hydronic_mpc.revert_calibration`: Restores the pre-calibration backup snapshot.
- `hydronic_mpc.start_zone_probe` / `hydronic_mpc.stop_zone_probe`: Runs or stops a temporary Bounded Hysteresis excitation cycle on a single zone (`duration_hours`, `min_temp`, `max_temp`, `max_heat_hours`, `max_cool_hours`, `piggyback_only`) to generate clean transients for calibration.
- `hydronic_mpc.start_guided_probe`: Rotates linearly independent valve subsets across multiple zones (`zone_ids`, `duration_hours`, `slot_hours`, `comfort_band_c`, `piggyback_only`, `overnight_only`) within comfort bounds to break hydraulic collinearity before whole-house calibration.

---

[← Getting Started](getting-started.md) | [Back to README](../README.md) | [Next: Scheduling & PV →](scheduling-and-pv.md)
