# Entities & Dashboards

[← Scheduling & PV](scheduling-and-pv.md) | [Back to README](../README.md) | [Next: Tuning & Advanced →](tuning-and-advanced.md)

Hydronic Coupled MPC creates **one central Hub device** and **one Device per controlled zone**. This guide documents every entity, key diagnostic attribute, `decision_reason` code, and provides ready-to-use Lovelace dashboard YAML.

---

## Hub Device Entities

### Controls (`switch` & `select`)

| Platform | Entity Name | Default | Purpose |
| :--- | :--- | :---: | :--- |
| `switch` | **Shadow Mode (Log Only)** | `ON` | Read-only mode: computes all estimates & valve recommendations without toggling relays or writing to the heat pump. |
| `switch` | **Allow Bounded Heat Pump Curve Control** | `OFF` | Authorizes bounded writes to `hp_offset_entity` (only active when Shadow Mode is OFF). |
| `switch` | **Schedule & PV Optimization** | `ON` | Enables schedule lookahead, Eco setbacks, morning solar forgiveness, and daytime PV pre-charging. |
| `switch` | **Adaptive Cold-Weather Setback** | `ON` | Scales Eco setbacks during cold outdoor weather for zones with `adaptive_cold_setback` enabled. |
| `select` | **Season Mode** | `auto` | `auto`, `heating`, `cooling`, or `off`. In `auto`, follows `cooling_active_entity` when configured. |

### Diagnostics (`binary_sensor` & `sensor`)

| Platform | Entity Name | Unit / State | Key `extra_state_attributes` |
| :--- | :--- | :---: | :--- |
| `binary_sensor` | **Thermal Demand** | `on` / `off` (`running`) | `ON` when any controlled zone has genuine heating/cooling demand (excluding pure `min_safe_flow_hold`) OR any uncontrolled zone is open; `OFF` when all zones are satisfied or `season_mode == off`. Useful for wiring an external HP/pump demand relay or automation. Attributes: `season_mode`, `min_safe_flow_active`, `min_safe_flow_weight`, `min_safe_flow_mode`, `always_on_weight`, `open_controlled_weight`, `open_uncontrolled_weight`, `controlled_demand_zones`, `safe_flow_hold_zones`, `open_uncontrolled_zones`. |
| `sensor` | **Active Hydraulic Flow Fraction** | `%` | Fraction of total hydraulic weight (`always_on_weight` + controlled + uncontrolled zones) currently open. Attributes: `always_on_weight`, `open_controlled_weight`, `open_uncontrolled_weight`, `total_hydraulic_weight`, `min_safe_flow_weight`, `min_safe_flow_mode`, `min_safe_flow_active`, `uncontrolled_zones_open`. |
| `sensor` | **Observer Rolling Prediction MAE** | `°C` | `mae_30m_c`, `mae_1h_c`, `mae_2h_c`, `mae_4h_c`, learned `u_out_scale` per zone, learned `solar_mult` per zone. |
| `sensor` | **Open-Loop Prediction MAE (`30m`, `1h`, `2h`, `4h`)** | `°C` | `horizon`, `zone_mae_c` (per-zone breakdown at each horizon). |
| `sensor` | **Required Water Temperature** | `°C` | `raw_required_water_temp_c`, `hp_modulation_type`, `hp_target_temp_ref`, `hp_control_reason`, `hp_target_temp_c`, `hp_offset_k`, `hp_base_offset_k`, `hp_pulse_offset_k`, `recommended_hp_offset_k`, `cycle_fatigue_min`, `cycle_trim_active`, `cycle_trim_offset_k`, `brine_in_temp_c`, `post_dhw_bonus_active`, `minutes_since_dhw_end`. Reports `unknown` when `always_on_weight == 0` and no controlled or uncontrolled zone demands heat. |
| `sensor` | **Heat Pump Curve Writes Last 24h** | count | Number of curve offset writes performed in the rolling 24-hour budget window. |
| `sensor` | **Weather Forecast Status** | string | `weather_entity`, `forecast_type`, `forecast_steps`, `forecast_cached`, `forecast_age_min`, `current_condition`, `current_cloud_pct`, `cloud_source`, `current_ghi_wm2`, `outdoor_temp_c`, `outdoor_temp_valid`, `last_error`. |
| `sensor` | **Schedule & PV Status** | string | Current `schedule_phase` (`comfort`, `eco`, `ramp`, `pv_precharge`, `mixed`, `disabled`, etc.), `zone_schedule_sources`, `zone_next_schedule_change`, `pv_power_w`, `grid_export_w`, `pv_surplus_w`, `pv_forecast_peak_w`. |
| `sensor` | **Dynamic Pricing Status** | string | Current `price_tier` (`cheap`, `normal`, `expensive`, `flat`, `disabled`, `unavailable`), `price_source`, `price_current`, `price_horizon_mean`, `price_factor_now`, `price_forecast_slots`, `price_weight`, `price_precharge_max_c`, `price_binary_mode`. |
| `sensor` | **Effective Heating Duty** | `%` | Learned effective sustained heating delivery fraction at current outdoor temperature (shrunk toward `HeatSourceProfile` priors until demand-window hours accumulate). Attributes: `observation_tier`, `total_demand_hours`, `dt_ref_k`, `source_type`, `bins` (per-bin `duty_pct` and `hours`). |

---

## Zone Device Entities (Per Controlled Room)

### Thermostat & Setpoints (`climate` & `number`)

| Platform | Entity Name | Details |
| :--- | :--- | :--- |
| `climate` | *(Zone Name)* | Current temp = **Operative Temperature** (`°C`). Modes: `heat`, `cool`, `off`. Presets: `comfort`, `eco`. Attributes: `effective_lower_target_c`, `effective_upper_target_c`, `schedule_source`, `next_schedule_change`, `sensor_healthy`. |
| `number` | **Comfort** | Heating Comfort preset target (`15.0–26.0 °C`, step `0.1`). |
| `number` | **Eco** | Heating Eco preset target (`15.0–26.0 °C`, step `0.1`). |
| `number` | **Comfort Cooling** *(if cooling configured)* | Cooling Comfort preset target (`18.0–28.0 °C`, step `0.1`). |
| `number` | **Eco Cooling** *(if cooling configured)* | Cooling Eco preset target (`18.0–28.0 °C`, step `0.1`). |

### Valve & Safety Binary Sensors (`binary_sensor`)

| Entity Name | Device Class | Meaning |
| :--- | :---: | :--- |
| **Recommended Valve** | `opening` | `ON` = MPC recommends opening this zone's valve(s), `OFF` = closed. Compare against your physical relay in Shadow Mode. |
| **Dew Point Guard Active** | `problem` | `ON` = emergency cooling valve shutoff active because supply water temperature is within `dew_point_margin_c` of the room's dew point. Attribute: `dew_point_c`. |
| **Fallback Mode** *(hub)* | `problem` | `ON` = automatic hysteresis fallback is active because an active zone's temperature sensor has been unavailable longer than `sensor_unavailable_timeout_minutes` (zones in `off` mode are ignored) or the observer/MPC solver raised an error. Also triggers an auto-dismissing `persistent_notification`. Attributes include `fallback_reason`, `degraded_zones`, `degraded_zone_names`, `solver_error`, `consecutive_solver_errors`, `last_solver_error_utc`, and `zone_reasons`. |

### Per-Zone Diagnostic Sensors (`sensor`)

| Entity Name | Unit | What It Shows |
| :--- | :---: | :--- |
| **Slab Temperature** | `°C` | EKF-estimated concrete slab temperature ($T_{\text{slab}}$). |
| **Operative Temperature** | `°C` | Feels-like comfort temperature combining air, slab, cold wall/window radiant chill, and optional humidity. Attributes: `air_temperature`, `envelope_radiant_offset_c`. |
| **MPC Forecast** *(diagnostic)* | `°C` | Predicted 6-hour peak operative temperature (`predicted_6h_peak_c`). Attributes: `forecast` (excluded from Recorder to avoid bloat; list of `{"datetime", "temperature"}` trajectory points) and `coast_6h_peak_c`. |
| **Solar Gain** | `W` | Estimated instantaneous solar heat entering this zone's windows (after shading & shutter attenuation). |
| **UFH Power** | `W` | Estimated hydronic heat power currently entering this zone's slab (0 W during DHW or idle). |
| **Internal Gain** | `W` | Total heat from mapped internal gain entities (plus any secondary bleed into this zone). Per-source `sources` attributes include `live_w`, `p_active_w`, `survival_2h`, `survival_4h`, `effective_tau_h`, `release_tau_min`, `release_tau_source` (`manual` / `learned` / `default`), and `n_eff`. |
| **Disturbance Bias** | `W` | Unmeasured heat gain/loss tracked by the EKF (e.g., open windows, guests, cooking, unmapped appliances). |
| **Decision Reason** | string | Short reason code explaining the current valve recommendation (see table below). Attributes include `recommended_valve`, `effective_lower_c`, `effective_upper_c`, `coast_6h_peak_c`, `schedule_phase`, `schedule_source`, `next_schedule_change`, and `zone_probe` (when an active SysID probe is running). |
| **Envelope Loss Scale** *(diagnostic)* | factor | Numeric `EntityCategory.DIAGNOSTIC` sensor (`u_out_scale`, Long-Term Statistics enabled) tracking online envelope heat-loss adaptation (`[0.65, 1.45]`). Attributes: `base_u_out_wk`, `effective_u_out_wk`, `bounds`, `adaptation_status`, `d_bias_baseline_w`. |
| **Solar Gain Multiplier** *(diagnostic)* | factor | Numeric `EntityCategory.DIAGNOSTIC` sensor (`solar_mult`, Long-Term Statistics enabled) tracking online clear-sky solar gain adaptation (`[0.55, 1.45]`). Attributes: `bounds`, `adaptation_status`, `d_bias_baseline_w`, `solar_gain_w`. |

---

## Decision Reason Reference

| `decision_reason` | Valve | Plain-English Meaning |
| :--- | :---: | :--- |
| `heating_demand` | Open | Room operative temperature is below its effective lower comfort band and needs heat. |
| `pv_precharge` | Open | Daytime PV surplus is available and this zone has headroom below its `pv_precharge_max_c` cap. |
| `price_precharge` | Open | Electricity is currently cheap ahead of a price spike and this zone is pre-charging within `price_precharge_max_c`. |
| `ramp_co_open` | Open | Synchronized pre-heat ramp-up ahead of an upcoming Eco → Comfort transition. |
| `flow_buddy` | Open | Opened alongside another demanding room to satisfy soft `min_active_flow_weight` without overheating. |
| `deadband_hold` | Open | Kept open alone inside the deadband (e.g., to avoid `switch_penalty` churn when no other zone is open). |
| `min_safe_flow_hold` | Open | Held open purely as a lowest-cost hydraulic fallback to satisfy the hard `min_safe_flow_weight` floor when `always_on_weight` alone is insufficient (does not turn Hub `Thermal Demand` on). |
| `defrost_flow_hold` | Open | Held open during an active ASHP defrost cycle (`hp_defrost_entity` or `hp_status == "defrost"`) to maintain safe heat-exchanger water flow. |
| `cold_keep_open` | Open | Held open during cold/cloudy conditions (`cold_keep_open_bonus`) to maintain steady hydraulic flow and avoid cycling. |
| `post_dhw_align` | Open | Gently biased open shortly after a domestic hot water cycle finished (`post_dhw_bonus_enabled`). |
| `mid_cycle_hold` | Open | Kept open while the heat pump is mid-cycle (`mid_cycle_close_penalty`) to avoid sudden hydraulic pressure jumps before reaching the upper deadband. |
| `dwell_hold_open` | Open | Recently opened and held open until `min_dwell_minutes` elapses. |
| `at_target` | Closed | Operative temperature is comfortably at or above target. |
| `overheat_guard` | Closed | Predicted 6-hour peak (e.g., incoming sun, warm slab, or a sustained high internal heat gain) exceeds the upper comfort bound; closed proactively to prevent overheating (bypassing `min_dwell_minutes` and `mid_cycle_close_penalty` for sustained internal-gain spikes). |
| `night_coast_down` | Closed | Coasting smoothly into or holding an Eco/night setback period while operative temperature is above the effective Eco floor. |
| `day_deferral` | Closed | Legacy 3-phase daytime schedule holding at or above the Eco floor until PV surplus or the synchronized afternoon ramp-up. |
| `peak_price_coast` | Closed | Electricity is currently expensive and the room is coasting within its comfort band above the lower bound. |
| `coast_to_target` | Closed | Slightly below target now, but existing slab inertia / solar gain will coast the room back to target without opening the valve. |
| `deferred` | Closed | Slightly below target, but the 8-hour optimizer found closing now has lower total cost (e.g., switching/hydraulic penalty outweighs minor deficit). |
| `min_flow_blocked` | Closed | Room wants heat, but its `hydraulic_weight` alone is below `min_active_flow_weight` and no other room can safely pair with it right now. |
| `mid_cycle_open_blocked` | Closed | Kept closed while a mature heating cycle is already running (`mid_cycle_open_penalty`) to avoid perturbing the active cycle (bypassed only for deep `> 0.50 °C` deficits, hard safe-flow, or a 10-minute warm-loop reopen grace after a brief mid-cycle closure). |
| `dwell_hold_closed` | Closed | Recently closed and held closed until `min_dwell_minutes` elapses. |
| `hvac_off` | Closed | Zone `climate` entity is set to `off` (or season mode does not match zone HVAC mode). |
| `sensor_unhealthy_hysteresis_open` | Open | Active room temperature sensor is unavailable/stale past `sensor_unavailable_timeout_minutes`; valve opened by bang-bang hysteresis fallback using EKF open-loop operative temperature. |
| `sensor_unhealthy_hysteresis_closed` | Closed | Active room temperature sensor is unavailable/stale past `sensor_unavailable_timeout_minutes`; valve closed by bang-bang hysteresis fallback using EKF open-loop operative temperature. |
| `sensor_unhealthy_overheat` | Closed | Room temperature sensor is unavailable/stale and estimated temperature exceeds `target + hard_overheat_c`; closed immediately bypassing `min_dwell_minutes`. |
| `fallback_hysteresis_open` | Open | Observer/MPC solver error fallback opened the valve using live or last-known room temperature. |
| `fallback_hysteresis_closed` | Closed | Observer/MPC solver error fallback closed the valve using live or last-known room temperature. |
| `fallback_overheat` | Closed | Observer/MPC solver error fallback closed the valve immediately because temperature exceeded `target + hard_overheat_c`. |
| `fallback_hold_no_temp` | Hold | Observer/MPC solver error fallback has no finite live or last-known temperature for this zone; holding last valve state. |
| `probe_heat` | Open | Active SysID zone probe is in its heating pulse phase (requests heat-pump demand). |
| `probe_heat_piggyback` | Open | Active `piggyback_only` zone probe is open because another room is already demanding heat. |
| `probe_heat_waiting_hp` | Closed | Active `piggyback_only` zone probe is in heat phase, waiting for another room to demand heat. |
| `probe_cool` | Closed | Active SysID zone probe is in its cool-down / coasting phase (excluded from `min_safe_flow_hold` padding). |
| `valve_exercise` | Open | Anti-seize valve exercise pulse after remaining closed for `valve_exercise_interval_days` (skipped during active cooling, defrost, and Shadow Mode; `climate` reports `idle`). |

---

## Dashboard Examples

Replace `mpc` and `living_room` below with your actual hub and zone entity IDs.

### 1. Hub Control & Diagnostics (Native Home Assistant Cards)

```yaml
type: vertical-stack
cards:
  - type: entities
    title: Hydronic MPC Hub Controls
    entities:
      - entity: switch.mpc_shadow_mode_log_only
      - entity: switch.mpc_allow_bounded_heat_pump_curve_nudge
      - entity: switch.mpc_schedule_pv_optimization
      - entity: switch.mpc_adaptive_cold_weather_setback
      - entity: select.mpc_season_mode

  - type: entities
    title: Hub Health & Observer Accuracy
    entities:
      - entity: binary_sensor.mpc_thermal_demand
      - entity: sensor.mpc_active_hydraulic_flow_fraction
      - entity: sensor.mpc_weather_forecast_status
      - entity: sensor.mpc_schedule_pv_status
      - entity: sensor.mpc_required_water_temperature
      - entity: sensor.mpc_heat_pump_curve_writes_last_24h
      - entity: sensor.mpc_observer_rolling_prediction_mae
      - entity: sensor.mpc_open_loop_prediction_mae_1h
      - entity: sensor.mpc_open_loop_prediction_mae_4h
```

### 2. Per-Zone Thermostat & Shadow Mode Comparison (Native HA Cards)

```yaml
type: vertical-stack
cards:
  - type: tile
    entity: climate.living_room
    features:
      - type: target-temperature
      - type: climate-preset-modes
        style: icons
        preset_modes:
          - comfort
          - eco

  - type: entities
    title: Living Room — Setpoints & MPC Diagnostics
    entities:
      - entity: number.living_room_comfort
      - entity: number.living_room_eco
      - entity: binary_sensor.living_room_recommended_valve
      - entity: switch.living_room_valve  # Your physical manifold relay
      - entity: sensor.living_room_decision_reason
      - entity: sensor.living_room_operative_temperature
      - entity: sensor.living_room_slab_temperature
      - entity: sensor.living_room_ufh_power
      - entity: sensor.living_room_solar_gain
      - entity: sensor.living_room_disturbance_bias

  - type: history-graph
    title: Living Room — Air vs. Slab vs. Operative (24h)
    hours_to_show: 24
    entities:
      - entity: sensor.living_room_temperature  # Your raw room temp sensor
        name: Air
      - entity: sensor.living_room_operative_temperature
        name: Operative
      - entity: sensor.living_room_slab_temperature
        name: Slab
```

### 3. ApexCharts Timeline (History + MPC Forecast)

Each zone `sensor.mpc_<zone>_mpc_forecast` entity exposes the predicted 6-hour peak temperature as its state and a `forecast` attribute (excluded from Recorder) containing the MPC's predicted operative temperature trajectory as a list of `{"datetime": "<ISO-8601>", "temperature": <°C>}` objects spaced by `trajectory_step_minutes` (default 30 min; empty list when not in heating mode), plus `coast_6h_peak_c`. See the copy-pasteable `custom:apexcharts-card` YAML snippet in the [README](../README.md#dashboard-example-apexcharts-card) to plot Operative Temp, Effective Lower/Upper Target, Simulated Slab Temp, MPC Forecast, and Valve State on one timeline.

### 4. Optional: HACS Scheduler Card Snippet

If you use the [HACS Scheduler Card](https://github.com/nielsfaber/scheduler-card) + Scheduler Component, schedules that call `climate.set_preset_mode` (`comfort` / `eco`) on your Hydronic Coupled MPC `climate.*` entities are **auto-discovered** for 8-hour predictive lookahead:

```yaml
type: custom:scheduler-card
title: Heating Schedules
include:
  - climate.living_room
  - climate.bedroom
  - climate.office
customize:
  climate.living_room:
    actions:
      - service: climate.set_preset_mode
        service_data:
          preset_mode: comfort
        name: Comfort
        icon: mdi:sofa
      - service: climate.set_preset_mode
        service_data:
          preset_mode: eco
        name: Eco
        icon: mdi:leaf
```

---

[← Scheduling & PV](scheduling-and-pv.md) | [Back to README](../README.md) | [Next: Tuning & Advanced →](tuning-and-advanced.md)
