# Tuning, Advanced Features & Troubleshooting

[← Entities & Dashboards](entities-and-dashboards.md) | [Back to README](../README.md) | [Next: Architecture & Thermal Physics →](architecture.md)

The default tuning values are chosen to be safe and conservative for fixed-speed heat pumps feeding concrete underfloor heating slabs. Leave optional features disabled and expert weights at defaults until you have observed at least a week of clean behavior.

---

## Hydraulic Protection & Cycle Stability

Fixed-speed heat pumps connected directly to UFH manifolds (or via a series return buffer) suffer from short-cycling and high-pressure trips if only one tiny room opens alone or if valves slam shut mid-cycle.

| Parameter | Default | Role |
| :--- | :---: | :--- |
| `always_on_weight` | `6.0` | Total hydraulic weight of unvalved, always-open loops (bathrooms, hallways, towel warmers). |
| `min_active_flow_weight` | `4.5` | Minimum combined `hydraulic_weight` of *controlled* zones that should be open together when heating. Prevents a single small room (e.g., weight `1.0`) from calling for heat alone; instead, the MPC pairs it with a `flow_buddy` or waits (`min_flow_blocked`). |
| `min_dwell_minutes` | `25` | Minimum time a valve must stay open or closed after switching (persisted across HA restarts), preventing relay chatter and slow thermal-actuator thrashing. |
| `mid_cycle_close_penalty` | `0.25` | Discourages closing a valve while a heating cycle is actively running (released automatically if the room reaches its upper deadband / overheat ceiling). |
| `mid_cycle_open_penalty` | `0.30` | Discourages opening new valves into an already-mature heating cycle unless needed. |
| `cold_keep_open_bonus` | `0.22` | Gentle incentive to keep valves open in cold/cloudy weather (`T_out < 8 °C`, low solar) so the heat pump runs long, steady cycles. |

> [!IMPORTANT]
> **Always-Open Zones (AOZ) Assumption:** Hydronic Coupled MPC currently relies on your physical always-open loops (`always_on_weight`) to guarantee safe minimum circulation-pump flow and assumes your heat pump's weather-compensated heating curve keeps those always-open rooms comfortable. Self-managed minimum-flow bypass (for houses with **zero** always-open loops) is planned for a future release.

---

## Bounded Heat Pump Curve Nudging *(Optional)*

If you configure a writable `number.*` entity under **Hub & Heat Pump Entities → Heat Pump Curve / Target Offset Entity** (`luxtronik_correction_entity`)—such as a Luxtronik / Alpha Innotec parallel curve shift or any generic heat pump target offset—Hydronic Coupled MPC can gently nudge the heating curve when **both**:
- **Shadow Mode (Log Only)** is **OFF**, and
- **Allow Bounded Heat Pump Curve Nudge** (`switch.<hub>_allow_bounded_heat_pump_curve_nudge`) is **ON**.

### Guardrails

- **Daily Write Budget (`max_luxtronik_writes_per_day`, default `4`):** Hard cap on writes per rolling 24-hour window (tracked by `sensor.<hub>_heat_pump_curve_writes_last_24h`), protecting heat-pump EEPROM/flash longevity.
- **Write Cooldown (`luxtronik_cooldown_hours`, default `4.0`):** Minimum interval between routine nudges.
- **Bounded Offsets:**
  - `luxtronik_suppress_offset_k` (default `-0.5 K`): Applied during mild weather / overheat suppression when rooms are coasting warm.
  - `luxtronik_boost_offset_k` (default `+0.5 K`): Applied for sustained underheat or daytime PV pre-charging.

---

## Brine-Drop Long-Cycle Curve Trim *(Optional, GSHP)*

For ground-source heat pumps with a **Brine / Source Input Temperature** sensor (`brine_in_entity`), very long heating cycles can pull borehole brine temperatures down sharply, hurting COP and stressing the ground loop.

When `brine_cycle_trim_enabled` is **ON**:
1. Once a heating cycle has run for at least `brine_trim_min_minutes` (default `75 min`), and
2. Brine inlet temperature has dropped by at least `brine_trim_drop_k` (default `2.2 K`) from the cycle start,
3. The controller applies a bounded negative curve offset (`brine_trim_max_offset_k`, default `-2.0 K`) to encourage a graceful cycle end, and holds that trim for `brine_trim_hold_minutes` (default `60 min`) after compressor stop (persisted atomically across restarts).

---

## Post-DHW Heating Alignment *(Optional)*

Right after a domestic hot water (DHW) cycle finishes, the tank is freshly charged—so another DHW cycle is **least likely to start again soon**. Enabling `post_dhw_bonus_enabled` applies a gentle opening incentive (`post_dhw_bonus`, default `0.06`) between `post_dhw_delay_minutes` (default `10 min`) and `post_dhw_window_end_minutes` (default `40 min`) after DHW ends, reducing the chance of a future DHW cycle interrupting an active space-heating cycle mid-run.

---

## Passive Cooling & Dew-Point Guard *(Optional)*

To use passive brine cooling (or active UFH cooling):
1. Configure **Passive Cooling Active Entity** (`cooling_active_entity`) under **Hub & Heat Pump Entities**.
2. Leave **Season Mode** (`select.<hub>_season_mode`) on `auto` (or switch manually to `cooling`).
3. Set each zone's `Comfort Cooling` and `Eco Cooling` target temperatures (and optional `cooling_priority_offset_c`).

### Emergency Dew-Point Guard

> [!CAUTION]
> Hydronic floor cooling can cause condensation on floors and manifolds if supply water temperature approaches the room's dew point.

To enable per-zone condensation protection:
1. Configure a **Room Humidity Sensor** (`humidity_entity`) on each cooled zone and a **Supply Temperature Sensor** (`flow_in_entity`) on the Hub.
2. Under **Optimizer & Safety Tuning → Cooling Safety**, enable **Enable Emergency Dew-Point Valve Shutoff** (`dew_point_guard_enabled`).
3. Set **Cooling Dew-Point Safety Margin** (`dew_point_margin_c`, default `1.5 °C`).

Whenever `flow_in_temp <= dew_point_c + dew_point_margin_c`, the controller immediately forces that zone's valve closed and raises `binary_sensor.<zone>_dew_point_guard_active`.

---

## Expert Cost Weights

All weights under **Optimizer & Safety Tuning → Expert / Cost Weights** are dimensionless MPC objective terms:

| Parameter | Default | Effect of Increasing |
| :--- | :---: | :--- |
| `cold_keep_open_bonus` | `0.22` | Stronger preference to keep valves open during cold, cloudy weather. |
| `min_flow_penalty` | `0.20` | Stronger reluctance to operate below `min_active_flow_weight`. |
| `switch_penalty` | `0.02` | Slightly more hysteresis against flipping valves back and forth. |
| `mid_cycle_close_penalty` | `0.25` | Stronger resistance to closing valves mid-cycle before upper deadband. |
| `mid_cycle_open_penalty` | `0.30` | Stronger resistance to opening additional valves mid-cycle. |
| `envelope_radiant_coeff` | `1.0` | `1.0` = physical cold exterior wall & window radiant chill in operative temperature; `0.0` = disables the radiant chill offset. |

---

## Current Tuning Limitations & Planned Auto-Tuning

> [!NOTE]
> Today (`v0.1.0`), initial zone thermal parameters ($C_{\text{slab}}, C_{\text{air}}, G_{sa}, U_{\text{out}}$) are estimated automatically from **Floor Area** and **Floor Finish**, and the EKF continuously adapts two per-zone multipliers online:
> - `u_out_scale` (effective heat-loss scaling)
> - `solar_mult` (effective solar gain scaling)
>
> **Full automatic multi-parameter system identification** (fitting hydraulic weights, slab/air capacities, slab-to-air conductance, inter-room couplings, and baseline gains from historical telemetry) is **not yet integrated** and is planned before `v1.0`. Because offline fitting requires several days of varied historical data and cannot run on a brand-new installation, a lightweight bootstrap/data-collection phase is also under consideration.

---

## Troubleshooting & FAQ

### Valves are not moving at all
- Check `switch.<hub>_shadow_mode_log_only`. It defaults to **ON** on every new installation. Turn it **OFF** only after completing the [Shadow Mode Checklist](getting-started.md#shadow-mode-onboarding-checklist-37-days).
- Check `select.<hub>_season_mode` and each zone's `climate.<zone>` HVAC mode (ensure it is `heat` or `cool`, not `off`).

### Physical valves move opposite to what MPC recommends
- Your manifold thermal actuators are likely **Normally Open** (`ON = Closed`) instead of **Normally Closed** (`ON = Open`).
- Go to **Configure → Manage Zones → Edit Zone → Thermal & Hydraulic Fine-Tuning** and uncheck **Normally Closed Actuators (ON = Open)**.

### A small room stays in `min_flow_blocked`
- Its `hydraulic_weight` alone is smaller than `min_active_flow_weight`, and no other room can safely open as a `flow_buddy` right now.
- Verify that your `hydraulic_weight` values and `min_active_flow_weight` use the **same unit** (e.g., both in loop counts, or both in `length_m / 100`).
- If you have an inverter heat pump or generous always-open loops, you can lower `min_active_flow_weight` under **Optimizer & Safety Tuning**.

### `weather_forecast_status` shows a warning or fallback
- Ensure your configured `weather_entity` supports Home Assistant's `weather.get_forecasts` hourly forecast service (e.g., Met.no, Open-Meteo, PirateWeather).
- When hourly forecasts are temporarily unavailable, the controller falls back safely to current outdoor temperature/conditions rather than crashing.

### Observer `rolling_mae` or `mae_4h` stays high (`> 0.6 °C`)
- Check `sensor.<hub>_observer_rolling_prediction_mae` attributes (`u_out_scale`, `solar_mult`) and `sensor.<hub>_open_loop_prediction_mae_4h` (`zone_mae_c`) to isolate which room is drifting.
- Common causes:
  - Missing large south/west windows (add them under **Manage Windows & Shutters**).
  - Unmapped high-wattage appliances like an oven, PC, or fireplace (add under **Manage Internal Heat Gains**).
  - Wrong `always_on_weight` or `hydraulic_weight` proportions, or `hp_status_entity` not excluding DHW cycles.
  - Missing `pass_through_weight` on a hallway/bedroom where transit pipes run under the floor.

### What happens if a room temperature sensor goes `unavailable`?
- The EKF marks `sensor_healthy = false` for that zone and continues predicting from the physics model.
- The optimizer freezes the valve in a safe hold (`sensor_unhealthy_hold`), or forces the valve closed (`sensor_unhealthy_overheat`) if estimated air temperature exceeds `target + hard_overheat_c` (`+0.8 °C`).

---

[← Entities & Dashboards](entities-and-dashboards.md) | [Back to README](../README.md) | [Next: Architecture & Thermal Physics →](architecture.md)
