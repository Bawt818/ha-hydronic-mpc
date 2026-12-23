# Tuning, Advanced Features & Troubleshooting

[← Entities & Dashboards](entities-and-dashboards.md) | [Back to README](../README.md) | [Next: Architecture & Thermal Physics →](architecture.md)

The default tuning values are chosen to be safe and conservative for fixed-speed heat pumps feeding concrete underfloor heating slabs. Leave optional features disabled and expert weights at defaults until you have observed at least a week of clean behavior.

---

## Hydraulic Protection & Cycle Stability

Fixed-speed heat pumps connected directly to UFH manifolds (or via a series return buffer) suffer from short-cycling and high-pressure trips if only one tiny room opens alone or if valves slam shut mid-cycle.

| Parameter | Default | Role |
| :--- | :---: | :--- |
| `always_on_weight` | `6.0` | Total hydraulic weight of unvalved, always-open loops (bathrooms, hallways, towel warmers). Set to `0.0` only if your system has no always-open loops. |
| `min_safe_flow_weight` | `0.0` | **Hard physical safety floor** on guaranteed total open flow (`always_on_weight + open_controlled_weight`). Uncontrolled zones are intentionally excluded for safety. Leave at `0.0` when always-open loops or a parallel buffer already guarantee safe flow. |
| `min_safe_flow_mode` | `always` | Enforcement policy when `min_safe_flow_weight > always_on_weight`: `always` maintains guaranteed flow `>= min_safe_flow_weight` even while idle (for direct-to-manifold HPs with autonomous pump kicks); `when_active` allows all valves closed while idle and enforces the floor whenever any controlled valve opens or the HP is running. |
| `min_active_flow_weight` | `2.5` | **Soft small-zone batching threshold** on active non-AOZ flow (`open_controlled_weight + open_uncontrolled_weight`). Discourages a single small room (e.g., weight `1.0`) from calling for heat alone on minor dips; instead, the MPC pairs it with a `flow_buddy`, piggybacks on an open uncontrolled zone, or waits (`min_flow_blocked`) until it falls significantly below setpoint. |
| `min_dwell_minutes` | `25` | Minimum time a valve must stay open or closed after switching (persisted across HA restarts), preventing relay chatter and slow thermal-actuator thrashing. Bypassed for closing when an active, sustained high internal heat gain is predicted to overheat the room over the next 6 hours (while still applying `switch_penalty` and hard `min_safe_flow_weight`). |
| `mid_cycle_close_penalty` | `0.0` | Discourages closing a valve while a heating cycle is actively running (released automatically if the room reaches its upper deadband / overheat ceiling). |
| `mid_cycle_open_penalty` | `0.5` | Discourages opening new valves into an already-mature heating cycle unless needed. |
| `cold_keep_open_bonus` | `0.22` | Gentle incentive to keep valves open in cold/cloudy weather (`T_out < 8 °C`, low solar) so the heat pump runs long, steady cycles. |

> [!CAUTION]
> **Running With Zero Always-Open Loops (`always_on_weight = 0`) Is Not Recommended Without a Physical Safeguard:**
> Home Assistant software is **not** a safety-rated hydraulic interlock. Even in `always` mode, a power outage, HA restart, relay module fault, or bug can cause **Normally Closed (NC)** actuators to fail closed while your heat pump or circulation pump runs (and wax actuators take 2–4 minutes to re-open). `when_active` mode is even stricter—only use it if closing all valves while idle is physically safe (e.g., an external demand relay wired to `binary_sensor.<hub>_thermal_demand` stops the HP/pump, or a parallel buffer / calibrated mechanical bypass valve protects the pump). Whenever possible, pair `always_on_weight = 0` with **Normally Open (NO)** actuators on minimum-flow loops, a mechanical differential bypass valve, or a parallel buffer tank.

### Hard Safe Flow vs. Soft Small-Zone Batching

- **Hard Safe Flow (`min_safe_flow_weight`)** is a strict feasibility constraint evaluated only on **guaranteed** flow (`always_on_weight + controlled`). Uncontrolled zones are excluded because an external thermostat could close mid-cycle before MPC can react. When all rooms are satisfied in `always` mode, MPC picks the lowest-cost eligible fallback zone(s) (respecting `hvac_mode == off`, unhealthy sensors, and cooling dew-point lockouts), tags them `min_safe_flow_hold`, keeps Hub `Thermal Demand` `OFF`, and skips the soft `min_active_flow_weight` penalty so extra satisfied rooms aren't dragged open unnecessarily.
- **Soft Small-Zone Batching (`min_active_flow_weight` + `min_flow_penalty`)** is a preference on active non-AOZ flow (`controlled + open uncontrolled`). In an AOZ house (`always_on_weight = 6.0`, `min_safe_flow_weight = 0.0`), it lets small rooms like an Office wait rather than solo-heat on minor dips, while still allowing them to open solo if genuinely cold or piggyback freely whenever an uncontrolled zone is already open.

---

## Bounded Heat Pump Curve Control *(Optional)*

If you configure a writable `number.*` entity under **Hub & Heat Pump Entities → Heat Pump Curve / Target Offset Entity** (`hp_offset_entity`)—such as a Luxtronik / Alpha Innotec parallel curve shift or any generic heat pump target offset—Hydronic Coupled MPC can gently control the heating curve when **both**:
- **Shadow Mode (Log Only)** is **OFF**, and
- **Allow Bounded Heat Pump Curve Control** (`switch.<hub>_allow_bounded_heat_pump_curve_control`) is **ON**.

### Guardrails & Modes

- **Daily Write Budget (`hp_max_writes_per_day`, default `6`) & Cooldown (`hp_write_cooldown_hours`, default `3.0 h`):** Conservative defaults to protect older heat-pump controllers with limited EEPROM write endurance. Tracked by `sensor.<hub>_heat_pump_curve_writes_last_24h`. On modern controllers — such as **Luxtronik V3.xx** or other Linux/ARM-based controllers using NAND/NOR flash with a wear-leveled filesystem, or RAM-safe Modbus/OpenTherm interfaces — you can safely raise this to **`24` writes/day** and **`1.0 h`** cooldown, or set `hp_max_writes_per_day` to **`0` (unlimited/disabled)**.
- **Write Cooldown (`hp_write_cooldown_hours`, default `4.0`):** Minimum interval between routine nudges (set to `0.0` for no cooldown).
- **Modulation & Reference (`hp_modulation_type`, `hp_target_temp_ref`, `hp_water_temp_margin_k`):**
  - `hp_modulation_type`: `fixed_speed` (blocks mid-cycle upward moves, supports the Cycle Shaper) or `inverter` (disables the Cycle Shaper and allows continuous mid-cycle upward/downward tracking).
  - `hp_target_temp_ref`: `return` (default) or `flow` (adds live `flow_in - flow_out` or `4.0 K` fallback), plus `hp_water_temp_margin_k` (default `0.0 K`, range `-3.0` to `+3.0 K` calibration offset above/below the raw estimate).
  - **Physics, Schedule Ramp & Smoothing:** Per-zone targets use a calibrated UFH model (`target + 1.5 + 1.8 * dt_sa` with bounded negative `d_bias`), track the highest-demand open primary zone (`hydraulic_weight >= 1.5`, plus up to `+0.5 K` for minor loops) so low-setpoint rooms cannot dilute warmer calling rooms, interpolate linearly across upcoming morning Eco→Comfort ramps with cold-slab pacing (`T_slab`) so recovery builds across cycles, anchor minor solo loops (`hydraulic_weight < 1.5`) to the AOZ baseline when `always_on_weight > 0`, and apply a 25-minute EMA filter (exposing both the smoothed `required_water_temp` state and `raw_required_water_temp_c` attribute).
- **Bounded Offsets:**
  - `hp_suppress_offset_k` (default `-2.0 K`, configurable down to `-5.0 K`): Applied during mild weather / overheat suppression when rooms are coasting warm, and in 0-AOZ systems when no controlled or uncontrolled zone demands heat (including proportional overshoot suppression when `min_safe_flow_hold` pins zones open). If open calling zones fall below comfort (`eff_underheat >= 0.20 °C`) while suppressed, Layer 1 releases negative suppression back toward `0.0 K` (bypassing cooldown when idle).
  - `hp_boost_offset_k` (default `+0.5 K`, configurable up to `+5.0 K`): Applied for PV surplus pre-charging (decoupled from night-setback schedules), legacy underheat fallback, and—when `always_on_weight == 0` or `hp_modulation_type == "inverter"` with `hp_target_temp_entity` linked—bounded bidirectional tracking of `required_water_temp_c` (AOZ fixed-speed systems remain suppress-only above `0.0 K` on `required_water_temp_c`).

---

## Fixed-Speed Rolling-Fatigue Cycle Shaper *(Optional)*

For fixed-speed heat pumps (`hp_modulation_type == "fixed_speed"`), very long heating cycles or back-to-back runs hurt COP and can cause unnecessary overheating on mild days.

When `cycle_trim_enabled` is **ON**:
1. **Rolling Compressor Fatigue (`cycle_fatigue_min`):** Accumulates `+1 min/min` while the compressor runs (both heating and DHW, floored at the elapsed compressor cycle duration across HA reloads) and decays exponentially with `cycle_fatigue_half_life_minutes` (default `45 min`) while off, catching back-to-back cycles without relying on a brine sensor.
2. **Load-Aware Trigger Interpolation (`cycle_trim_mild_minutes` → `cycle_trim_heavy_minutes`):** Interpolates the effective fatigue trigger continuously between `45 min` on mild/high-curve-excess days (`cycle_split_mild`) and `90 min` during heavy load or cold-slab recovery (`cycle_fatigue_trim`).
3. **Relative Trim Drop & Latch (`cycle_trim_drop_k`, default `-2.5 K`):** Once triggered, applies a single relative drop below the current curve offset (clamped at `min(-5.0, hp_suppress_offset_k)`) without staircasing on subsequent ticks, then holds for `cycle_trim_hold_minutes` (default `25 min`) after compressor stop (persisted atomically across restarts).
4. **Cold-Weather Comfort-Deficit Guard:** Skips initiating trim when open calling zones have a weighted comfort deficit `>= 0.30 °C` (or predicted 6h underheat `>= 0.15 °C`), holds an already active trim without deepening it (`cycle_trim_deficit_hold`), and releases post-stop hold early after `20 min` on severe deficits (`>= 0.50 °C` weighted or `>= 0.30 °C` predicted underheat).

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
| `min_flow_penalty` | `0.02` | Stronger reluctance to operate below `min_active_flow_weight`. |
| `switch_penalty` | `0.015` | Slightly more hysteresis against flipping valves back and forth. |
| `mid_cycle_close_penalty` | `0.0` | Stronger resistance to closing valves mid-cycle before upper deadband. |
| `mid_cycle_open_penalty` | `0.5` | Stronger resistance to opening additional valves mid-cycle. |
| `envelope_radiant_coeff` | `1.0` | `1.0` = physical cold exterior wall & window radiant chill in operative temperature; `0.0` = disables the radiant chill offset. |

---

## Built-In Auto-Calibration & Online EKF Adaptation

Hydronic Coupled MPC combines two complementary layers of model learning:

1. **Offline Historical Auto-Calibration (`Configure → Auto-Calibrate Model` / `hydronic_mpc.calibrate_model`):**
   - Pulls 3–30 days of Home Assistant Recorder history (excluding cooling intervals, treating DHW cycles strictly as `0 W`, and by default excluding high-wattage `state_step` gain events ≥ 1500 W such as fireplaces/wood stoves plus an 18-hour per-zone thermal cooldown tail via `exclude_high_watt_gains`), splits it 70% train / 30% strictly held-out validation, and fits hydraulic weights, `u_out_wk`, non-negative `base_gain_w`, solar gain (`solar_mult` for windowed zones or `fallback_solar_area_m2` for windowless zones), prior-bounded configured couplings, source-capped pass-through links, and ±25% thermal mass fine-tuning (`c_slab_mj_k`, `c_air_mj_k`, `g_sa_wk`, recommended and enabled by default).
   - Uses a pure-Python reverse-mode adjoint Adam optimizer with Huber loss ($\delta = 0.5\text{ °C}$) and flags any fitted parameter that pins against an optimizer bound (a strong signal of an unmodeled heat source or tight prior).
   - When `always_on_weight == 0`, hydraulic weights are normalized to preserve their prior sum (keeping `min_active_flow_weight` and `min_safe_flow_weight` properly scaled).
   - Applying calibration resets the live EKF's `u_out_scale` to `1.0` (for non-frozen zones), seeds `solar_mult`, and stores a 1-click rollback snapshot (`hydronic_mpc.revert_calibration`).
   - **Golden Episodes Library & Drift Detection (`Calibration Library` sensor):** Clean 24h pockets (with a 24h pre-episode quiet margin after any fireplace/high-wattage gain or unmodeled spike) are automatically harvested daily into a persistent `.storage` library (up to 12 episodes across `cold_night`, `active_heating`, `high_solar`, and `general_clean` buckets) that outlives HA's 10-day Recorder purge and is fingerprinted to your zone/sensor topology. By default (`data_source: "auto"`), `calibrate_model` merges compatible Golden Episodes with recent Recorder history. A daily read-only drift check sets `recalibration_recommended: true` on the `Calibration Library` diagnostic sensor if 4h MAE stays `>= 0.50 °C` or `u_out_scale` pins near bounds (`<= 0.55` / `>= 1.85`) for 3+ consecutive days.
   - **Onboarding a New Room Without Disturbing Existing Zones:**
     1. If you moved a temperature sensor from another room, set that zone's **Calibration History Cutoff** (`history_start`) in **Configure → Manage Zones** to the relocation timestamp so older readings are ignored.
     2. Run `hydronic_mpc.start_zone_probe` on the new zone (default 72 h Bounded Hysteresis between `18.5 °C` and `21.5 °C`, capped at 6 h heat / 10 h cool; optionally `piggyback_only: true` to avoid extra heat-pump starts). While probing, online `u_out_scale`/`solar_mult` adaptation is automatically paused for that zone.
     3. For whole-house hydraulic identification (when rotameters are unreadable), run `hydronic_mpc.start_guided_probe` instead—it rotates linearly independent valve subsets within `±0.5 °C` comfort bounds (`piggyback_only: true` by default) to break loop collinearity.
     4. Once the probe completes (or after ~3 days), run `hydronic_mpc.calibrate_model` with `zones: ["<new_zone_id>"]` (and optionally `start_time` / `end_time`). Existing rooms stay frozen while the new zone and any couplings touching it are fitted.

2. **Continuous Online EKF Adaptation (`u_out_scale`, `solar_mult`):**
   - Between calibrations, the 3N EKF continuously tracks unmeasured disturbances (`d_bias`) and gently shifts steady quiet-period envelope errors into `u_out_scale` (`[0.65, 1.45]`, `100 h` night / `200 h` low-sun day time constant, `20 W` deadband) and clear-sky solar errors into `solar_mult` (`[0.55, 1.45]`, `40 h` time constant, `25 W` deadband).
   - Both multipliers freeze while the compressor is active, for a **45-minute post-compressor cooldown**, and for a **45-minute cooldown after `> 100 W` internal-gain jumps**.
   - `solar_mult` only adapts under clear/bright skies (`cloud_coverage_pct <= 45%` and transmittance `>= 0.65`, or live pyranometer confirmation), solar elevation `>= 10°`, raw unscaled solar gain `>= 200 W`, and `<= 35%` shutter attenuation, and is driven by excess `d_bias` above a 6-hour low-solar baseline EWMA (`d_bias_base`) so overcast/winter noise or steady envelope errors do not drag solar gain down.
   - Monitor per-zone trends in Home Assistant History/Statistics via the numeric diagnostic sensors `sensor.<zone>_envelope_loss_scale` and `sensor.<zone>_solar_gain_multiplier` (including `adaptation_status`). To reset drifted multipliers back to `1.0` without re-running full calibration, call **`hydronic_mpc.reset_online_adaptation`** (optionally targeting specific `zone_ids` or only one multiplier).

---

## Troubleshooting & FAQ

> [!TIP]
> **Need to report a bug?** Export a diagnostics snapshot from **Settings → Devices & Services → Hydronic Coupled MPC → ⋮ → Download diagnostics** and attach the `.json` file to your GitHub issue (latitude/longitude are automatically redacted).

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
- Check `sensor.<hub>_observer_rolling_prediction_mae`, `sensor.<hub>_open_loop_prediction_mae_4h` (`zone_mae_c`), and each room's diagnostic **Envelope Loss Scale** (`u_out_scale`) and **Solar Gain Multiplier** (`solar_mult`) sensors (plus `adaptation_status`) to isolate which room is drifting. If an online multiplier drifted after temporary sensor/weather anomalies, reset it with `hydronic_mpc.reset_online_adaptation`.
- Common causes:
  - Missing large south/west windows (add them under **Manage Windows & Shutters**).
  - Unmapped high-wattage appliances like an oven, PC, or fireplace (add under **Manage Internal Heat Gains**).
  - Wrong `always_on_weight` or `hydraulic_weight` proportions, or `hp_status_entity` not excluding DHW cycles.
  - Missing `pass_through_weight` on a hallway/bedroom where transit pipes run under the floor.

### What happens if a room temperature sensor goes `unavailable` or the solver throws an error?
- **Active room sensor unavailable past `sensor_unavailable_timeout_minutes` (default `60 min`):**
  - The EKF marks `sensor_healthy = false` and continues predicting open-loop operative temperature from the physics model.
  - Affected active zones (heating or cooling; `hvac_mode == off` zones and hub `season_mode == off` are ignored) switch to bang-bang hysteresis fallback (`±fallback_hysteresis_c`, default `0.3 °C`) respecting `min_dwell_minutes`, `min_safe_flow_weight`, cooling `dew_point_guard_enabled`, and immediate `hard_overheat_c` (`+0.8 °C`) shutoff bypassing dwell. Healthy zones continue normal MPC.
  - Reason codes report `sensor_unhealthy_hysteresis_open`, `sensor_unhealthy_hysteresis_closed`, or `sensor_unhealthy_overheat`.
- **Observer or MPC solver exception:**
  - The coordinator catches the exception so updates stay online, switches all active zones to pure hysteresis fallback (`engine/fallback.py`) using live sensor temperature → persisted last-known temperature → neutral hold, preserves `min_safe_flow_weight`, and leaves heat-source curve/offset untouched (`None`).
- **Alerting:** Both conditions turn on `binary_sensor.<hub>_fallback_mode` (`device_class: problem`) and create a deduplicated `persistent_notification` that auto-dismisses once normal operation resumes.

## Anti-Seize Valve Exercise (Summer Protection)

During summer or long idle periods when the MPC keeps manifold loops at 0% for weeks, thermal actuators and valve pins can seize. When enabled (**Tuning → Anti-Seize Valve Exercise**, on by default), any controlled zone valve that has remained continuously closed for `valve_exercise_interval_days` (default `7` days) receives a brief open pulse for `valve_exercise_duration_minutes` (default `5` minutes).

- **Active Cooling & Safety Guard:** Valve exercise never opens zones while the heat pump is actively cooling (`cooling_active`, `hp_status == "cooling"`, compressor running in cooling mode, or any zone actively open for cooling), during defrost, or in Shadow Mode. If active cooling starts mid-pulse, the exercise is aborted immediately.
- **No Dwell Lock or False HVAC Action:** Exercise pulses do not update `last_valve_change_ts` (so `min_dwell_minutes` cannot hold an exercised valve open afterward), and the zone `climate` entity continues reporting `idle`.

---

[← Entities & Dashboards](entities-and-dashboards.md) | [Back to README](../README.md) | [Next: Architecture & Thermal Physics →](architecture.md)
