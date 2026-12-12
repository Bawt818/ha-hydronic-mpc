# Scheduling & PV Pre-Charging

[← Configuration Reference](configuration.md) | [Back to README](../README.md) | [Next: Entities & Dashboards →](entities-and-dashboards.md)

Concrete underfloor heating slabs take hours to warm up and hours to cool down. Traditional on/off schedules that flip a setpoint at 07:00 or 17:00 arrive hours late. **Hydronic Coupled MPC** inspects each zone's upcoming schedule over the full **8-hour MPC horizon** so it can coast down smoothly into Eco periods, pre-heat rooms ahead of Comfort periods, and store daytime PV surplus in the slab.

---

## Comfort & Eco Presets

Each controlled zone exposes:
- A `climate.<zone>` entity with two presets: **`comfort`** and **`eco`**.
- Dedicated per-zone `number` entities for each preset temperature:
  - `number.<zone>_comfort` (`15.0–26.0 °C`)
  - `number.<zone>_eco` (`15.0–26.0 °C`)
  - Plus `Comfort Cooling` and `Eco Cooling` (`18.0–28.0 °C`) when a `cooling_active_entity` is configured.

Changing the target temperature directly on `climate.<zone>` updates the currently active preset (`comfort` or `eco`) and persists it across Home Assistant restarts.

---

## Schedule Resolution Priority

To enable predictive schedule & PV optimization, ensure the hub switch **Schedule & PV Optimization** (`switch.<hub>_schedule_pv_optimization`) is **ON**.

For every zone, the coordinator resolves its schedule using the following priority order:

```mermaid
flowchart TD
    A["Zone Schedule Lookup"] --> B{"Enabled HACS Scheduler Card<br/>targeting climate.&lt;zone&gt;?"}
    B -- Yes --> C["Use Scheduler Card timeslots<br/>(preset_mode or set_temperature)"]
    B -- No --> D{"Per-zone HA schedule.*<br/>override configured?"}
    D -- Yes --> E["Use Zone Schedule Helper<br/>(ON = Comfort, OFF = Eco)"]
    D -- No --> F{"Hub Default House<br/>schedule.* configured?"}
    F -- Yes --> G["Use Hub Default Schedule<br/>(ON = Comfort, OFF = Eco)"]
    F -- No --> H["Hold Comfort 24/7<br/>(no setback)"]
```

### Supported Schedule Sources

1. **HACS Scheduler Card (`switch.schedule_*`) — Auto-Discovered**
   - Any enabled Scheduler Component schedule (`state` is `on` or `triggered`) whose target includes `climate.<zone>` is automatically discovered—no manual entity linking required.
   - Supported actions:
     - `climate.set_preset_mode` with `preset_mode: comfort` or `eco` *(recommended — lets you adjust temperatures from the per-zone `Comfort`/`Eco` number entities without editing schedules)*.
     - `climate.set_temperature` with an explicit `temperature` (automatically classified as `comfort` or `eco` relative to the midpoint between the zone's Comfort and Eco temperatures).
2. **Home Assistant `schedule.*` Helpers**
   - Create a standard **Schedule** helper in **Settings → Devices & Services → Helpers**.
   - Time blocks marked **ON** map to **Comfort**; blocks marked **OFF** map to **Eco**.
   - Assign it either per zone (**Manage Zones → Edit Zone → Zone Schedule Override**) or house-wide (**Schedule & PV Self-Consumption → Default House Schedule Helper**).
3. **No Schedule Configured**
   - The zone holds its **Comfort** setpoint 24/7.

You can inspect which source is active and when the next transition occurs on `sensor.<hub>_schedule_pv_status` or in the `schedule_source` and `next_schedule_change` attributes of each zone's `climate` / `decision_reason` entity.

---

## Predictive Schedule Behaviors

Because the optimizer reads the schedule across the full 8-hour horizon:

- **Predictive Night / Eco Coast-Down (`night_coast_down`):** Proactively closes setback zones while operative temperature is still above the effective Eco floor so you do not waste a heating cycle right before or during Eco, without starving rooms that drop below their Eco floor.
- **Morning & Daytime Opportunistic Eco Co-Opening:** Splits non-ramp Eco hours into three clear windows without adding extra presets:
  - **Overnight (`night_start_hour → 07:00`):** Keeps Eco ceilings strictly capped at `eco_target + deadband_c`.
  - **Early-Morning Wake-Up (`07:00 → morning_end_hour`):** When another zone starts a heating cycle, Eco rooms already within `0.15 °C` of their Eco floor can co-open (up to `min(comfort_target, eco_target + 0.30 °C)`) so rooms near their floor join an active cycle while sleeping/waking rooms stay cool.
  - **Daytime Opportunistic Pre-Heat (`morning_end_hour → night_start_hour`):** Once `morning_end_hour` (default `9.0`, configurable under **Schedule & PV Self-Consumption**) has passed and another zone calls for heat, Eco rooms with an upcoming Comfort period within the 8-hour horizon relax their ceiling up to their Comfort target (`comfort_ref`), piggybacking on active heat-pump cycles for higher hydraulic flow and lower return temperatures while staying quiet when no zone calls or on mild/sunny days.
- **Synchronized Pre-Heat Ramp-Up (`ramp_co_open`):** Dynamically computes `sync_ramp_h` (`2.5–6.0 h`) from the slowest-recovering primary setback zone (`hydraulic_weight >= 1.5`, using slab + air thermal deficit and effective HP duty), beginning synchronized warming ahead of Eco → Comfort step-ups so operative temperature arrives on schedule and small rooms don't short-cycle alone.
- **Daytime Deferral (`day_deferral`):** In the legacy 3-phase schedule, holds setback zones at or above their Eco floor during low-demand daytime periods when evening Comfort is still far away and no PV surplus is present, waiting until PV surplus arrives or the synchronized afternoon ramp-up begins. Per-zone schedules (`schedule.*` / Scheduler Card) use Eco hold (`night_coast_down`) above the Eco floor and open normally once a room falls below its Eco floor.
- **Morning Solar Eco-Floor Forgiveness (`solar_morning_forgiveness_c`, default `0.25 °C`):** Driven solely by forecast window solar gain (`q_sol`), not PV export forecasts—if a room is slightly below its Eco floor in the morning and strong window sun will warm it naturally, the optimizer forgives up to `solar_morning_forgiveness_c` without destabilizing cold-weather setback floors on cloudy mornings.

---

## Adaptive Cold-Weather Setback

Deep Eco setbacks work great in mild weather (+5 to +15 °C), but during freezing cold snaps a concrete slab that cools by 2 °C can take many hours to recover.

- **Hub Switch:** **Adaptive Cold-Weather Setback** (`switch.<hub>_adaptive_cold_setback`) linearly scales down the effective Eco drop as the blended outdoor reference (`0.75 × 6h EMA + 0.25 × horizon mean`) falls from `+3 °C` (100% of setback) to `-7 °C` (35% of setback, with a minimum floor of `max(35% × setback, 0.1 °C)`), keeping slabs responsive.
- **Per-Zone Opt-Out:** Under **Manage Zones → Edit Zone → Schedule, Cooling & PV**, uncheck **Reduce Eco Setback in Cold Weather** (`adaptive_cold_setback`) for rooms such as bedrooms that you always want to cool fully to their Eco target even in deep winter.

---

## Daytime PV Pre-Charging

If you have rooftop solar (PV), concrete UFH slabs act as a massive thermal battery. When surplus PV power is available, Hydronic Coupled MPC can gently over-charge eligible slabs up to a per-zone cap so the house coasts further into the evening on free solar heat. Across the 8-hour horizon, the PV pre-charge ceiling carries forward onto later steps so stored slab heat is not penalized as `overheat_guard` as solar production tapers.

### Recommended Sensors (Configure → Schedule & PV Self-Consumption)

- **Live PV Production Sensor (`pv_power_entity`):** Current inverter generation (W or kW).
- **Net Grid Export Power Sensor (`grid_export_entity`):** Live export to grid (W or kW).
- **PV Next-Hour Forecast Sensors (`pv_forecast_entities`):** Optional Solcast / Forecast.Solar next-hour power sensors for proactive pre-charging.
- **Installed PV Array Size (`pv_installed_kwp`):** Used as a fallback estimator from weather cloud cover when live/forecast PV sensors are not available.
- **Heat Pump Electrical Draw (`pv_hp_elec_power_w`, default `2000 W`)** and **Expected House Baseload (`pv_baseload_w`, default `400 W`):** Used to estimate what fraction of the heat pump's electrical draw is covered by PV surplus.

### Per-Zone Safety Cap (`pv_precharge_max_c`)

- Default: **`0.35 °C`** above Comfort operative temperature.
- Increase slightly (e.g., `0.5–0.8 °C`) on high-mass living areas with tile floors if you want more thermal storage.
- Set to **`0.0 °C`** on bedrooms or already-warm rooms to exclude them from PV pre-charging.

> [!TIP]
> Check `sensor.<hub>_schedule_pv_status` attributes (`pv_surplus_w`, `pv_forecast_peak_w`) on a sunny day to confirm your PV sensors are reporting in the expected sign/units before increasing `pv_precharge_max_c` or `pv_self_consumption_bonus`.

---

[← Configuration Reference](configuration.md) | [Back to README](../README.md) | [Next: Entities & Dashboards →](entities-and-dashboards.md)
