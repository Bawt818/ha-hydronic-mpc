# Architecture & Thermal Physics

[← Tuning & Advanced](tuning-and-advanced.md) | [Back to README](../README.md)

Hydronic Coupled MPC is implemented in **pure Python with zero external runtime dependencies** (`requirements: []` in `manifest.json`), keeping Home Assistant installs fast, portable, and free of compiled scientific-package wheels.

---

## 5-Minute Control Loop & Event Triggers

The `HydronicMPCCoordinator` (`coordinator.py`) runs every **5 minutes** (`UPDATE_INTERVAL_MINUTES = 5`) and also subscribes to state-change listeners on `compressor_entity`, `hp_status_entity`, and `cooling_active_entity` for prompt cycle-edge reactions. Home Assistant I/O bridges are split cleanly from the pure-Python `engine/` package:
- `telemetry.py` — live HA state readers (temperatures, valves, shutters, internal gains, solar pyranometer scaling)
- `engine/heat_source.py` — `HeatSourceProfile` capability registry (`gshp_fixed`, `gshp_inverter`, `ashp_inverter`, `ashp_fixed`, `boiler`, `district_shared`), legacy migration (`normalize_heat_source_type`), temperature-adjusted inverter minimum output (`effective_min_power_w`), part-load & ASHP high-speed frosting COP (`estimate_cop(..., load_frac=...)`), defrost-band detection (`is_in_defrost_band`), and centralized `is_heating_active()` / `is_dhw_active()` detection (including supply/return $\Delta T \ge 1.5\text{ K}$ fallback at supply $\ge 25.0\text{ °C}$ for `boiler` and `district_shared`)
- `weather.py` — `WeatherForecastFetcher` caching `weather.get_forecasts` for 15 minutes (with preferred forecast-type memory, 60-second failure retry backoff, and 1-hour stale-grace fallback) while still reading live outdoor temperature, cloud cover, and weather condition every tick
- `schedule_bridge.py` — Scheduler Card switch auto-discovery and native HA `schedule.*` horizon resolution
- `gain_history.py` — daily non-blocking Recorder loader (`get_significant_states` + `statistics_during_period`) refreshing per-source internal heat gain persistence profiles

Persistent state (EKF state vector, covariance, learned `u_out_scale` / `solar_mult`, per-zone UFH cooldown timestamps, learned internal gain persistence & thermal release-lag profiles, internal-gain reservoir EMA state, valve dwell timestamps, cycle-trim hold state, preset temperatures, and daily curve-write timestamps) is stored atomically in Home Assistant `.storage/hydronic_mpc_state_*`.

```mermaid
sequenceDiagram
    participant HA as Home Assistant State
    participant Coord as HydronicMPCCoordinator
    participant Obs as CoupledThermalObserver (3N EKF)
    participant MPC as CoupledMPCOptimizer (8h Horizon)
    participant Act as Relays & HP Curve

    HA->>Coord: 5-min tick (or compressor/status change)
    Coord->>HA: Read TelemetrySnapshot + Hourly Weather + Schedules
    Coord->>Obs: predict_and_update(dt, telemetry, q_sol, q_int)
    Obs-->>Coord: ZoneEstimate[] + multi-horizon MAEs + adapted scales
    Coord->>MPC: decide(config, observer, telemetry, forecast, schedules)
    MPC-->>Coord: ControlDecision (valves, reasons, curve offset, diagnostics)
    alt Shadow Mode ON
        Coord->>HA: Publish recommended_valve & diagnostics only
    else Shadow Mode OFF
        Coord->>Act: Apply manifold relay switches (respecting polarity & dwell)
        opt Curve Nudge Enabled & Within Budget/Cooldown
            Coord->>Act: Write bounded curve offset to number.*
        end
    end
```

---

## Coupled 2-Node Thermal Model (`engine/thermal.py`)

Each controlled zone $i \in \{1, \dots, N\}$ is modeled with **three states**:
- $T_{\text{air}, i}$ — room air temperature (°C)
- $T_{\text{slab}, i}$ — concrete floor slab temperature (°C)
- $d_{\text{bias}, i}$ — slowly decaying unmeasured heat disturbance (W, time constant $\tau_d = 3\text{ h}$)

### Hydraulic Power Sharing

Total heat pump thermal output $Q_{\text{hp}}$ is strictly `0 W` whenever the compressor is off or `hp_status != "heating"` (so domestic hot water cycles never inject phantom heat into slabs), and `0 W` if total open flow weight is `0`. When heating with positive open flow, power is shared proportionally across always-open loops, currently open uncontrolled loops, and currently open controlled loops:

$$
Q_{\text{ufh}, i} = Q_{\text{hp}} \cdot \min\!\left(1,\ \frac{w_i \cdot u_i + w_{\text{pass}, i}^{\text{eff}}}{w_{\text{aoz}} + w_{\text{unctrl,open}} + \sum_j w_j \cdot u_j}\right)
$$

where $u_i \in \{0, 1\}$ is zone $i$'s valve state, $w_i$ is `hydraulic_weight`, $w_{\text{pass}, i}^{\text{eff}}$ is `pass_through_weight` (credited only when downstream loops other than zone $i$ are flowing), $w_{\text{aoz}}$ is `always_on_weight` ($\ge 0$), and $w_{\text{unctrl,open}}$ is the sum of live open `uncontrolled_zones` weights.

### Energy Balance Equations

Integrated with sub-stepped Euler ($\Delta t_{\text{sub}} \le 300\text{ s}$):

$$
C_{\text{slab}, i} \frac{dT_{\text{slab}, i}}{dt} = Q_{\text{ufh}, i} + 0.35 \cdot Q_{\text{sol}, i} + 0.25 \cdot Q_{\text{int,rad}, i} - G_{sa, i}(T_{\text{slab}, i} - T_{\text{air}, i})
$$

$$
C_{\text{air}, i} \frac{dT_{\text{air}, i}}{dt} = G_{sa, i}(T_{\text{slab}, i} - T_{\text{air}, i}) - U_{\text{out}, i}^{\text{eff}}(T_{\text{air}, i} - T_{\text{out}}) + \sum_{j} G_{ij}(T_{\text{air}, j} - T_{\text{air}, i}) + 0.65 \cdot Q_{\text{sol}, i} + (Q_{\text{int}, i} - 0.25 \cdot Q_{\text{int,rad}, i}) + Q_{\text{base}, i} + d_{\text{bias}, i}
$$

where $35\%$ of window solar gain heats the slab directly (`SOLAR_SLAB_FRACTION = 0.35`) and $65\%$ heats the room air, $25\%$ of radiant internal gains (`is_radiant = true`, e.g. fireplaces/wood stoves, smoothed with a 45-minute EMA) heats the slab directly (`RADIANT_GAIN_SLAB_FRACTION = 0.25`), $G_{ij}$ is the inter-room conductance from **Manage Inter-Room Couplings**, and $U_{\text{out}, i}^{\text{eff}} = U_{\text{out}, i} \cdot s_{u, i}$ (where $s_{u, i}$ is the learned `u_out_scale`). Zones with opt-in `ambient_coupling_wk` ($G_{\text{amb}, i} > 0$) additionally include a house-core boundary term $G_{\text{amb}, i}(T_{\text{amb}} - T_{\text{air}, i})$ where $T_{\text{amb}}$ is read from `ambient_temp_entity` (or falls back to `ambient_temp_c`, default `21.0 °C`).

### Initial Thermal Priors from Floor Area & Finish

When a zone is configured, `compute_zone_thermal_params()` in `const.py` estimates its starting 2-node parameters from its rough floor area $A$ (m²), floor finish, rug/furniture coverage $\text{cov}$ (`covered_floor_pct`, %), and envelope multiplier $f_{\text{env}}$ (`envelope_loss_factor`):

| Floor Finish | $g_{sa}$ per m² (W/(K·m²)) | Base Operative $\alpha_{\text{base}}$ | Derived Priors |
| :--- | :---: | :---: | :--- |
| **Tile / Stone** (`tile`) | `10.5` | `0.70` | $C_{\text{slab}} = 0.42 \cdot A$ MJ/K, $C_{\text{air}} = 0.14 \cdot A$ MJ/K |
| **Mixed (Tile & Wood)** (`mixed`) | `9.0` | `0.72` | $G_{sa} = A \cdot g_{sa} \cdot (1 - 0.5 \cdot \text{cov}/100)$ W/K |
| **Hardwood / Laminate** (`hardwood`) | `8.0` | `0.74` | $U_{\text{out}} = (4.0 + 0.32 \cdot A) \cdot f_{\text{env}}$ W/K |
| **Carpet / Heavy Rugs** (`carpet`) | `5.5` | `0.80` | $\alpha_{\text{op}} = \text{clamp}(\alpha_{\text{base}} + 0.08 \cdot \text{cov}/100,\ 0.65,\ 0.85)$ |

---

## Operative Temperature & Radiant Chill (`engine/comfort.py`)

Rather than controlling raw air temperature alone, the optimizer regulates **operative (feels-like) temperature**:

$$
T_{\text{op}, i} = \alpha_i T_{\text{air}, i} + (1 - \alpha_i) T_{\text{slab}, i} + \Delta T_{\text{env}, i} + \Delta T_{\text{rad}, i} + c_{\text{rh}} \cdot \text{clamp}(\text{RH}_i - 45,\ -20,\ 25)
$$

- **Slab Radiant Weight ($1 - \alpha_i$):** Derived from floor finish (`tile` = `0.30`, `mixed` = `0.28`, `hardwood` = `0.26`, `carpet` = `0.20`, adjusted for `covered_floor_pct`).
- **Cold Exterior Wall & Window Radiant Offset ($\Delta T_{\text{env}, i}$):** Controlled by `envelope_radiant_coeff` (default `1.0`). Estimates radiant chill from cold exterior walls (tracked with a slow outdoor temperature filter) and glazing (tracked with live outdoor temperature), accounting for a `30%` window-conductance reduction when motorized shutters are closed. Clamped to `[-1.0, +0.5] °C`.
- **Radiant Internal Gain Boost ($\Delta T_{\text{rad}, i}$):** For gains flagged `is_radiant = true`, estimates mean-radiant warmth (`RADIANT_GAIN_MRT_FRACTION = 0.35`, scaled by `envelope_radiant_coeff`, clamped to `[0.0, +1.0] °C`).
- **Humidity Adjustment ($c_{\text{rh}} = 0.01\text{ °C}/\%$):** Mild comfort shift when a zone humidity sensor is configured.

---

## 3N Extended Kalman Filter & Online Adaptation (`engine/observer.py`)

The observer maintains a $3N$-dimensional state vector $[T_{\text{air}, 1..N},\ T_{\text{slab}, 1..N},\ d_{\text{bias}, 1..N}]$ and full $3N \times 3N$ covariance matrix $P$ using pure-Python matrix linear algebra (`engine/linalg.py`):

- **Predict:** Advances states through `step_thermal_model` and propagates covariance via the discrete-time $3N \times 3N$ Jacobian $F$ and process noise $Q$.
- **Measurement Update:** Assimilates healthy room air temperature measurements, automatically flagging missing/stale sensors (`sensor_healthy = false`) so the model coasts cleanly without corrupting covariance.
- **Open-Loop Horizon Verification:** Stores historical state snapshots and scores pure open-loop predictions at **30m, 1h, 2h, and 4h** horizons (`mae_30m`, `mae_1h`, `mae_2h`, `mae_4h`).
- **Bounded Online Adaptation:** Gently nudges per-zone `u_out_scale` (`[0.65, 1.45]`, time constant `40 h` at night / `80 h` low-sun daytime, `20 W` deadband, with a 30-hour directional consistency damper down to `0.15x` when oscillating vs. full speed on consistent drift) and `solar_mult` (`[0.55, 1.45]`, time constant `20 h` at `>= 600 W` raw solar and scaled linearly by `min(1, q_sol_raw / 600 W)`, `25 W` deadband) while preserving net heat balance. Adaptation is gated **per zone**—pausing only for zones whose own UFH circuit is active (`> 50 W` or valve open) or within a `45 min` post-UFH cooldown, plus global defrost pauses, a `45 min` cooldown after internal-gain jumps `> 100 W`, and an `18 h` `heat_spike_cooldown` on `u_out_scale` after high-watt internal gains (`>= 1000 W`) or positive low-solar `d_bias` spikes (`>= 250 W` above `max(0, d_bias_base)`, with symmetric `negative_disturbance` gating on `<= -250 W` drops so overestimated gain tails cannot pull `d_bias_base` negative and self-lock the cooldown) so lingering radiant wall discharge cannot drag `u_out_scale` downward—so idle zones continue adapting even while other zones heat. `solar_mult` additionally requires clear/partly-cloudy skies (transmittance `>= 0.55`, cloud cover `<= 60%`, or live pyranometer confirmation), solar elevation `>= 7°`, raw unscaled solar gain `>= 200 W`, low shutter obstruction (`<= 35%`), and is driven by excess `d_bias` above a 6-hour low-solar baseline EWMA (`d_bias_base`) so steady envelope bias is never misattributed to the sun.

---

## 8-Hour Horizon MPC Optimizer & Solar Geometry (`engine/optimizer.py`, `engine/mpc/`, `engine/solar.py`)

- **Solar Geometry (`solar.py`):** Computes sun elevation and azimuth from Home Assistant's configured latitude/longitude, decomposes clear-sky irradiance through an energy-conserving cloud model (`decompose_cloudy_irradiance`, collapsing direct beam `DNI → 0` under overcast skies so vertical windows receive only diffuse and ground-reflected radiation rather than phantom direct beam), and projects irradiance onto each configured window's azimuth, tilt, SHGC, overhang elevation cutoff, side-wall azimuth bounds, fixed shading factor, and live/expected shutter closure.
- **Modular Optimizer Facade (`engine/optimizer.py` + `engine/mpc/`):** `HydronicMPCOptimizer` delegates each stage of the 8-hour horizon solve (`horizon_hours = 8`, `step_minutes = 30`, i.e., 16 steps) to focused submodules:
  - `engine/mpc/horizon.py` — weather/solar/PV horizon precomputation, per-source internal heat gain persistence, energy-conserving thermal release lag (`learned_tau_release_s` auto-learned from isolated `d_bias` residuals or manually overridden via `thermal_lag_min`), & optional habitual forecasting (`engine/gain_persistence.py`, `gain_history.py`), feasible valve candidate enumeration, safe-flow bounds/padding, and shared operative-temperature helpers.
  - `engine/duty_cycle.py` — online `DutyCycleLearner` learning outdoor-temperature-binned (`-10, -3, +2, +7, +13 °C`) effective sustained heating delivery fraction `d(T_out)` during genuine demand windows via a 4-tier telemetry hierarchy (`heat_output` → `flow_delta` with self-calibrating `dt_ref_k` → `binary` → `HeatSourceProfile` prior), persisted in `.storage` and resettable via `hydronic_mpc.reset_online_adaptation`.
  - `engine/mpc/bounds.py` — per-tick `HeatingContext` assembly (two-regime inverter classification via house net demand vs temperature-adjusted `eff_min_hp_power_w` ramping `mod_regime_frac ∈ [0, 1]`, unified normalized `thermal_cost_h` combining `eff_price / COP` across the horizon) and `ComfortBounds` builder (per-zone or legacy schedules, adaptive cold setback, slab+air slowest-primary `sync_ramp_h` duration (`2.5–6.0 h`) scaled by learned `d(T_out_mean)`, unified ASHP COP × dynamic-price pre-charge headroom with `peak_high` carry-over, early-morning vs. post-`morning_end_hour` opportunistic Eco co-open ceilings, solar/PV forgiveness, and PV pre-charge headroom).
  - `engine/mpc/rollout.py` — closed-loop future valve policy, isolated per-step UFH heat-delivery model (`compute_step_ufh_power`, capping future-step sustained power at `d(T_out[k]) * nominal_hp_power_w` while allowing `k == 0` active cycles to reach `active_actual_w`), Regime A inverter hydraulic slew-rate penalty (active only while heating), emitter-area flow-temp pinch & high-speed ASHP frosting COP penalties, Regime B low-load batching fallback (`batch_scale = 1 - mod_regime_frac`), physical ASHP defrost flow floor separated from `cand_low_load_scale`, asymmetric horizon/terminal candidate scoring (`overheat_weight = 4.0` vs `underheat_weight = 1.0`, `deadband_c = 0.15 °C`, soft flow batching, valve dwell locks with sustained internal-gain overheat bypass and fast reopen, mid-cycle stability penalties, cold-cloudy / PV / post-DHW bonuses), and pure 6h diagnostic coasting rollout.
  - `engine/mpc/reasons.py` — unhealthy-sensor fallback, per-zone diagnostic reason classification, and hub schedule-phase summary.
  - `engine/mpc/cooling.py` — passive GSHP and active ASHP cooling valve selection with profile-aware dew-point lock (`2.0 °C` active / `1.5 °C` passive), PV pre-cool bias for active cooling, and hard safe-flow padding.
  - `engine/mpc/hp_control.py` — `required_water_temp_c` estimation (return or flow referenced, calibrated $1.5 + 1.8\,\Delta T_{\text{sa}}$ UFH model with bounded negative $d_{\text{bias}}$, highest-demand open primary zone with `+0.5 K` minor-zone cap, AOZ minor-zone baseline anchor, linear schedule ramp progression, cold-slab pacing, and 25-minute EMA smoothing), two-layer heat-pump curve-offset control (Layer 1: base curve tracking with idle underheat suppression release toward `0.0 K`, proactive Regime A downward trim, unified thermal-cost boost/suppress, ASHP frosting-band high-load boost cap, 0-AOZ `min_safe_flow_hold` proportional suppression, and decoupled PV boost; Layer 2: fixed-speed rolling-fatigue & mild-day cycle shaper with reload fatigue floor and cold-weather comfort-deficit guard), and optional direct absolute target water-temperature control (`hp_target_write_entity` within `[hp_min_water_temp_c, hp_max_water_temp_c]`) gated by write budgets and cooldowns.

---

## Historical System Identification (`engine/calibration.py`, `calibration.py`)

In addition to floor-area/finish priors and live EKF adaptation, Hydronic Coupled MPC includes a **zero-dependency, pure-Python reverse-mode adjoint optimizer** that fits the coupled 2-node model directly to Home Assistant Recorder history:

- **Recorder Pipeline (`calibration.py`):** Queries `get_significant_states` (plus optional `statistics_during_period` fallback for sparse numeric sensors), aligns telemetry onto a 5-minute UTC grid using the exact same rules as `telemetry.py` (actuator polarity, `kW -> W` normalization, DHW `0 W` exclusion, cooling interval exclusion, shutter positions, and explicit internal gains), and executes fitting inside Home Assistant's executor thread.
- **Exact Discrete Adjoint + Annealed Robust Loss (`engine/calibration.py`):** Evaluates overlapping 48h contiguous training blocks (with 4h slab-state warm-up) using a two-stage Huber ($\delta = 0.5\text{ °C}$) → Cauchy ($\sigma = 0.35\text{ °C}$) loss schedule and weighted L2 regularization toward physical priors, computing exact gradients across all parameters in a single forward + backward sweep per iteration. Monitored high-wattage gains (`18 h` cooldown) and sensorless unmodeled warming spikes are masked **per zone** (plus strongly coupled neighbors `>= 15 W/K`) so unaffected rooms remain usable for fitting.
- **Golden Episodes Library (`engine/episodes.py`):** Automatically harvests clean, high-excitation 24h pockets (requiring a 24h pre-episode quiet margin so radiant wall heat from prior burns has dissipated) into a topology-fingerprinted `.storage/hydronic_mpc_episodes_<entry_id>` library stratified across 4 buckets (`cold_night`, `active_heating`, `high_solar`, `general_clean`; max 12 episodes). Adjacent clean episodes stitch seamlessly into 48h+ blocks while disjoint episodes are separated by `valid_step=False` sentinels.
- **Held-Out Validation & Safe Rollback:** Evaluates both the current baseline (including live EKF `u_out_scale` / `solar_mult`) and the calibrated parameters on the strictly held-out final 30% of history (`rolling_4h_rmse_c`, `rolling_6h_rmse_c`, `open_loop_rmse_c`), enforcing safety gates for short/low-heating datasets and saving a pre-calibration storage snapshot for 1-click revert.

---

## Testing

Run the unit and mocked Home Assistant integration test suite locally:

```bash
PYTHONPATH=. pytest -v tests
```

---

[← Tuning & Advanced](tuning-and-advanced.md) | [Back to README](../README.md)
