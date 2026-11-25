# Hydronic Coupled MPC

> [!WARNING]
> **Early Development (`v0.1.0`):** This integration is under active development and has not yet been thoroughly field-tested across diverse installations. It has primarily been developed and validated on a single ground-source heat pump (Luxtronik) and hydronic underfloor heating setup. Configuration options, entity schemas, and controller behavior may still change. Always start in **Shadow Mode** (enabled by default) before allowing live valve or heat-pump control.

Centralized **Model Predictive Control (MPC)** custom integration for Home Assistant, designed for hydronic underfloor heating (UFH) and optional passive brine cooling.

Instead of letting each room thermostat toggle actuators blindly, **Hydronic Coupled MPC** models the coupled thermal physics of all zones together, looks ahead over an 8-hour weather, solar, and PV horizon, and coordinates manifold valves—and optionally your heat pump's target curve offset—every 5 minutes.

---

## Who It's For

This integration is built for Home Assistant users with:

* **Hydronic underfloor heating (UFH)** connected to a heat pump (especially weather-compensated ground-source heat pumps such as **Luxtronik / Alpha Innotec**, though generic heat pumps work too).
* **Multiple motorized manifold loops** (with or without always-on / unvalved loops such as bathrooms).
* **Per-zone room temperature sensors** (plus optional humidity sensors, window shutters, internal power meters, and PV/grid telemetry).

It is especially helpful if you deal with concrete slab thermal lag, solar overheating through large windows, short-cycling caused by single small rooms opening alone, or wanting to pre-charge slabs with daytime PV surplus.

---

## How It Works

Every 5 minutes (plus event-driven refreshes on compressor/status changes), the integration runs a two-stage pipeline implemented in pure Python with zero external runtime dependencies:

1. **Coupled 2-Node Extended Kalman Filter (EKF) Observer**
   * Tracks air temperature ($T_{\text{air}}$), slab temperature ($T_{\text{slab}}$), and unmeasured heat disturbance bias ($d_{\text{bias}}$) for every zone.
   * Models inter-room thermal conductance (`couplings`), orientation-aware solar heat gain through windows (azimuth, tilt, overhangs, side-wall shading, and motorized shutter attenuation), and mapped internal gains (both sustained loads and short high-power spikes).
   * Online adaptation learns each zone's effective envelope heat-loss factor (`u_out_scale`) and solar multiplier while logging multi-horizon open-loop prediction MAEs (`30m`, `1h`, `2h`, `4h`).

2. **8-Hour Horizon MPC Optimizer**
   * Evaluates feasible valve combinations over an 8-hour forecast (30-minute steps) using **operative temperature** (a comfort blend of air temperature, slab temperature, and optional humidity).
   * Enforces minimum active hydraulic flow (`min_active_flow_weight`), minimum valve dwell times, and mid-cycle switching stability to protect compressor longevity and hydraulic balance.

---

## Key Features

* **Shadow Mode First:** Starts in read-only Shadow Mode, publishing recommended valves (`binary_sensor`), zone climates (`climate`), and full diagnostics without toggling any physical relays or heat-pump settings.
* **Night Setback & Daytime Deferral:** Weather-scaled cold-weather setback floors, morning solar/PV forgiveness, predictive night coast-down, and largest-room synchronized afternoon ramp-up.
* **Daytime PV Pre-Charging:** Stores surplus PV energy in the concrete slab within configurable per-zone temperature caps.
* **Optional Heat-Pump Curve Nudging:** Bounded adjustment of `heating_target_correction` (or equivalent offset) for mild-weather overheat suppression, PV pre-charge boost, and brine-drop long-cycle trimming—protected by daily write budgets, cooldowns, and hysteresis.
* **Passive Cooling & Dew-Point Guard:** Supports passive cooling prioritization with optional dew-point condensation lockout per zone.
* **Post-DHW Alignment (Opt-In):** Gentle optional opening bias after domestic hot water cycles finish to reduce future DHW interruptions.
* **Diagnostics:** Per-zone slab temp, operative temp, solar/UFH/internal gains, disturbance bias, 6 h predicted peak, required return temperature, active hydraulic flow fraction, and observer prediction MAEs.

---

## Installation

1. Copy `custom_components/hydronic_mpc` into your Home Assistant `config/custom_components/hydronic_mpc` directory.
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration** and search for **Hydronic Coupled MPC**.

To run the unit and mocked HA integration test suite locally:

```bash
PYTHONPATH=. pytest -v tests
```

---

## Documentation

Detailed configuration guides and tuning references are planned under [`docs/`](docs/) *(coming soon as the configuration schema stabilizes)*.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
