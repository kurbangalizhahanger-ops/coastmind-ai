# Synthetic dataset schema

**Nature:** synthetic numerical-model output for a hypothetical port. These are not observations.
**Generator:** `python scripts/generate_dataset.py` (seed 2024, 56 scenarios, about 7 min on 7 cores).
**Files:** `data/synthetic/scenarios/<id>.nc` (NetCDF3, written by xarray's scipy engine, about 2.7 MB each);
parameters in `data/metadata/dataset_scenarios.csv`; run log in `data/metadata/dataset_metadata.json`.
Scenario ids `id_000…id_047` are in-distribution; `ood_000…ood_007` have stronger currents.

## Dimensions and coordinates
`time` (13 snapshots, every 1800 s after a 3600 s spin-up), `y` (60), `x` (60).
Coordinates: `time` [s, hydrodynamic], `morph_time` [s, = (time − spin-up) × MORFAC], `x`, `y` [m, cell centres].

## Variables (time, y, x)
| name | units | description |
|---|---|---|
| eta | m | free-surface elevation (MODEL_MSL); NaN on solid cells |
| h | m | water depth |
| u, v | m/s | depth-averaged velocity |
| z_b | m | bed elevation (MODEL_MSL) |
| tau_max, tau_c, tau_w | Pa | max combined, current, wave skin bed shear stress |
| theta_max | – | Shields parameter from tau_max |
| qx, qy | m²/s | volumetric sediment transport per unit width |
| mobile | 0/1 | threshold of motion exceeded |
| hs_local, u_orbital | m, m/s | parametric local wave height, orbital velocity |
| c_susp | – | suspended concentration (0 when the extension is disabled) |

## Variables (time)
max_speed [m/s], water_volume [m³], water_mass_error [m³], sediment_mass_error [m³],
sediment_boundary_inflow [m³], bc_level [m], f_current_speed [m/s], f_wind_speed [m/s],
f_wave_height [m], f_wave_period [s].

## Static (y, x)
z_b_initial [m]; mask_land, mask_breakwater, mask_basin, mask_entrance, mask_channel,
mask_navigation, mask_exclusion, mask_terminal, mask_solid [0/1]; environmental_weight [0–1].

## Global attributes
scenario_id, data_nature, coastmind_version, grid_dx_m/dy_m/nx/ny, horizontal_crs, vertical_datum,
manning_n, d50_m, d90_m, porosity, rho_s, theta_cr, settling_velocity_ms, transport_formula, morfac,
spinup_s, cfl, tidal_amplitude_m, current/wind/wave_direction_deg, n_steps, dt_min_s, dt_max_s,
max_dz_step_m, wall_time_s, scenario_json (full scenario dictionary), scenario_* (scalar inputs).

## ML sample tables (`data/processed/samples_<split>.npz`)
One row per (scenario, snapshot k, horizon m, cell j,i): the 26 features listed in
`src/coastmind/ai/preprocessing.py`, target `dz_target` [m], and meta columns
`scenario_id, k, m, j, i, in_nav`. The split is in `data/processed/split.json`.
