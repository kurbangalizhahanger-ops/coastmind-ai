# Web data exchange schema (version 1.0)

Produced by `scripts/export_demo.py` (`src/coastmind/export/json_export.py`), read by
`web/js/data-loader.js`. Files live in `web/public/demo-data/`.

## manifest.json

| key | type | meaning |
|---|---|---|
| schema_version | string | "1.0" |
| project, project_version | string | "CoastMind AI", package version |
| generated_utc | string | ISO 8601 time of export |
| data_nature | string | always states SYNTHETIC / HYPOTHETICAL |
| scenarios | list | `{id, description, file, size_bytes}` per scenario |
| model_metrics_heldout | list | held-out RMSE/MAE/R² per model (from `results/tables/model_metrics.csv`) |

## Encoded arrays

Large arrays use `{"encoding": "int16-base64-le", "scale": s, "units": u, "missing": -32768, "data": "<base64>"}`.
The value is `int16 × scale`; the sentinel `-32768` means missing (NaN, e.g. land).
`scale` is chosen per field so the largest |value| maps to about 32 000, so the quantisation error is at most `scale/2`.
Arrays are row-major: `index = j*nx + i`, with `j = 0` the offshore (south) row and `i = 0` the west column.
Time-dependent fields have `shape = [nt, ny, nx]` (time-major).
Masks are strings of `'0'`/`'1'` characters in the same order.

## Scenario file (`S1.json` … `S6.json`)

| key | content | units |
|---|---|---|
| schema_version, project_version, simulation_id, scenario_id, description, timestamp_utc, data_nature | identification | – |
| grid | nx, ny, dx_m, dy_m, x0_m, y0_m, index_order | m |
| coordinate_system | horizontal CRS, vertical_datum (MODEL_MSL), chart_datum_below_msl_m, z_positive = "up" | m |
| time | hydro_time_s[nt], morph_time_s[nt], morfac, spinup_s | s |
| forcing | tidal_amplitude_m, current/wind/wave direction (deg CCW from +x, direction travelled toward); series: boundary_level_m, current_speed_ms, wind_speed_ms, wave_height_m, wave_period_s (one value per snapshot) | m, m/s, s |
| sediment | d50_m, porosity, rho_s_kgm3, theta_cr, transport_formula, settling_velocity_ms | SI |
| bathymetry.z_b_initial | encoded [ny, nx] | m (MSL) |
| masks | land, breakwater, basin, entrance, channel, navigation, exclusion, terminal, solid | 0/1 |
| fields | eta (m), h (m), u, v (m/s), z_b (m), tau_max (Pa), q_mag (m²/s), hs_local (m); each encoded [nt, ny, nx] | see entry |
| diagnostics | water_mass_error_m3[nt], sediment_mass_error_m3[nt] | m³ |
| ai_predictions | t0_index, t_end_index, horizon_morph_s, simulated_dz (encoded), default_model, models{name: {dz, std or null, metrics{all, navigation}: mae_m, rmse_m, r2, bias_m}}, note | m |
| dredging | required_charted_depth_m, chart_datum_below_msl_m, capacity_m3, max_excavation_m, cost_units, plan_t0_index, plan_t_end_index, default_strategy, strategies{name: planned_volume_m3, remaining_shortfall_volume_m3, compliance_fraction, min_charted_depth_m, planned/reactive/environmental/total_cost_hcu, constraints_ok, cut (encoded, m)} | m, m³, HCU |

`ai_predictions` and `dredging` may be `null`; the viewer then shows "not available" and
never substitutes values. Costs are HCU (hypothetical cost units), not real currency.
