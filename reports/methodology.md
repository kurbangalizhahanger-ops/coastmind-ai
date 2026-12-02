# CoastMind AI: Methodology and Assumptions

This document lists every equation, numerical method and assumption in the code, with
units. Source files are given so each statement can be checked in the implementation.

> **Status of the data.** All results come from a numerical model of a **hypothetical**
> port. They are synthetic. Nothing in this project has been compared with field
> measurements, so the model is **verified** (the code solves its equations correctly)
> but **not validated** (we do not know how well the equations describe a real port).

---

## 1. Domain, datums and coordinates (`physics/grid.py`, `physics/bathymetry.py`)

| Item | Value | Note |
|---|---|---|
| Grid | 60 × 60 cells, Δx = Δy = 50 m (3 km × 3 km) | configurable; refinement study uses 90 and 120 |
| Horizontal frame | local planar metres, x alongshore, y cross-shore (landward) | rotation/translation to a projected CRS is supported |
| Vertical datum | MODEL_MSL (z = 0), z positive up | hypothetical |
| Chart datum (CD) | 1.0 m below MODEL_MSL | assumption standing in for lowest astronomical tide |
| Offshore bed | −14 m at y = 0, linear to 0 m at y = 2400 m | assumption |
| Beach / land | slope 0.02 above MSL; cells ≥ +2.5 m are solid (no flow) | assumption |
| Harbour basin | 800 m × 850 m, dredged to −12 m | hypothetical layout |
| Approach channel | 200 m wide, y = 300–1850 m, dredged to −12 m | hypothetical layout |
| Breakwaters | 50 m wide arms with a 200 m entrance | solid cells |
| Exclusion zone | 100 m × 150 m on the channel ("cable crossing"), no dredging | illustrative constraint |
| Initial-bed noise | Gaussian-smoothed random field, std 0.15 m, length 250 m, seed 42 | represents survey/bedform variability |

Quantities that must not be confused:
* **bed elevation** z_b (m, MSL, negative under water);
* **water-surface elevation** η (m, MSL);
* **water depth** h = η − z_b (m, changes with the tide);
* **charted depth** d_CD = z_CD − z_b with z_CD = −1.0 m (depth below chart datum, independent of the tide);
* **required navigable depth** d_req = 10.5 m below CD (assumption).

Real bathymetry can be imported (`data/bathymetry.py`) from ESRI ASCII, XYZ, NetCDF or
(with rasterio) GeoTIFF. Vertical datums are checked by `DatumRegistry`: combining two
datums without a registered, documented offset raises an error.

## 2. Hydrodynamics (`physics/hydrodynamics.py`, `physics/solver.py`)

2D depth-averaged shallow-water equations in conservative form, U = (u, v):

    ∂h/∂t + ∂(hu)/∂x + ∂(hv)/∂y = 0
    ∂(hu)/∂t + ∂(hu² + ½gh²)/∂x + ∂(huv)/∂y = −gh ∂z_b/∂x − g n² |U| u / h^{1/3} + τ_wx/ρ_w
    ∂(hv)/∂t + ∂(huv)/∂x + ∂(hv² + ½gh²)/∂y = −gh ∂z_b/∂y − g n² |U| v / h^{1/3} + τ_wy/ρ_w

Units: h [m], hu, hv [m²/s], every momentum term [m²/s²]. g = 9.81 m/s², ρ_w = 1025 kg/m³.
Because the bed is fixed within one hydrodynamic step, ∂h/∂t = ∂η/∂t.

**Spatial discretisation.** Cell-centred finite volumes, first order. Fluxes use the
**Rusanov (local Lax–Friedrichs)** flux with the **hydrostatic reconstruction** of
Audusse et al. (2004): at each face, z* = max(z_L, z_R) and h*_{L,R} = max(0, h + z − z*).
The bed-slope term is folded into the face fluxes, which gives three properties:
1. the lake at rest (η = const, U = 0) is preserved exactly, including at wet/dry edges;
2. water depth stays ≥ 0 under the CFL condition;
3. the same mass flux leaves one cell and enters its neighbour, so water volume is
   conserved to round-off.

**Time integration.** Explicit forward Euler, unsplit, adaptive step:

    Δt = C / max_cells( (|u| + √(gh))/Δx + (|v| + √(gh))/Δy ),   C = 0.45 ≤ 0.5

√(gh) is the shallow-water wave speed (≈ 11.7 m/s at 14 m depth), so Δt ≈ 1 s at 50 m
resolution. Recorded Δt ranged from 0.96 s down to a few ms; the very small values occur
only when the final step is shortened to land exactly on an output time.

**Friction.** Manning, n = 0.022 s/m^{1/3} (range 0.018–0.030 in the dataset), integrated
point-implicitly: q^{n+1} = q*/(1 + Δt g n² |U| / h^{4/3}). This is unconditionally stable
and cannot reverse the flow.

**Wind.** τ_w = ρ_a C_d |W| W with C_d = (0.8 + 0.065|W|)·10⁻³ (Wu 1982), ρ_a = 1.225 kg/m³.
Spatially uniform, applied where h > 0.05 m.

**Wetting and drying.** Cells with h ≤ 10⁻³ m are dry (velocity 0). Land and breakwaters are
"solid" cells with a numerical bed of +20 m, so the hydrostatic reconstruction turns them
into reflective walls.

**Boundaries** (one ghost-cell layer, `physics/boundaries.py`):
* offshore (south): prescribed level η = r(t)[η_mean + A sin(2πt/T_M2)], T_M2 = 12.42 h,
  with velocity zero-gradient;
* upstream lateral side: prescribed inflow velocity, scaled with depth as
  U(h) = U_ref (h/10 m)^{2/3} (Manning uniform-flow scaling) so shallow nearshore cells do
  not get the deep-water speed;
* downstream lateral side: transmissive (zero gradient; partly reflective);
* landward (north): wall.
All forcing is ramped in over 30 min with r(t) = sin²(πt/2T_ramp).
The model has no Coriolis force (domain 3 km) and no horizontal eddy viscosity; the
numerical diffusion of the first-order scheme dominates.

**Stability checks.** Every 50 steps: no NaN or inf, no negative depth, |U| < 10 m/s, else
`NumericalInstabilityError`. The water-mass budget V(t) − V(0) − ∫(boundary inflow) is
recorded at every output.

## 3. Waves (`physics/wave_model.py`): parametric, not a wave model

For offshore Hs₀, Tp and direction, each wet cell receives:
* the wavenumber k from ω² = gk tanh(kh), solved with Newton iterations;
* the linear shoaling coefficient K_s = √(c_g,deep / c_g);
* the depth-limited cap H_s ≤ γh, γ = 0.6 (assumption);
* an **assumed** sheltering factor of 0.25 inside the basin (diffraction is not computed);
* near-bed orbital velocity U_w = πH_s/(T_p sinh kh) and U_rms = U_w/√2.

The depth used here is Gaussian-smoothed over 100 m (about one wavelength). Without
smoothing, depth-limited waves gave a cell-scale feedback (deeper cell → higher waves →
more transport → deeper cell) that produced a checkerboard instability in the surf zone
during development.
**Not included:** refraction, diffraction, breaking dissipation, wave-driven set-up, and
radiation-stress-driven longshore currents. In this version waves only **stir sediment**,
by raising the bed shear stress.

## 4. Sediment transport (`sediment/`)

Sand: d50 = 0.2 mm (range 0.12–0.45 mm), d90 = 2·d50, ρ_s = 2650 kg/m³, porosity p = 0.4,
ν = 1.36·10⁻⁶ m²/s.

* Dimensionless grain size: D* = [g(s−1)/ν²]^{1/3} d50.
* Critical Shields parameter (Soulsby & Whitehouse 1997): θ_cr = 0.30/(1+1.2D*) + 0.055[1 − exp(−0.020D*)].
* Settling velocity (Soulsby 1997): w_s = ν/d [√(10.36² + 1.049D*³) − 10.36].
* Skin-friction stresses (Soulsby 1997): current τ_c = ρC_D|U|², C_D = [0.40/(ln(h/z₀) − 1)]²,
  z₀ = 2.5d50/30. Wave τ_w = ½ρ f_w U_w², f_w = 1.39(A/z₀)^{−0.52}.
  Combined τ_m = τ_c[1 + 1.2(τ_w/(τ_c+τ_w))^{3.2}] and
  τ_max = √((τ_m + τ_w|cos φ|)² + (τ_w sin φ)²).
  The hydrodynamic solver uses Manning (total resistance), while sediment uses skin
  friction, because bedform drag does not move grains.

**Transport formula (default): Soulsby–van Rijn total load** (Soulsby 1997):

    q_t = A_s Ū [(Ū² + 0.018 U_rms²/C_D)^{1/2} − U_cr]^{2.4}
    A_sb = 0.005 h (d50/h)^{1.2} / [(s−1) g d50]^{1.2}
    A_ss = 0.012 d50 D*^{−0.6} / [(s−1) g d50]^{1.2}
    U_cr = 0.19 d50^{0.1} log10(4h/d90)     (0.1 ≤ d50 ≤ 0.5 mm)
    U_cr = 8.5  d50^{0.6} log10(4h/d90)     (0.5 < d50 ≤ 2 mm)

q_t is a volumetric rate per unit width [m²/s]. **Why this formula:** it is made for sand in
combined waves and currents, which is the setting here. The other candidate, Meyer-Peter &
Müller (corrected by Wong & Parker 2006: q_b = 3.97(θ − 0.0495)^{1.5}√((s−1)gd³)), was derived
for steady river bed load on sand–gravel beds and ignores suspension. It is implemented
only for comparison (`--formula mpm_wong_parker`). Neither formula is combined with the
other. SvR assumes **local equilibrium**: suspended sediment responds instantly to the
flow, with no settling lag.

**Optional suspended-load extension** (`suspended_load.py`, off by default): depth-averaged
advection of hc with exchange E − D = w_s(c_eq − αc). When it is enabled, only the
bed-load part A_sb goes into the Exner equation, which avoids counting the suspended part twice.

**Direction and slope.** Transport follows the depth-averaged current. The gravity (bed-slope)
effect is applied at cell faces as q = q₀ − α_bs|q₀|∇z_b with α_bs = 1.6. Along the flow this
equals Soulsby's (1 − 1.6 tan β) factor; it is also diffusive, which damps grid-scale bed noise.

## 5. Bed evolution (`sediment/exner.py`, `morphodynamics.py`)

Exner: (1 − p) ∂z_b/∂t + ∇·q = 0, discretised conservatively with **upwind face fluxes**.
Faces next to inactive cells (solid, or h < 0.1 m) carry no flux. During development,
transport into dry beach cells, which could never export it again, produced unbounded
spikes. Open boundaries pass the adjacent cell's flux (equilibrium inflow/outflow).

Sequential coupling at every hydrodynamic step, after a 1 h hydro-only spin-up:
flow → waves (updated every 300 s) → stresses → transport → Exner with Δt_m = MORFAC·Δt
→ new bed passed to the solver. The solver keeps h, so water volume is conserved and
η = h + z_b changes.

**MORFAC = 20** (Roelvink 2006): 6 h of flow represents 5 days of morphology. This assumes
the flow adjusts quickly to bed change and that forcing is roughly steady over the scaled
period. It is a large simplification for the storm scenario S6.
Safeguards: |Δz_b| per step ≤ 0.05 m (the largest seen was about 5·10⁻⁴ m); sediment budget
(1 − p)ΣΔz_b A − ∫(boundary inflow) recorded. In all runs it is < 4·10⁻⁹ m³, which is round-off.

## 6. Scenarios and dataset (`experiments/scenarios.py`, `configs/scenarios.yaml`)

Six named experiments (S1 calm … S6 passing storm) plus 56 Latin-hypercube scenarios
(seed 2024). The parameter ranges are **assumptions** for a micro-tidal sandy coast with a
moderate wave climate: tide amplitude 0.3–1.0 m, current 0–0.9 m/s, wind 0–16 m/s,
Hs 0.2–2.2 m, Tp 4–11 s, d50 0.12–0.45 mm, n 0.018–0.030, offshore bed −16 to −11 m,
perturbation 0–0.4 m. Eight out-of-distribution (OOD) scenarios differ only in the current
speed (0.95–1.25 m/s). Each run saves 13 snapshots (every 30 min of hydrodynamic time
= 10 h of morphology) of 15 gridded fields to NetCDF (`docs/dataset_schema.md`).

## 7. Machine learning (`ai/`)

* **Target:** Δz_b = z_b(t_{k+m}) − z_b(t_k), horizons m = 1, 2, 4 snapshots (0.42, 0.83 and 1.67 morphological days).
* **Inputs (26):** h, u, v, |U|, η, z_b, ∂z_b/∂x, ∂z_b/∂y, τ_max, θ_max, q_x, q_y, |q|, ∇·q, previous Δz_b,
  local Hs, U_w, wind speed and direction (cos, sin), offshore Hs, Tp, boundary current,
  d50, n, and horizon Δt_m. All are known at t_k; nothing comes from the future.
* **Split by scenario:** 34 train, 7 validation and 7 test scenarios, plus 8 OOD. No grid cell of a
  test scenario is ever seen in training, which prevents spatial and temporal leakage.
* **Models:**
  - A. persistence (Δz = 0, mandatory);
  - A2. Exner extrapolation Δz = −Δt_m ∇·q/(1−p) (a physics baseline using the same inputs);
  - ridge regression;
  - Random Forest (200 trees, depth 18, min leaf 5, 50 % of features per split);
  - XGBoost (≤ 800 trees, depth 8, learning rate 0.05, early stopping on validation);
  - **hybrid** RF and XGBoost, which learn only the *residual* left after Exner extrapolation;
  - LSTM (sequence length 4, 48 hidden units), trained on m = 1 only.
* **Metrics:** MAE, RMSE, R², bias, skill versus persistence, runtime, spatial error maps,
  plausibility flags (|Δz| > 2 m, or deposition larger than the water depth), and coverage of
  the RF tree-spread interval. The spread is reported as an uncertainty *indicator*. Its
  measured coverage (≈ 97–99 % for ±1.96σ) shows it is **not** a calibrated probability.

## 8. Dredging decision support (`optimization/`)

Deficit s_i = max(0, d_req − d_CD,i) inside the navigation area; V_i = A_i s_i; V_total = ΣV_i.
The AI-assisted plan solves a linear programme (SciPy HiGHS):

    min Σ A_i [(c + λ p_env w_i) x_i + P π_i s_i]
    s.t. x_i + s_i ≥ deficit_i;  Σ A_i x_i ≤ 60 000 m³;  c Σ A_i x_i ≤ budget − mobilisation;
         0 ≤ x_i ≤ 1.5 m;  x_i = 0 in the exclusion zone

where x_i is the cut depth [m], s_i the remaining shortfall, w_i ∈ [0, 1] a habitat weight,
and π_i the priority (entrance 1.0, channel 0.9, basin 0.7). The safety margin is
1 × the validation RMSE of the model in the navigation area. All costs are **HCU
(hypothetical cost units)**: unit 12 HCU/m³, mobilisation 50 000 HCU, reactive dredging ×1.5,
environmental penalty 20 HCU/m³ at w = 1, shortfall penalty 500 HCU/m³.

Strategies compared on the true simulated bed at the end of the horizon:
no predictive maintenance (reactive), threshold (dredge cells within 0.3 m of d_req down to
d_req + 0.5 m), AI-LP for each model, and an oracle LP with perfect foresight.
**Limitation:** the dredged trench is not re-simulated, so its faster infill is ignored.

## 9. Verification versus validation

| Level | What we did | Result |
|---|---|---|
| Code verification | lake at rest, closed-basin mass, Ritter dam break, wind set-up, Manning normal flow, Exner conservation; 57 pytest tests | all pass (see report) |
| Numerical convergence | dam-break grid refinement (observed order 0.65); port grid 60/90/120; CFL 0.2–0.45 | converging; time step does not matter |
| Physical validation | **not done**: needs field data (bathymetric surveys before/after, ADCP currents, wave buoy) | pending |
| AI validation | held-out synthetic scenarios only | reflects the simulator, not reality |
