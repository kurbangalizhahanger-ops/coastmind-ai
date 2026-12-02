# CoastMind AI: An Integrated Hydrodynamic and Machine Learning Framework for Coastal Sediment Prediction and Intelligent Dredging Support

*Independent educational engineering research project. Built with help from AI tools (Claude) for code and explanations.*
*All results are synthetic numerical-model output for a hypothetical port. Version 0.1.0, December 2026.*

## 1. Abstract

Navigation channels fill with sediment, and the cost of keeping them deep depends on
knowing *where* and *when* they will become too shallow. CoastMind AI couples a 2D
finite-volume shallow-water solver with a Soulsby–van Rijn sediment-transport model and an
Exner bed update to simulate a hypothetical 3 km × 3 km sandy-coast port. From 56
simulated scenarios we trained machine-learning models to predict seabed change 0.4–1.7
morphological days ahead, and used the predictions in a linear-programming dredging planner.
The solver conserves water and sediment to round-off and agrees with analytical benchmarks
(dam break, wind set-up, normal flow). On held-out scenarios, a simple physics extrapolation
of the present transport divergence (RMSE 0.0101 m in the navigation area) beat a plain
Random Forest (0.0129 m) and XGBoost (0.0521 m). A hybrid model in which a Random Forest
learns only the residual of the physics extrapolation was best (0.0061 m in-distribution,
0.0163 m out-of-distribution versus 0.0184 m). In the dredging comparison, AI-assisted plans
left less unmet depth than a threshold rule (mean shortfall 11 200 vs 15 700 m³) but were
not cheaper than purely reactive dredging under the assumed cost model. None of these
numbers has been validated against field data.

## 2. Introduction

Ports and waterways are maintained by dredging. Sand carried by tidal and wind-driven
currents, stirred up by waves, settles where the flow slows down. Deepened channels and
sheltered harbour basins are exactly such places. Dredging is usually planned either
reactively (after a survey shows insufficient depth) or with fixed thresholds. A *digital
twin* that predicts the future seabed could, in principle, allow dredging to be planned
before depth is lost. This project asks how far a transparent, laptop-scale model chain can go
towards that, and where its limits are.

## 3. Engineering problem

A ship needs a guaranteed depth below chart datum (here d_req = 10.5 m). Sedimentation
reduces the charted depth d_CD = z_CD − z_b. The engineering questions are: (i) which cells
will fall below d_req within the planning horizon, (ii) how much material must be removed
(V = Σ A_i · max(0, d_req − d_CD,i)), and (iii) how to spend limited dredging capacity
(60 000 m³), budget and environmental allowance to keep the channel usable.

**Research question:** Can an integrated hydrodynamic and machine-learning system predict
sediment accumulation and seabed evolution accurately enough to support more efficient
navigation-channel maintenance?

## 4. Research objectives

1. Build and verify a conservative shallow-water solver with wetting/drying, tide, current, wind.
2. Add sediment transport and bed evolution for waves plus currents, with mass checks.
3. Generate a reproducible scenario dataset and train ML models, evaluated on held-out scenarios
   against honest baselines.
4. Turn predictions into constrained dredging plans and compare them with conventional strategies.
5. Present everything in a browser-based 3D digital twin driven only by exported model data.

## 5. Mathematical model

* **Flow:** depth-averaged shallow-water equations (mass and momentum) with bed slope,
  Manning friction (n = 0.022 s/m^{1/3}) and wind stress (Wu 1982).
* **Waves (parametric):** linear dispersion, shoaling, depth-limited height γ = 0.6, an assumed
  harbour sheltering factor, and near-bed orbital velocity. Waves stir sediment; they do not drive currents.
* **Stresses:** current, wave and combined skin-friction stresses after Soulsby (1997);
  critical Shields parameter after Soulsby & Whitehouse (1997).
* **Transport:** Soulsby–van Rijn total load (sand 0.1–2 mm, waves + current), with a
  bed-slope term q = q₀ − 1.6|q₀|∇z_b.
* **Bed:** Exner equation (1 − p)∂z_b/∂t + ∇·q = 0, porosity p = 0.4.

All equations, units and parameter values are listed in `reports/methodology.md`.

## 6. Hydrodynamic methodology

A cell-centred finite-volume scheme uses the Rusanov flux with the hydrostatic
reconstruction of Audusse et al. (2004), which keeps the lake at rest exactly and water
depth non-negative. Time stepping is explicit and adaptive with
Δt = 0.45 / max((|u| + √(gh))/Δx + (|v| + √(gh))/Δy), about 1 s on the 50 m grid.
Friction is integrated point-implicitly. The offshore boundary prescribes a tide
(amplitude 0.6 m, M2 period). The upstream side prescribes an alongshore current, scaled
with depth^{2/3}; the downstream side is transmissive; land and breakwaters are reflective
walls. A 7 h run (27 000 steps) takes about 44 s on one CPU core.

**Verification** (`scripts/validate_model.py`, `results/tables/verification.csv`):

| Test | Result | Criterion |
|---|---|---|
| Lake at rest, irregular bed with dry island, 1800 s | max \|U\| = 3.3·10⁻¹⁵ m/s | < 10⁻¹⁰ — PASS |
| Closed basin with wetting/drying, 1800 s | relative volume change 0 (round-off) | < 10⁻¹² — PASS |
| Dam break on dry bed vs Ritter (L1 error, 50/100/200/400 cells) | 0.0211 / 0.0157 / 0.0107 / 0.0069 m; order 0.65 | decreasing, order > 0.5 — PASS |
| Steady wind set-up slope / analytical τ/(ρgh) | 0.998 | within 5 % — PASS |
| Uniform flow depth / Manning normal depth | 1.009 | within 5 % — PASS |
| Exner, closed domain, 100 steps | Σ Δz = 1.4·10⁻¹⁶ m | < 10⁻⁹ — PASS |

An observed order below 1 is expected for a first-order scheme near a discontinuity.
![Dam-break verification](../results/figures/fig00_dam_break_verification.png)
*Figure 1. Dam break on a dry bed compared with Ritter's solution, and the error under grid refinement (code verification, not validation against nature).*

## 7. Sediment transport model

Soulsby–van Rijn was chosen over Meyer-Peter–Müller because it is intended for sand under
combined waves and currents. MPM (with the Wong & Parker 2006 correction) is kept only as a
comparison option, because it describes river bed load and ignores suspension. Two
numerical problems found during development, and their fixes, are documented in the code:

* Transport into dry beach cells created unbounded deposits. **Fix:** faces next to inactive
  cells carry no flux.
* Depth-limited waves produced a cell-scale positive feedback (checkerboard bed). **Fix:** the
  wave field sees depth smoothed over about one wavelength (100 m), and the bed-slope term
  is applied at faces.

Morphology runs with MORFAC = 20 after a 1 h spin-up, so 6 h of flow represents 5 days.
Across all 62 production runs (56 dataset + 6 experiments) the sediment budget error was below
4·10⁻⁹ m³ and the water budget error below 6·10⁻⁸ m³ (out of about 5.7·10⁷ m³), i.e. round-off.

## 8. AI methodology

**Target:** seabed change Δz_b over 1, 2 or 4 snapshot intervals (0.42 / 0.83 / 1.67
morphological days). **Inputs:** 26 present-state features: flow, stresses, transport,
transport divergence, slopes, previous bed change, waves, wind, sediment, horizon.
**Split by whole scenario:** 34 train, 7 validation and 7 test; plus 8 out-of-distribution
(OOD) scenarios with stronger currents (0.95–1.25 m/s, above the 0–0.9 m/s training range).
Rows: 218 154 train, 74 578 validation, 598 542 test, 687 077 OOD. Models: persistence,
Exner extrapolation, ridge, Random Forest, XGBoost, hybrid RF/XGB (residual learning) and an
LSTM (m = 1). All models are scored on identical rows.

## 9. Dredging optimisation

The planner minimises J = C_dredging + λC_environment plus a large penalty on unmet depth,
subject to capacity, budget, a maximum cut of 1.5 m and a no-dredge exclusion zone (linear
programme, HiGHS). The AI plan uses the predicted bed at the end of the horizon plus a safety
margin equal to the model's validation RMSE. Plans are evaluated on the true simulated bed.
Costs are in hypothetical cost units (HCU).

## 10. Experimental setup

| Scenario | Current [m/s] | Hs [m] / Tp [s] | Wind [m/s] |
|---|---|---|---|
| S1 calm | 0.05 | 0.2 / 5 | 2 |
| S2 weak | 0.3 | 0.5 / 6 | 5 |
| S3 moderate | 0.6 | 1.0 / 8 | 8 |
| S4 strong current | 1.0 | 1.0 / 8 | 10 |
| S5 strong waves | 0.6 | 2.0 / 10 | 12 |
| S6 passing storm | 0.3→0.9→0.3 | 0.5→2.0→0.5 / 6→10→6 | 5→15→5 |

All scenarios use tide amplitude 0.6 m, d50 = 0.2 mm, n = 0.022 and an eastward current. The
values are assumptions, not site data. The AI and dredging analysis uses snapshot 4 → 8
(a horizon of 1.67 days). Sensitivity runs (4 h, S3 settings) vary one parameter at a time.

## 11. Results

**Hydrodynamics and morphology.** Flow converges in front of the west breakwater and is
deflected offshore; the basin is almost stagnant (Fig. 2). Typical sedimentation patterns
appear: accretion updrift of the breakwater, and infill on the upstream edge of the channel
with erosion on its downstream edge, so the channel migrates downstream (Fig. 3).

![Currents](../results/figures/fig05_current_vectors.png)
*Figure 2. Depth-averaged current speed and vectors, S3 at t = 7 h (synthetic).*

![Bed change](../results/figures/fig11_bed_change.png)
*Figure 3. Bed change after 5 morphological days, S3 (brown = erosion, teal = deposition).*

| Scenario | Max \|U\| [m/s] | Deposition in nav. area [m³] | Max dep. / ero. [m] | Min charted depth [m] | Deficit volume [m³] |
|---|---|---|---|---|---|
| S1 | 0.06 | 0 | 0.0001 / 0.0001 | 11.00 | 0 |
| S2 | 0.38 | 0 | 0.025 / 0.019 | 11.00 | 0 |
| S3 | 0.76 | 12 477 | 0.39 / 0.12 | 10.81 | 0 |
| S4 | 1.27 | 101 380 | 1.57 / 1.01 | 9.43 | 38 201 |
| S5 | 0.76 | 219 529 | 3.54 / 2.94 | 8.12 | 133 271 |
| S6 | 1.14 | 220 755 | 3.66 / 1.59 | 8.44 | 131 153 |

**Sensitivity** (navigation-area deposition after 4 h, S3 settings): grid 60/90/120 cells →
6 015 / 4 955 / 4 453 m³: the result fell by 18 % and then by a further 10 %, so it is converging
but the 60-cell grid is not grid-converged and over-predicts deposition. CFL 0.2–0.45 → no
change (6 015 m³), so the time step is not a source of error. Manning n 0.018→0.030 → 6 327→5 371 m³.
d50 0.15→0.45 mm → 7 517→3 358 m³. θ_cr ×0.8/1.0/1.2 → 8 068 / 6 015 / 4 427 m³.
Current 0.3/0.6/0.9 m/s → 911 / 6 015 / 30 296 m³. Current speed is by far the dominant control (`results/figures/fig20_sensitivity.png`).

**AI prediction (held-out scenarios, all horizons pooled):**

| Model | Test RMSE all [m] | Test RMSE nav. [m] | Test R² nav. | OOD RMSE nav. [m] |
|---|---|---|---|---|
| Persistence | 0.0607 | 0.0889 | −0.03 | 0.1280 |
| Ridge regression | 0.0323 | 0.0458 | 0.73 | 0.0653 |
| Exner extrapolation (physics) | 0.0160 | 0.0101 | 0.987 | 0.0184 |
| Random Forest | 0.0182 | 0.0129 | 0.978 | 0.0300 |
| XGBoost | 0.0317 | 0.0521 | 0.65 | 0.0853 |
| **Hybrid RF (physics + ML residual)** | **0.0147** | **0.0061** | **0.995** | **0.0163** |
| Hybrid XGBoost | 0.0149 | 0.0097 | 0.988 | 0.0167 |

Over the 4-snapshot horizon (navigation cells), RMSE is 0.0185 m for Exner, 0.0217 m for RF
and 0.0111 m for the hybrid RF. For m = 1 on identical sequence rows, the LSTM (0.0051 m)
beat RF (0.0069 m) and XGBoost (0.0142 m) but not Exner (0.0032 m) or the hybrid RF
(0.0047 m). XGBoost had the best *validation* score but generalised worst to test and OOD
scenarios, because it under-predicted the large changes of energetic scenarios. Validation
error alone was therefore a misleading guide. The RF tree-spread interval (±1.96σ) covered
98.9 % of test errors, more than the nominal 95 %, so it is conservative, not calibrated.
The most important RF feature was the previous bed change (`results/figures/fig18_feature_importance.png`).

![AI prediction](../results/figures/fig12_ai_prediction_hybrid_rf.png)
*Figure 4. S3: simulated versus hybrid-RF-predicted bed change over 1.67 days, and the error. The largest errors are in the surf zone next to the breakwater.*

![Model comparison](../results/figures/fig14_model_comparison.png)
*Figure 5. Held-out RMSE of all models, in-distribution test (blue) and OOD (orange).*

**Dredging (mean over S1–S6, evaluated on the simulated bed):**

| Strategy | Dredged [m³] | Remaining shortfall [m³] | Compliant cells | Total cost [kHCU] |
|---|---|---|---|---|
| No predictive maintenance | 0 | 30 533 | 95.2 % | 575 |
| Threshold | 17 336 | 15 735 | 96.6 % | 732 |
| AI-LP (hybrid RF) | 19 619 | 11 197 | 96.3 % | 671 |
| AI-LP (RF) | 18 457 | 12 142 | 95.5 % | 667 |
| AI-LP (XGBoost) | 10 715 | 19 839 | 95.3 % | 654 |
| Oracle LP (perfect foresight) | 19 890 | 10 643 | 98.5 % | 665 |

In S4 the hybrid-AI plan dredged 32 % less than the threshold rule (12 590 vs 18 510 m³),
left slightly less shortfall (2 896 vs 3 227 m³), and cost 22 % less (500 vs 641 kHCU).

![Strategies](../results/figures/fig17_strategy_comparison.png)
*Figure 6. Dredging strategies (hypothetical costs).*

## 12. Discussion

* **Physics beat pure ML.** The training targets are produced by the same Exner equation, so
  extrapolating the present transport divergence is already a very good short-term predictor.
  Pure tree models had to rediscover this from data and extrapolate poorly beyond the
  training range. ML added value only when it corrected the physics (hybrid RF: 40 % lower
  navigation-area RMSE than Exner in-distribution, 11 % lower OOD). The physics baseline was
  kept at full strength so this comparison is fair.
* **Errors grow with horizon and energy.** RMSE rises more than 10× from 0.42 to 1.67 days, and
  from S3 to the storm S6. The storm and OOD cases are where prediction matters most and
  works least.
* **Dredging value is in placement, not total cost.** Forecast-based plans placed dredging
  where depth would be lost, so they left less shortfall than the threshold rule. With our cost
  assumptions, reactive dredging looks cheapest, because the model does not charge for
  the time ships cannot use the channel (downtime, draught restrictions). Any cost conclusion
  depends on that unpriced risk. The oracle shows that better prediction is worth at most about
  0.6k m³ of additional shortfall reduction on average here.

## 13. Limitations

1. **No real-world validation.** Hypothetical port, synthetic data. No survey, ADCP or wave-buoy data were used.
2. First-order numerics; the grid study shows the 60-cell deposition volume is not grid-converged (−18 % at 90 cells, −26 % at 120 cells).
3. No wave propagation, refraction, diffraction or wave-driven currents; the basin sheltering factor is assumed.
4. SvR local-equilibrium transport (no suspended-sediment lag); only non-cohesive sand; no mud.
5. MORFAC = 20 compresses forcing; this is questionable for the storm scenario.
6. Dredged trenches are not re-simulated; costs are hypothetical; the uncertainty indicator is uncalibrated.
7. The ML models learn the simulator, including its errors. Their skill cannot exceed the physics model's realism.

## 14. Conclusion

Within a synthetic, verified setting, a coupled hydrodynamic–sediment model plus a
physics-informed ML correction predicted channel infill over 0.4–1.7 days with
centimetre-level error in the navigation area. It also supported dredging plans that left
less unmet depth than a threshold rule. The honest answer to the research question is:
**not yet demonstrated for a real port.** The framework is in place, but the decisive step is
validation against repeated bathymetric surveys and measured forcing, followed by grid
refinement and a proper wave model.

## 15. References

Audusse et al. (2004) SIAM J. Sci. Comput. 25(6) 2050–2065, doi:10.1137/S1064827503431090 ·
Breiman (2001) Mach. Learn. 45, 5–32, doi:10.1023/A:1010933404324 ·
Chen & Guestrin (2016) KDD, 785–794, doi:10.1145/2939672.2939785 ·
Courant, Friedrichs & Lewy (1928) Math. Ann. 100, 32–74, doi:10.1007/BF01448839 ·
Hochreiter & Schmidhuber (1997) Neural Comput. 9(8), doi:10.1162/neco.1997.9.8.1735 ·
Lesser et al. (2004) Coast. Eng. 51, 883–915, doi:10.1016/j.coastaleng.2004.07.014 ·
Paola & Voller (2005) JGR 110 F04014, doi:10.1029/2004JF000274 ·
Roelvink (2006) Coast. Eng. 53, 277–287, doi:10.1016/j.coastaleng.2005.10.015 ·
Soulsby (1997) Dynamics of Marine Sands, Thomas Telford, ISBN 0-7277-2584-X ·
Soulsby & Whitehouse (1997) Pacific Coasts and Ports '97 ·
Toro (2001) Shock-Capturing Methods for Free-Surface Shallow Flows, Wiley ·
van Rijn (1984) J. Hydraul. Eng. 110(10), doi:10.1061/(ASCE)0733-9429(1984)110:10(1431) ·
Wong & Parker (2006) J. Hydraul. Eng. 132(11), doi:10.1061/(ASCE)0733-9429(2006)132:11(1159) ·
Wu (1982) JGR 87(C12), 9704–9706, doi:10.1029/JC087iC12p09704.
Full BibTeX with verification notes: `reports/references.bib`.
