# CoastMind AI

**AI-Powered Coastal Waterway Digital Twin for Hydrodynamic Modelling, Sediment Transport Prediction, Seabed Evolution and Intelligent Dredging Optimization**

CoastMind AI is an educational coastal engineering research prototype. It combines a numerical
shallow-water model, sediment transport, machine learning and dredging optimisation, and shows
the results in an interactive 3D digital twin that runs in the browser.

> **Honesty statement.** The port is hypothetical and every result is synthetic numerical-model
> output. The model has been **verified** (it solves its equations correctly) but **not
> validated** against real measurements. This is not a forecasting, navigation-safety or
> dredging-design tool, and it is not equivalent to professional systems such as Delft3D or XBeach.
>
> This is an independently directed educational engineering research project.
> Built with help from AI tools (Claude) for code and explanations.

![Digital twin - storm scenario S5](docs/screenshots/digital_twin_S5_storm.png)
*Scenario S5 (Hs = 2 m) after 5 morphological days: water colour = simulated depth, foam where model waves reach the depth limit. Wave height, period and direction come from the model; individual crest positions are illustrative.*

![Seabed change](docs/screenshots/digital_twin_S5_bed_change.png)
*Same scenario, seabed-change layer: teal = deposition (channel infill, updrift of the breakwater), brown = erosion.*

## Research question
*Can an integrated hydrodynamic and machine-learning system predict sediment accumulation and
seabed evolution accurately enough to support more efficient navigation-channel maintenance?*

**Short answer from this study:** in a synthetic, verified setting, a physics-informed hybrid
model predicted channel infill with centimetre-level error over 0.4–1.7 days, and helped place
dredging where depth would be lost. Whether this works for a real port is **not yet
demonstrated**; that requires field data.

## Engineering motivation
Sand carried by currents and stirred by waves settles where the flow slows down. Dredged
channels and sheltered basins are such places. Ports therefore dredge regularly, and if
ships lose depth they face delays or must load less. Predicting *where* and *when* depth
will be lost lets dredging be planned instead of done in an emergency.

## Architecture

```
configs/*.yaml ──► physics/ (grid, bathymetry, boundaries, wind, waves, FV solver)
                        │  h, u, v, η each step
                        ▼
                  sediment/ (stresses, Soulsby-van Rijn, Exner)  ◄── morphodynamics.py (coupling, MORFAC)
                        │  NetCDF snapshots (data/synthetic, results/scenarios)
                        ▼
                  ai/ (features, scenario split, baselines, RF, XGBoost, hybrid, LSTM, evaluation)
                        │  predicted Δz_b
                        ▼
                  optimization/ (charted depth, deficits, LP planner, scheduler)
                        │
                        ▼
           export/ (JSON int16-base64) ──► web/ (Three.js digital twin, static)
           visualization/ (Matplotlib figures)  ──► reports/
```

## Mathematical model (summary; full detail in [reports/methodology.md](reports/methodology.md))
* **Flow:** 2D depth-averaged shallow-water equations
  ∂h/∂t + ∇·(hU) = 0, ∂(hU)/∂t + ∇·(hU⊗U + ½gh²I) = −gh∇z_b − g n²|U|U/h^{1/3} + τ_wind/ρ.
* **Solver:** finite volume, Rusanov flux plus hydrostatic reconstruction (Audusse et al. 2004),
  adaptive CFL time step (C = 0.45), implicit Manning friction, wetting/drying, tide, current and wind boundaries.
* **Waves:** parametric only (dispersion, shoaling, depth-limited height). They stir sediment but do not drive currents.
* **Sediment:** Soulsby (1997) skin stresses, Soulsby–van Rijn total load for sand under waves and currents,
  Soulsby–Whitehouse threshold, gravity slope term; MPM/Wong–Parker kept as an alternative.
* **Bed:** Exner equation (1−p)∂z_b/∂t + ∇·q = 0, conservative upwind finite volumes, MORFAC = 20.

## AI architecture
Target Δz_b over 1/2/4 snapshots (0.42/0.83/1.67 morphological days); 26 present-state features.
Data are split **by whole scenario** (34 train / 7 validation / 7 test), plus 8
out-of-distribution scenarios with stronger currents. Models: persistence (mandatory
baseline), Exner extrapolation (physics baseline), ridge, Random Forest, XGBoost, **hybrid**
RF/XGBoost (ML learns the residual of the physics extrapolation), and an LSTM.

## Dredging optimisation
Deficit s_i = max(0, d_req − d_CD,i), V = Σ A_i s_i. A linear programme minimises
dredging cost + λ·environmental penalty + shortfall penalty, subject to capacity, budget,
a maximum cut and an exclusion zone. It is compared with reactive, threshold and
perfect-foresight (oracle) strategies. Costs are in **hypothetical cost units (HCU)**.

## Experimental results (all synthetic, from `results/tables/`)

**Verification:** lake at rest |U| = 3·10⁻¹⁵ m/s; closed-basin volume change 0; dam break vs
Ritter L1 error 0.021→0.0069 m over 50→400 cells (order 0.65); wind set-up 0.998× analytical;
normal-flow depth 1.009× Manning; Exner closed-domain sum 1·10⁻¹⁶ m. All mass-budget errors
are below 6·10⁻⁸ m³.

**Held-out seabed-change prediction (RMSE, navigation area, all horizons):**

| Model | In-distribution test | Out-of-distribution |
|---|---|---|
| Persistence | 0.0889 m | 0.1280 m |
| Exner extrapolation (physics) | 0.0101 m | 0.0184 m |
| Random Forest | 0.0129 m | 0.0300 m |
| XGBoost | 0.0521 m | 0.0853 m |
| **Hybrid RF** | **0.0061 m** | **0.0163 m** |

The pure ML models did **not** beat the physics baseline; only the hybrid did.

**Dredging (mean of S1–S6):** remaining depth shortfall 30 533 m³ (no planning),
15 735 m³ (threshold), 11 197 m³ (AI-LP, hybrid RF), 10 643 m³ (oracle). Under the
hypothetical cost model, reactive dredging was cheapest, because ship downtime is not priced.

**Sensitivity:** navigation-area deposition is dominated by current speed (0.3/0.6/0.9 m/s →
911/6 015/30 296 m³), is insensitive to the CFL number, and is not yet grid-converged
(60/90/120 cells → 6 015/4 955/4 453 m³).

Full report: [reports/engineering_report.md](reports/engineering_report.md) · all tables:
[results/tables/report_tables.md](results/tables/report_tables.md) · figure captions:
[results/figures/captions.md](results/figures/captions.md)

## Installation
Python 3.11 (tested on Windows 11, 3.11.7).

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```
```powershell
pip install -e .
```
Optional LSTM: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
On Windows, keep the project path short: long paths can break the PyTorch installation.

## Usage / reproduction
```powershell
python scripts/run_all.py
```
That runs every step in order (about 25 min on 8 cores). Individual steps:

| Step | Command | Output |
|---|---|---|
| tests | `pytest -q` | 57 tests |
| verification | `python scripts/validate_model.py` | `results/tables/verification.csv`, fig00 |
| one scenario | `python scripts/run_simulation.py --scenario S3` | NetCDF + CSV |
| dataset | `python scripts/generate_dataset.py` | 56 NetCDF files |
| AI | `python scripts/train_ai.py` | models, metrics, predictions |
| experiments | `python scripts/run_experiments.py` | S1–S6, sensitivity, 21 figures |
| dredging | `python scripts/optimize_dredging.py --scenario S5` | plan + schedule |
| web data | `python scripts/export_demo.py` | `web/public/demo-data/*.json` |
| report tables | `python scripts/make_report_tables.py` | `results/tables/report_tables.md` |
| notebooks | `python scripts/build_notebooks.py --execute` | `notebooks/*.ipynb` |
| viewer | `python -m http.server 8000 --directory web` | http://localhost:8000 |

Random seeds: bathymetry 42, dataset 2024, ML 7.

## Dataset
56 Latin-hypercube scenarios × 13 snapshots × 60 × 60 cells, 15 fields, NetCDF. See
[docs/dataset_schema.md](docs/dataset_schema.md). The web JSON format is described in
[docs/json_schema.md](docs/json_schema.md).

## GitHub Pages
The viewer is published from the `gh-pages` branch, which contains the contents of `web/`. See [docs/deployment.md](docs/deployment.md). Shareable views: add `?scenario=S5&t=12&color=change&seabed=ai` to the URL.

## Limitations
No field validation · first-order numerics, not grid-converged · parametric waves (no
refraction, diffraction or wave-driven currents) · equilibrium sand transport only, no mud ·
MORFAC compresses storms · dredged trenches not re-simulated · costs hypothetical ·
uncertainty indicator not calibrated · ML learns the simulator, including its errors.

## Future improvements
Validate against repeated multibeam surveys and ADCP/wave-buoy data for a real channel;
second-order (MUSCL) reconstruction; coupling with a spectral wave model; suspended-sediment
lag and cohesive sediment; re-simulation of dredged trenches; calibrated uncertainty
(quantile regression or conformal prediction); downtime cost in the planner.

## Scientific references
Audusse et al. 2004; Soulsby 1997; Soulsby & Whitehouse 1997; van Rijn 1984; Meyer-Peter &
Müller 1948; Wong & Parker 2006; Paola & Voller 2005; Roelvink 2006; Wu 1982; Toro 2001;
Breiman 2001; Chen & Guestrin 2016; Hochreiter & Schmidhuber 1997. Full list with DOIs
(checked with Crossref): [reports/references.bib](reports/references.bib).

## Other documents
[Interview preparation](docs/interview_preparation.md) · [2-minute presentation](docs/presentation_2min.md) ·
[LinkedIn post draft](docs/linkedin_post.md) · [Acceptance report](docs/acceptance_report.md)

## Licence
MIT. See [LICENSE](LICENSE).
