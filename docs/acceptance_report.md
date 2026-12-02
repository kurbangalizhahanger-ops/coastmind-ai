# Final acceptance report

Environment: Windows 11, Python 3.11.7, 8 CPU cores, 2 December 2026.
"Evidence" points to a file produced by actually running the code. PASS requires evidence.

## Python
| Requirement | Status | Evidence |
|---|---|---|
| Project installs successfully | PASS | `pip install -e .` (via uv) succeeded; `import coastmind` → v0.1.0 |
| Core simulation executes | PASS | 62 full runs (56 dataset + S1–S6) completed, 0 failures (`data/metadata/dataset_metadata.json`) |
| Hydrodynamic outputs generated | PASS | `results/scenarios/S*.nc`, figures fig03–fig07 |
| Sediment transport executes | PASS | qx, qy, tau fields in NetCDF; fig07, fig08 |
| Seabed elevation updates | PASS | non-zero dz in S2–S6 (`results/tables/scenario_summary.csv`); fig09–fig11 |
| Numerical checks run | PASS | `results/tables/verification.csv`: 6 verification tests (12 rows), all PASS |
| Automated tests execute | PASS | `pytest`: 57 passed in 13 s |

## AI
| Requirement | Status | Evidence |
|---|---|---|
| Training dataset generated | PASS | 56 NetCDF files; `data/processed/samples_*.npz` (218 154 train rows) |
| Persistence baseline exists | PASS | `ai/baselines.py`; row in `results/tables/model_metrics.csv` |
| Random Forest trained | PASS | `results/models/random_forest.joblib`, metrics table |
| XGBoost trained | PASS | `results/models/xgboost.joblib` (early stopping) |
| Test scenarios held out | PASS | `data/processed/split.json` (scenario-level; 7 test + 8 OOD); test `test_split_has_no_scenario_overlap` |
| Evaluation metrics generated | PASS | `model_metrics.csv`, `_by_horizon.csv`, `_by_scenario.csv`, `experiment_ai_metrics.csv` |
| Predictions saved | PASS | `results/predictions/predictions_test.npz`, `predictions_ood_test.npz`, `S*_predictions.npz` |
| AI results compared fairly | PASS | identical rows for all models; strong physics baseline kept; unfavourable results reported |
| LSTM (optional) | PASS | trained (24 epochs, 40 800 sequences); `results/tables/lstm_comparison.csv` |

## Optimisation
| Requirement | Status | Evidence |
|---|---|---|
| Navigation depth calculated correctly | PASS | `test_depth_definitions` (charted vs instantaneous depth) |
| Dredging volume with documented units | PASS | `test_volume_formula`; V = ΣA·deficit [m³] |
| Constraints applied | PASS | `test_lp_respects_exclusion_capacity_and_max_cut`; `constraints_ok = True` for all plans in `dredging_comparison.csv` |
| Recommendations exported | PASS | `dredging_comparison.csv`, `dredging_schedule_S3.csv`, `S*_dredge_plans.npz`, JSON `dredging` block |

## Visualisation (checked in the built-in browser at http://localhost:8791)
| Requirement | Status | Evidence |
|---|---|---|
| Browser loads successfully | PASS | page loaded, 0 console errors |
| Three.js scene renders | PASS | screenshot `docs/screenshots/digital_twin_S3.jpg` |
| Bathymetry loads | PASS | terrain from `z_b_initial` / `z_b` |
| Current fields display | PASS | particles + vector toggle driven by u, v |
| Erosion and deposition maps display | PASS | legend ranges read back from the page (e.g. erosion 0–0.075 m) |
| AI predictions load | PASS | AI layer, AI error, ensemble spread and per-scenario RMSE shown |
| Timeline works | PASS | slider set to last snapshot; Play at 2× advanced 5 snapshots in 2.7 s; Pause; Reset |
| Scenario selection works | PASS | switched S3 → S5, telemetry updated |
| Telemetry from exported data | PASS | `telemetry.js` computes every value from the arrays; caught and fixed a real bug (transport scale rounded to 0) |
| GitHub Pages public site | PASS | https://kurbangalizhahanger-ops.github.io/coastmind-ai/ loads, 0 console errors, 6 scenarios |
| Rendering speed at full frame rate | NOT TESTED | the browser pane was hidden, so animation frames did not run; static renders were checked |

## Research
| Requirement | Status | Evidence |
|---|---|---|
| Report exists | PASS | `reports/engineering_report.md` |
| Figures generated | PASS | 21 figures in `results/figures/` + `captions.md` |
| References verifiable | PASS | 15 DOIs checked with Crossref, 2 ISBNs with Open Library; unverified classics are labelled in `references.bib` |
| Limitations documented | PASS | report §13, methodology §9, README |
| Claims supported by saved results | PASS | numbers copied from `results/tables/report_tables.md` (auto-generated) |
| Validation against real observations | NOT TESTED | no field data; stated as pending everywhere |

## Delivery
| Requirement | Status | Evidence |
|---|---|---|
| README exists | PASS | includes the required AI-assistance sentence |
| Requirements documented | PASS | `requirements.txt` (pinned), `pyproject.toml` |
| GitHub deployment instructions | PASS | `docs/deployment.md`; site served from `gh-pages` branch; Actions templates in `docs/ci-templates/` |
| Interview preparation | PASS | `docs/interview_preparation.md` (33 questions), `docs/presentation_2min.md` |
| LinkedIn post | PASS | `docs/linkedin_post.md` (links left as placeholders) |
| Colab notebooks | PASS (locally) | all 5 executed with nbclient, 0 errors; **not run in Google Colab itself** |
| Git repository | PASS | https://github.com/kurbangalizhahanger-ops/coastmind-ai (public) |
