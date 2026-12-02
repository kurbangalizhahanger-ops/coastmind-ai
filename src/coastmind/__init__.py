"""CoastMind AI - educational coastal waterway digital twin.

Sub-packages
------------
physics       2D depth-averaged shallow-water solver (finite volume, Rusanov flux,
              hydrostatic reconstruction), wind and simplified wave forcing.
sediment      Non-cohesive sediment transport (Soulsby-van Rijn, MPM/Wong-Parker),
              bed shear stress, Exner bed update, optional suspended load.
ai            Dataset construction, baselines, Random Forest, XGBoost, LSTM, evaluation.
optimization  Navigation depth, dredging volumes, linear-programming dredge planner.
experiments   Scenario definitions, runner, evaluation and strategy comparison.
export        JSON/CSV/metrics exporters for the web digital twin and reports.
data          Bathymetry import, preprocessing, metadata and datum validation.

This is a research prototype for education. It is NOT a certified coastal model.
"""

__version__ = "0.1.0"
PROJECT_NAME = "CoastMind AI"
