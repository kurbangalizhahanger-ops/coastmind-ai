"""Collect saved result CSVs into Markdown tables (results/tables/report_tables.md).

Every number in reports/engineering_report.md is copied from this file, which is
generated only from saved results - nothing is typed by hand.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import pandas as pd

from coastmind.config import PROJECT_ROOT
from coastmind.export.metrics_export import write_markdown_tables

T = PROJECT_ROOT / "results" / "tables"


def main() -> None:
    tabs = {}
    tabs["Verification (scripts/validate_model.py)"] = pd.read_csv(T / "verification.csv")[
        ["test", "quantity", "value", "criterion", "result"]]
    s = pd.read_csv(T / "scenario_summary.csv")
    tabs["Experiment scenarios (5 morphological days, MORFAC 20)"] = s[[
        "scenario_id", "mean_speed_ms", "max_speed_ms", "max_tau_max_pa", "deposition_volume_nav_m3",
        "erosion_volume_nav_m3", "max_deposition_m", "max_erosion_m", "min_charted_depth_nav_final_m",
        "deficit_volume_final_m3", "water_mass_error_m3", "sediment_mass_error_m3"]]
    m = pd.read_csv(T / "model_metrics.csv")
    for split in ("test", "ood_test"):
        tabs[f"Held-out model metrics - {split} (all horizons pooled)"] = m[m.split == split][[
            "region", "model", "n", "mae", "rmse", "r2", "bias", "skill_vs_persistence", "runtime_ms_per_1000"]]
    h = pd.read_csv(T / "model_metrics_by_horizon.csv")
    hh = h[(h.split == "test") & (h.in_nav == True)]  # noqa: E712
    tabs["Test RMSE [m] by horizon, navigation cells"] = hh.pivot(index="model", columns="m", values="rmse").reset_index()
    tabs["LSTM comparison (horizon m = 1, identical sequence rows)"] = pd.read_csv(T / "lstm_comparison.csv")[
        ["split", "region", "model", "rmse", "r2"]]
    tabs["Hyper-parameter sensitivity (validation scenarios)"] = pd.read_csv(T / "hyperparameter_sensitivity.csv")[
        ["model", "max_depth", "rmse", "r2"]]
    tabs["Feature importance"] = pd.read_csv(T / "feature_importance.csv").head(10)
    a = pd.read_csv(T / "experiment_ai_metrics.csv")
    tabs["Experiment scenarios: navigation-area RMSE [m] (t4 -> t8)"] = (
        a[a.region == "navigation"].pivot(index="scenario_id", columns="model", values="rmse").reset_index())
    d = pd.read_csv(T / "dredging_comparison.csv")
    tabs["Dredging strategies per scenario"] = d[d.scenario_id.isin(["S3", "S4", "S5", "S6"])][[
        "scenario_id", "strategy", "planned_volume_m3", "remaining_shortfall_volume_m3", "compliance_fraction",
        "planned_cost_hcu", "reactive_cost_hcu", "total_cost_hcu", "constraints_ok"]]
    tabs["Dredging strategies - mean over S1-S6"] = d.groupby("strategy", sort=False)[[
        "planned_volume_m3", "remaining_shortfall_volume_m3", "compliance_fraction", "total_cost_hcu"]].mean().reset_index()
    tabs["Physical sensitivity (S3 settings, 4 h runs)"] = pd.read_csv(T / "sensitivity.csv")[[
        "study", "value", "grid_nx", "mean_speed_channel_ms", "deposition_volume_nav_m3", "max_deposition_m",
        "sediment_mass_error_m3", "wall_time_s"]]
    out = write_markdown_tables(tabs, T / "report_tables.md", "CoastMind AI - result tables (auto-generated)")
    print("Wrote", out)


if __name__ == "__main__":
    main()
