"""Export experiment results (S1-S6) as JSON for the Three.js digital twin.

Output: web/public/demo-data/manifest.json and one <scenario>.json per scenario.
Schema: docs/json_schema.md. Requires scripts/run_experiments.py to have been run.

Usage:
    python scripts/export_demo.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from coastmind.config import PROJECT_ROOT, load_all_configs
from coastmind.experiments.runner import load_dataset
from coastmind.experiments.scenarios import named_scenarios
from coastmind.export.json_export import encode_array, scenario_to_json, write_json, write_manifest

OUT = PROJECT_ROOT / "web" / "public" / "demo-data"
TAB = PROJECT_ROOT / "results" / "tables"
PRED = PROJECT_ROOT / "results" / "predictions"
SHOW_MODELS = ["hybrid_random_forest", "random_forest", "xgboost", "exner_extrapolation"]
DEFAULT_MODEL = "hybrid_random_forest"


def main() -> None:
    cfgs = load_all_configs()
    scen = named_scenarios(cfgs["scenarios"])
    ai_metrics = pd.read_csv(TAB / "experiment_ai_metrics.csv")
    dredge = pd.read_csv(TAB / "dredging_comparison.csv")
    d = cfgs["experiments"]["dredging"]
    entries = []
    OUT.mkdir(parents=True, exist_ok=True)
    for sid, sc in scen.items():
        ds = load_dataset(PROJECT_ROOT / "results" / "scenarios" / f"{sid}.nc")
        pz = np.load(PRED / f"{sid}_predictions.npz")
        plans = np.load(PRED / f"{sid}_dredge_plans.npz")
        k0, m = int(pz["k0"]), int(pz["m"])
        models = {}
        for name in SHOW_MODELS:
            met = ai_metrics[(ai_metrics.scenario_id == sid) & (ai_metrics.model == name)]
            models[name] = {
                "dz": encode_array(pz[f"dz_{name}"], "m"),
                "std": encode_array(pz[f"std_{name}"], "m") if f"std_{name}" in pz.files else None,
                "metrics": {r.region: {"mae_m": r.mae, "rmse_m": r.rmse, "r2": r.r2, "bias_m": r.bias}
                            for r in met.itertuples()},
            }
        ai_block = {
            "t0_index": k0, "t_end_index": k0 + m,
            "horizon_morph_s": float(ds["morph_time"].values[k0 + m] - ds["morph_time"].values[k0]),
            "simulated_dz": encode_array(pz["truth"], "m"),
            "default_model": DEFAULT_MODEL, "models": models,
            "note": ("Predictions made from the state at t0 for the horizon t0 -> t_end. 'std' is the spread of "
                     "the Random Forest trees: an uncertainty indicator, NOT a calibrated probability."),
        }
        rows = dredge[dredge.scenario_id == sid]
        strategies = {}
        for r in rows.itertuples():
            strategies[r.strategy] = {
                "planned_volume_m3": r.planned_volume_m3, "remaining_shortfall_volume_m3": r.remaining_shortfall_volume_m3,
                "compliance_fraction": r.compliance_fraction, "min_charted_depth_m": r.min_charted_depth_m,
                "planned_cost_hcu": r.planned_cost_hcu, "reactive_cost_hcu": r.reactive_cost_hcu,
                "environmental_cost_hcu": r.environmental_cost_hcu, "total_cost_hcu": r.total_cost_hcu,
                "constraints_ok": bool(r.constraints_ok),
                "cut": encode_array(plans[r.strategy], "m") if r.strategy in plans.files else None,
            }
        dredging_block = {
            "required_charted_depth_m": float(d["required_charted_depth_m"]),
            "chart_datum_below_msl_m": float(cfgs["domain"]["reference_systems"]["chart_datum_below_msl_m"]),
            "capacity_m3": float(d["capacity_m3"]), "max_excavation_m": float(d["max_excavation_m"]),
            "cost_units": "HCU - hypothetical cost units, NOT real prices",
            "plan_t0_index": k0, "plan_t_end_index": k0 + m, "default_strategy": f"ai_lp_{DEFAULT_MODEL}",
            "strategies": strategies,
        }
        doc = scenario_to_json(ds, sc, cfgs, ai_block, dredging_block)
        size = write_json(doc, OUT / f"{sid}.json")
        entries.append({"id": sid, "description": sc["description"], "file": f"{sid}.json", "size_bytes": size})
        print(f"{sid}: {size / 1e6:.2f} MB")
    mm = pd.read_csv(TAB / "model_metrics.csv")
    summary = mm[mm.split.isin(["test", "ood_test"])][["split", "region", "model", "rmse", "mae", "r2"]]
    write_manifest(entries, OUT / "manifest.json",
                   {"model_metrics_heldout": summary.to_dict(orient="records"),
                    "schema_doc": "docs/json_schema.md"})
    print("Manifest written to", OUT / "manifest.json")


if __name__ == "__main__":
    main()
