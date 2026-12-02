"""End-to-end ML pipeline: split -> build tables -> train -> evaluate -> save.

All models are evaluated on IDENTICAL held-out rows:
  * ``test``     : in-distribution scenarios never seen in training (all predicted cells)
  * ``ood_test`` : scenarios whose current speed lies outside the training range
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_all_configs
from .baselines import ExnerExtrapolationModel, PersistenceModel, RidgeModel
from .dataset import build_split_table, load_table, save_table, split_scenarios, xy
from .hybrid import hybrid_random_forest, hybrid_xgboost
from .evaluation import (grouped_metrics, interval_coverage, plausibility_flags, regression_metrics,
                         timed_predict)
from .lstm_model import TORCH_AVAILABLE, LSTMModel, sequences_from_dataset
from .random_forest import RandomForestModel
from .xgboost_model import XGBOOST_AVAILABLE, XGBoostModel
from ..experiments.runner import load_dataset

SCENARIO_DIR = PROJECT_ROOT / "data" / "synthetic" / "scenarios"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
PRED_DIR = PROJECT_ROOT / "results" / "predictions"
META_DIR = PROJECT_ROOT / "results" / "metadata"


def _files(ids: list[str], scenario_dir: Path) -> list[Path]:
    return [scenario_dir / f"{s}.nc" for s in ids]


def prepare_tables(cfgs: dict, scenario_dir: Path = SCENARIO_DIR, out_dir: Path = PROCESSED_DIR,
                   rebuild: bool = False) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    """Create (or load cached) sample tables for each split."""
    ai = cfgs["experiments"]["ai"]
    ids = sorted(p.stem for p in scenario_dir.glob("*.nc"))
    if len(ids) < 4:
        raise FileNotFoundError(f"Need scenario NetCDF files in {scenario_dir}; run scripts/generate_dataset.py")
    split = split_scenarios(ids, ai["split"], int(ai["seed"])).to_dict()
    slope = float(cfgs["sediment"]["transport"].get("bed_slope_coefficient", 1.6))
    horizons = list(ai["horizons_snapshots"])
    n_train = int(ai["cells_per_snapshot_train"])
    plan = {"train": (n_train, n_train // 2), "validation": (2 * n_train, n_train // 2),
            "test": (ai.get("cells_per_snapshot_eval"), None), "ood_test": (ai.get("cells_per_snapshot_eval"), None)}
    tables = {}
    for i, (name, (ncell, nnav)) in enumerate(plan.items()):
        path = out_dir / f"samples_{name}.npz"
        if path.exists() and not rebuild:
            tables[name] = load_table(path)
            continue
        if not split[name]:
            continue
        tables[name] = build_split_table(_files(split[name], scenario_dir), horizons, ncell,
                                         int(ai["seed"]) + i, nnav, slope)
        save_table(tables[name], path)
    (out_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    return tables, split


def _evaluate_tabular(models: dict[str, Any], tables: dict[str, pd.DataFrame], limit: float
                      ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    rows, preds, extra = [], {}, {}
    for split_name in ("test", "ood_test"):
        if split_name not in tables:
            continue
        df = tables[split_name]
        X, y = xy(df)
        out = df[["scenario_id", "k", "m", "j", "i", "in_nav", "h", "dz_target"]].copy()
        for name, model in models.items():
            pred, ms = timed_predict(model.predict, X)
            out[f"pred_{name}"] = pred
            if getattr(model, "supports_uncertainty", False):
                mean, std = model.predict_with_uncertainty(X)
                out[f"std_{name}"] = std
                extra[f"{split_name}_{name}_coverage_95"] = interval_coverage(y, mean, std, 1.96)
                extra[f"{split_name}_{name}_coverage_68"] = interval_coverage(y, mean, std, 1.0)
            for region, sel in (("all", np.ones(len(df), bool)), ("navigation", df["in_nav"].to_numpy(bool))):
                r = regression_metrics(y[sel], pred[sel])
                r.update({"split": split_name, "model": name, "region": region, "runtime_ms_per_1000": ms})
                r.update(plausibility_flags(pred[sel], limit, df["h"].to_numpy()[sel]))
                rows.append(r)
        preds[split_name] = out
    metrics = pd.DataFrame(rows)
    # skill relative to persistence on identical rows
    base = metrics[metrics.model == "persistence"].set_index(["split", "region"])["rmse"]
    metrics["skill_vs_persistence"] = [1 - r.rmse / base.loc[(r.split, r.region)] for r in metrics.itertuples()]
    return metrics, preds, extra


def hyperparameter_sensitivity(cfgs: dict, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Validation RMSE for different tree depths (smaller ensembles for speed)."""
    ai = cfgs["experiments"]["ai"]
    Xtr, ytr = xy(tables["train"])
    Xva, yva = xy(tables["validation"])
    rows = []
    for d in ai["sensitivity"]["rf_max_depth"]:
        p = dict(ai["random_forest"], n_estimators=60, max_depth=int(d))
        m = RandomForestModel(**p, random_state=int(ai["seed"])).fit(Xtr, ytr)
        rows.append({"model": "random_forest", "max_depth": d, **regression_metrics(yva, m.predict(Xva))})
    if XGBOOST_AVAILABLE:
        for d in ai["sensitivity"]["xgb_max_depth"]:
            p = dict(ai["xgboost"], max_depth=int(d))
            m = XGBoostModel(**p, random_state=int(ai["seed"])).fit(Xtr, ytr, Xva, yva)
            rows.append({"model": "xgboost", "max_depth": d, "n_trees_used": m.best_iteration,
                         **regression_metrics(yva, m.predict(Xva))})
    return pd.DataFrame(rows)


def train_lstm_experiment(cfgs: dict, split: dict[str, list[str]], tab_models: dict[str, Any],
                          scenario_dir: Path = SCENARIO_DIR) -> tuple[pd.DataFrame | None, str]:
    """Train the LSTM and compare with tabular models on identical (m = 1) sequence rows."""
    lc = cfgs["experiments"]["ai"]["lstm"]
    if not lc.get("enabled", True):
        return None, "LSTM disabled in configs/experiments.yaml"
    if not TORCH_AVAILABLE:
        return None, "PyTorch not installed - LSTM experiment skipped"
    seed = int(cfgs["experiments"]["ai"]["seed"])
    slope = float(cfgs["sediment"]["transport"].get("bed_slope_coefficient", 1.6))
    L = int(lc["sequence_length"])

    def build(ids, ncells, s):
        rng = np.random.default_rng(s)
        parts = [sequences_from_dataset(load_dataset(f), L, ncells, rng, slope) for f in _files(ids, scenario_dir)]
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                pd.concat([p[2] for p in parts], ignore_index=True))

    Xtr, ytr, _ = build(split["train"], int(lc["cells_per_snapshot"]), seed + 11)
    Xva, yva, _ = build(split["validation"], int(lc["cells_per_snapshot"]), seed + 12)
    lstm = LSTMModel(**lc, seed=seed).fit(Xtr, ytr, Xva, yva)
    lstm.save(MODEL_DIR / "lstm.pt")
    rows = []
    for split_name in ("test", "ood_test"):
        if not split.get(split_name):
            continue
        Xte, yte, meta = build(split[split_name], None, seed + 13)
        nav = meta["in_nav"].to_numpy(bool)
        preds = {"lstm": timed_predict(lstm.predict, Xte)}
        X_last = Xte[:, -1, :]
        for name, m in tab_models.items():
            preds[name] = timed_predict(m.predict, X_last)
        for name, (p, ms) in preds.items():
            for region, sel in (("all", np.ones(len(yte), bool)), ("navigation", nav)):
                r = regression_metrics(yte[sel], p[sel])
                r.update({"split": split_name, "model": name, "region": region, "runtime_ms_per_1000": ms,
                          "horizon": "m=1 sequence rows"})
                rows.append(r)
    pd.DataFrame(lstm.history).to_csv(TABLE_DIR / "lstm_training_history.csv", index=False)
    return pd.DataFrame(rows), f"LSTM trained on {len(ytr)} sequences (L={L}), {len(lstm.history)} epochs"


def run_training_pipeline(rebuild_tables: bool = False, run_sensitivity: bool = True, run_lstm: bool = True,
                          cfgs: dict | None = None) -> dict[str, Any]:
    """Run the complete AI pipeline and write models, predictions, tables and a summary."""
    cfgs = cfgs or load_all_configs()
    ai = cfgs["experiments"]["ai"]
    for d in (MODEL_DIR, TABLE_DIR, PRED_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tables, split = prepare_tables(cfgs, rebuild=rebuild_tables)
    Xtr, ytr = xy(tables["train"])
    Xva, yva = xy(tables["validation"])
    seed = int(ai["seed"])
    porosity = float(cfgs["sediment"]["sediment"]["porosity"])

    models: dict[str, Any] = {
        "persistence": PersistenceModel(),
        "exner_extrapolation": ExnerExtrapolationModel(porosity),
        "ridge": RidgeModel(alpha=1.0),
        "random_forest": RandomForestModel(**ai["random_forest"], random_state=seed),
    }
    if XGBOOST_AVAILABLE:
        models["xgboost"] = XGBoostModel(**ai["xgboost"], random_state=seed)
    # physics-informed hybrids: ML learns the residual of the Exner extrapolation
    models["hybrid_random_forest"] = hybrid_random_forest(ai["random_forest"], porosity, seed)
    if XGBOOST_AVAILABLE:
        models["hybrid_xgboost"] = hybrid_xgboost(ai["xgboost"], porosity, seed)
    train_times = {}
    for name, m in models.items():
        t = time.perf_counter()
        m.fit(Xtr, ytr, Xva, yva)
        train_times[name] = time.perf_counter() - t
        m.save(MODEL_DIR / f"{name}.joblib")

    metrics, preds, extra = _evaluate_tabular(models, tables, float(ai["plausibility_limit_m"]))
    metrics.to_csv(TABLE_DIR / "model_metrics.csv", index=False)
    per_h = []
    for split_name, df in preds.items():
        for name in models:
            g = grouped_metrics(df, f"pred_{name}", ["m", "in_nav"])
            g["model"], g["split"] = name, split_name
            per_h.append(g)
    pd.concat(per_h).to_csv(TABLE_DIR / "model_metrics_by_horizon.csv", index=False)
    per_s = []
    for split_name, df in preds.items():
        for name in models:
            g = grouped_metrics(df, f"pred_{name}", ["scenario_id"])
            g["model"], g["split"] = name, split_name
            per_s.append(g)
    pd.concat(per_s).to_csv(TABLE_DIR / "model_metrics_by_scenario.csv", index=False)
    for split_name, df in preds.items():
        save_table(df, PRED_DIR / f"predictions_{split_name}.npz")

    val_rmse_nav = {}
    nav_va = tables["validation"]["in_nav"].to_numpy(bool)
    for name, m in models.items():
        val_rmse_nav[name] = regression_metrics(yva[nav_va], m.predict(Xva[nav_va]))["rmse"]

    rf: RandomForestModel = models["random_forest"]
    imp = pd.DataFrame({"feature": list(rf.feature_importance().keys()),
                        "rf_impurity": list(rf.feature_importance().values())})
    imp["rf_permutation_val"] = imp["feature"].map(rf.permutation_importance(Xva, yva, seed=seed))
    if "xgboost" in models:
        imp["xgb_gain"] = imp["feature"].map(models["xgboost"].feature_importance())
    imp.sort_values("rf_permutation_val", ascending=False).to_csv(TABLE_DIR / "feature_importance.csv", index=False)

    sens = None
    if run_sensitivity:
        sens = hyperparameter_sensitivity(cfgs, tables)
        sens.to_csv(TABLE_DIR / "hyperparameter_sensitivity.csv", index=False)

    lstm_msg = "not run"
    if run_lstm:
        lstm_df, lstm_msg = train_lstm_experiment(cfgs, split, {k: models[k] for k in models
                                                               if k in ("persistence", "exner_extrapolation",
                                                                        "random_forest", "xgboost",
                                                                        "hybrid_random_forest", "hybrid_xgboost")})
        if lstm_df is not None:
            lstm_df.to_csv(TABLE_DIR / "lstm_comparison.csv", index=False)

    summary = {
        "split": split, "n_rows": {k: int(len(v)) for k, v in tables.items()},
        "train_time_s": train_times, "xgboost_best_iteration": getattr(models.get("xgboost"), "best_iteration", None),
        "validation_rmse_navigation_m": val_rmse_nav, "uncertainty": extra, "lstm": lstm_msg,
        "total_time_s": time.perf_counter() - t0,
        "notes": "All metrics computed on held-out scenarios. Data are synthetic model output.",
    }
    (META_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    return {"metrics": metrics, "summary": summary, "sensitivity": sens, "models": models}
