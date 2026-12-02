"""AI: feature shapes, leakage-safe splits, baselines, model fitting, serialization, metrics."""

import numpy as np
import pandas as pd
import pytest

from coastmind.ai.baselines import BaseModel, ExnerExtrapolationModel, PersistenceModel, RidgeModel
from coastmind.ai.dataset import samples_from_dataset, split_scenarios, xy
from coastmind.ai.evaluation import interval_coverage, plausibility_flags, regression_metrics, spatial_error_map
from coastmind.ai.lstm_model import TORCH_AVAILABLE, sequences_from_dataset
from coastmind.ai.prediction import predict_seabed
from coastmind.ai.preprocessing import FEATURES
from coastmind.ai.random_forest import RandomForestModel
from coastmind.ai.xgboost_model import XGBOOST_AVAILABLE, XGBoostModel
from coastmind.experiments.runner import run_scenario
from coastmind.experiments.scenarios import named_scenarios


@pytest.fixture(scope="module")
def tiny_ds(cfgs):
    sc = named_scenarios(cfgs["scenarios"])["S3"]
    return run_scenario(sc, None, cfgs, nx=20, duration_s=3600.0 + 6 * 600.0, spinup_s=3600.0,
                        output_interval_s=600.0)


def _synthetic_xy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURES))).astype(np.float32)
    y = (0.3 * X[:, 0] - 0.2 * X[:, 3] ** 2 + 0.05 * rng.normal(size=n)).astype(np.float32)
    return X, y


def test_split_has_no_scenario_overlap():
    ids = [f"id_{i:03d}" for i in range(20)] + ["ood_000", "ood_001"]
    s = split_scenarios(ids, {"train": 0.7, "validation": 0.15, "test": 0.15}, seed=3)
    sets = [set(s.train), set(s.validation), set(s.test), set(s.ood_test)]
    for a in range(4):
        for b in range(a + 1, 4):
            assert not sets[a] & sets[b]
    assert sum(map(len, sets)) == len(ids)
    assert set(s.ood_test) == {"ood_000", "ood_001"}
    # deterministic
    assert split_scenarios(ids, {"train": 0.7, "validation": 0.15, "test": 0.15}, seed=3).test == s.test


def test_feature_table_shapes_and_no_future_leak(tiny_ds):
    df = samples_from_dataset(tiny_ds, [1, 2], cells_per_snapshot=30, rng=np.random.default_rng(0))
    X, y = xy(df)
    assert X.shape == (len(df), len(FEATURES)) and y.shape == (len(df),)
    assert np.all(np.isfinite(X))
    # target equals future minus present bed for one row
    r = df.iloc[5]
    zf = tiny_ds.z_b.values[int(r.k) + int(r.m), int(r.j), int(r.i)]
    zn = tiny_ds.z_b.values[int(r.k), int(r.j), int(r.i)]
    assert r.dz_target == pytest.approx(zf - zn, abs=1e-6)
    assert r.z_b == pytest.approx(zn, abs=1e-5)       # input is the PRESENT bed


def test_baselines(tiny_ds):
    X, y = _synthetic_xy()
    assert np.all(PersistenceModel().predict(X) == 0)
    ex = ExnerExtrapolationModel(0.4)
    i_div, i_dt = FEATURES.index("div_q"), FEATURES.index("dt_morph")
    np.testing.assert_allclose(ex.predict(X), -X[:, i_dt] * X[:, i_div] / 0.6, rtol=1e-5)
    with pytest.raises(ValueError):
        PersistenceModel().predict(X[:, :3])            # wrong input shape
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        RidgeModel().fit(bad, y)


def test_random_forest_fit_predict_uncertainty_and_save(tmp_path):
    X, y = _synthetic_xy()
    rf = RandomForestModel(n_estimators=20, max_depth=8, n_jobs=1).fit(X[:500], y[:500])
    p = rf.predict(X[500:])
    assert p.shape == (100,)
    assert regression_metrics(y[500:], p)["r2"] > 0.5
    mean, std = rf.predict_with_uncertainty(X[500:])
    np.testing.assert_allclose(mean, p, rtol=1e-4, atol=1e-6)
    assert np.all(std >= 0)
    path = tmp_path / "rf.joblib"
    rf.save(path)
    np.testing.assert_allclose(BaseModel.load(path).predict(X[500:]), p)
    imp = rf.feature_importance()
    assert set(imp) == set(FEATURES) and abs(sum(imp.values()) - 1) < 1e-6


@pytest.mark.skipif(not XGBOOST_AVAILABLE, reason="xgboost not installed")
def test_xgboost_fit_and_save(tmp_path):
    X, y = _synthetic_xy()
    m = XGBoostModel(n_estimators=200, max_depth=4, n_jobs=1, early_stopping_rounds=20)
    m.fit(X[:400], y[:400], X[400:500], y[400:500])
    assert m.best_iteration is not None
    p = m.predict(X[500:])
    assert p.shape == (100,) and regression_metrics(y[500:], p)["r2"] > 0.5
    m.save(tmp_path / "x.joblib")
    np.testing.assert_allclose(BaseModel.load(tmp_path / "x.joblib").predict(X[500:]), p, rtol=1e-6)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_lstm_sequences_and_training(tiny_ds, tmp_path):
    from coastmind.ai.lstm_model import LSTMModel
    Xs, ys, meta = sequences_from_dataset(tiny_ds, 3, 20, np.random.default_rng(0))
    assert Xs.ndim == 3 and Xs.shape[1:] == (3, len(FEATURES)) and len(ys) == len(meta) == Xs.shape[0]
    m = LSTMModel(sequence_length=3, hidden_size=8, epochs=2, batch_size=64).fit(Xs, ys, Xs, ys)
    p = m.predict(Xs)
    assert p.shape == ys.shape
    m.save(tmp_path / "l.pt")
    np.testing.assert_allclose(LSTMModel.load(tmp_path / "l.pt").predict(Xs), p, rtol=1e-5, atol=1e-7)


def test_prediction_interface(tiny_ds):
    df = samples_from_dataset(tiny_ds, [1], cells_per_snapshot=80, rng=np.random.default_rng(1))
    X, y = xy(df)
    rf = RandomForestModel(n_estimators=10, max_depth=6, n_jobs=1).fit(X, y)
    pred = predict_seabed(rf, tiny_ds, k=2, m=2, chart_datum_below_msl=1.0)
    shape = tiny_ds.z_b.shape[1:]
    assert pred.dz.shape == shape and pred.z_future.shape == shape and pred.uncertainty_std.shape == shape
    ok = np.isfinite(pred.z_future)
    np.testing.assert_allclose(pred.charted_depth[ok], -1.0 - pred.z_future[ok])
    with pytest.raises(ValueError):
        predict_seabed(rf, tiny_ds, k=5, m=3, chart_datum_below_msl=1.0)


def test_metrics_and_flags():
    y = np.array([0.0, 1.0, 2.0])
    m = regression_metrics(y, y + 0.5)
    assert m["mae"] == pytest.approx(0.5) and m["rmse"] == pytest.approx(0.5) and m["bias"] == pytest.approx(0.5)
    assert regression_metrics(y, y)["r2"] == pytest.approx(1.0)
    f = plausibility_flags(np.array([0.1, 3.0, 0.5]), 2.0, depth=np.array([5.0, 5.0, 0.2]))
    assert f["n_abs_exceeds_limit"] == 1 and f["n_deposition_exceeds_depth"] == 1
    assert interval_coverage(np.zeros(4), np.zeros(4), np.ones(4)) == 1.0
    df = pd.DataFrame({"j": [0, 0, 1], "i": [0, 0, 1], "dz_target": [0.0, 0.0, 1.0], "p": [1.0, 3.0, 1.0]})
    em = spatial_error_map(df, "p", (2, 2))
    assert em[0, 0] == pytest.approx(2.0) and em[1, 1] == 0.0 and np.isnan(em[0, 1])


def test_table_save_load_roundtrip(tmp_path):
    from coastmind.ai.dataset import load_table, save_table
    df = pd.DataFrame({"a": [1.0, 2.0], "scenario_id": ["id_001", "ood_002"], "in_nav": [True, False]})
    save_table(df, tmp_path / "t.npz")
    back = load_table(tmp_path / "t.npz")
    assert list(back["scenario_id"]) == ["id_001", "ood_002"] and list(back["in_nav"]) == [True, False]
