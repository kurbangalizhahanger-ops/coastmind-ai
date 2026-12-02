"""Optional LSTM (Hochreiter & Schmidhuber, 1997) temporal model, implemented in PyTorch.

Input:  for one grid cell, the feature vectors of the last L snapshots
        (t_{k-L+1}, ..., t_k), shape (L, n_features).
Output: dz over the NEXT snapshot interval (horizon m = 1).

Justification and honesty note: each scenario has only ~13 snapshots, so sequences are
short (L = 4) and the temporal signal is limited. The LSTM is therefore an exploratory
experiment. It is compared with Random Forest / XGBoost on exactly the same rows
(the tabular models see only the last time step of each sequence).

If PyTorch is not installed the module still imports; ``TORCH_AVAILABLE`` is False and
training is skipped by the pipeline with a clear message.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import FEATURES, morph_dt, prediction_mask, snapshot_feature_grids, feature_matrix

try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    TORCH_AVAILABLE = False


def sequences_from_dataset(ds, seq_len: int, cells_per_snapshot: int | None, rng: np.random.Generator,
                           slope_coef: float = 1.6) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build (X_seq [n, L, F], y [n], meta) for horizon m = 1 from one scenario."""
    n_t = ds.sizes["time"]
    grids_cache = {}
    X_list, y_list, metas = [], [], []
    nav = ds["mask_navigation"].values.astype(bool)
    for k in range(seq_len, n_t - 1):   # k - L + 1 >= 1 so dz_prev is defined for all steps
        mask = prediction_mask(ds, k)
        for kk in range(k - seq_len + 1, k + 1):
            mask &= prediction_mask(ds, kk)
        jj, ii = np.nonzero(mask)
        if cells_per_snapshot is not None and cells_per_snapshot < jj.size:
            sel = rng.choice(jj.size, size=cells_per_snapshot, replace=False)
            jj, ii = jj[sel], ii[sel]
        steps = []
        for kk in range(k - seq_len + 1, k + 1):
            if kk not in grids_cache:
                grids_cache[kk] = snapshot_feature_grids(ds, kk, slope_coef)
            steps.append(feature_matrix(grids_cache[kk], (jj, ii), morph_dt(ds, k, 1)))
        X_list.append(np.stack(steps, axis=1))
        y_list.append((ds["z_b"].values[k + 1] - ds["z_b"].values[k])[jj, ii].astype(np.float32))
        metas.append(pd.DataFrame({"scenario_id": str(ds.attrs["scenario_id"]), "k": k, "m": 1,
                                   "j": jj, "i": ii, "in_nav": nav[jj, ii]}))
    if not X_list:
        return np.zeros((0, seq_len, len(FEATURES)), np.float32), np.zeros(0, np.float32), pd.DataFrame()
    return np.concatenate(X_list), np.concatenate(y_list), pd.concat(metas, ignore_index=True)


if TORCH_AVAILABLE:
    class _LSTMNet(nn.Module):
        def __init__(self, n_features: int, hidden: int, layers: int):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)


class LSTMModel:
    """Sequence model wrapper with standardisation, early stopping and save/load."""

    name = "lstm"

    def __init__(self, sequence_length: int = 4, hidden_size: int = 48, num_layers: int = 1, epochs: int = 25,
                 batch_size: int = 1024, learning_rate: float = 2e-3, seed: int = 7, **_):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed: pip install torch (CPU build is enough)")
        self.cfg = dict(sequence_length=sequence_length, hidden_size=hidden_size, num_layers=num_layers,
                        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed)
        self.net = None
        self.x_mean = self.x_std = None
        self.y_std = 1.0
        self.history: list[dict[str, float]] = []

    def _check(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3 or X.shape[2] != len(FEATURES):
            raise ValueError(f"Expected X with shape (n, L, {len(FEATURES)}), got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input sequences contain NaN or inf")
        return X

    def _norm(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def fit(self, X, y, X_val=None, y_val=None):
        X = self._check(X)
        torch.manual_seed(self.cfg["seed"])
        rng = np.random.default_rng(self.cfg["seed"])
        flat = X.reshape(-1, X.shape[2])
        self.x_mean = flat.mean(axis=0)
        self.x_std = np.where(flat.std(axis=0) > 1e-12, flat.std(axis=0), 1.0).astype(np.float32)
        self.y_std = float(np.std(y)) if np.std(y) > 0 else 1.0
        self.net = _LSTMNet(X.shape[2], self.cfg["hidden_size"], self.cfg["num_layers"])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"])
        loss_fn = nn.MSELoss()
        Xt = torch.from_numpy(self._norm(X).astype(np.float32))
        yt = torch.from_numpy((np.asarray(y) / self.y_std).astype(np.float32))
        best = (np.inf, None)
        patience, bad = 5, 0
        for epoch in range(self.cfg["epochs"]):
            self.net.train()
            perm = rng.permutation(len(Xt))
            total = 0.0
            for s in range(0, len(perm), self.cfg["batch_size"]):
                idx = torch.from_numpy(perm[s:s + self.cfg["batch_size"]])
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            rec = {"epoch": epoch, "train_mse_norm": total / len(perm)}
            if X_val is not None and y_val is not None and len(y_val):
                pv = self.predict(X_val)
                val_mse = float(np.mean((pv - y_val) ** 2))
                rec["val_rmse_m"] = float(np.sqrt(val_mse))
                if val_mse < best[0]:
                    best = (val_mse, {k: v.clone() for k, v in self.net.state_dict().items()})
                    bad = 0
                else:
                    bad += 1
            self.history.append(rec)
            if bad >= patience:
                break
        if best[1] is not None:
            self.net.load_state_dict(best[1])
        return self

    def predict(self, X) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model not trained")
        X = self._check(X)
        self.net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 8192):
                xb = torch.from_numpy(self._norm(X[s:s + 8192]).astype(np.float32))
                out.append(self.net(xb).numpy() * self.y_std)
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": self.cfg, "state": self.net.state_dict(), "x_mean": self.x_mean,
                    "x_std": self.x_std, "y_std": self.y_std, "history": self.history}, path)

    @classmethod
    def load(cls, path: str | Path) -> "LSTMModel":
        blob = torch.load(path, weights_only=False)
        m = cls(**blob["cfg"])
        m.net = _LSTMNet(len(FEATURES), m.cfg["hidden_size"], m.cfg["num_layers"])
        m.net.load_state_dict(blob["state"])
        m.x_mean, m.x_std, m.y_std, m.history = blob["x_mean"], blob["x_std"], blob["y_std"], blob["history"]
        return m
