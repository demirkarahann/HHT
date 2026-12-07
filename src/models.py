"""
Base Neural & Boosted-Tree Architectures Used by Purged Multi-Day Trend Models:
  - LSBoostRTE: Vectorized Least-Squares Boosted Regression Tree Ensemble (Pure NumPy)
  - HHTLSTMNet: 2-Layer LSTM + Dropout + 2 ReLU FC Layers (PyTorch)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class LSBoostRTE:
    """
    Vectorized Least-Squares Boosted Regression Tree Ensemble (Breiman;
    Hastie, Tibshirani & Friedman, Section 3.3 of Leung & Zhao 2021).
    """

    def __init__(
        self,
        n_estimators: int = 55,
        max_depth: int = 3,
        learning_rate: float = 0.04,
        subsample: float = 0.85,
        colsample: float = 0.80,
        min_samples_leaf: int = 10,
        n_bins: int = 16,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample = colsample
        self.min_samples_leaf = min_samples_leaf
        self.n_bins = n_bins
        self.random_state = random_state
        self.base_value_: float = 0.0
        self.trees_: list[dict] = []

    def _fit_node(
        self,
        X: np.ndarray,
        r: np.ndarray,
        feat_idx: np.ndarray,
        thresholds: np.ndarray,
        depth: int,
    ) -> dict:
        val = float(np.mean(r))
        n = len(r)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return {"leaf": True, "val": val}

        X_f = X[:, feat_idx]
        mask_l = X_f[:, :, None] <= thresholds[None, :, :]
        n_l = mask_l.sum(axis=0)
        n_r = n - n_l

        valid = (n_l >= self.min_samples_leaf) & (n_r >= self.min_samples_leaf)
        if not np.any(valid):
            return {"leaf": True, "val": val}

        sum_total = float(np.sum(r))
        sum_l = np.einsum("i,ijk->jk", r, mask_l)
        sum_r = sum_total - sum_l

        gain = np.full_like(sum_l, -np.inf, dtype=np.float64)
        gain[valid] = (sum_l[valid] ** 2) / n_l[valid] + (sum_r[valid] ** 2) / n_r[valid] - (sum_total ** 2) / n

        best_flat = int(np.argmax(gain))
        f_local, b_idx = divmod(best_flat, gain.shape[1])
        if gain[f_local, b_idx] <= 1e-16:
            return {"leaf": True, "val": val}

        best_feat = int(feat_idx[f_local])
        best_thr = float(thresholds[f_local, b_idx])
        left_sel = X[:, best_feat] <= best_thr

        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._fit_node(X[left_sel], r[left_sel], feat_idx, thresholds, depth + 1),
            "right": self._fit_node(X[~left_sel], r[~left_sel], feat_idx, thresholds, depth + 1),
        }

    def _predict_node(self, node: dict, X: np.ndarray) -> np.ndarray:
        if node["leaf"]:
            return np.full(len(X), node["val"], dtype=np.float64)
        sel = X[:, node["feat"]] <= node["thr"]
        out = np.empty(len(X), dtype=np.float64)
        if np.any(sel):
            out[sel] = self._predict_node(node["left"], X[sel])
        if np.any(~sel):
            out[~sel] = self._predict_node(node["right"], X[~sel])
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LSBoostRTE":
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        n, p = X64.shape
        rng = np.random.default_rng(self.random_state)

        self.base_value_ = float(np.mean(y64))
        pred = np.full(n, self.base_value_, dtype=np.float64)
        q_grid = np.linspace(0.08, 0.92, self.n_bins)
        all_thresholds = np.quantile(X64, q_grid, axis=0).T

        n_sub = max(2 * self.min_samples_leaf, int(self.subsample * n))
        p_sub = max(1, int(self.colsample * p))
        self.trees_ = []

        for _ in range(self.n_estimators):
            residual = y64 - pred
            row_idx = rng.choice(n, size=n_sub, replace=False)
            feat_idx = np.sort(rng.choice(p, size=p_sub, replace=False))
            tree = self._fit_node(
                X64[row_idx],
                residual[row_idx],
                feat_idx,
                all_thresholds[feat_idx],
                depth=0,
            )
            pred += self.learning_rate * self._predict_node(tree, X64)
            self.trees_.append(tree)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        out = np.full(len(X64), self.base_value_, dtype=np.float64)
        for tree in self.trees_:
            out += self.learning_rate * self._predict_node(tree, X64)
        return out


class HHTLSTMNet(nn.Module):
    """
    2-Layer LSTM + Dropout + 2 ReLU FC layers matching Figure 9 of Leung & Zhao (2021).
    """

    def __init__(
        self,
        input_dim: int,
        lstm_hidden_1: int = 96,
        lstm_hidden_2: int = 64,
        fc_hidden_1: int = 48,
        fc_hidden_2: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_dim, hidden_size=lstm_hidden_1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(input_size=lstm_hidden_1, hidden_size=lstm_hidden_2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_hidden_2, fc_hidden_1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden_1, fc_hidden_2)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(fc_hidden_2, 1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h1, _ = self.lstm1(x_seq)
        h1 = self.drop1(h1)
        h2, _ = self.lstm2(h1)
        last_h = self.drop2(h2[:, -1, :])
        z = self.relu1(self.fc1(last_h))
        z = self.relu2(self.fc2(z))
        return self.out(z).squeeze(-1)
