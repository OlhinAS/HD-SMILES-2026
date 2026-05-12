"""Bootstrap logistic-regression probe over three feature blocks."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from aggregation import BLOCK_A_DIM, BLOCK_B_DIM, BLOCK_C_DIM, TOTAL_DIM

BLOCK_SLICES = (
    slice(0, BLOCK_A_DIM),
    slice(BLOCK_A_DIM, BLOCK_A_DIM + BLOCK_B_DIM),
    slice(BLOCK_A_DIM + BLOCK_B_DIM, TOTAL_DIM),
)

PARENT_SEEDS = (42, 43, 44, 45, 46)
N_BOOTSTRAPS = 30
C_VALUE = 0.003


class _BootstrapLR:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.models: list[LogisticRegression] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        progress: tqdm | None = None,
    ) -> "_BootstrapLR":
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        self.models = []
        for _ in range(N_BOOTSTRAPS):
            idx = rng.choice(n, size=n, replace=True)
            m = LogisticRegression(C=C_VALUE, max_iter=2000)
            m.fit(X[idx], y[idx])
            self.models.append(m)
            if progress is not None:
                progress.update()
        return self

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        probs = [model.predict_proba(X)[:, 1] for model in self.models]
        return np.stack(probs, axis=0).mean(axis=0)


class _MetaBLR:
    def __init__(self) -> None:
        self.bags: list[_BootstrapLR] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        progress: tqdm | None = None,
    ) -> "_MetaBLR":
        self.bags = [_BootstrapLR(seed).fit(X, y, progress) for seed in PARENT_SEEDS]
        return self

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        probs = [bag.predict_proba_pos(X) for bag in self.bags]
        return np.stack(probs, axis=0).mean(axis=0)


class HallucinationProbe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._scalers: list[StandardScaler] = []
        self._bags: list[_MetaBLR] = []
        self._threshold: float = 0.5

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        if X.shape[1] != TOTAL_DIM:
            raise ValueError(f"Probe expects {TOTAL_DIM}-d features, got {X.shape[1]}.")
        self._scalers = []
        self._bags = []
        total_fits = len(BLOCK_SLICES) * len(PARENT_SEEDS) * N_BOOTSTRAPS
        with tqdm(
            total=total_fits,
            desc="Probe LR fits",
            unit="fit",
            leave=False,
        ) as progress:
            for sl in BLOCK_SLICES:
                sc = StandardScaler().fit(X[:, sl])
                self._scalers.append(sc)
                self._bags.append(_MetaBLR().fit(sc.transform(X[:, sl]), y, progress))
        return self

    def fit_hyperparameters(
        self, X_val: np.ndarray, y_val: np.ndarray,
    ) -> "HallucinationProbe":
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._bags:
            raise RuntimeError("Probe not fitted.")
        X = np.asarray(X, dtype=np.float32)
        block_probs = [
            bag.predict_proba_pos(sc.transform(X[:, sl]))
            for sl, sc, bag in zip(BLOCK_SLICES, self._scalers, self._bags)
        ]
        ps = np.stack(block_probs, axis=0).mean(axis=0)
        return np.stack([1.0 - ps, ps], axis=1)
