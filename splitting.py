"""Repeated stratified folds for evaluation."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

N_REPEATS = 5
N_SPLITS = 5
RANDOM_STATE = 42


def split_data(
    y: np.ndarray,
    df: object | None = None,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    """Return ``(idx_train, None, idx_test)`` folds."""
    folds: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]] = []
    for r in range(N_REPEATS):
        skf = StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + r,
        )
        for idx_train, idx_test in skf.split(np.zeros((len(y), 1)), y):
            train = idx_train.astype(np.int64)
            test = idx_test.astype(np.int64)
            folds.append((train, None, test))
    return folds
