from __future__ import annotations

import numpy as np


class MSELoss:
    def __init__(self) -> None:
        self._diff: np.ndarray | None = None

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        if predictions.shape != targets.shape:
            raise ValueError("predictions and targets must have the same shape.")
        self._diff = predictions - targets
        return float(np.mean(self._diff ** 2))

    def backward(self) -> np.ndarray:
        if self._diff is None:
            raise RuntimeError("Cannot call backward before forward.")
        return 2.0 * self._diff / self._diff.size