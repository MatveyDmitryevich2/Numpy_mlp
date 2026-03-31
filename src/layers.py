from __future__ import annotations

import numpy as np


class Linear:
    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator) -> None:
        limit = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0.0, limit, size=(in_features, out_features)).astype(np.float64)
        self.b = np.zeros((1, out_features), dtype=np.float64)

        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b)

        self._input: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return x @ self.W + self.b

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._input is None:
            raise RuntimeError("Cannot call backward before forward.")

        self.grad_W += self._input.T @ grad_output
        self.grad_b += np.sum(grad_output, axis=0, keepdims=True)

        grad_input = grad_output @ self.W.T
        return grad_input

    def zero_grad(self) -> None:
        self.grad_W.fill(0.0)
        self.grad_b.fill(0.0)

    def step(self, learning_rate: float) -> None:
        self.W -= learning_rate * self.grad_W
        self.b -= learning_rate * self.grad_b


class ReLU:
    def __init__(self) -> None:
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0.0
        return np.maximum(0.0, x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("Cannot call backward before forward.")
        return grad_output * self._mask

    def zero_grad(self) -> None:
        return

    def step(self, learning_rate: float) -> None:
        return