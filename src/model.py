from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.layers import Linear, ReLU


class MLP:
    def __init__(self, layer_sizes: list[int], seed: int = 42) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output size.")

        self.layer_sizes = layer_sizes
        self.rng = np.random.default_rng(seed)
        self.layers: list[Any] = []
        self.linear_layers: list[Linear] = []

        for i in range(len(layer_sizes) - 1):
            linear = Linear(layer_sizes[i], layer_sizes[i + 1], self.rng)
            self.layers.append(linear)
            self.linear_layers.append(linear)

            is_last_layer = i == len(layer_sizes) - 2
            if not is_last_layer:
                self.layers.append(ReLU())

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def zero_grad(self) -> None:
        for layer in self.layers:
            layer.zero_grad()

    def step(self, learning_rate: float) -> None:
        for layer in self.layers:
            layer.step(learning_rate)

    def scale_gradients(self, factor: float) -> None:
        for layer in self.linear_layers:
            layer.grad_W *= factor
            layer.grad_b *= factor

    def l2_penalty(self, l2_lambda: float) -> float:
        if l2_lambda <= 0.0:
            return 0.0
        penalty = 0.0
        for layer in self.linear_layers:
            penalty += np.sum(layer.W ** 2)
        return float(l2_lambda * penalty)

    def add_l2_grad(self, l2_lambda: float) -> None:
        if l2_lambda <= 0.0:
            return
        for layer in self.linear_layers:
            layer.grad_W += 2.0 * l2_lambda * layer.W

    def grad_norm(self) -> float:
        total = 0.0
        for layer in self.linear_layers:
            total += float(np.sum(layer.grad_W ** 2))
            total += float(np.sum(layer.grad_b ** 2))
        return float(np.sqrt(total))

    def clip_gradients(self, max_norm: float) -> float:
        if max_norm <= 0.0:
            return self.grad_norm()

        current_norm = self.grad_norm()
        if current_norm > max_norm:
            scale = max_norm / (current_norm + 1e-12)
            self.scale_gradients(scale)
        return current_norm

    def parameter_count(self) -> int:
        count = 0
        for layer in self.linear_layers:
            count += layer.W.size + layer.b.size
        return count

    def get_state(self) -> list[dict[str, np.ndarray]]:
        state: list[dict[str, np.ndarray]] = []
        for layer in self.linear_layers:
            state.append({"W": layer.W.copy(), "b": layer.b.copy()})
        return state

    def load_state(self, state: list[dict[str, np.ndarray]]) -> None:
        if len(state) != len(self.linear_layers):
            raise ValueError("State does not match model structure.")
        for layer, layer_state in zip(self.linear_layers, state):
            layer.W[...] = layer_state["W"]
            layer.b[...] = layer_state["b"]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {"layer_sizes": np.array(self.layer_sizes, dtype=np.int64)}
        for i, layer in enumerate(self.linear_layers):
            payload[f"W_{i}"] = layer.W
            payload[f"b_{i}"] = layer.b

        np.savez_compressed(path, **payload)