from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.data import iterate_minibatches
from src.losses import MSELoss
from src.model import MLP


@dataclass
class TrainingConfig:
    epochs: int = 200
    learning_rate: float = 0.01
    batch_size: int = 64
    accum_steps: int = 4
    l2_lambda: float = 1e-4
    grad_clip: float = 5.0
    shuffle_seed: int = 42
    print_every: int = 10


def evaluate(model: MLP, X: np.ndarray, y: np.ndarray) -> float:
    predictions = model.forward(X)
    return float(np.mean((predictions - y) ** 2))


def train(
    model: MLP,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainingConfig,
) -> dict[str, Any]:
    history: dict[str, list[float]] = {
        "train_mse": [],
        "train_total_loss": [],
        "val_mse": [],
    }

    best_val_mse = float("inf")
    best_state = model.get_state()

    for epoch in range(1, config.epochs + 1):
        model.zero_grad()
        accum_counter = 0
        batch_losses: list[float] = []

        batch_seed = config.shuffle_seed + epoch
        for X_batch, y_batch in iterate_minibatches(
            X_train,
            y_train,
            batch_size=config.batch_size,
            shuffle=True,
            seed=batch_seed,
        ):
            predictions = model.forward(X_batch)

            loss_fn = MSELoss()
            batch_mse = loss_fn.forward(predictions, y_batch)
            grad = loss_fn.backward()

            model.backward(grad)
            batch_losses.append(batch_mse)
            accum_counter += 1

            if accum_counter == config.accum_steps:
                apply_update(model, config, accum_counter)
                accum_counter = 0

        if accum_counter > 0:
            apply_update(model, config, accum_counter)

        train_mse = evaluate(model, X_train, y_train)
        val_mse = evaluate(model, X_val, y_val)
        train_total_loss = train_mse + model.l2_penalty(config.l2_lambda)

        history["train_mse"].append(train_mse)
        history["train_total_loss"].append(train_total_loss)
        history["val_mse"].append(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = model.get_state()

        if epoch == 1 or epoch % config.print_every == 0 or epoch == config.epochs:
            mean_batch_mse = float(np.mean(batch_losses)) if batch_losses else 0.0
            print(
                f"Epoch {epoch:03d}/{config.epochs} | "
                f"batch_mse={mean_batch_mse:.6f} | "
                f"train_mse={train_mse:.6f} | "
                f"val_mse={val_mse:.6f}"
            )

    model.load_state(best_state)
    return history


def apply_update(model: MLP, config: TrainingConfig, accum_counter: int) -> None:
    model.scale_gradients(1.0 / accum_counter)
    model.add_l2_grad(config.l2_lambda)
    model.clip_gradients(config.grad_clip)
    model.step(config.learning_rate)
    model.zero_grad()