from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data import generate_dataset, split_dataset
from src.model import MLP
from src.trainer import TrainingConfig, evaluate, train
from src.utils import ensure_dir, plot_history, save_json


SEED = 42
NUM_SAMPLES = 8000
LAYER_SIZES = [4, 64, 64, 4]

CONFIG = TrainingConfig(
    epochs=100,
    learning_rate=0.01,
    batch_size=64,
    accum_steps=4,
    l2_lambda=1e-4,
    grad_clip=5.0,
    shuffle_seed=SEED,
    print_every=10,
)

OUTPUT_DIR = Path("outputs")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PLOT_DIR = OUTPUT_DIR / "plots"


def main() -> None:
    ensure_dir(CHECKPOINT_DIR)
    ensure_dir(PLOT_DIR)

    X, y = generate_dataset(num_samples=NUM_SAMPLES, seed=SEED)
    data = split_dataset(X, y, train_ratio=0.7, val_ratio=0.15, seed=SEED)

    model = MLP(layer_sizes=LAYER_SIZES, seed=SEED)

    print("Starting training...")
    print(f"Model layers: {LAYER_SIZES}")
    print(f"Train samples: {len(data.X_train)}")
    print(f"Validation samples: {len(data.X_val)}")
    print(f"Test samples: {len(data.X_test)}")
    print(f"Trainable parameters: {model.parameter_count()}")

    history = train(
        model=model,
        X_train=data.X_train,
        y_train=data.y_train,
        X_val=data.X_val,
        y_val=data.y_val,
        config=CONFIG,
    )

    test_mse = evaluate(model, data.X_test, data.y_test)
    final_metrics = {
        "layer_sizes": LAYER_SIZES,
        "epochs": CONFIG.epochs,
        "learning_rate": CONFIG.learning_rate,
        "batch_size": CONFIG.batch_size,
        "accum_steps": CONFIG.accum_steps,
        "l2_lambda": CONFIG.l2_lambda,
        "grad_clip": CONFIG.grad_clip,
        "test_mse": test_mse,
    }

    print()
    print(f"Final test MSE: {test_mse:.8f}")

    model.save(CHECKPOINT_DIR / "mlp_weights.npz")
    save_json(final_metrics, OUTPUT_DIR / "metrics.json")
    plot_history(history, PLOT_DIR / "training_history.png")
    save_predictions_example(model, data.X_test, data.y_test, OUTPUT_DIR / "sample_predictions.txt")

    print("Saved files:")
    print(f"- {CHECKPOINT_DIR / 'mlp_weights.npz'}")
    print(f"- {OUTPUT_DIR / 'metrics.json'}")
    print(f"- {PLOT_DIR / 'training_history.png'}")
    print(f"- {OUTPUT_DIR / 'sample_predictions.txt'}")


def save_predictions_example(
    model: MLP,
    X_test: np.ndarray,
    y_test: np.ndarray,
    path: Path,
    num_examples: int = 5,
) -> None:
    predictions = model.forward(X_test[:num_examples])
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for i in range(num_examples):
            file.write(f"Example {i + 1}\n")
            file.write(f"x      = {np.array2string(X_test[i], precision=4)}\n")
            file.write(f"target = {np.array2string(y_test[i], precision=4)}\n")
            file.write(f"pred   = {np.array2string(predictions[i], precision=4)}\n")
            file.write("\n")


if __name__ == "__main__":
    main()