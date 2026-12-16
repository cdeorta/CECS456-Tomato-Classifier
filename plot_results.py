import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

output_dir = Path("outputs/figures")
output_dir.mkdir(parents=True, exist_ok=True)

models = ["simple", "deep"]
titles = ["SimpleCNN", "DeepCNN"]

# Training and validation curves
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for i, model in enumerate(models):
    history = json.loads(
        (Path("outputs") / model / "history.json").read_text()
    )

    epochs = [row["epoch"] for row in history]

    axes[i, 0].plot(
        epochs, [row["train_loss"] for row in history],
        label="Training"
    )
    axes[i, 0].plot(
        epochs, [row["val_loss"] for row in history],
        label="Validation"
    )
    axes[i, 0].set_title(f"{titles[i]} Loss")
    axes[i, 0].set_xlabel("Epoch")
    axes[i, 0].set_ylabel("Loss")
    axes[i, 0].legend()
    axes[i, 0].grid(alpha=0.3)

    axes[i, 1].plot(
        epochs, [row["train_accuracy"] * 100 for row in history],
        label="Training"
    )
    axes[i, 1].plot(
        epochs, [row["val_accuracy"] * 100 for row in history],
        label="Validation"
    )
    axes[i, 1].set_title(f"{titles[i]} Accuracy")
    axes[i, 1].set_xlabel("Epoch")
    axes[i, 1].set_ylabel("Accuracy (%)")
    axes[i, 1].legend()
    axes[i, 1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(output_dir / "training_curves.png", dpi=300)
plt.close(fig)

# Test confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
class_labels = ["Healthy", "Early blight", "Late blight"]

for i, model in enumerate(models):
    results = json.loads(
        (Path("outputs") / model / "test_results.json").read_text()
    )
    matrix = np.array(results["confusion_matrix"])

    axes[i].imshow(matrix, cmap="Blues")
    axes[i].set_title(f"{titles[i]} Test Confusion Matrix")
    axes[i].set_xticks(range(3), class_labels, rotation=25)
    axes[i].set_yticks(range(3), class_labels)
    axes[i].set_xlabel("Predicted label")
    axes[i].set_ylabel("True label")

    for row in range(3):
        for col in range(3):
            value = matrix[row, col]
            color = "white" if value > matrix.max() / 2 else "black"
            axes[i].text(
                col, row, str(value),
                ha="center", va="center", color=color
            )

fig.tight_layout()
fig.savefig(output_dir / "confusion_matrices.png", dpi=300)
plt.close(fig)

print("Figures saved to:", output_dir)
