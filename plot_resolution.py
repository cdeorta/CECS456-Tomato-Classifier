import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for i, model in enumerate(["simple", "deep"]):
        title = "SimpleCNN" if model == "simple" else "DeepCNN"

        paths = {
            "64x64": Path("outputs") / model / "history.json",
            "128x128": (
                Path("outputs/resolution")
                / f"{model}_128_seed42"
                / "history.json"
            ),
        }

        for size, path in paths.items():
            history = json.loads(path.read_text())
            epochs = [row["epoch"] for row in history]

            axes[i, 0].plot(
                epochs,
                [row["val_loss"] for row in history],
                label=size,
            )

            axes[i, 1].plot(
                epochs,
                [row["val_accuracy"] * 100 for row in history],
                label=size,
            )

        axes[i, 0].set_title(f"{title} Validation Loss")
        axes[i, 0].set_ylabel("Loss")

        axes[i, 1].set_title(f"{title} Validation Accuracy")
        axes[i, 1].set_ylabel("Accuracy (%)")

        for ax in axes[i]:
            ax.set_xlabel("Epoch")
            ax.legend(title="Resolution")
            ax.grid(alpha=0.3)

    output_dir = Path("outputs/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.suptitle("Resolution Comparison — Seed 42")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(
        output_dir / "resolution_comparison.png",
        dpi=300,
    )
    plt.close(fig)

    print("Saved outputs/figures/resolution_comparison.png")


if __name__ == "__main__":
    main()