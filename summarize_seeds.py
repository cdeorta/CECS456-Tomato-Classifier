import json
from pathlib import Path
from statistics import mean, stdev


def main():
    for model in ["simple", "deep"]:
        accuracies = []
        losses = []

        print(f"\n{model.upper()} CNN")

        for seed in [42, 43, 44]:
            if seed == 42:
                folder = Path("outputs") / model
            else:
                folder = (
                    Path("outputs/seeds") / f"{model}_{seed}"
                )

            history = json.loads(
                (folder / "history.json").read_text()
            )

            best = min(history, key=lambda row: row["val_loss"])

            accuracies.append(best["val_accuracy"] * 100)
            losses.append(best["val_loss"])

            print(
                f"Seed {seed} | "
                f"Epoch {best['epoch']} | "
                f"Val accuracy {accuracies[-1]:.2f}% | "
                f"Val loss {losses[-1]:.4f}"
            )

        print(
            f"Mean validation accuracy: "
            f"{mean(accuracies):.2f}%"
        )
        print(
            f"Accuracy standard deviation: "
            f"{stdev(accuracies):.2f} percentage points"
        )
        print(
            f"Mean validation loss: {mean(losses):.4f}"
        )


if __name__ == "__main__":
    main()