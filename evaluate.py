import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from data_utils import (
    CLASSES,
    collect_records,
    split_records,
    LeafDataset,
    get_transform,
)
from models import SimpleCNN, DeepCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["simple", "deep"], required=True
    )
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    root = Path("data/plantvillage")
    leaf_map = json.loads(
        (root / "leaf-map.json").read_text()
    )

    records = split_records(collect_records(root, leaf_map))

    test_dataset = LeafDataset(
        root, records, "test", get_transform(False)
    )
    test_loader = DataLoader(
        test_dataset, batch_size=32, shuffle=False
    )

    output_dir = Path("outputs") / args.model

    model = SimpleCNN() if args.model == "simple" else DeepCNN()
    model.load_state_dict(
        torch.load(
            output_dir / "best.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model = model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            predictions = outputs.argmax(dim=1).cpu()

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)
    macro_f1 = f1_score(
        all_labels, all_predictions,
        labels=[0, 1, 2], average="macro", zero_division=0
    )
    matrix = confusion_matrix(
        all_labels, all_predictions, labels=[0, 1, 2]
    )
    report = classification_report(
        all_labels, all_predictions,
        labels=[0, 1, 2], target_names=CLASSES,
        output_dict=True, zero_division=0
    )

    results = {
        "model": args.model,
        "test_images": len(all_labels),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "class_names": list(CLASSES),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }

    (output_dir / "test_results.json").write_text(
        json.dumps(results, indent=2)
    )

    print("Model:", args.model)
    print("Test images:", len(all_labels))
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("Confusion matrix:")
    print(matrix)


if __name__ == "__main__":
    main()