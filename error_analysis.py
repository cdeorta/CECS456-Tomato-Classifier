import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Normalize

from data_utils import (
    collect_records,
    split_records,
    LeafDataset,
    get_transform,
)
from models import SimpleCNN, DeepCNN


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    root = Path("data/plantvillage")
    leaf_map = json.loads(
        (root / "leaf-map.json").read_text()
    )
    records = split_records(collect_records(root, leaf_map))

    transform = get_transform(False)

    dataset = LeafDataset(
        root, records, "test", transform
    )
    loader = DataLoader(
        dataset, batch_size=32, shuffle=False
    )

    class_names = [
        "Healthy", "Early blight", "Late blight"
    ]

    output_dir = Path("outputs/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, model_class in [
        ("simple", SimpleCNN),
        ("deep", DeepCNN),
    ]:
        model = model_class()
        model.load_state_dict(
            torch.load(
                Path("outputs") / name / "best.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        model = model.to(device)
        model.eval()

        examples = []
        error_count = 0

        with torch.no_grad():
            for images, labels in loader:
                outputs = model(images.to(device))
                predictions = outputs.argmax(dim=1).cpu()

                for image, true, predicted in zip(
                    images, labels, predictions
                ):
                    if true.item() != predicted.item():
                        error_count += 1

                        if len(examples) < 6:
                            examples.append((
                                image,
                                true.item(),
                                predicted.item(),
                            ))

        print(f"{name}: {error_count} misclassified")

        if not examples:
            continue

        fig, axes = plt.subplots(
            2, 3, figsize=(10, 7)
        )

        for ax in axes.flat:
            ax.axis("off")

        for ax, (image, true, predicted) in zip(
            axes.flat, examples
        ):
            # Reverse normalization for display.
            for operation in reversed(transform.transforms):
                if isinstance(operation, Normalize):
                    mean = torch.tensor(
                        operation.mean
                    ).view(-1, 1, 1)
                    std = torch.tensor(
                        operation.std
                    ).view(-1, 1, 1)
                    image = image * std + mean

            image = image.clamp(0, 1)
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.set_title(
                f"True: {class_names[true]}\n"
                f"Predicted: {class_names[predicted]}"
            )

        fig.suptitle(f"{name.capitalize()}CNN Errors")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{name}_errors.png",
            dpi=300
        )
        plt.close(fig)

    print("Error figures saved to:", output_dir)


if __name__ == "__main__":
    main()