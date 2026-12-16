import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_utils import (
    collect_records,
    split_records,
    LeafDataset,
    get_transform,
)
from models import SimpleCNN, DeepCNN


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["simple", "deep"], required=True
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, choices=[64, 128], default=64)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive.")

    torch.manual_seed(args.seed)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Device:", device, flush=True)

    root = Path("data/plantvillage")
    leaf_map = json.loads((root / "leaf-map.json").read_text())
    records = split_records(collect_records(root, leaf_map))

    train_dataset = LeafDataset(
        root, records, "train", get_transform(True, image_size=args.image_size)
    )
    val_dataset = LeafDataset(
        root, records, "val", get_transform(False, image_size=args.image_size)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )

    if args.model == "simple":
        model = SimpleCNN(num_classes=3)
    else:
        model = DeepCNN(num_classes=3)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )

        elapsed = time.perf_counter() - start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": elapsed,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(),
                args.output_dir / "best.pth"
            )

        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2)
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train loss {train_loss:.4f} | "
            f"Train acc {train_acc:.2%} | "
            f"Val loss {val_loss:.4f} | "
            f"Val acc {val_acc:.2%} | "
            f"{elapsed:.1f}s",
            flush=True
        )


if __name__ == "__main__":
    main()