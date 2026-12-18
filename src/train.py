
"""Train baseline, modified, or both CNNs using identical data and settings."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd

from .preprocess import make_loaders
from .model_baseline import BaselineCNN
from .model_modified import ModifiedCNN


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy(model, loader, device):
    """Calculate model accuracy."""
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            predictions = model(x).argmax(1)

            correct += (predictions == y).sum().item()
            total += y.size(0)

    return correct / total


def train_one(
    name,
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    lr
):
    """Train one CNN and save its best validation checkpoint."""

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_val_accuracy = -1.0
    best_state = None

    for epoch in range(epochs):

        # -------------------------
        # Training
        # -------------------------

        model.train()

        running_loss = 0.0
        seen = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            seen += y.size(0)

        train_loss = running_loss / seen

        # -------------------------
        # Validation loss
        # -------------------------

        model.eval()

        val_loss_sum = 0.0
        val_seen = 0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device)
                y = y.to(device)

                logits = model(x)

                loss = criterion(logits, y)

                val_loss_sum += loss.item() * y.size(0)
                val_seen += y.size(0)
    
        if val_seen == 0:
            raise ValueError("Validation dataset is empty")
        val_loss = val_loss_sum / val_seen

        # -------------------------
        # Accuracy
        # -------------------------

        train_acc = accuracy(
            model,
            train_loader,
            device
        )

        val_acc = accuracy(
            model,
            val_loader,
            device
        )

        # -------------------------
        # Save history
        # -------------------------

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(
            f"{name} | Epoch {epoch + 1}/{epochs} "
            f"| train loss {train_loss:.4f} "
            f"| val loss {val_loss:.4f} "
            f"| train acc {train_acc:.4f} "
            f"| val acc {val_acc:.4f}"
        )

        # -------------------------
        # Save best model state
        # -------------------------

        if val_acc > best_val_accuracy:

            best_val_accuracy = val_acc

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    # -------------------------
    # Restore best checkpoint
    # -------------------------

    if best_state is not None:
        model.load_state_dict(best_state)

    checkpoint = {
        "model_name": name,
        "model_state_dict": model.state_dict(),
        "history": history,
        "epochs": epochs,
        "learning_rate": lr,
        "best_validation_accuracy": best_val_accuracy
    }

    torch.save(
        checkpoint,
        MODELS / f"{name}_model.pth"
    )

    # Save training history
    with open(
        RESULTS / f"{name}_history.json",
        "w"
    ) as f:

        json.dump(history, f, indent=2)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(
        f"\n{name} best validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )

    print(
        f"{name} parameters: {total_parameters:,}\n"
    )

    return history, total_parameters


def plot_training_curves(histories):
    """Plot loss and accuracy for the trained models."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4)
    )

    for name, history in histories.items():

        axes[0].plot(
            history["train_loss"],
            label=f"{name} train"
        )

        axes[0].plot(
            history["val_loss"],
            linestyle="--",
            label=f"{name} val"
        )

        axes[1].plot(
            history["train_accuracy"],
            label=f"{name} train"
        )

        axes[1].plot(
            history["val_accuracy"],
            linestyle="--",
            label=f"{name} val"
        )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "training_curves.png",
        dpi=160
    )

    plt.close(fig)

    print("Training curves saved.")


def main():

    parser = argparse.ArgumentParser(
        description="Fashion-MNIST CNN Training"
    )

    parser.add_argument(
        "--model",
        choices=["baseline", "modified", "both"],
        default="both"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be positive")

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    if args.lr <= 0:
        parser.error("--lr must be positive")

    # -------------------------
    # Reproducibility
    # -------------------------

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # -------------------------
    # Create shared data loaders
    # -------------------------

    train_loader, val_loader, _ = make_loaders(
        args.batch_size,
        args.seed
    )

    # -------------------------
    # Model selection
    # -------------------------

    models = {
        "baseline": BaselineCNN,
        "modified": ModifiedCNN
    }

    if args.model == "both":
        names = ["baseline", "modified"]
    else:
        names = [args.model]

    histories = {}
    rows = []

    # -------------------------
    # Train selected models
    # -------------------------

    for name in names:

        print("\n" + "=" * 50)
        print(f"Training {name.upper()} CNN")
        print("=" * 50)

        # Reset seed for fair comparison
        set_seed(args.seed)

        model = models[name]().to(device)

        history, params = train_one(
            name,
            model,
            train_loader,
            val_loader,
            device,
            args.epochs,
            args.lr
        )

        histories[name] = history

        rows.append({
            "model": name,
            "parameters": params,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "best_validation_accuracy": max(
                history["val_accuracy"]
            )
        })

    # -------------------------
    # Save experiment comparison
    # -------------------------

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS / "experiments.csv",
        index=False
    )

    print("\nExperiment comparison:")
    print(df.to_string(index=False))

    # -------------------------
    # Save training curves
    # -------------------------

    plot_training_curves(histories)

    print("\nTraining completed successfully!")
    print("Models saved in:", MODELS)
    print("Results saved in:", RESULTS)


if __name__ == "__main__":
    main()
