"""Train baseline, modified, or both CNNs using identical data and settings."""
import argparse, json, random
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
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def accuracy(model, loader, device):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item(); total += y.size(0)
    return correct / total

def train_one(name, model, train_loader, val_loader, device, epochs, lr):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
<<<<<<< HEAD
    best_val_accuracy = -1.0
    best_state = None
=======
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
    for epoch in range(epochs):
        model.train(); running_loss = 0.0; seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward(); optimizer.step()
            running_loss += loss.item() * y.size(0); seen += y.size(0)
        train_loss = running_loss / seen
        model.eval(); val_loss_sum = 0.0; val_seen = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                loss = criterion(model(x), y)
                val_loss_sum += loss.item() * y.size(0); val_seen += y.size(0)
        val_loss = val_loss_sum / val_seen
        train_acc = accuracy(model, train_loader, device)
        val_acc = accuracy(model, val_loader, device)
        for key, value in [
            ("train_loss", train_loss), ("val_loss", val_loss),
            ("train_accuracy", train_acc), ("val_accuracy", val_acc)
        ]: history[key].append(value)
        print(f"{name} | Epoch {epoch+1}/{epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | train acc {train_acc:.4f} | val acc {val_acc:.4f}")
<<<<<<< HEAD
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Retain the epoch with the highest validation accuracy.
    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint = {
        "model_name": name, "model_state_dict": model.state_dict(),
        "history": history, "epochs": epochs, "learning_rate": lr,
        "best_validation_accuracy": best_val_accuracy
=======
    checkpoint = {
        "model_name": name, "model_state_dict": model.state_dict(),
        "history": history, "epochs": epochs, "learning_rate": lr
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
    }
    torch.save(checkpoint, MODELS / f"{name}_model.pth")
    with open(RESULTS / f"{name}_history.json", "w") as f: json.dump(history, f, indent=2)
    return history, sum(p.numel() for p in model.parameters())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "modified", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
<<<<<<< HEAD
    # Recreate loaders with the same seed for each model: same split and batch order.
=======
    # One shared split and loaders are created once for both models.
    train_loader, val_loader, _ = make_loaders(args.batch_size, args.seed)
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
    models = {"baseline": BaselineCNN, "modified": ModifiedCNN}
    names = ["baseline", "modified"] if args.model == "both" else [args.model]
    histories, rows = {}, []
    for name in names:
        set_seed(args.seed)
<<<<<<< HEAD
        train_loader, val_loader, _ = make_loaders(args.batch_size, args.seed)
=======
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
        model = models[name]().to(device)
        history, params = train_one(name, model, train_loader, val_loader, device, args.epochs, args.lr)
        histories[name] = history
        rows.append({"model": name, "parameters": params, "epochs": args.epochs,
                     "learning_rate": args.lr, "batch_size": args.batch_size,
                     "best_validation_accuracy": max(history["val_accuracy"])})
    pd.DataFrame(rows).to_csv(RESULTS / "experiments.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        axes[0].plot(h["train_loss"], label=f"{name} train")
        axes[0].plot(h["val_loss"], linestyle="--", label=f"{name} val")
        axes[1].plot(h["train_accuracy"], label=f"{name} train")
        axes[1].plot(h["val_accuracy"], linestyle="--", label=f"{name} val")
    axes[0].set_title("Training and validation loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].set_title("Training and validation accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS / "training_curves.png", dpi=160); plt.close(fig)

if __name__ == "__main__": main()
