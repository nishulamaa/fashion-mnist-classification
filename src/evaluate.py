"""Evaluate saved checkpoints on the official test set. Run after model development."""
import argparse
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from .preprocess import make_loaders
from .dataset import CLASS_NAMES
from .model_baseline import BaselineCNN
from .model_modified import ModifiedCNN

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(name):
    cls = BaselineCNN if name == "baseline" else ModifiedCNN
    model = cls().to(DEVICE)
    path = ROOT / "models" / f"{name}_model.pth"
    if not path.exists(): raise FileNotFoundError(f"Train {name} first: missing {path}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "modified", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    # The test loader is the official held-out test set, never used in training.
    _, _, test_loader = make_loaders(args.batch_size)
    names = ["baseline", "modified"] if args.model == "both" else [args.model]
    fig, axes = plt.subplots(1, len(names), figsize=(7 * len(names), 6))
    if len(names) == 1: axes = [axes]
    for name, ax in zip(names, axes):
        model = load_model(name); model.eval()
        y_true, y_pred, all_images = [], [], []
        with torch.no_grad():
            for x, y in test_loader:
                logits = model(x.to(DEVICE))
                y_pred.extend(logits.argmax(1).cpu().numpy())
                y_true.extend(y.numpy())
                all_images.extend(x.cpu())
        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
        (ROOT / "results" / f"{name}_classification_report.txt").write_text(report)
        cm = confusion_matrix(y_true, y_pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name.capitalize()} confusion matrix")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(range(10)); ax.set_yticklabels(range(10))
        for i in range(10):
            for j in range(10):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6)
        # Save a set of misclassified examples for qualitative analysis.
        wrong = [i for i, (a, b) in enumerate(zip(y_true, y_pred)) if a != b][:25]
        fig2, axs = plt.subplots(5, 5, figsize=(9, 9))
        for ax2, idx in zip(axs.flat, wrong):
            ax2.imshow(all_images[idx].squeeze(), cmap="gray")
            ax2.set_title(f"T:{CLASS_NAMES[y_true[idx]]}\nP:{CLASS_NAMES[y_pred[idx]]}", fontsize=7)
            ax2.axis("off")
        for ax2 in list(axs.flat)[len(wrong):]: ax2.axis("off")
        fig2.tight_layout()
        fig2.savefig(ROOT / "results" / f"{name}_misclassified_examples.png", dpi=160)
        plt.close(fig2)
        print(f"\n{name.upper()} official test classification report:\n{report}")
<<<<<<< HEAD
        totals = cm.sum(axis=1)
        class_acc = np.divide(cm.diagonal(), totals, out=np.zeros(10, dtype=float), where=totals != 0)
        print("Per-category test accuracy (lowest first):")
        for category, score in sorted(zip(CLASS_NAMES, class_acc), key=lambda item: item[1]):
            print(f"  {category}: {score:.4f}")
        pairs = [(int(cm[i, j]), CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(10) for j in range(10) if i != j]
        top_pairs = sorted(pairs, reverse=True)[:10]
        print("Most confused actual -> predicted pairs:")
        for count, actual, predicted in top_pairs:
            print(f"  {actual} -> {predicted}: {count}")
        import csv
        with (ROOT / "results" / f"{name}_most_confused_pairs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["actual_category", "predicted_category", "count"])
            writer.writerows([[actual, predicted, count] for count, actual, predicted in top_pairs])
=======
        pairs = [(cm[i, j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(10) for j in range(10) if i != j]
        print("Most confused actual -> predicted pairs:")
        for count, actual, predicted in sorted(pairs, reverse=True)[:5]:
            print(f"  {actual} -> {predicted}: {count}")
>>>>>>> 0531e8a38af595cb4b44dcd89a0f6ca0999d07e4
    fig.tight_layout(); fig.savefig(ROOT / "results" / "confusion_matrices.png", dpi=160); plt.close(fig)

if __name__ == "__main__": main()
