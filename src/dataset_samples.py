"""Save one representative image from each Fashion-MNIST category."""
from pathlib import Path
import matplotlib.pyplot as plt
from torchvision import datasets
from .dataset import DATA_DIR, CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    targets = dataset.targets.tolist()
    for class_id, ax in enumerate(axes.flat):
        index = targets.index(class_id)
        image, label = dataset[index]
        ax.imshow(image, cmap="gray")
        ax.set_title(CLASS_NAMES[label])
        ax.axis("off")
    fig.tight_layout()
    output = ROOT / "results" / "dataset_samples.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
