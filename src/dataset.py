"""Dataset loading. The official test set remains separate from train/validation."""
from pathlib import Path
from torch.utils.data import random_split
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

def load_datasets(transform, val_fraction=0.10, seed=42):
    full_train = datasets.FashionMNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    official_test = datasets.FashionMNIST(
        root=str(DATA_DIR), train=False, download=True, transform=transform
    )
    val_size = int(len(full_train) * val_fraction)
    train_size = len(full_train) - val_size
    generator = __import__("torch").Generator().manual_seed(seed)
    train_set, val_set = random_split(
        full_train, [train_size, val_size], generator=generator
    )
    return train_set, val_set, official_test
