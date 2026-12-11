"""Shared preprocessing and DataLoader construction."""
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from .dataset import load_datasets

def get_transform():
    # Same normalization is applied to both models.
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

def make_loaders(batch_size=128, seed=42, num_workers=0):
    train_set, val_set, test_set = load_datasets(get_transform(), seed=seed)
    generator = torch.Generator().manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader
