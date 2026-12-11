"""Predict a Fashion-MNIST-like grayscale image (28x28)."""
import argparse
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from .model_baseline import BaselineCNN
from .model_modified import ModifiedCNN
from .dataset import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--model", choices=["baseline", "modified"], default="baseline")
    args = p.parse_args()
    cls = BaselineCNN if args.model == "baseline" else ModifiedCNN
    model = cls()
    ckpt = torch.load(ROOT / "models" / f"{args.model}_model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    transform = transforms.Compose([
        transforms.Grayscale(), transforms.Resize((28, 28)), transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    image = Image.open(args.image).convert("L")
    x = transform(image).unsqueeze(0)
    with torch.no_grad(): probs = torch.softmax(model(x), dim=1)[0]
    values, indices = probs.topk(3)
    for value, idx in zip(values, indices):
        print(f"{CLASS_NAMES[idx]}: {value.item():.4f}")
if __name__ == "__main__": main()
