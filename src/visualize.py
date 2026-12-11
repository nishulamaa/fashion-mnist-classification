"""Visualize first-layer filters and intermediate feature maps."""
import argparse
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from .model_baseline import BaselineCNN
from .model_modified import ModifiedCNN
from .preprocess import make_loaders

ROOT = Path(__file__).resolve().parents[1]
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "modified", "both"], default="both")
    args = p.parse_args()
    names = ["baseline", "modified"] if args.model == "both" else [args.model]
    _, _, test_loader = make_loaders()
    images, _ = next(iter(test_loader))
    sample = images[:1]
    for name in names:
        cls = BaselineCNN if name == "baseline" else ModifiedCNN
        model = cls()
        ckpt = torch.load(ROOT / "models" / f"{name}_model.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"]); model.eval()
        # First convolution filters
        weights = model.features[0][0].weight.detach().cpu()
        filt = weights[:, 0:1, :, :]
        grid = make_grid(filt, nrow=8, normalize=True, scale_each=True)
        plt.figure(figsize=(9, 5)); plt.imshow(grid.permute(1,2,0).squeeze(), cmap="gray")
        plt.title(f"{name}: first-layer learned filters"); plt.axis("off"); plt.tight_layout()
        plt.savefig(ROOT / "results" / f"{name}_learned_filters.png", dpi=160); plt.close()
        # Capture output after each convolutional block.
        activations = []
        hooks = []
        for layer in model.features:
            hooks.append(layer.register_forward_hook(lambda m, inp, out: activations.append(out.detach().cpu())))
        with torch.no_grad(): model(sample)
        for hook in hooks: hook.remove()
        for layer_idx, activation in enumerate(activations, start=1):
            fmap = activation[0, :min(16, activation.shape[1])].unsqueeze(1)
            grid = make_grid(fmap, nrow=4, normalize=True, scale_each=True, padding=2)
            plt.figure(figsize=(8, 8)); plt.imshow(grid.permute(1,2,0).squeeze(), cmap="viridis")
            plt.title(f"{name}: feature maps after block {layer_idx}"); plt.axis("off"); plt.tight_layout()
            plt.savefig(ROOT / "results" / f"{name}_feature_maps_block_{layer_idx}.png", dpi=160); plt.close()
if __name__ == "__main__": main()
