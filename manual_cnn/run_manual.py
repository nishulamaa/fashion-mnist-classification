"""Run a Part A NumPy-only CNN forward-pass demonstration.

Examples:
  python -m manual_cnn.run_manual --sample-index 0
  python -m manual_cnn.run_manual --random-input
"""
import argparse
import numpy as np
from .manual_cnn import ManualNumpyCNN

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_fashion_mnist_sample(index):
    try:
        from torchvision.datasets import FashionMNIST
        from pathlib import Path
        root = Path(__file__).resolve().parents[1] / "data" / "raw"
        dataset = FashionMNIST(root=str(root), train=False, download=True)
        image, label = dataset[index]
        array = np.asarray(image, dtype=np.float32) / 255.0
        # Match the project's normalization: ToTensor then Normalize(0.5, 0.5).
        array = (array - 0.5) / 0.5
        return array[None, None, :, :], int(label)
    except Exception as exc:
        raise RuntimeError(
            "Could not load Fashion-MNIST. Check the internet connection, or use --random-input for a shape/operation smoke test."
        ) from exc


def main():
    parser = argparse.ArgumentParser(description="Manual NumPy CNN forward pass (Part A, Level 5)")
    parser.add_argument("--sample-index", type=int, default=0, help="Official test-set sample index (0-9999)")
    parser.add_argument("--random-input", action="store_true", help="Use a synthetic input only to test tensor operations")
    args = parser.parse_args()
    if args.random_input:
        rng = np.random.default_rng(7)
        images = rng.uniform(-1, 1, size=(1, 1, 28, 28)).astype(np.float32)
        true_label = None
        print("Input: synthetic random image (not a dataset evaluation)")
    else:
        images, true_label = load_fashion_mnist_sample(args.sample_index)
        print(f"Official test sample index: {args.sample_index}")
        print(f"True label: {true_label} - {CLASS_NAMES[true_label]}")

    model = ManualNumpyCNN(seed=42)
    values = model.forward(images, return_intermediates=True)
    for stage in ["convolution", "relu", "max_pool", "flatten", "logits", "probabilities"]:
        print(f"{stage:>14}: shape={values[stage].shape}")
    probs = values["probabilities"][0]
    prediction = int(np.argmax(probs))
    print(f"Predicted class: {prediction} - {CLASS_NAMES[prediction]}")
    print(f"Class probabilities sum: {probs.sum():.6f}")
    print("Note: weights are deterministic demonstration parameters, not trained weights.")
    print("This demonstrates manual forward computation; manual backpropagation is optional Level 6.")


if __name__ == "__main__":
    main()
