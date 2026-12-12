# Dataset information

**Dataset:** Fashion-MNIST (Zalando article images), distributed through `torchvision.datasets.FashionMNIST`.

- 60,000 official training images (28 × 28 grayscale).
- 10,000 official test images (28 × 28 grayscale).
- 10 clothing categories, integer labels 0–9.
- Pixel values are converted to tensors and normalized using mean 0.5 and standard deviation 0.5.

The code makes a deterministic 90%/10% train-validation split from the 60,000 official training images. The official 10,000-image test set remains separate and is used only for final evaluation.
