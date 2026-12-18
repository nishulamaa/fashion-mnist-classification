"""A small CNN forward pass built entirely from manual NumPy operations."""
import numpy as np
from .operations import conv2d, relu, max_pool2d, flatten, dense, softmax


class ManualNumpyCNN:
    """Conv(1->4)-ReLU-MaxPool-FC(784->10)-Softmax manual forward network.

    The parameter arrays are initialized deterministically for a forward-pass
    demonstration. This Level 5 implementation does not claim to train weights;
    implementing backward propagation manually would be Level 6.
    """
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.conv_weights = rng.normal(0, 0.08, size=(4, 1, 3, 3)).astype(np.float32)
        self.conv_bias = np.zeros(4, dtype=np.float32)
        self.fc_weights = rng.normal(0, 0.01, size=(4 * 14 * 14, 10)).astype(np.float32)
        self.fc_bias = np.zeros(10, dtype=np.float32)

    def forward(self, images, return_intermediates=False):
        """Compute logits and class probabilities for NCHW 28x28 images."""
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 4 or images.shape[1:] != (1, 28, 28):
            raise ValueError("Expected input shape (N, 1, 28, 28)")
        conv = conv2d(images, self.conv_weights, self.conv_bias, padding=1)
        activated = relu(conv)
        pooled = max_pool2d(activated, kernel_size=2, stride=2)
        flattened = flatten(pooled)
        logits = dense(flattened, self.fc_weights, self.fc_bias)
        probabilities = softmax(logits)
        if return_intermediates:
            return {
                "convolution": conv,
                "relu": activated,
                "max_pool": pooled,
                "flatten": flattened,
                "logits": logits,
                "probabilities": probabilities,
            }
        return probabilities
