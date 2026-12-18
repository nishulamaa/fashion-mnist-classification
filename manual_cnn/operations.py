"""Manual CNN operations implemented with NumPy only (Part A, Level 5).

No torch.nn, torchvision model, or ready-made convolution/pooling operation is used.
"""
import numpy as np


def conv2d(x, weights, bias=None, stride=1, padding=0):
    """2-D convolution for NCHW input and OIHW filters, implemented with loops.

    x: (N, C_in, H, W); weights: (C_out, C_in, K_h, K_w)
    returns: (N, C_out, H_out, W_out)
    """
    x = np.asarray(x, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    if x.ndim != 4 or weights.ndim != 4:
        raise ValueError("x and weights must both be 4-D arrays")
    n, in_ch, height, width = x.shape
    out_ch, weight_in_ch, kh, kw = weights.shape
    if in_ch != weight_in_ch:
        raise ValueError("Input channels do not match filter channels")
    if stride < 1 or padding < 0:
        raise ValueError("stride must be >= 1 and padding must be >= 0")
    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    out_h = (height + 2 * padding - kh) // stride + 1
    out_w = (width + 2 * padding - kw) // stride + 1
    output = np.zeros((n, out_ch, out_h, out_w), dtype=np.float32)
    for batch in range(n):
        for oc in range(out_ch):
            for oy in range(out_h):
                for ox in range(out_w):
                    patch = padded[batch, :, oy*stride:oy*stride+kh, ox*stride:ox*stride+kw]
                    output[batch, oc, oy, ox] = np.sum(patch * weights[oc])
    if bias is not None:
        output += np.asarray(bias, dtype=np.float32).reshape(1, -1, 1, 1)
    return output


def relu(x):
    """Element-wise rectified linear activation."""
    return np.maximum(np.asarray(x, dtype=np.float32), 0.0)


def max_pool2d(x, kernel_size=2, stride=2):
    """Non-overlapping/strided max pooling, implemented with NumPy loops."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError("x must have shape (N, C, H, W)")
    n, channels, height, width = x.shape
    out_h = (height - kernel_size) // stride + 1
    out_w = (width - kernel_size) // stride + 1
    output = np.empty((n, channels, out_h, out_w), dtype=np.float32)
    for b in range(n):
        for c in range(channels):
            for oy in range(out_h):
                for ox in range(out_w):
                    patch = x[b, c,
                              oy*stride:oy*stride+kernel_size,
                              ox*stride:ox*stride+kernel_size]
                    output[b, c, oy, ox] = np.max(patch)
    return output


def flatten(x):
    """Flatten each batch item while retaining the batch dimension."""
    x = np.asarray(x, dtype=np.float32)
    return x.reshape(x.shape[0], -1)


def dense(x, weights, bias):
    """Fully connected layer using matrix multiplication."""
    return np.asarray(x, dtype=np.float32) @ np.asarray(weights, dtype=np.float32) + np.asarray(bias, dtype=np.float32)


def softmax(logits):
    """Numerically stable softmax across the class dimension."""
    logits = np.asarray(logits, dtype=np.float32)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)
