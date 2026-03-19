import numpy as np


def validate_mnist_images(x: np.ndarray) -> None:
    if not isinstance(x, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if x.ndim != 3:
        raise ValueError("Input must have 3 dimensions: (n_samples, 28, 28).")

    if x.shape[1:] != (28, 28):
        raise ValueError("Each image must have shape (28, 28).")


def validate_mnist_labels(y: np.ndarray) -> None:
    if not isinstance(y, np.ndarray):
        raise TypeError("Labels must be a NumPy array.")

    if y.ndim != 1:
        raise ValueError("Labels must have shape (n_samples,).")