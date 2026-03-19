from typing import Tuple

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_mnist(
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MNIST dataset from OpenML.

    Returns:
        x_train, x_test, y_train, y_test
        where images have shape (n_samples, 28, 28)
        and pixel values are normalized to [0, 1].
    """
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)

    x = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(np.int64)

    x = x.reshape(-1, 28, 28)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return x_train, x_test, y_train, y_test