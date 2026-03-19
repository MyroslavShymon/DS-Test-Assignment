from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class MnistClassifierInterface(ABC):
    """
    Abstract interface for MNIST classifiers.

    Every model must implement the same public API:
    - train
    - predict
    """

    @abstractmethod
    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train the model on the provided training data.

        Args:
            x_train: Training images of shape (n_samples, 28, 28).
            y_train: Training labels of shape (n_samples,).
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, x_test: np.ndarray) -> np.ndarray:
        """
        Predict labels for the provided input images.

        Args:
            x_test: Test images of shape (n_samples, 28, 28).

        Returns:
            Predicted labels as a NumPy array of shape (n_samples,).
        """
        raise NotImplementedError