import numpy as np

from task_1.interfaces.mnist_classifier_interface import MnistClassifierInterface
from task_1.models.cnn_classifier import CNNMnistClassifier
from task_1.models.feed_forward_nn_classifier import FeedForwardNNMnistClassifier
from task_1.models.random_forest_classifier import RandomForestMnistClassifier


class MnistClassifier(MnistClassifierInterface):
    """
    Wrapper class that hides the specific classifier implementation.

    Supported algorithms:
    - "rf"  : Random Forest
    - "nn"  : Feed-Forward Neural Network
    - "cnn" : Convolutional Neural Network
    """

    def __init__(self, algorithm: str, **kwargs) -> None:
        self.algorithm = algorithm.lower()
        self.model = self._create_model(**kwargs)

    def _create_model(self, **kwargs) -> MnistClassifierInterface:
        if self.algorithm == "rf":
            return RandomForestMnistClassifier(**kwargs)
        if self.algorithm == "nn":
            return FeedForwardNNMnistClassifier(**kwargs)
        if self.algorithm == "cnn":
            return CNNMnistClassifier(**kwargs)

        raise ValueError(
            "Unsupported algorithm. Available options are: 'rf', 'nn', 'cnn'."
        )

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.train(x_train, y_train)

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return self.model.predict(x_test)