import numpy as np
from sklearn.ensemble import RandomForestClassifier

from task_1.interfaces.mnist_classifier_interface import MnistClassifierInterface
from task_1.utils.validation import validate_mnist_images, validate_mnist_labels


class RandomForestMnistClassifier(MnistClassifierInterface):
    """
    Random Forest classifier for MNIST.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        random_state: int = 42,
    ) -> None:
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        validate_mnist_images(x_train)
        validate_mnist_labels(y_train)

        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        self.model.fit(x_train_flat, y_train)

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        validate_mnist_images(x_test)

        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        predictions = self.model.predict(x_test_flat)
        return predictions.astype(np.int64)