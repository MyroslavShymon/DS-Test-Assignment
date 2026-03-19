import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from task_1.interfaces.mnist_classifier_interface import MnistClassifierInterface
from task_1.utils.validation import validate_mnist_labels, validate_mnist_images


class SimpleCnnNet(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


class CNNMnistClassifier(MnistClassifierInterface):
    """
    Convolutional neural network classifier for MNIST.
    """

    def __init__(
        self,
        epochs: int = 5,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        device: str | None = None,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = SimpleCnnNet().to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        validate_mnist_images(x_train)
        validate_mnist_labels(y_train)

        x_train_tensor = torch.tensor(x_train[:, None, :, :], dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)

        dataset = TensorDataset(x_train_tensor, y_train_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for _ in range(self.epochs):
            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = self.loss_fn(logits, batch_y)
                loss.backward()
                self.optimizer.step()

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        validate_mnist_images(x_test)

        x_test_tensor = torch.tensor(x_test[:, None, :, :], dtype=torch.float32).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(x_test_tensor)
            predictions = torch.argmax(logits, dim=1)

        return predictions.cpu().numpy().astype(np.int64)