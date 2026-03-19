from sklearn.metrics import accuracy_score, classification_report

from task_1.data.mnist_data import load_mnist
from task_1.models.mnist_classifier import MnistClassifier
from task_1.utils.seed import set_seed


def run_demo(algorithm: str) -> None:
    print(f"\nRunning algorithm: {algorithm}")

    x_train, x_test, y_train, y_test = load_mnist()
    classifier = MnistClassifier(algorithm=algorithm)

    classifier.train(x_train, y_train)
    predictions = classifier.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions))



if __name__ == "__main__":
    set_seed(42)

    for algo in ["rf", "nn", "cnn"]:
        run_demo(algo)