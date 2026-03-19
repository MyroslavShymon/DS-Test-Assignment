# Task 1: MNIST Classification via Unified OOP Interface

This project implements an image classification system for the MNIST dataset. The main goal is to demonstrate how different machine learning models can be used through a single, consistent interface.

## Architecture

To keep the code clear and easy to maintain, I used an interface-driven design:
- **MnistClassifierInterface**: An abstract base class that defines the contract (`train` and `predict`) for all models.

- **Model Implementations**: Three distinct classes (`RandomForestMnistClassifier`, `FeedForwardNNMnistClassifier`, and `CNNMnistClassifier`) that handle the specific logic for their respective algorithms.

- **MnistClassifier (The Wrapper)**: A wrapper class that acts as a single entry point. It hides the implementation details and allows switching between algorithms (`'rf'`, `'nn'`, `'cnn'`) without changing the external usage.

## Project Structure

```text
task_1/
├── interfaces/      # Contract definitions (MnistClassifierInterface)
├── models/          # Model implementations and the MnistClassifier wrapper
├── data/            # Data loading utilities (MNIST via OpenML)
├── utils/           # Helper functions (seeding, logging)
├── notebooks/       # Task 1 Demo: detailed analysis and edge cases
└── demo_task_1.py   # Main entry point for a quick CLI execution
```

## Quick Start
### 1. Installation

Ensure you have Python 3.10+ installed. Install the necessary dependencies:

```bash
pip install -r task_1/requirements.txt
```

### 2. Usage Example

The unified API allows switching between models with zero changes to the training pipeline

```python
from task_1.models.mnist_classifier import MnistClassifier

# Initialize with your chosen algorithm: 'rf', 'nn', or 'cnn'
clf = MnistClassifier(algorithm='cnn')

# The interface remains identical regardless of the model
clf.train(x_train, y_train)
predictions = clf.predict(x_test)
```
### 3. Running the Demo

To see the models in action, compare their performance, and view evaluation metrics, run the demo script:

```bash
python -m task_1.demo_task_1
```

## Implementation Details
- **Consistency**: All models expect input as NumPy arrays of shape `(n_samples, 28, 28)`. Internal reshaping (flattening for RF/NN or adding a channel dimension for CNN) is handled automatically inside each class.
- **Edge Case Handling**: The implementation includes validation for invalid algorithm names and supports predictions for both single images and batches.
- **Extensibility**: Adding a new model (e.g., SVM or XGBoost) is as simple as creating a new class that inherits from `MnistClassifierInterface`.

For additional examples, visualizations, and edge-case scenarios, please refer to `notebooks/task_1_demo.ipynb`.