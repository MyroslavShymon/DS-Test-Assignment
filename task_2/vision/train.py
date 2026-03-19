import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from task_2.utils.paths import ANIMALS_TRAIN_DIR, ANIMALS_VAL_DIR, ANIMALS_TEST_DIR, VISION_CLASS_MAPPING_PATH, \
    VISION_MODEL_DIR, VISION_MODEL_PATH

BATCH_SIZE = 32
NUM_EPOCHS = 2
LEARNING_RATE = 1e-4


def get_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )

    return train_transform, val_transform


def get_datasets_and_loaders():
    train_transform, val_transform = get_transforms()

    train_dataset = ImageFolder(ANIMALS_TRAIN_DIR, transform=train_transform)
    val_dataset = ImageFolder(ANIMALS_VAL_DIR, transform=val_transform)
    test_dataset = ImageFolder(ANIMALS_TEST_DIR, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


def save_class_mapping(train_dataset):
    class_to_idx = train_dataset.class_to_idx
    with open(VISION_CLASS_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)


def build_model(num_classes, device):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    model = model.to(device)
    return model


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, num_epochs):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]"):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device, desc="Val"):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc=desc):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def main():
    VISION_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = (
        get_datasets_and_loaders()
    )

    print("Class to idx:", train_dataset.class_to_idx)
    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")

    save_class_mapping(train_dataset)

    num_classes = len(train_dataset.class_to_idx)
    model = build_model(num_classes=num_classes, device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            num_epochs=NUM_EPOCHS,
        )

        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} [Val]",
        )

        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
        print(f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), VISION_MODEL_PATH)
            print("Best model saved.")

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")

    model.load_state_dict(torch.load(VISION_MODEL_PATH, map_location=device))
    model.to(device)

    test_loss, test_acc = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        desc="Final [Test]",
    )

    print("\nFinal test results:")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()