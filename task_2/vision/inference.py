import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from task_2.utils.io import load_json
from task_2.utils.paths import VISION_MODEL_DIR


MODEL_PATH = VISION_MODEL_DIR / "best_model.pth"
CLASS_MAPPING_PATH = VISION_MODEL_DIR / "class_to_idx.json"


def load_class_mapping():
    class_to_idx = load_json(CLASS_MAPPING_PATH)

    idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}
    return class_to_idx, idx_to_class


def build_model(num_classes: int, device: torch.device):
    model = models.resnet18(weights=None)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    return model


def get_inference_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )


def predict_image_class(image_path: str, model, idx_to_class, device) -> str:
    transform = get_inference_transform()

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        predicted_idx = torch.argmax(outputs, dim=1).item()

    predicted_class = idx_to_class[predicted_idx]
    return predicted_class


def load_vision_model_params():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_to_idx, idx_to_class = load_class_mapping()
    model = build_model(num_classes=len(class_to_idx), device=device)
    return model, idx_to_class, device


if __name__ == "__main__":
    model, idx_to_class, device = load_vision_model_params()

    test_image_path = "../data/animals/raw/test/dog.png"
    predicted_class = predict_image_class(test_image_path, model, idx_to_class, device)

    print(f"Predicted class: {predicted_class}")