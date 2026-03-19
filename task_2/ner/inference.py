from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from task_2.utils.paths import NER_MODEL_DIR


BASE_MODEL_NAME = "distilbert-base-uncased"


def load_model_and_tokenizer(checkpoint_path: Path | None = None):
    model_path = checkpoint_path or (NER_MODEL_DIR / "checkpoint-141")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        clean_up_tokenization_spaces=False
    )
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()

    return tokenizer, model


def predict_labels(text: str, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = torch.argmax(outputs.logits, dim=-1)

    input_ids = inputs["input_ids"][0]
    predicted_ids = predictions[0]

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    labels = [model.config.id2label[int(label_id)] for label_id in predicted_ids]

    return tokens, labels


def extract_animal(text: str, tokenizer, model) -> str | None:
    tokens, labels = predict_labels(text, tokenizer, model)

    animal_tokens = []

    for token, label in zip(tokens, labels):
        if label == "B-ANIMAL":
            animal_tokens.append(token)

    if not animal_tokens:
        return None

    animal = "".join(token.replace("##", "") for token in animal_tokens)
    return animal.lower()


if __name__ == "__main__":
    tokenizer, model = load_model_and_tokenizer()

    test_texts = [
        "Although the image is a bit blurry, I would still say that the animal shown here is probably an elephant.",
        "At first glance I thought it might be a dog, but now it really looks more like a squirrel to me.",
        "Even though the picture quality is poor, it seems that a butterfly is visible near the center of the image.",
        "I am not completely sure, but if I had to guess, I would say this photo most likely contains a spider.",
        "The object is not very clear, yet it still feels as if the picture is showing a horse.",
        "Although the picture is quite blurry, I still cannot confidently determine what is shown in the image.",
    ]

    for text in test_texts:
        animal = extract_animal(text, tokenizer, model)
        print(f"Text: {text}")
        print(f"Predicted animal: {animal}")
        print("-" * 50)