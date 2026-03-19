import json

from task_2.ner.inference import extract_animal, load_model_and_tokenizer
from task_2.utils.paths import NER_TEST_PATH


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_expected_animal(example):
    for token, label in zip(example["tokens"], example["labels"]):
        if label == "B-ANIMAL":
            return token.lower()
    return None


def evaluate(test_data, tokenizer, model):
    correct = 0
    total = len(test_data)
    errors = []

    for example in test_data:
        text = example["text"]
        expected = extract_expected_animal(example)
        predicted = extract_animal(text, tokenizer, model)

        if predicted == expected:
            correct += 1
        else:
            errors.append(
                {
                    "text": text,
                    "expected": expected,
                    "predicted": predicted,
                }
            )

    accuracy = correct / total if total > 0 else 0.0

    print(f"Total examples: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Wrong predictions: {total - correct}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nSome errors:")
    for err in errors[:10]:
        print("-" * 50)
        print(f"Text: {err['text']}")
        print(f"Expected: {err['expected']}")
        print(f"Predicted: {err['predicted']}")


if __name__ == "__main__":
    tokenizer, model = load_model_and_tokenizer()
    test_data = load_json(NER_TEST_PATH)
    evaluate(test_data, tokenizer, model)