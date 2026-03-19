import argparse

from task_2.ner.inference import extract_animal, load_model_and_tokenizer
from task_2.vision.inference import load_vision_model_params, predict_image_class


def run_pipeline(text: str, image_path: str) -> bool:
    ner_tokenizer, ner_model = load_model_and_tokenizer()
    vision_model, idx_to_class, device = load_vision_model_params()

    animal_from_text = extract_animal(text, ner_tokenizer, ner_model)
    animal_from_image = predict_image_class(image_path, vision_model, idx_to_class, device)

    print(f"Predicted animal from image: {animal_from_image}")
    print(f"Extracted animal from text: {animal_from_text}")

    if animal_from_text is None:
        return False

    return animal_from_text.lower() == animal_from_image.lower()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run text-image animal verification pipeline."
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input text describing the image.",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to the input image.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_pipeline(args.text, args.image_path)
    print(f"Final result: {result}")