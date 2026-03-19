import json
import random
import re

from task_2.utils.paths import NER_DATA_DIR

ANIMALS = [
    "dog",
    "cat",
    "horse",
    "spider",
    "butterfly",
    "chicken",
    "sheep",
    "cow",
    "squirrel",
    "elephant"
]

# Negative templates (no animal mentioned)
negative_templates = [
    "This is a beautiful image.",
    "The picture is blurry",
    "I cannot identify the object.",
    "The image quality is poor",
    "Something is shown in the photo.",
    "I do not know what is in the picture.",
    "The object is hard to recognize",
    "This photo is unclear",
    "There is something in the image.",
    "The picture does not show anything clearly.",
    "I am not sure what this is",
    "The image is too dark to understand",
    "It is difficult to say what is shown here",
    "The photo is not clear enough",
    "I cannot tell what is in the image.",

    "I do not know what this picture shows.",
    "It is hard to understand what is in the photo.",
    "The image is too blurry to identify anything.",
    "The picture is not clear",
    "I cannot recognize what is shown",
    "This image is difficult to interpret.",
    "The object in the image is unclear",
    "The content of the picture is not obvious",
    "I am unable to identify anything in this image.",
    "The photo is too dark.",
    "The image is too bright to understand.",
    "The picture is low quality.",
    "This is an unclear photo",
    "The image does not provide enough detail.",
    "I cannot clearly see what is here",

    "It is not possible to identify the object.",
    "I do not have enough information from this image",
    "The scene is hard to interpret",
    "This picture is difficult to analyze.",
    "The image is confusing",
    "It is hard to say what this is.",
    "I am uncertain about what is shown",
    "This photo does not clearly show the subject.",
    "The image is too noisy.",
    "The object cannot be recognized clearly",
    "I cannot determine what appears in the picture.",
    "The picture is too unclear for identification",
    "This image does not show the subject well",
    "The photo quality makes recognition difficult.",
    "There is not enough detail in the image.",

    "Can you tell what is in this picture?",
    "What is shown in this image?",
    "I wonder what is in the photo",
    "Do you know what this is",
    "It is difficult to guess what is shown here",
    "I cannot figure out what is in the frame.",
    "The subject of the image is unclear.",
    "This does not clearly show anything specific.",
    "The main object is hard to identify.",
    "The image is not sharp enough",
    "This picture lacks detail",
    "The photo is poorly captured",
    "The scene is not easy to recognize",
    "Nothing is clearly visible in the image.",
    "The image is hard to read visually.",

    "This picture does not help much.",
    "The photo is ambiguous",
    "It is unclear what this image contains.",
    "The contents of the image are difficult to identify.",
    "I cannot confidently say what is shown.",
    "The picture is too vague",
    "This image is not easy to understand",
    "There is no clear subject in the photo",
    "The image does not show enough information",
    "The photo is difficult to interpret visually."
]

positive_templates_with_article = [
    # Direct statements
    "There is {article} {animal} in the picture.",
    "There is {article} {animal} in the image",
    "There is {article} {animal} in the photo.",
    "The picture shows {article} {animal}.",
    "The image shows {article} {animal}",
    "The photo shows {article} {animal}.",
    "This is {article} {animal}.",
    "It is {article} {animal}",
    "That is {article} {animal}.",
    "Here is {article} {animal}",

    # More natural descriptions
    "I can see {article} {animal}.",
    "I can see {article} {animal} here.",
    "I think this is {article} {animal}",
    "I think it is {article} {animal}.",
    "Looks like {article} {animal}",
    "This looks like {article} {animal}.",
    "The animal in the image is {article} {animal}.",
    "The animal in the picture is {article} {animal}.",
    "The image contains {article} {animal}.",
    "The picture contains {article} {animal}.",

    # Uncertain statements
    "Maybe it is {article} {animal}.",
    "It might be {article} {animal}.",
    "I guess this is {article} {animal}.",
    "This could be {article} {animal}.",
    "Could this be {article} {animal}?",

    # Questions
    "Is this {article} {animal}?",
    "Is it {article} {animal}?",
    "Do you think this is {article} {animal}?",
    "Can this be {article} {animal}?",
    "Would you say this is {article} {animal}?",

    # Additional variations
    "In my opinion, this is {article} {animal}.",
    "To me, it looks like {article} {animal}.",
    "I believe the picture contains {article} {animal}.",
    "The photo probably shows {article} {animal}",
    "This image most likely shows {article} {animal}",

    # Animal closer to the beginning
    "{Article} {animal} is in the picture.",
    "{Article} {animal} is shown in the image.",
    "{Article} {animal} appears in the photo",
    "{Article} {animal} can be seen in the picture.",
    "{Article} {animal} is visible in the image.",

    # Animal in the middle of the sentence
    "In the picture, {article} {animal} is shown.",
    "In the image, {article} {animal} can be seen",
    "In the photo, there is {article} {animal}",
    "In this image, {article} {animal} is visible.",
    "In this picture, {article} {animal} appears clearly.",

    # Slightly different natural phrasing
    "I believe {article} {animal} is shown in the image.",
    "I believe there is {article} {animal} in the picture",
    "It seems that {article} {animal} is in the photo.",
    "It seems like the image shows {article} {animal}.",
    "From this picture, I can recognize {article} {animal}",

    # Shorter / more varied structures
    "This picture features {article} {animal}.",
    "This image features {article} {animal}",
    "The photo contains one {animal}.",
    "The picture includes {article} {animal}.",
    "The image includes {article} {animal}"
]


positive_templates_without_article = [
    # Direct statements
    "The picture shows {animal}",
    "The image shows {animal}.",
    "The photo shows {animal}.",
    "This is {animal}",
    "It is {animal}.",
    "That is {animal}",

    # More natural descriptions
    "I can see {animal}.",
    "I think this is {animal}.",
    "I think it is {animal}",
    "Looks like {animal}",
    "This looks like {animal}.",
    "The image contains {animal}.",
    "The picture contains {animal}",

    # Uncertain statements
    "Maybe it is {animal}",
    "It might be {animal}",
    "I guess this is {animal}.",
    "This could be {animal}.",
    "Could this be {animal}",

    # Questions
    "Is this {animal}?",
    "Is it {animal}",
    "Do you think this is {animal}?",
    "Can this be {animal}",
    "Would you say this is {animal}?",

    # Beginning / middle position variations
    "{Animal} is in the picture.",
    "{Animal} is shown in the image",
    "{Animal} appears in the photo.",
    "{Animal} can be seen in the picture",
    "{Animal} is visible in the image",
    "In the picture, {animal} is shown",
    "In the image, {animal} can be seen",
    "In this image, {animal} is visible",
    "In this picture, {animal} appears clearly.",

    # Additional natural variants
    "I believe {animal} is shown in the image",
    "It seems that {animal} is in the photo.",
    "It seems like the image shows {animal}",
    "From this picture, I can recognize {animal}",
    "This picture features {animal}.",
    "This image features {animal}",
    "The photo contains {animal}.",
    "The picture includes {animal}",
    "The image includes {animal}.",
    "This image most likely shows {animal}.",
    "The photo probably shows {animal}",
    "To me, it looks like {animal}"
]

def get_article(animal: str) -> str:
    return "an" if animal[0].lower() in "aeiou" else "a"


def capitalize_first(text: str) -> str:
    return text[0].upper() + text[1:] if text else text


def label_sentences(sentences: list[str]) -> list[dict[str, list[str]]]:
    labeled_sentences = []

    for text in sentences:
        tokens = re.findall(r"\w+|[^\w\s]", text)
        labels = ["B-ANIMAL" if token.lower() in ANIMALS else "O" for token in tokens]

        labeled_sentences.append(
            {
                "text": text,
                "tokens": tokens,
                "labels": labels,
            }
        )

    return labeled_sentences


def generate_dataset():
    sentences = []

    sentences.extend(negative_templates)

    for animal in ANIMALS:
        for template in positive_templates_with_article:
            article = get_article(animal)

            sentence = template.format(
                animal=animal,
                article=article,
                Article=capitalize_first(article),
            )
            sentences.append(sentence)

        for template in positive_templates_without_article:
            sentence = template.format(
                animal=animal,
                Animal=animal.capitalize(),
            )
            sentences.append(sentence)

    random.seed(42)
    random.shuffle(sentences)

    labeled_sentences = label_sentences(sentences)

    n = len(labeled_sentences)
    train_data = labeled_sentences[: int(0.7 * n)]
    val_data = labeled_sentences[int(0.7 * n) : int(0.85 * n)]
    test_data = labeled_sentences[int(0.85 * n) :]

    NER_DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(NER_DATA_DIR / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    with open(NER_DATA_DIR / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    with open(NER_DATA_DIR / "test.json", "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    print(f"Saved train: {len(train_data)}")
    print(f"Saved val: {len(val_data)}")
    print(f"Saved test: {len(test_data)}")


if __name__ == "__main__":
    generate_dataset()