import importlib.util
import random
import shutil
import zipfile
from pathlib import Path

from task_2.utils.paths import ANIMALS_INTERMEDIATE_DIR, ANIMALS_RAW_DIR, ANIMALS_PROCESSED_DIR

DEFAULT_TRANSLATE = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel",
}


def unzip_archive(extract_to: Path):
    zip_path = ANIMALS_RAW_DIR / "animals10.zip"

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)

    print("Archive extracted successfully.")


def load_mapping_from_py(file_path: Path, variable_name: str = "translate"):
    spec = importlib.util.spec_from_file_location("translate_module", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, variable_name)


def rename_dataset(raw_classes_dir: Path, translate_file: Path):
    intermediate_root = ANIMALS_INTERMEDIATE_DIR / "all_classes"

    if intermediate_root.exists():
        shutil.rmtree(intermediate_root)
    intermediate_root.mkdir(parents=True, exist_ok=True)

    translate_mapping = load_mapping_from_py(translate_file)

    valid_suffixes = {".jpg", ".jpeg", ".png"}

    for raw_folder in raw_classes_dir.iterdir():
        if not raw_folder.is_dir():
            continue

        raw_name = raw_folder.name
        eng_name = translate_mapping.get(raw_name) or DEFAULT_TRANSLATE.get(raw_name)

        if eng_name is None:
            print(f"Skipping unknown class: {raw_name}")
            continue

        target_folder = intermediate_root / eng_name
        target_folder.mkdir(parents=True, exist_ok=True)

        for image_path in raw_folder.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in valid_suffixes:
                shutil.copy2(image_path, target_folder / image_path.name)

    print("Class folders mapped and copied.")


def split_dataset():
    random.seed(42)

    raw_folder = ANIMALS_INTERMEDIATE_DIR / "all_classes"
    processed_root = ANIMALS_PROCESSED_DIR

    if processed_root.exists():
        shutil.rmtree(processed_root)
    processed_root.mkdir(parents=True, exist_ok=True)

    train_dir = processed_root / "train"
    test_dir = processed_root / "test"
    val_dir = processed_root / "val"

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    valid_suffixes = {".jpg", ".jpeg", ".png"}

    for class_dir in raw_folder.iterdir():
        if not class_dir.is_dir():
            continue

        image_paths = [
            p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_suffixes
        ]

        random.shuffle(image_paths)

        n = len(image_paths)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)

        train_images = image_paths[:train_end]
        val_images = image_paths[train_end:val_end]
        test_images = image_paths[val_end:]

        train_class_dir = train_dir / class_dir.name
        val_class_dir = val_dir / class_dir.name
        test_class_dir = test_dir / class_dir.name

        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)
        test_class_dir.mkdir(parents=True, exist_ok=True)

        for image_path in train_images:
            shutil.copy2(image_path, train_class_dir / image_path.name)

        for image_path in val_images:
            shutil.copy2(image_path, val_class_dir / image_path.name)

        for image_path in test_images:
            shutil.copy2(image_path, test_class_dir / image_path.name)

    print("Dataset prepared successfully.")


def main():
    ANIMALS_RAW_DIR.mkdir(parents=True, exist_ok=True)

    unzip_archive(ANIMALS_RAW_DIR)

    raw_classes_dir = next(
        (p for p in ANIMALS_RAW_DIR.iterdir() if p.is_dir() and p.name == "raw-img"),
        None,
    )

    translate_file = next(
        (p for p in ANIMALS_RAW_DIR.iterdir() if p.is_file() and p.stem == "translate"),
        None,
    )

    if raw_classes_dir is None:
        raise FileNotFoundError("Could not find raw-img directory")

    if translate_file is None:
        raise FileNotFoundError("Could not find translate.py file")

    rename_dataset(raw_classes_dir, translate_file)
    split_dataset()


if __name__ == "__main__":
    main()