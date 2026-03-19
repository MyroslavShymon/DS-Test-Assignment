# Task 2: Multimodal Animal Verification Pipeline

This project implements a cross-modal verification system that validates whether a text description matches the content of an image. It combines NLP and Computer Vision in a single boolean verification pipeline.

## Architecture
The system is organized as a unified pipeline with three parts:

- **NLP Head**: a fine-tuned DistilBERT model extracts animal entities from unstructured text.
- **Vision Head**: a ResNet-18 classifier predicts the animal species in the input image.
- **Logic Layer**: a verification step compares both outputs and returns a boolean result.

## Project Structure
```text
task_2/
├── data/            # Synthetic NER data and Animals-10 dataset
├── models/          # Saved model weights (excluded from Git)
├── ner/             # NER training and inference logic (DistilBERT)
├── vision/          # Image classification logic (ResNet-18)
├── pipeline/        # Integration script (the main entry point)
├── scripts/         # Data generation and preprocessing utilities
└── notebooks/       # EDA and dataset analysis
```

## Technical Details
### 1. Named Entity Recognition (NER)
- **Model**: `distilbert-base-uncased` for token classification.
- **Why DistilBERT**: it is lightweight, fast to fine-tune, and strong enough for a focused entity extraction task.
- **Data**: the NER dataset is generated synthetically with multiple sentence templates and negative examples.
- **Classes**:
  - `O`
  - `B-ANIMAL`

The synthetic data generator is used because standard NER datasets are not designed for animal extraction in this specific setting. The generated samples include multiple sentence structures so the model does not rely on a single fixed template.

### 2. Image Classification
- **Model**: ResNet-18
- **Why ResNet-18**: it provides a strong baseline, is easy to train, and is well-suited for small and medium-scale image classification tasks.
- **Dataset**: Animals-10
- **Classes**:
  - dog
  - cat
  - horse
  - spider
  - butterfly
  - chicken
  - sheep
  - cow
  - squirrel
  - elephant

Training uses resized images, tensor conversion, and basic augmentation for the training split. Validation and test preprocessing remain deterministic to keep evaluation consistent.

### 3. Verification Pipeline
The final pipeline compares:
- the animal extracted from text,
- the animal predicted from the image.

If both values match, the pipeline returns `True`. Otherwise, it returns `False`.

The pipeline accepts two inputs:
- a text string,
- an image path.

It returns one boolean value.

## Setup and Execution
### 1. Requirements
```bash
python -m pip install -r task_2/requirements.txt
```
### 2. Data Preparation
Place the `animals10.zip` archive into:

```text
task_2/data/animals/raw/
```

Then run:

```bash
python -m task_2.scripts.generate_ner_dataset
python -m task_2.scripts.prepare_animals_dataset
```

### 3. Training
```bash
python -m task_2.ner.train
python -m task_2.ner.evaluate
python -m task_2.vision.train
```
### 4. Running the Pipeline
The pipeline script accepts a text input and an image path:

```bash
python -m task_2.pipeline.run_pipeline --text "I think there is a squirrel on that branch" --image_path "path/to/test_image.jpg"
```

Expected output:

```text
True
``` 
or
```text
False
```


## Robustness and Edge Cases
- **Entity Absence**: if the NER model does not extract any supported animal from the text, the pipeline returns `False`.
- **Class Mismatch**: if the extracted animal and the predicted image class differ, the pipeline returns `False`.
- **Phrasing Variance**: the NER dataset includes multiple sentence forms such as "There is a...", "I think it is...", and "This image contains..." to reduce dependence on fixed wording.

## Exploratory Data Analysis
Detailed analysis of the image dataset, class distribution, and prepared examples is provided in:

```text
task_2/notebooks/task_2_eda.ipynb
```

## Notes
- Paths are managed through `Path` objects to keep file handling consistent across scripts.
- The image dataset and trained model weights are excluded from Git because they can be large.
- The NER dataset is lightweight and can be regenerated with the provided script.

## Conclusion
This solution implements a multimodal verification pipeline that combines transformer-based NER, image classification, and a final comparison step. The project is separated into independent modules for training, inference, preprocessing, and pipeline execution to keep the code reusable and easier to maintain.

