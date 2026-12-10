# Chicken Disease Detection

A college project that uses a **Convolutional Neural Network (CNN)** with transfer learning to classify chicken fecal-excreta images as **Healthy** or **Coccidiosis**.

This repository contains the training pipeline, model configuration, saved model, and a small Flask web application for submitting an image and viewing the model prediction. It is an academic learning project rather than a production-ready veterinary diagnostic system.

## Project overview

- **Task:** Binary image classification
- **Classes:** Healthy and Coccidiosis
- **Input:** Images of chicken fecal excreta
- **Model:** VGG16 pretrained on ImageNet, with a new classification head
- **Framework:** TensorFlow / Keras
- **Web interface:** Flask with an HTML upload page
- **Pipeline tools:** YAML configuration and DVC stage definitions

The project uses one disease class (Coccidiosis) plus a healthy class. It does not identify multiple chicken diseases.

## How it works

1. **Data ingestion:** Downloads and extracts the chicken fecal-image dataset.
2. **Prepare base model:** Loads pretrained VGG16 weights and attaches a two-class softmax classification layer.
3. **Training:** Creates training and validation image generators, applies augmentation when enabled, and trains the classifier.
4. **Evaluation:** Evaluates the saved model and writes evaluation scores to `scores.json`.
5. **Prediction:** The Flask interface accepts an image, sends it to the prediction endpoint, and returns either `Healthy` or `Coccidiosis`.

## Model configuration

The main settings are stored in `params.yaml`:

| Setting | Current value | Meaning |
|---|---:|---|
| Image size | 224 × 224 × 3 | RGB input dimensions |
| Batch size | 16 | Images per training batch |
| Epochs | 1 | Training epochs configured in this version |
| Classes | 2 | Healthy and Coccidiosis |
| Weights | ImageNet | Pretrained VGG16 initialization |
| Augmentation | Enabled | Applies image transformations to training data |

The model preparation code uses VGG16 without its original top classification layer and adds a two-unit softmax output. The base model is frozen in the current configuration.

## Repository structure

```text
chicken_disease/
├── config/
│   └── config.yaml
├── research/                 # Experiment and development notebooks
├── src/cnnClassifier/
│   ├── components/            # Data, model, training, and evaluation code
│   ├── config/                # Configuration management
│   ├── entity/                # Configuration data classes
│   ├── pipeline/              # Individual pipeline stages and prediction
│   └── utils/                 # Shared helper functions
├── templates/
│   └── index.html             # Image upload page for the Flask app
├── app.py                     # Flask prediction interface
├── main.py                    # Runs the training stages
├── params.yaml                # Model and training parameters
├── dvc.yaml                   # DVC pipeline definition
├── requirements.txt            # Python dependencies
├── setup.py                    # Local package configuration
├── model.h5                    # Model file currently stored at repository root
├── scores.json                 # Evaluation metrics output
├── detector.py                 # Separate Streamlit demo; not part of chicken workflow
└── template.py                 # Project-structure helper script
```

The `research/` folder contains notebooks used during development. The `.dvc/` directory stores DVC configuration, while `.dvcignore` and `.gitignore` define files ignored by DVC and Git respectively.

## Run locally

This is an older TensorFlow project. The dependencies in `requirements.txt` include TensorFlow 2.13.0, so use a compatible Python environment (Python 3.10 is a sensible starting point).

1. Clone the repository:

```bash
git clone https://github.com/jhalakkotwani/chicken_disease.git
cd chicken_disease
```

2. Create and activate a virtual environment:

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. To run the training pipeline:

```bash
python main.py
```

5. To start the Flask application:

```bash
python app.py
```

Open `http://localhost:8080` in your browser.

The full training and web flow may require dataset/model artifacts and environment setup beyond the files committed in the repository. See the notes below before assuming a fresh clone will run end to end.

## Notes and limitations

- This is a **binary classifier** for Healthy versus Coccidiosis, not a multi-disease diagnosis tool.
- The prediction pipeline loads `artifacts/training/model.h5`. A saved `model.h5` is also present at the repository root, so the current prediction path and the committed model file are not aligned.
- The repository contains an older `detector.py` Streamlit example whose title and output labels refer to breast-cancer X-ray classification. It does not match this chicken-disease project and is not part of the documented chicken prediction flow.
- The evaluation component currently has an implementation issue in its model evaluation call; the evaluation stage should be checked before relying on `scores.json`.
- DVC configuration and data/model artifacts may need to be restored or configured for a fresh environment.
- Model predictions are for educational demonstration only. They should not be used as a substitute for veterinary assessment.

## Possible future improvements

- Fix and test the evaluation stage.
- Align the saved-model location used by prediction with the model produced by training.
- Remove or separate the unrelated Streamlit demo.
- Add a reproducible setup and data instructions.
- Report class-wise precision, recall, F1-score, and a confusion matrix.
- Extend to multiple disease classes only after adding suitable labeled data.

## Acknowledgement

Built as a college-level learning project to explore CNN image classification, transfer learning, model training pipelines, and deploying a basic prediction interface.
