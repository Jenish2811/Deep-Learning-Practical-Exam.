# Applied Deep Learning & Computer Vision Practical

An end-to-end practical covering five core areas of applied machine learning, implemented in a single reproducible Jupyter notebook: **ANN**, **classical computer vision (OpenCV)**, **CNN**, **RNN/GRU time-series forecasting**, and **Transformer inference (Hugging Face)**.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-HF-FFD21E?logo=huggingface&logoColor=black)

---

## Table of Contents

- [Overview](#overview)
- [Results at a Glance](#results-at-a-glance)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Modules in Detail](#modules-in-detail)
  - [1. ANN: Wine Classification](#1-ann--wine-classification)
  - [2. OpenCV: Preprocessing & Face Detection](#2-opencv--preprocessing--face-detection)
  - [3. CNN: MNIST Digit Classification](#3-cnn--mnist-digit-classification)
  - [4. RNN: Temperature Forecasting](#4-rnn--temperature-forecasting)
  - [5. Transformers: QA, Fill-Mask & Generation](#5-transformers--qa-fill-mask--text-generation)
- [Using the Saved Models](#using-the-saved-models)
- [Known Issues & Limitations](#known-issues--limitations)
- [Tech Stack](#tech-stack)

---

## Overview

| Module | Task | Dataset | Framework |
|---|---|---|---|
| ANN | Multi-class classification | Wine Recognition (178 samples, 13 features) | TensorFlow / Keras |
| OpenCV | Preprocessing & face detection | 5 images (4 scikit-image + 1 fallback) | OpenCV, scikit-image |
| CNN | Image classification | MNIST subset (20,000 train / 4,000 test) | TensorFlow / Keras |
| RNN (GRU) | Time-series regression | Melbourne daily minimum temperature (3,650 days) | TensorFlow / Keras |
| Transformers | QA, fill-mask, text generation | 5 India-themed paragraphs, 10 questions, 3 prompts | Hugging Face + PyTorch |

## Results at a Glance

| Module | Metric | Result |
|---|---|---|
| ANN (Wine) | Test accuracy | **97.22%** (35/36 correct) |
| OpenCV | Faces detected (Haar cascade, `minNeighbors=5`) | **1** face (astronaut image) |
| CNN (MNIST) | Validation accuracy (best epochs) | **~97.9%** (CNN) vs ~96.6% (dense ANN baseline) |
| RNN (GRU) | RMSE / MAE | **2.31 °C / 1.83 °C** vs naive baseline 2.49 °C / 1.95 °C |
| Transformer QA | Manually checked accuracy | **9 / 10** correct |

> The GRU beats the naive "tomorrow equals today" baseline, and the CNN reaches higher accuracy than the dense baseline with roughly half the parameters (56,714 vs 109,386).

## Project Structure

```
.
├── PracticalExam.ipynb              # Main notebook (all five modules)
├── requirements.txt                 # Python dependencies
├── README.md
├── models/
│   ├── ann_wine_model.h5            # Trained wine classifier
│   ├── cnn_mnist_model.h5           # Trained MNIST CNN
│   └── rnn_temperature_model.h5     # Trained GRU forecaster
├── data/
│   └── haarcascade_frontalface_default.xml
├── outputs/
│   └── results_summary.csv          # Per-module summary table
└── assets/
    ├── Image.jpg                    # Sample input images
    ├── Photo.jpg                    # Wine class distribution
    ├── summary_grid.png             # OpenCV processing grid
    └── face_detection_row.png       # Face detection results
```

## Getting Started

### Prerequisites

- Python 3.9 or newer
- ~2 GB free disk space (Hugging Face model downloads)
- Internet access on first run (the temperature dataset and transformer weights are downloaded)

### Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-name>

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 📸 Preview
![Image](Image.png)
![Preview](Preview.png)
![Photo](Photo.pngs)

### Run the notebook

```bash
jupyter notebook PracticalExam.ipynb
```

Run the cells top to bottom. Random seeds are fixed (`42`) for the ANN to keep results consistent between runs.

> **Optional:** place your own photo at `my_image.jpg` in the project root. If it is missing, the notebook falls back to scikit-image's Hubble Deep Field image.

## Modules in Detail

### 1. ANN: Wine Classification

Classifies wines into three cultivars from 13 chemical features.

- **Preprocessing:** 80/20 stratified split, `StandardScaler` fitted on the training set only (no data leakage), one-hot encoded labels
- **Architecture:** `Dense(16, ReLU) → Dense(8, ReLU) → Dense(3, Softmax)`, 387 parameters
- **Training:** Adam, categorical cross-entropy, 60 epochs, batch size 8, 20% validation split
- **Result:** 97.22% test accuracy, with macro F1 of 0.97

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 12 |
| 1 | 0.93 | 1.00 | 0.97 | 14 |
| 2 | 1.00 | 0.90 | 0.95 | 10 |

<p align="center">
  <img src="assets/Photo.jpg" alt="Wine class distribution" width="380">
</p>

### 2. OpenCV: Preprocessing & Face Detection

Applies a classical computer-vision pipeline to five images: resize (256×256), BGR→HSV conversion, colour thresholding with `cv2.inRange`, morphological opening (erode then dilate), Sobel edge detection, and Haar cascade face detection.

<p align="center">
  <img src="assets/Image.jpg" alt="Input images" width="800">
</p>

<p align="center">
  <img src="assets/summary_grid.png" alt="Original, HSV, colour mask, morphology and Sobel edges for each image" width="700">
</p>

Face detection uses `haarcascade_frontalface_default.xml` with `scaleFactor=1.1` and `minNeighbors=5`. Only the astronaut portrait contains a detectable face; the other four images correctly return zero detections.

<p align="center">
  <img src="assets/face_detection_row.png" alt="Face detection results" width="800">
</p>

### 3. CNN: MNIST Digit Classification

Compares a convolutional network against a dense baseline on a 20,000-image MNIST training subset.

| Model | Architecture | Parameters |
|---|---|---|
| **CNN** | `Conv(16) → MaxPool → Conv(32) → MaxPool → Flatten → Dense(64) → Softmax(10)` | 56,714 |
| Dense baseline | `Flatten → Dense(128) → Dense(64) → Softmax(10)` | 109,386 |

- **Training:** Adam, batch size 64, up to 8 epochs, 10% validation split; the CNN uses `EarlyStopping` (patience 2, restores best weights)
- **Result:** the CNN reaches ~97.9% validation accuracy versus ~96.6% for the dense baseline, using about half the parameters
- **Extras:** first-layer feature-map visualisation (16 filters)

### 4. RNN: Temperature Forecasting

Forecasts next-day minimum temperature in Melbourne (1981–1990) from the previous 30 days.

- **Preprocessing:** chronological 80/20 split (no shuffling), `MinMaxScaler` fitted on training data only, sliding windows of 30 days
- **Model:** `GRU(32) → Dense(1)`, 3,393 parameters, MSE loss, 15 epochs
- **Evaluation:** compared with a naive persistence baseline

| Model | RMSE (°C) | MAE (°C) |
|---|---|---|
| **GRU** | **2.307** | **1.826** |
| Naive baseline | 2.486 | 1.951 |

### 5. Transformers: QA, Fill-Mask & Text Generation

Three Hugging Face pipelines running on Apple Silicon (MPS) or CPU:

| Pipeline | Model | Task |
|---|---|---|
| `question-answering` | `distilbert-base-cased-distilled-squad` | Extractive QA over 5 paragraphs about India |
| `fill-mask` | `distilbert-base-uncased` | Factual completion, top-3 predictions |
| `text-generation` | `distilgpt2` | Sampling with temperature comparison (0.5 vs 1.5) |

- **QA:** 9 of 10 correct. The one miss is a deliberately **unanswerable** question, where the model returned a low-confidence (0.17) wrong answer, a useful illustration that extractive QA models always produce a span.
- **Fill-mask:** shows the model's factual limits (e.g. predicting "pune" for the capital of India), as it is a small, uncased model.
- **Temperature:** at 0.5 output is coherent but repetitive; at 1.5 it is more diverse but often incoherent.

## Using the Saved Models

```python
import numpy as np
from tensorflow.keras.models import load_model

ann = load_model("models/ann_wine_model.h5")
cnn = load_model("models/cnn_mnist_model.h5")
gru = load_model("models/rnn_temperature_model.h5")

# Example: predict a digit (input: 28x28 grayscale scaled to [0, 1])
digit = np.random.rand(1, 28, 28, 1).astype("float32")
print(np.argmax(cnn.predict(digit), axis=1))
```

> The ANN expects inputs standardised with the **same scaler fitted on the training data**. The scaler is not saved alongside the model; see the notebook to reproduce it. The `.h5` format is legacy; for new work, re-save with `model.save("model.keras")`.

## Known Issues & Limitations

Documented here for transparency, as these are worth fixing before relying on the numbers:

1. **CNN evaluated on the wrong dataset.** The `X_test` variable is overwritten by Fashion-MNIST in the cell that follows training, so the later classification report and confusion matrix score the MNIST-trained CNN on Fashion-MNIST (~5% accuracy). Re-evaluate on the MNIST test split (before the overwrite) for a valid test accuracy.
2. **Hard-coded summary values.** The final summary cell sets results by hand, and some do not match the notebook's own outputs: faces detected (`3` vs `1` observed), GRU RMSE (`2.35` vs `2.307`), QA correct (`8/10` vs `9/10`), and CNN accuracy (`98.10%`, which is not printed anywhere in the notebook). `outputs/results_summary.csv` inherits these values. Derive the summary directly from computed variables to keep it consistent.
3. **Small ANN test set.** With 36 test samples, one error shifts accuracy by ~2.8 points; consider cross-validation.
4. **Own image not included.** `my_image.jpg` was not found, so the fifth image is the scikit-image Hubble Deep Field.
5. **Network dependence.** The temperature CSV is fetched from GitHub at runtime and the Hugging Face models are downloaded on first use.

## Tech Stack

TensorFlow / Keras · PyTorch · Hugging Face Transformers · OpenCV · scikit-image · scikit-learn · pandas · NumPy · Matplotlib · Seaborn

---

*Prepared as a hands-on practical demonstrating the full workflow of data preparation, modelling, evaluation and interpretation across multiple ML domains.*
