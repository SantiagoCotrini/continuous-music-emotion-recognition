# 🎵 Continuous Music Emotion Recognition (MER) using ResNet34 & BiLSTM

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📌 Project Overview

This repository contains a comprehensive, state-of-the-art machine learning pipeline for **Continuous Music Emotion Recognition (MER)**. Moving beyond subjective categorical labels (e.g., "happy", "sad"), this project maps audio signals directly onto **Russell's Circumplex Model of Affect**, predicting continuous coordinates for **Valence** (positivity) and **Arousal** (energy).

The project demonstrates a clear progression from traditional statistical baselines to advanced deep learning architectures, culminating in a highly robust **ResNet34-BiLSTM hybrid network** that achieves strong Pearson correlations (>0.72) validated through rigorous 5-Fold Cross-Validation.

---

## 🧠 Model Architectures

### 1. The Baseline: Random Forest Regressor

- **Input:** 20 Mel-frequency cepstral coefficients (MFCCs).
- **Preprocessing:** Temporal dimension collapsed via statistical aggregations (mean and standard deviation), resulting in a 40-dimensional static feature vector.
- **Model:** Two separate 100-estimator Random Forest models.

### 2. State-of-the-Art: Titan CRNN (ResNet34 + BiLSTM)

- **Input:** 2D Log-Mel Spectrograms (128 Mel bands, 8000 Hz max frequency).
- **Data Augmentation:** `SpecAugment` (Frequency and Time masking) to prevent overfitting and improve generalization.
- **Spatial Extractor:** A modified **ResNet34** core processes the spectrograms to extract deep hierarchical acoustic textures without vanishing gradients.
- **Temporal Modeler:** A **Bidirectional LSTM** (128 hidden units) reads the sequence in both directions to capture the structural evolution and musical tension.
- **Validation:** 5-Fold Cross-Validation with dynamic learning rate scheduling (`ReduceLROnPlateau`).

---

## 📊 Results & Performance

### 5-Fold Cross Validation Results (Titan CRNN)

_Evaluated across the entire DEAM dataset (2,000 tracks) to guarantee absolute generalization._

| Emotion Dimension        |   Mean R² Score    | Mean Pearson Correlation | Mean Spearman Correlation |
| :----------------------- | :----------------: | :----------------------: | :-----------------------: |
| **Valence (Positivity)** | **0.4791 ± 0.026** |    **0.7026 ± 0.013**    |      0.7065 ± 0.013       |
| **Arousal (Energy)**     | **0.5122 ± 0.074** |    **0.7218 ± 0.048**    |      0.7246 ± 0.042       |

_(Note: The static test-set evaluation of the best performing fold achieved an exceptional peak `R²` of **0.5584** and Pearson of **0.7509** for Valence)._

---

## 💽 Dataset (DEAM)

This project utilizes the **MediaEval Database for Emotional Analysis in Music (DEAM)**. Due to licensing and size constraints, the raw audio files (`.mp3`) and original annotations (`.csv`) are not included in this repository.

To fully reproduce this project, please download the dataset from its official source and place it in the corresponding directories:

1. Download the dataset from the [official DEAM repository](https://cvml.unige.ch/databases/DEAM/).
2. Place the extracted audio files in `data/raw/DEAM_audio/MEMD_audio/`.
3. Place the annotations in `data/raw/DEAM_Annotations/`.

**Dataset Reference:**
> Aljanaki, A., Yang, Y. H., & Soleymani, M. (2017). *Developing a benchmark for emotional analysis of music*. PLoS one, 12(3), e0173392.

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone [https://github.com/SantiagoCotrini/continuous-music-emotion-recognition](https://github.com/SantiagoCotrini/continuous-music-emotion-recognition.git)
cd music-emotion-recognition
2. Set up the environment
It is highly recommended to use a virtual environment and a CUDA-enabled GPU.

Bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
3. Pipeline Execution
Run the scripts in the following order to reproduce the research:

Extract Spectrograms: Convert raw audio .mp3 into .npy tensors.

Bash
python src/extract_spectrograms.py
Train Baseline (Optional): Train the Random Forest model.

Bash
python src/baseline_model.py
Train Deep Learning Model: Execute the 5-Fold CV for the ResNet34-BiLSTM.

Bash
python src/cross_validation_titan.py
📂 Repository Structure
Plaintext
music-emotion-recognition/
│
├── data/
│   ├── raw/                 # DEAM dataset audio and annotations
│   └── processed/           # Extracted MFCCs and Log-Mel Spectrograms (.npy)
│
├── models/
│   ├── baseline/            # Saved Random Forest weights (.pkl)
│   └── cv_weights/          # Saved ResNet34-BiLSTM weights per fold (.pth)
│
├── results/
│   └── figures/             # Output plots (Real vs Predicted, Feature Importance)
│
├── src/
│   ├── extract_spectrograms.py   # Data preprocessing pipeline
│   ├── baseline_model.py         # RF implementation
│   ├── visualize_results.py      # Plot generation for papers
│   ├── deep_model_titan.py       # ResNet34-BiLSTM architecture
│   └── cross_validation_titan.py # 5-Fold CV training loop
│
├── README.md
└── requirements.txt
👨‍💻 Author
Santiago Jimenez Cotrini

Systems Engineering Student | Universidad Autónoma de Manizales, Colombia.

Contact: santiago.jimenezc@autonoma.edu.co

Developed as a comprehensive research project aiming to advance automated musical analysis systems and algorithmic recommendation engines.
```
