# Speech Emotion Recognition (SER) with Dynamic Acoustic Features and Regularized 2D-CNN

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange.svg)](https://tensorflow.org/)
[![Librosa](https://img.shields.io/badge/Librosa-1.0-green.svg)](https://librosa.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning and Audio Signal Processing system that classifies human speech into **8 distinct emotional categories** using the **RAVDESS** dataset. 

Built with **3-channel dynamic acoustic features (MFCC + Delta + Delta-Delta)**, **training-only data augmentation**, and a **regularized 2D Convolutional Neural Network (CNN)** with **Global Average Pooling (GAP)**.

---

## 📊 Key Results (Truthful Measured Performance)

| Metric | Initial Baseline (V1) | Final Model (V7) | Improvement |
| :--- | :---: | :---: | :---: |
| **Model Parameters** | 5,442,458 | **110,952** | **-97.96% (Overfitting Eliminated)** |
| **Random Stratified Test Accuracy** | 47.57% | **75.35%** | **+27.78%** |
| **Macro F1-Score** | 0.4768 | **0.7475** | **+0.2707** |
| **Weighted F1-Score** | 0.4727 | **0.7521** | **+0.2794** |
| **Best Validation Accuracy** | 59.31% | **77.49%** | **+18.18%** |
| **Speaker-Independent Test Accuracy** | 61.00% | **85.67%** | **+24.67%** |

---

## 🎯 Emotion Classes

The model classifies speech into 8 emotional categories:
1. **Angry** (F1: 0.9333)
2. **Calm** (F1: 0.6377)
3. **Disgust** (F1: 0.8108)
4. **Fearful** (F1: 0.7556)
5. **Happy** (F1: 0.8000)
6. **Neutral** (F1: 0.6829)
7. **Sad** (F1: 0.5833)
8. **Surprised** (F1: 0.7765)

---

## 🏗️ Project Architecture & Data Flow

```mermaid
flowchart TD
    A["Raw Audio (.wav)"] --> B["Librosa Audio Loading (Mono, 48kHz)"]
    B --> C["Acoustic Feature Extraction"]
    C --> C1["Channel 1: 40 MFCCs"]
    C --> C2["Channel 2: Delta MFCCs (Velocity)"]
    C --> C3["Channel 3: Delta-Delta MFCCs (Acceleration)"]
    C1 & C2 & C3 --> D["Stacked Tensor: (40, 300, 3)"]
    D --> E["Data Partitioning (Stratified & Speaker-Independent)"]
    E --> F["Training-Only Data Augmentation (Noise, Pitch Shift, Time Stretch)"]
    F --> G["3-Stage Regularized 2D-CNN + GAP (110k params)"]
    G --> H["Model Evaluation & Metric Tracking (Accuracy, Macro F1, CM)"]
    G --> I["Inference CLI & Live Microphone Predictor"]
```

---

## 📁 Repository Structure

```
Speech-Emotion-Recognition/
├── data/                             # Extracted feature caches (features_mfcc_deltas.npz)
├── dataset/                          # RAVDESS speech dataset (Actor_01 to Actor_24)
├── docs/                             # Project documentation & reports
│   ├── PROJECT_REPORT.md             # In-depth technical & internship report
│   └── RESUME_PROJECT_SUMMARY.md     # Resume-ready bullet points & metrics
├── models/                           # Versioned model checkpoints
│   ├── V1_baseline/best_cnn.keras    # Original baseline checkpoint
│   ├── V2_class_weighted/            # Unweighted vs weighted comparison
│   ├── V3_improved_cnn/              # Architecture experiments
│   ├── V4_mfcc_delta/                # 3-channel dynamic features checkpoint
│   ├── V5_augmentation/              # Augmented training checkpoint
│   ├── V6_tuning/                    # Fine-tuned checkpoint
│   ├── V7_final/final_model.keras    # Final production champion model
│   └── best_cnn.keras                # Preserved original root baseline
├── results/                          # Evaluation outputs, reports, and plots
│   ├── data_validation/              # Dataset quality & integrity audit
│   ├── V1_baseline/                  # Baseline confusion matrix & metrics
│   ├── V5_augmentation/              # V5 curves & metrics
│   ├── V7_final/                     # Final evaluation report, JSON, & CM plot
│   ├── experiment_results.csv        # Master experiment tracking log
│   ├── final_results.json            # Final metrics summary
│   ├── predictions.csv               # Automated batch per-sample predictions
│   └── confusion_matrix_analysis.txt # Error diagnostic report
├── src/                              # Source code modules
│   ├── config.py                     # Central project configuration
│   ├── validate_data.py              # Dataset validation & integrity checker
│   ├── create_dataset.py             # Metadata parser & CSV generator
│   ├── features.py                   # Multi-channel MFCC extraction & augmentation
│   ├── data_split.py                 # Stratified & speaker-independent splitting
│   ├── train.py                      # Unified training & experiment runner
│   ├── evaluate.py                   # Standardized model evaluation suite
│   ├── analyze_confusion.py          # Confusion matrix error diagnostics
│   ├── predict.py                    # Standalone single-file inference
│   ├── test_predictions.py           # Automated batch evaluation
│   └── record_and_predict.py         # Live microphone recording & prediction
├── dataset.csv                       # Parsed dataset metadata (1,440 entries)
├── requirements.txt                  # Verified Python dependencies
├── .gitignore                        # Git exclusion configuration
└── README.md                         # Project documentation
```

---

## 🔬 Controlled Experiment Progression

All experiments are logged in `results/experiment_results.csv`:

| Version | Experiment Name | Features | Architecture | Augment | Class Weights | Test Acc | Macro F1 | Weighted F1 | Best Val Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1** | Baseline CNN (Random Split) | 1-ch MFCC | Baseline (Flatten) | None | Balanced | 47.57% | 0.4768 | 0.4727 | 59.31% |
| **V1_spk**| Baseline CNN (Speaker-Indep) | 1-ch MFCC | Baseline (Flatten) | None | Balanced | 61.00% | 0.6110 | 0.6089 | 59.31% |
| **V2** | Unweighted Baseline Comparison | 1-ch MFCC | Baseline (Flatten) | None | None | 69.44% | 0.6457 | 0.6698 | 67.97% |
| **V3** | 4-Stage Deep Regularized CNN | 1-ch MFCC | 4-Block Deep | None | Balanced | 18.40% | 0.0970 | 0.1032 | 19.48% |
| **V4** | MFCC + Delta + Delta-Delta | 3-ch Dynamic | Improved (GAP) | None | Balanced | 63.19% | 0.6027 | 0.6148 | 63.20% |
| **V5 (Final)**| **Augmented 3-Channel CNN** | **3-ch Dynamic** | **Improved (GAP)** | **Enabled** | **Balanced** | **75.35%** | **0.7475** | **0.7521** | **77.49%** |
| **V5_spk**| **Augmented 3-ch (Speaker-Indep)**| **3-ch Dynamic** | **Improved (GAP)** | **Enabled** | **Balanced** | **85.67%** | **0.8584** | **0.8580** | **77.49%** |
| **V6** | Hyperparameter Fine-Tuning | 3-ch Dynamic | Improved (GAP) | Enabled | Balanced | 67.01% | 0.6401 | 0.6505 | 66.23% |

---

## 🚀 Quickstart & Reproduction Guide

### 1. Installation
Clone the repository and set up a virtual environment:
```bash
git clone https://github.com/muhammad-ishaque-tareen/CodeAlpha_Speech-Emotion-Recognition.git
cd CodeAlpha_Speech-Emotion-Recognition

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Validate Dataset Quality
```bash
python src/validate_data.py
```

### 3. Extract 3-Channel Dynamic Features
```bash
python src/features.py --type mfcc_deltas
```

### 4. Train Final Model
```bash
python src/train.py --version V7_final --name "Final Model" --features mfcc_deltas --arch improved --augment --dropout 0.3 --dense 128
```

### 5. Evaluate Final Model
```bash
python src/evaluate.py --model models/V7_final/final_model.keras --version V7_final --features mfcc_deltas
```

### 6. Run Diagnostic Error Analysis
```bash
python src/analyze_confusion.py
```

### 7. Run Single-File Audio Prediction
```bash
python src/predict.py dataset/Audio_Speech_Actors_01-24/Actor_01/03-01-05-01-01-01-01.wav
```
**Example Output:**
```
==========================================
EMOTION PREDICTION RESULT
==========================================
File:               dataset/Audio_Speech_Actors_01-24/Actor_01/03-01-05-01-01-01-01.wav
Predicted Emotion:  ANGRY
Confidence:         94.04%

------------------------------------------
Class Probabilities:
------------------------------------------
  angry      :  94.04%  [============================  ]
  happy      :   5.54%  [=                             ]
  surprised  :   0.29%  [                              ]
  fearful    :   0.07%  [                              ]
  disgust    :   0.05%  [                              ]
  sad        :   0.00%  [                              ]
  neutral    :   0.00%  [                              ]
  calm       :   0.00%  [                              ]
==========================================
```

### 8. Automated Test-Set Verification
```bash
python src/test_predictions.py
```

### 9. Live Microphone Prediction (Optional)
```bash
python src/record_and_predict.py --duration 3.5
```

---

## 🔍 Confusion Matrix & Error Analysis

Automated error diagnosis identified two primary psychoacoustic confusion patterns:
1. **Low-Arousal Valence Overlap (`Calm` $\leftrightarrow$ `Sad` $\leftrightarrow$ `Neutral`):** Shared acoustic characteristics (low energy variance, restricted fundamental frequency range).
2. **High-Arousal Pitch Confusion (`Happy` $\leftrightarrow$ `Surprised` $\leftrightarrow$ `Fearful`):** High pitch inflections and rapid onset transients without lexical context.
3. **High-Intensity Distinguishability (`Angry`):** Achieved **93.33% F1-score**, driven by distinct spectral harmonic distortion and sharp attack envelopes.

---

## ⚙️ Technologies Used

- **Deep Learning:** TensorFlow 2.21, Keras 3.15
- **Audio Processing:** Librosa 1.0, SoundFile 0.14
- **Machine Learning:** Scikit-learn 1.9, NumPy 2.5, Pandas 3.0
- **Visualization:** Matplotlib 3.11, Seaborn 0.13

---

## 📄 License & Attribution
This project is developed as part of an AI/ML internship focusing on Speech Emotion Recognition and Audio Signal Processing. Dataset provided by the [RAVDESS project](https://zenodo.org/record/1188976).
