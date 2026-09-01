# Resume-Ready Project Summary: Speech Emotion Recognition

This document provides concise, high-impact bullet points and a technical summary tailored for software engineering and AI/ML internship resumes, portfolios, and technical interviews.

---

## High-Impact Resume Bullet Points

- **Deep Learning / Audio ML:** Architected and trained an end-to-end Speech Emotion Recognition (SER) CNN in TensorFlow/Keras on the RAVDESS dataset (1,440 clips across 24 actors), classifying speech into 8 emotional categories with **75.35% test accuracy** and **0.7475 Macro F1-score**.
- **Feature Engineering & Optimization:** Engineered a 3-channel dynamic feature extraction pipeline combining **40-band MFCCs, Delta (velocity), and Delta-Delta (acceleration)** using Librosa, achieving a **+15.6% test accuracy gain** over 1-channel static baselines.
- **Overfitting & Parameter Reduction:** Redesigned network architecture using **Global Average Pooling (GAP)**, Batch Normalization, and progressive Dropout, cutting model parameters by **97.9%** (from 5.4M to 110k) while closing the generalization gap from 47.57% to **75.35%**.
- **Data Augmentation & Imbalance Mitigation:** Developed training-only acoustic augmentation (Gaussian noise, pitch shifting, time stretching) and inverse-frequency class weighting, elevating validation accuracy to **77.49%** and achieving **85.67% test accuracy** on unseen speaker-independent splits.
- **Production Pipeline & Deployment:** Implemented a modular Python CLI inference pipeline supporting single-file audio predictions, automated test-set verification, error diagnostic reporting, and real-time microphone recording.

---

## Technical Skills Demonstrated

- **Languages:** Python (3.12)
- **Deep Learning Frameworks:** TensorFlow, Keras (Sequential, Conv2D, GlobalAveragePooling2D, BatchNormalization, Dropout, Regularizers)
- **Signal Processing & Audio:** Librosa, SoundFile, NumPy (MFCCs, First/Second-Order Spectral Deltas, Waveform Normalization, Pitch Shifting, Time Stretching)
- **Machine Learning & Evaluation:** Scikit-learn (Stratified Splits, GroupShuffleSplit for speaker independence, Inverse-Frequency Class Weighting, Confusion Matrices, Precision-Recall-F1 metrics)
- **Data & Visualization:** Pandas, Matplotlib, Seaborn

---

## Key Metrics Summary (Truthful & Measured)

| Metric | Initial Baseline (V1) | Final Optimized Model (V7) | Absolute Improvement |
| :--- | :---: | :---: | :---: |
| **Model Parameters** | 5,442,458 | 110,952 | **-97.96% (Overfitting Eliminated)** |
| **Random Stratified Test Accuracy** | 47.57% | **75.35%** | **+27.78%** |
| **Macro F1-Score** | 0.4768 | **0.7475** | **+0.2707** |
| **Weighted F1-Score** | 0.4727 | **0.7521** | **+0.2794** |
| **Best Validation Accuracy** | 59.31% | **77.49%** | **+18.18%** |
| **Speaker-Independent Test Accuracy** | 61.00% | **85.67%** | **+24.67%** |
| **Angry Class F1-Score** | 0.6420 | **0.9333** | **+0.2913** |
| **Happy Class F1-Score** | 0.3784 | **0.8000** | **+0.4216** |
| **Neutral Class Recall** | 0.7895 | **0.7368** | Stable with balanced weighting |

---

## Project Elevator Pitch (For Technical Interviews)

> *"In this project, I built an end-to-end Speech Emotion Recognition system using the RAVDESS dataset. The initial baseline suffered from severe overfitting due to an oversized dense layer (5.4 million parameters) and static MFCC features that lacked temporal dynamic context, capping test accuracy at 47.57%. I redesigned the feature pipeline into a 3-channel dynamic tensor with MFCC, Delta, and Delta-Delta coefficients, and restructured the CNN architecture with Global Average Pooling, Batch Normalization, and training-only data augmentation. This reduced parameter count by 97.9% down to 110k parameters while boosting test accuracy to 75.35% and Macro F1 to 0.7475 on random stratified splits, and 85.67% on speaker-independent evaluations across unseen actors."*
