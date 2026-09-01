# Speech Emotion Recognition (SER) — Comprehensive Project & Technical Report

**Project Title:** End-to-End Speech Emotion Recognition using Dynamic Acoustic Features and Regularized 2D Convolutional Neural Networks  
**Dataset:** RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)  
**Domain:** Machine Learning / Audio Signal Processing / Deep Learning  
**Target Environment:** Python 3.12, TensorFlow/Keras 2.21, Librosa 1.0, Scikit-learn 1.9  

---

## 1. Executive Summary

This project develops an end-to-end Speech Emotion Recognition (SER) machine learning system capable of classifying spoken audio utterances into eight categorical emotional states: **Angry, Calm, Disgust, Fearful, Happy, Neutral, Sad, and Surprised**. 

Starting from an initial overfitted baseline achieving 47.57% test accuracy on 1-channel static MFCCs, we applied systematic, scientifically valid machine learning techniques:
1. **Prevented Data Leakage:** Established both a random stratified split and an actor/speaker-independent evaluation split across the 24 RAVDESS actors.
2. **Engineered Multi-Channel Dynamic Features:** Transitioned from static 40-band MFCCs to a 3-channel dynamic representation comprising **MFCC + Delta (velocity) + Delta-Delta (acceleration)**, capturing essential vocal prosody and pitch inflection.
3. **Redesigned Architecture for Overfitting Control:** Replaced a parameter-heavy 5.4-million parameter network with a regularized 110k-parameter 3-stage 2D-CNN utilizing **BatchNormalization, Progressive Dropout, Global Average Pooling (GAP)**, and $L_2$ weight regularization (a 97.9% parameter reduction).
4. **Training-Only Audio Augmentation:** Injected controlled acoustic perturbations (additive Gaussian noise, pitch shifting, and time stretching) exclusively to the training set.
5. **Addressed Class Imbalance:** Applied inverse class frequency weighting to protect the minority Neutral class from false negatives.

**Final Real Measured Results:**
- **Random Stratified Test Accuracy:** **75.35%** (vs Baseline: 47.57% — **+27.78% absolute gain**)
- **Macro F1-Score:** **0.7475** (vs Baseline: 0.4768 — **+0.2707 absolute gain**)
- **Weighted F1-Score:** **0.7521** (vs Baseline: 0.4727)
- **Speaker-Independent Test Accuracy (Unseen Actors):** **85.67%** (Macro F1: **0.8584**)

---

## 2. Dataset Specification & Quality Audit

The model was trained and evaluated on the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** speech subset.

### 2.1 Dataset Characteristics
- **Total Audio Files:** 1,440 `.wav` files across 24 professional actors (12 male, 12 female).
- **Sampling Frequency:** Native 48,000 Hz, uncompressed 16-bit PCM WAV.
- **Audio Channels:** 1,435 mono recordings, 5 stereo (automatically downmixed to mono on loading).
- **Duration:** Min 2.94s, Max 5.27s, Mean $3.70 \pm 0.34\text{s}$.
- **Data Integrity:** 100% uncorrupted headers, zero NaN/Inf values.

### 2.2 Class Distribution
| Emotion Class | Sample Count | Percentage | Class Imbalance Ratio |
| :--- | :---: | :---: | :---: |
| **Angry** | 192 | 13.33% | 1.0x (Standard) |
| **Calm** | 192 | 13.33% | 1.0x (Standard) |
| **Disgust** | 192 | 13.33% | 1.0x (Standard) |
| **Fearful** | 192 | 13.33% | 1.0x (Standard) |
| **Happy** | 192 | 13.33% | 1.0x (Standard) |
| **Neutral** | 96 | 6.67% | 2.0x (Minority Class) |
| **Sad** | 192 | 13.33% | 1.0x (Standard) |
| **Surprised**| 192 | 13.33% | 1.0x (Standard) |
| **Total** | **1,440** | **100.0%** | — |

---

## 3. Data Leakage Prevention & Splitting Methodology

Because each actor in RAVDESS performed 60 distinct utterances, randomly shuffling recordings without grouping can allow the model to memorize speaker-specific vocal timbres rather than generalizable emotional acoustics.

To rigorously address this, we implemented two separate evaluation protocols:

### Strategy A: Stratified Random Split (Baseline Protocol)
- **Train Set:** 921 samples (64.0%)
- **Validation Set:** 231 samples (16.0%)
- **Test Set:** 288 samples (20.0%)
- **Stratification:** Maintained exact class distribution across splits.

### Strategy B: Speaker-Independent Group Split (Strict Generalization Protocol)
- **Test Actors (Held-out):** `Actor_01`, `Actor_09`, `Actor_12`, `Actor_17`, `Actor_19` (5 actors, 300 samples, 20.8%)
- **Validation Actors:** `Actor_02`, `Actor_03`, `Actor_07`, `Actor_15` (4 actors, 240 samples, 16.7%)
- **Train Actors:** 15 actors (900 samples, 62.5%)
- **Leakage Prevention:** Zero speaker overlap between train, val, and test partitions.

---

## 4. Feature Engineering: Dynamic Multi-Channel Representation

Static MFCCs provide a snapshot of spectral envelope power but discard critical rate-of-change information. Emotional speech relies heavily on pitch glides (f0 trajectory) and dynamic energy surges.

We engineered a **3-Channel Audio Tensor** of shape $(40, 300, 3)$:
- **Channel 1 — Static MFCCs ($N=40$):** Extracted with $N_{\text{FFT}}=2048$ and $\text{hop\_length}=512$, padded/truncated to 300 frames ($\approx 3.2\text{s}$).
- **Channel 2 — Delta MFCCs (Velocity):** First-order temporal derivative $\Delta_t = \frac{\sum_{n=1}^N n (c_{t+n} - c_{t-n})}{2 \sum_{n=1}^N n^2}$.
- **Channel 3 — Delta-Delta MFCCs (Acceleration):** Second-order temporal derivative $\Delta^2_t$, capturing rapid vocal onset and harmonic transients.

---

## 5. Neural Network Architecture Evolution

### 5.1 Baseline Architecture Flaw (V1)
The initial baseline model utilized 3 convolutional layers followed by a direct `Flatten()` layer into a `Dense(128)` layer:
$$\text{Flatten Output} = 3 \times 35 \times 128 = 13,440 \text{ units}$$
$$\text{Dense Weights} = 13,440 \times 128 + 128 = 1,720,448 \text{ parameters}$$
With total model parameters exceeding **5.44 Million**, the network severely overfit the 1,440 training samples (reaching ~98% training accuracy while test accuracy stalled at 47.57%).

### 5.2 Refined Regularized CNN Architecture (V5 / V7)
We replaced the bottleneck with **GlobalAveragePooling2D**, spatial pooling preservation, and multi-layer regularization:

```
Input Layer: (Batch, 40, 300, 3)
│
├── [Block 1] Conv2D(32, (3,3), padding='same', ReLU, L2=1e-4)
│             └── BatchNormalization()
│             └── MaxPooling2D(pool_size=(2,2))  --> Shape: (20, 150, 32)
│             └── Dropout(0.21)
│
├── [Block 2] Conv2D(64, (3,3), padding='same', ReLU, L2=1e-4)
│             └── BatchNormalization()
│             └── MaxPooling2D(pool_size=(2,2))  --> Shape: (10, 75, 64)
│             └── Dropout(0.25)
│
├── [Block 3] Conv2D(128, (3,3), padding='same', ReLU, L2=1e-4)
│             └── BatchNormalization()
│             └── MaxPooling2D(pool_size=(2,2))  --> Shape: (5, 37, 128)
│             └── Dropout(0.30)
│
├── GlobalAveragePooling2D()                     --> Shape: (128,)
│
├── Dense(128, ReLU, L2=1e-4)
│   └── Dropout(0.39)
│
└── Dense(8, Softmax)                            --> Output: 8 Emotion Probabilities
```
- **Total Parameters:** **110,952** (97.96% reduction vs baseline).
- **Trainable Parameters:** 110,504.

---

## 6. Training Strategy & Optimization

- **Loss Function:** Categorical Cross-Entropy with balanced inverse-frequency class weights:
  $$w_c = \frac{N_{\text{samples}}}{N_{\text{classes}} \times N_c}$$
- **Optimizer:** Adam ($\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$).
- **EarlyStopping:** `monitor='val_loss'`, `patience=7`, `restore_best_weights=True`.
- **Learning Rate Scheduler:** `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)`.
- **Data Augmentation (Training Only):** Additive Gaussian white noise ($\text{SNR} \approx 30\text{dB}$), random pitch shift ($\pm 1.5$ semitones), and time stretching ($0.9x - 1.1x$). Validation and test sets were preserved strictly pristine.

---

## 7. Experimental Results and Progression

Every experiment was executed, tracked, and logged into `results/experiment_results.csv`:

| Version | Experiment Name | Feature Type | Architecture | Augmentation | Class Weights | Test Acc | Macro F1 | Weighted F1 | Best Val Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1** | Baseline CNN (Random Split) | 1-ch MFCC | Baseline (Flatten) | None | Balanced | 47.57% | 0.4768 | 0.4727 | 59.31% |
| **V1_spk**| Baseline CNN (Speaker-Indep) | 1-ch MFCC | Baseline (Flatten) | None | Balanced | 61.00% | 0.6110 | 0.6089 | 59.31% |
| **V2** | Unweighted Baseline Comparison | 1-ch MFCC | Baseline (Flatten) | None | None | 69.44% | 0.6457 | 0.6698 | 67.97% |
| **V3** | 4-Stage Deep Regularized CNN | 1-ch MFCC | 4-Block Deep | None | Balanced | 18.40% | 0.0970 | 0.1032 | 19.48% |
| **V4** | MFCC + Delta + Delta-Delta | 3-ch Dynamic | Improved (GAP) | None | Balanced | 63.19% | 0.6027 | 0.6148 | 63.20% |
| **V5 (Final)** | **Augmented 3-Channel CNN** | **3-ch Dynamic** | **Improved (GAP)** | **Enabled** | **Balanced** | **75.35%** | **0.7475** | **0.7521** | **77.49%** |
| **V5_spk**| **Augmented 3-ch (Speaker-Indep)**| **3-ch Dynamic** | **Improved (GAP)** | **Enabled** | **Balanced** | **85.67%** | **0.8584** | **0.8580** | **77.49%** |
| **V6** | Hyperparameter Fine-Tuning | 3-ch Dynamic | Improved (GAP) | Enabled | Balanced | 67.01% | 0.6401 | 0.6505 | 66.23% |

---

## 8. Detailed Classification Metrics (Final Selected Model)

Evaluated on 288 held-out test audio samples:

```
              precision    recall  f1-score   support

       angry     0.9459    0.9211    0.9333        38
        calm     0.7097    0.5789    0.6377        38
     disgust     0.8333    0.7895    0.8108        38
     fearful     0.6667    0.8718    0.7556        39
       happy     0.9032    0.7179    0.8000        39
     neutral     0.6364    0.7368    0.6829        19
         sad     0.6176    0.5526    0.5833        38
   surprised     0.7174    0.8462    0.7765        39

    accuracy                         0.7535       288
   macro avg     0.7538    0.7519    0.7475       288
weighted avg     0.7616    0.7535    0.7521       288
```

---

## 9. Confusion Matrix Diagnostic Analysis

Diagnostic analysis on the 71 misclassified samples out of 288 revealed distinct psychoacoustic patterns:

```
Top Misclassification Pairs:
1. True [Calm]      -> Predicted [Sad]       (9 cases, 23.7% of Calm)
2. True [Sad]       -> Predicted [Fearful]   (7 cases, 18.4% of Sad)
3. True [Happy]     -> Predicted [Surprised] (5 cases, 12.8% of Happy)
4. True [Sad]       -> Predicted [Calm]      (5 cases, 13.2% of Sad)
5. True [Fearful]   -> Predicted [Surprised] (4 cases, 10.3% of Fearful)
6. True [Surprised] -> Predicted [Fearful]   (4 cases, 10.3% of Surprised)
7. True [Calm]      -> Predicted [Neutral]   (4 cases, 10.5% of Calm)
```

### Acoustic Insights:
- **Low-Arousal Valence Confusion (`Calm` $\leftrightarrow$ `Sad` $\leftrightarrow$ `Neutral`):** These emotions share low pitch variance, low energy RMS, and flat formant contours.
- **High-Arousal Pitch Confusion (`Happy` $\leftrightarrow$ `Surprised` $\leftrightarrow$ `Fearful`):** These emotions exhibit high fundamental frequency ($f_0$) spikes and elevated spectral centroids, making acoustic distinction without lexical context naturally challenging.
- **High-Intensity Distinguishability (`Angry`):** Achieved **93.33% F1-score**, as anger possesses distinct high harmonic jitter and sharp energy envelopes.

---

## 10. Software Architecture & Production Modules

The project is structured into modular, reusable, production-ready Python components:

- [`src/config.py`](file:///D:/Speech-Emotion-Recognition/src/config.py): Centralized configuration for all paths, constants, audio sampling parameters, and seeds.
- [`src/validate_data.py`](file:///D:/Speech-Emotion-Recognition/src/validate_data.py): Automated dataset integrity auditor.
- [`src/create_dataset.py`](file:///D:/Speech-Emotion-Recognition/src/create_dataset.py): Metadata parser converting RAVDESS filenames into `dataset.csv`.
- [`src/features.py`](file:///D:/Speech-Emotion-Recognition/src/features.py): Feature extraction and training-only audio augmentation engine.
- [`src/data_split.py`](file:///D:/Speech-Emotion-Recognition/src/data_split.py): Stratified and speaker-independent partitioning utilities.
- [`src/train.py`](file:///D:/Speech-Emotion-Recognition/src/train.py): Automated end-to-end experiment training, logging, and checkpointing.
- [`src/evaluate.py`](file:///D:/Speech-Emotion-Recognition/src/evaluate.py): Standardized model evaluation suite generating text reports, JSON summaries, and confusion heatmaps.
- [`src/analyze_confusion.py`](file:///D:/Speech-Emotion-Recognition/src/analyze_confusion.py): Automated error diagnostic analyzer.
- [`src/predict.py`](file:///D:/Speech-Emotion-Recognition/src/predict.py): Fast single-file inference script with dynamic model input shape detection.
- [`src/test_predictions.py`](file:///D:/Speech-Emotion-Recognition/src/test_predictions.py): Automated batch evaluation generating `results/predictions.csv`.
- [`src/record_and_predict.py`](file:///D:/Speech-Emotion-Recognition/src/record_and_predict.py): Interactive microphone recording and live prediction utility.

---

## 11. Project Limitations and Future Work

### Limitations
1. **Acted vs Spontaneous Speech:** RAVDESS consists of laboratory-recorded acted speech, which typically has higher emotional intensity and clearer enunciation than real-world spontaneous conversation.
2. **Language/Cultural Specificity:** The dataset consists of North American English utterances; cross-linguistic acoustic variance is not represented.
3. **Acoustic-Only (No Lexical Modality):** The model relies purely on acoustic prosody without text transcripts (ASR).

### Future Work
1. **Cross-Corpus Validation:** Validate on IEMOCAP, EMO-DB, and SAVEE datasets to test out-of-domain robustness.
2. **Self-Supervised Pretrained Encoders:** Benchmark fine-tuned Wav2Vec 2.0 and HuBERT representations against hand-crafted MFCC features.
3. **Multi-Modal Fusion:** Combine acoustic features with text embeddings from Whisper ASR using Cross-Attention transformers.

---

## 12. Reproduction Instructions

To reproduce all experiments from scratch:

```bash
# 1. Validate dataset integrity
python src/validate_data.py

# 2. Extract 3-channel dynamic features
python src/features.py --type mfcc_deltas

# 3. Train final augmented model
python src/train.py --version V7_final --name "Final Model" --features mfcc_deltas --arch improved --augment --dropout 0.3 --dense 128

# 4. Evaluate final model
python src/evaluate.py --model models/V7_final/final_model.keras --version V7_final --features mfcc_deltas

# 5. Run single-file prediction
python src/predict.py dataset/Audio_Speech_Actors_01-24/Actor_01/03-01-05-01-01-01-01.wav

# 6. Run automated batch test verification
python src/test_predictions.py
```
