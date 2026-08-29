# Speech Emotion Recognition Using Deep Learning

A deep learning-based Speech Emotion Recognition (SER) system that analyzes human speech audio and predicts the underlying emotion from the speaker's voice.

This project is developed as part of the **CodeAlpha Machine Learning Internship**.

## 🎯 Objective

The objective of this project is to build a deep learning model capable of recognizing emotions from human speech audio.

The project uses the RAVDESS speech dataset, extracts MFCC (Mel-Frequency Cepstral Coefficients) features from audio recordings, and uses deep learning techniques for emotion classification.

## 🧠 Emotions

The system works with the following emotion categories:

* Neutral
* Calm
* Happy
* Sad
* Angry
* Fearful
* Disgust
* Surprised

## 🔄 Project Workflow

```text
Audio Dataset
     ↓
Audio Preprocessing
     ↓
MFCC Feature Extraction
     ↓
Feature Preparation
     ↓
Train/Test Split
     ↓
Deep Learning Model
     ↓
Training
     ↓
Evaluation
     ↓
Emotion Prediction
```

## 🛠️ Technologies

* Python
* NumPy
* Pandas
* Librosa
* Scikit-learn
* TensorFlow / Keras
* Matplotlib
* Seaborn
* Jupyter Notebook

## 📊 Dataset

This project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

The speech portion contains 1,440 audio recordings representing eight emotional categories.

The original audio dataset is not included in this repository. Please download it from the official RAVDESS source and place it in the required `dataset/` directory.

## 🔬 Current Progress

* [x] Python environment setup
* [x] RAVDESS dataset downloaded
* [x] Dataset verified — 1,440 audio files
* [x] Emotion labels extracted from filenames
* [x] Dataset CSV created
* [x] Audio file loading implemented
* [x] Audio waveform visualization
* [x] MFCC extraction tested on an audio sample
* [ ] MFCC extraction for complete dataset
* [ ] Feature preprocessing
* [ ] Train/test split
* [ ] CNN model development
* [ ] Model training
* [ ] Model evaluation
* [ ] Model improvement
* [ ] Emotion prediction
* [ ] Final application
* [ ] GitHub documentation

## 📁 Project Structure

```text
CodeAlpha_SpeechEmotionRecognition/
│
├── dataset/
│
├── src/
│   ├── explore_dataset.py
│   ├── create_dataset.py
│   ├── audio_analysis.py
│   ├── mfcc_analysis.py
│   └── feature_extraction.py
│
├── models/
├── results/
├── dataset.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## 📈 Model Evaluation

The final model will be evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

Final model results will be added after training and evaluation.

## 🚀 Future Improvements

* CNN-LSTM architecture
* Audio data augmentation
* Hyperparameter tuning
* Real-time emotion recognition
* Interactive web application
* Model deployment

## 👨‍💻 Internship

**CodeAlpha — Machine Learning Internship**

This project is developed as part of the Speech Emotion Recognition task in the CodeAlpha Machine Learning Internship.
