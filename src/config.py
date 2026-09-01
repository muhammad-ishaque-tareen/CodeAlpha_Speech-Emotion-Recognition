"""
Speech Emotion Recognition (SER) - Central Configuration
=========================================================
Defines paths, audio feature extraction parameters, training hyperparameters,
and emotion label mappings used throughout the project pipeline.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "Audio_Speech_Actors_01-24"
DATASET_CSV = BASE_DIR / "dataset.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"

# Ensure essential output directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

# Audio Processing & Feature Extraction Settings
SAMPLE_RATE = None          # None preserves native recording sample rate (~48kHz in RAVDESS)
N_MFCC = 40                 # Number of Mel-Frequency Cepstral Coefficients
MAX_MFCC_LENGTH = 300       # Fixed frame length across time dimension for CNN input
N_FFT = 2048                # FFT window size
HOP_LENGTH = 512            # Frame step size

# Reproducibility & Splitting
RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.20

# Model Training Hyperparameters
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 0.001
PATIENCE_EARLY_STOPPING = 7
PATIENCE_REDUCE_LR = 3

# Emotion Mappings (RAVDESS Code to Label)
EMOTION_CODE_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Sorted standard class names corresponding to LabelEncoder output
EMOTION_CLASSES = [
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised"
]
