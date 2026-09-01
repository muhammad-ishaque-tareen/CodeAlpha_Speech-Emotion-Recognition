"""
Standalone Speech Emotion Prediction Module
============================================
Infers the predicted emotion from an individual audio file (.wav) using the
trained Speech Emotion Recognition CNN model.

Features:
- Supports arbitrary WAV files (handles any sample rate, mono/stereo conversion)
- Auto-detects model feature input shape (1-channel MFCC or 3-channel MFCC+Delta+Delta2)
- Formats probability distributions and confidence scores
- Usable via Command Line Interface (CLI) or Python import (predict_emotion)
"""

import os
import sys
import argparse
import numpy as np
import librosa
from pathlib import Path
from tensorflow.keras.models import load_model

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    N_MFCC,
    MAX_MFCC_LENGTH,
    EMOTION_CLASSES
)
from src.features import extract_features_from_audio

# Default final model path
DEFAULT_FINAL_MODEL = "models/V7_final/final_model.keras"
FALLBACK_BASELINE_MODEL = "models/best_cnn.keras"


def get_default_model_path():
    if os.path.exists(DEFAULT_FINAL_MODEL):
        return DEFAULT_FINAL_MODEL
    elif os.path.exists(FALLBACK_BASELINE_MODEL):
        return FALLBACK_BASELINE_MODEL
    return DEFAULT_FINAL_MODEL


def extract_prediction_features(
    audio_path: str,
    target_channels: int = 3,
    n_mfcc: int = N_MFCC,
    max_length: int = MAX_MFCC_LENGTH
) -> np.ndarray:
    """
    Load an arbitrary audio file and extract the required feature tensor.
    
    Args:
        audio_path: Path to audio file (.wav)
        target_channels: 1 for MFCC, 3 for MFCC + Delta + Delta-Delta
        n_mfcc: Number of MFCC coefficients (default: 40)
        max_length: Fixed time dimension (default: 300)
        
    Returns:
        np.ndarray: Shape (1, n_mfcc, max_length, target_channels)
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Load audio (librosa automatically converts stereo to mono)
    audio, sr = librosa.load(audio_path, sr=None, mono=True)

    if len(audio) == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    feat_type = "mfcc_deltas" if target_channels == 3 else "mfcc"
    feat_tensor = extract_features_from_audio(
        audio=audio,
        sr=sr,
        feature_type=feat_type,
        n_mfcc=n_mfcc,
        max_length=max_length
    )

    # Add batch dimension -> (1, 40, 300, channels)
    return np.expand_dims(feat_tensor, axis=0)


def predict_emotion(
    audio_path: str,
    model_path: str = None,
    model=None
) -> dict:
    """
    Run emotion prediction on a single audio file.
    
    Args:
        audio_path: Path to .wav audio file
        model_path: Path to .keras model checkpoint (optional)
        model: Preloaded Keras model instance (optional, for fast batching)
        
    Returns:
        dict: Predicted emotion, confidence, and all class probabilities
    """
    if model is None:
        if model_path is None:
            model_path = get_default_model_path()
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
        model = load_model(model_path)
    else:
        model_path = str(getattr(model, "name", "in-memory-model"))

    # Determine required channels from model input shape
    # Expected shape: (None, 40, 300, channels)
    input_shape = model.input_shape
    target_channels = input_shape[-1] if len(input_shape) == 4 else 1

    # Extract matching features
    features = extract_prediction_features(audio_path, target_channels=target_channels)

    # Inference
    probabilities = model.predict(features, verbose=0)[0]
    predicted_idx = int(np.argmax(probabilities))
    predicted_emotion = EMOTION_CLASSES[predicted_idx]
    confidence = float(probabilities[predicted_idx])

    prob_dict = {
        emotion: float(prob)
        for emotion, prob in zip(EMOTION_CLASSES, probabilities)
    }

    return {
        "audio_path": audio_path,
        "model_used": model_path,
        "predicted_emotion": predicted_emotion,
        "confidence": confidence,
        "probabilities": prob_dict
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict human speech emotion from a single audio file (.wav)."
    )
    parser.add_argument(
        "audio_path",
        nargs="?",
        default=None,
        help="Path to the input audio file (.wav)"
    )
    parser.add_argument(
        "--audio",
        "-a",
        dest="audio_opt",
        default=None,
        help="Path to the input audio file (.wav)"
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Path to trained model file (.keras)"
    )

    args = parser.parse_args()
    audio_file = args.audio_opt or args.audio_path
    model_path = args.model or get_default_model_path()

    if audio_file is None:
        # Default sample from RAVDESS dataset
        sample_path = "dataset/Audio_Speech_Actors_01-24/Actor_01/03-01-01-01-01-01-01.wav"
        if os.path.exists(sample_path):
            print("No audio file provided. Using default sample from dataset:")
            print(f"  {sample_path}\n")
            audio_file = sample_path
        else:
            print("Error: Please provide a path to an audio file.")
            print("Usage: python src/predict.py <path_to_audio_file.wav>")
            sys.exit(1)

    print(f"Input Audio: {audio_file}")
    print(f"Model Checkpoint: {model_path}")

    try:
        result = predict_emotion(audio_file, model_path=model_path)
    except Exception as e:
        print(f"\nPrediction failed: {e}")
        sys.exit(1)

    print("\n==========================================")
    print("EMOTION PREDICTION RESULT")
    print("==========================================")
    print(f"File:               {result['audio_path']}")
    print(f"Predicted Emotion:  {result['predicted_emotion'].upper()}")
    print(f"Confidence:         {result['confidence'] * 100:.2f}%")
    print("\n------------------------------------------")
    print("Class Probabilities:")
    print("------------------------------------------")
    for emotion, prob in sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True):
        bar_len = int(prob * 30)
        bar = "=" * bar_len + " " * (30 - bar_len)
        print(f"  {emotion:<10} : {prob * 100:6.2f}%  [{bar}]")
    print("==========================================\n")


if __name__ == "__main__":
    main()
