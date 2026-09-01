"""
Audio Feature Extraction and Augmentation Module
=================================================
Provides functions for:
1. Extracting MFCC features (1 channel)
2. Extracting MFCC + Delta (2 channels)
3. Extracting MFCC + Delta + Delta-Delta (3 channels)
4. Audio augmentations (Gaussian noise, pitch shift, time stretch)
5. Fixed-length padding/truncation to (40, 300)
"""

import os
import sys
import numpy as np
import pandas as pd
import librosa
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATASET_CSV,
    N_MFCC,
    MAX_MFCC_LENGTH,
    RANDOM_STATE
)


def apply_audio_augmentation(
    audio: np.ndarray,
    sr: int,
    add_noise: bool = True,
    pitch_shift: bool = True,
    time_stretch: bool = True,
    rng: np.random.RandomState = None
) -> np.ndarray:
    """
    Apply conservative audio data augmentations for training speech data.
    
    Args:
        audio: 1D audio time series
        sr: Sample rate
        add_noise: Whether to inject low-amplitude Gaussian noise
        pitch_shift: Whether to apply slight pitch shifting (-1.5 to +1.5 semitones)
        time_stretch: Whether to apply slight time stretching (0.9 to 1.1)
        rng: RandomState instance for reproducibility
        
    Returns:
        Augmented 1D audio time series
    """
    if rng is None:
        rng = np.random.RandomState(RANDOM_STATE)

    aug_audio = audio.copy()

    # 1. Add Gaussian Noise (SNR ~ 25-35 dB)
    if add_noise and rng.rand() < 0.5:
        noise_amp = 0.005 * rng.uniform() * np.amax(np.abs(aug_audio))
        aug_audio = aug_audio + noise_amp * rng.normal(size=aug_audio.shape[0])

    # 2. Pitch Shifting (moderate: -1.5 to +1.5 semitones)
    if pitch_shift and rng.rand() < 0.5:
        n_steps = float(rng.uniform(-1.5, 1.5))
        aug_audio = librosa.effects.pitch_shift(aug_audio, sr=sr, n_steps=n_steps)

    # 3. Time Stretching (moderate: 0.9x to 1.1x speed)
    if time_stretch and rng.rand() < 0.5:
        rate = float(rng.uniform(0.9, 1.1))
        aug_audio = librosa.effects.time_stretch(aug_audio, rate=rate)

    return aug_audio


def extract_features_from_audio(
    audio: np.ndarray,
    sr: int,
    feature_type: str = "mfcc_deltas",
    n_mfcc: int = N_MFCC,
    max_length: int = MAX_MFCC_LENGTH
) -> np.ndarray:
    """
    Extract 2D/3D feature tensor from audio time series.
    
    Args:
        audio: 1D audio signal
        sr: Audio sample rate
        feature_type: 'mfcc' (1 ch), 'mfcc_delta' (2 ch), or 'mfcc_deltas' (3 ch)
        n_mfcc: Number of MFCC coefficients (default: 40)
        max_length: Time frame dimension (default: 300)
        
    Returns:
        Feature tensor of shape (n_mfcc, max_length, num_channels)
    """
    # 1. Compute MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

    # Pad or truncate to max_length
    if mfcc.shape[1] < max_length:
        padding = max_length - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, padding)), mode="constant")
    else:
        mfcc = mfcc[:, :max_length]

    # Compute additional channels if requested
    channels = [mfcc]

    if feature_type in ["mfcc_delta", "mfcc_deltas"]:
        delta = librosa.feature.delta(mfcc)
        channels.append(delta)

    if feature_type == "mfcc_deltas":
        delta2 = librosa.feature.delta(mfcc, order=2)
        channels.append(delta2)

    # Stack along the channel axis (last dimension) -> (n_mfcc, max_length, num_channels)
    stacked = np.stack(channels, axis=-1)
    return stacked.astype(np.float32)


def extract_single_file(
    file_path: str,
    feature_type: str = "mfcc",
    augment: bool = False,
    rng: np.random.RandomState = None
) -> np.ndarray:
    """
    Load a single audio file and extract features.
    
    Args:
        file_path: Path to .wav file
        feature_type: 'mfcc', 'mfcc_delta', or 'mfcc_deltas'
        augment: Whether to apply audio augmentation
        rng: Random state for reproducible augmentation
        
    Returns:
        Feature tensor (n_mfcc, max_length, num_channels)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    audio, sr = librosa.load(file_path, sr=None)

    if augment:
        audio = apply_audio_augmentation(audio, sr=sr, rng=rng)

    return extract_features_from_audio(audio, sr, feature_type=feature_type)


def extract_dataset_features(
    feature_type: str = "mfcc",
    csv_path: str = DATASET_CSV,
    save_output: bool = True
):
    """
    Extract features for all samples listed in dataset.csv.
    
    Args:
        feature_type: 'mfcc' (1 channel), 'mfcc_delta' (2 channels), 'mfcc_deltas' (3 channels)
        csv_path: Path to dataset.csv
        save_output: Whether to save to disk
        
    Returns:
        X (np.ndarray): Shape (N, 40, 300, C)
        y (np.ndarray): Shape (N,)
        actors (np.ndarray): Shape (N,)
    """
    df = pd.read_csv(csv_path)
    X = []
    y = []
    actors = []

    print(f"Extracting {feature_type.upper()} features for {len(df)} audio files...")

    for idx, row in df.iterrows():
        file_path = row["file_path"]
        emotion = row["emotion"]
        actor = row.get("actor", f"Actor_{row.get('actor_id', 1):02d}")

        features = extract_single_file(file_path, feature_type=feature_type, augment=False)
        X.append(features)
        y.append(emotion)
        actors.append(actor)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(df):
            print(f"  Processed {idx + 1}/{len(df)} files...")

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    actors = np.array(actors)

    print(f"\nExtraction Complete!")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    if save_output:
        out_dir = Path("data")
        out_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            out_dir / f"features_{feature_type}.npz",
            X=X,
            y=y,
            actors=actors
        )
        print(f"Saved to data/features_{feature_type}.npz")

    return X, y, actors


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract SER Features")
    parser.add_argument(
        "--type",
        choices=["mfcc", "mfcc_delta", "mfcc_deltas", "all"],
        default="mfcc",
        help="Feature representation to extract"
    )
    args = parser.parse_args()

    if args.type == "all":
        for feat in ["mfcc", "mfcc_delta", "mfcc_deltas"]:
            extract_dataset_features(feat)
    else:
        extract_dataset_features(args.type)
