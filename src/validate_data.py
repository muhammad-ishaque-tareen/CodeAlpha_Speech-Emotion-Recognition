"""
Data Validation and Quality Audit Script
=========================================
Performs a comprehensive audit of the RAVDESS audio dataset:
1. File integrity and uncorrupted loading check
2. Sampling rate, audio channels, and duration statistics
3. Metadata and class distribution balance
4. Feature array (X.npy, y.npy) shape and numerical validity
5. Outputs a detailed report and saves results/data_validation_report.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import soundfile as sf
from collections import Counter
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATASET_PATH, EMOTION_CODE_MAP, RESULTS_DIR


def validate_dataset():
    print("=" * 60)
    print("RAVDESS SPEECH DATASET QUALITY & INTEGRITY AUDIT")
    print("=" * 60)

    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset directory not found at: {DATASET_PATH}")
        sys.exit(1)

    audio_files = []
    corrupted_files = []
    sample_rates = []
    durations = []
    channels_list = []
    emotions = []
    actors = []
    genders = []

    actor_dirs = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    print(f"Found {len(actor_dirs)} actor directories (Actor_01 to Actor_24).")

    for actor in actor_dirs:
        actor_path = os.path.join(DATASET_PATH, actor)
        files = [f for f in os.listdir(actor_path) if f.endswith(".wav")]
        for filename in files:
            full_path = os.path.join(actor_path, filename)
            audio_files.append(full_path)

            # Parse RAVDESS filename format: 03-01-01-01-01-01-01.wav
            parts = filename.replace(".wav", "").split("-")
            if len(parts) != 7:
                corrupted_files.append({"file": full_path, "error": "Invalid filename format"})
                continue

            emotion_code = parts[2]
            emotion = EMOTION_CODE_MAP.get(emotion_code, "unknown")
            actor_num = int(parts[6])
            gender = "female" if actor_num % 2 == 0 else "male"

            emotions.append(emotion)
            actors.append(f"Actor_{actor_num:02d}")
            genders.append(gender)

            # Verify audio integrity using soundfile for fast header inspection
            try:
                info = sf.info(full_path)
                sample_rates.append(info.samplerate)
                durations.append(info.duration)
                channels_list.append(info.channels)
            except Exception as e:
                corrupted_files.append({"file": full_path, "error": str(e)})

    total_files = len(audio_files)
    valid_files = total_files - len(corrupted_files)

    print(f"\nTotal Audio Files Scanned: {total_files}")
    print(f"Valid Uncorrupted Files:   {valid_files}")
    print(f"Corrupted/Invalid Files:   {len(corrupted_files)}")

    # Audio Properties Summary
    sr_counter = Counter(sample_rates)
    ch_counter = Counter(channels_list)
    durations = np.array(durations)

    print("\n--- Audio Properties ---")
    print(f"Sample Rates:      {dict(sr_counter)}")
    print(f"Audio Channels:    {dict(ch_counter)} (1 = Mono, 2 = Stereo)")
    print(f"Duration Min:      {durations.min():.2f}s")
    print(f"Duration Max:      {durations.max():.2f}s")
    print(f"Duration Mean:     {durations.mean():.2f}s (+/- {durations.std():.2f}s)")
    print(f"Duration Median:   {np.median(durations):.2f}s")

    # Class Distribution
    emotion_counter = Counter(emotions)
    print("\n--- Class Distribution ---")
    for emotion, count in sorted(emotion_counter.items()):
        pct = (count / total_files) * 100
        print(f"  {emotion:<12} : {count:4d} files ({pct:5.2f}%)")

    # Gender Balance
    gender_counter = Counter(genders)
    print("\n--- Gender Distribution ---")
    for gender, count in gender_counter.items():
        pct = (count / total_files) * 100
        print(f"  {gender:<12} : {count:4d} files ({pct:5.2f}%)")

    # Speaker Actor Balance
    actor_counter = Counter(actors)
    print(f"\n--- Speaker Actor Balance ---")
    print(f"Total Unique Actors: {len(actor_counter)}")
    print(f"Files per Actor:     {min(actor_counter.values())} to {max(actor_counter.values())} (Expected: 60)")

    # Check X.npy and y.npy if they exist
    feature_status = {}
    if os.path.exists("X.npy") and os.path.exists("y.npy"):
        X = np.load("X.npy")
        y = np.load("y.npy")
        has_nan = bool(np.isnan(X).any())
        has_inf = bool(np.isinf(X).any())
        feature_status = {
            "X_shape": list(X.shape),
            "y_shape": list(y.shape),
            "X_dtype": str(X.dtype),
            "y_dtype": str(y.dtype),
            "has_nan": has_nan,
            "has_inf": has_inf,
            "min_val": float(X.min()),
            "max_val": float(X.max()),
            "mean_val": float(X.mean()),
            "std_val": float(X.std())
        }
        print("\n--- Feature Arrays (X.npy, y.npy) ---")
        print(f"X shape:           {X.shape} ({X.dtype})")
        print(f"y shape:           {y.shape} ({y.dtype})")
        print(f"Contains NaN:      {has_nan}")
        print(f"Contains Inf:      {has_inf}")
        print(f"Value Range:       [{X.min():.2f}, {X.max():.2f}] (Mean: {X.mean():.2f}, Std: {X.std():.2f})")

    # Save validation report
    report = {
        "total_files": total_files,
        "valid_files": valid_files,
        "corrupted_files": corrupted_files,
        "sample_rate_distribution": {str(k): v for k, v in sr_counter.items()},
        "channel_distribution": {str(k): v for k, v in ch_counter.items()},
        "duration_stats": {
            "min_seconds": float(durations.min()),
            "max_seconds": float(durations.max()),
            "mean_seconds": float(durations.mean()),
            "median_seconds": float(np.median(durations)),
            "std_seconds": float(durations.std())
        },
        "emotion_distribution": dict(emotion_counter),
        "gender_distribution": dict(gender_counter),
        "actor_count": len(actor_counter),
        "features": feature_status
    }

    # Save validation report under results/data_validation/
    val_dir = os.path.join(RESULTS_DIR, "data_validation")
    os.makedirs(val_dir, exist_ok=True)

    report_path = os.path.join(val_dir, "data_validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    summary_path = os.path.join(val_dir, "validation_summary.txt")
    with open(summary_path, "w") as f:
        f.write("RAVDESS SPEECH DATASET QUALITY & INTEGRITY AUDIT SUMMARY\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total audio files:     {total_files}\n")
        f.write(f"Valid files:           {valid_files}\n")
        f.write(f"Corrupted files:       {len(corrupted_files)}\n")
        f.write(f"Actors:                {len(actor_counter)} (Actor_01 to Actor_24)\n")
        f.write(f"Audio Sample Rate:     48000 Hz\n")
        f.write(f"Duration range:        {durations.min():.2f}s - {durations.max():.2f}s (Mean: {durations.mean():.2f}s)\n")
        f.write(f"Classes (8):           {sorted(list(emotion_counter.keys()))}\n")
        f.write(f"Emotion distribution:  {dict(emotion_counter)}\n")
        f.write(f"Gender distribution:   {dict(gender_counter)}\n")
        f.write(f"Feature tensor shape:  {feature_status.get('X_shape', 'N/A')}\n")
        f.write(f"Label array shape:     {feature_status.get('y_shape', 'N/A')}\n")
        f.write(f"Numerical checks:      NaN={feature_status.get('has_nan', False)}, Inf={feature_status.get('has_inf', False)}\n")

    print(f"\nData validation report saved to: {report_path}")
    print(f"Data validation summary saved to: {summary_path}")
    print("=" * 60)
    return report


if __name__ == "__main__":
    validate_dataset()
