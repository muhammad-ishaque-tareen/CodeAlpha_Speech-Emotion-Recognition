"""
Automated Test Set Prediction and Verification Module
======================================================
Iterates through all held-out test audio files, runs inference using the
selected model, computes accuracy and F1 scores, and saves detailed per-file
predictions to results/predictions.csv.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATASET_CSV, RESULTS_DIR, EMOTION_CLASSES
from src.data_split import get_dataset_splits
from src.predict import predict_emotion, get_default_model_path


def run_automated_test_predictions(
    model_path: str = None,
    strategy: str = "random_stratified",
    features_type: str = "mfcc_deltas",
    output_csv: str = "results/predictions.csv"
):
    if model_path is None:
        model_path = get_default_model_path()

    print("=" * 65)
    print("AUTOMATED TEST PREDICTION EVALUATION")
    print(f"Model:    {model_path}")
    print(f"Strategy: {strategy}")
    print(f"Features: {features_type}")
    print("=" * 65)

    # Preload model once for high performance
    from tensorflow.keras.models import load_model
    loaded_model = load_model(model_path)

    df = pd.read_csv(DATASET_CSV)
    y_raw = df["emotion"].values
    actors = df["actor"].values
    dummy_X = np.arange(len(df))  # Use indices to split DataFrame rows

    # Get split indices
    splits = get_dataset_splits(
        dummy_X, y_raw, actors=actors, strategy=strategy
    )
    test_indices = splits["X_test"]
    test_df = df.iloc[test_indices].copy().reset_index(drop=True)

    print(f"Total Test Audio Files to Evaluate: {len(test_df)}")

    records = []
    y_true = []
    y_pred = []

    for idx, row in test_df.iterrows():
        file_path = row["file_path"]
        true_emotion = row["emotion"]
        actor = row.get("actor", f"Actor_{row.get('actor_id', 1):02d}")

        try:
            pred_res = predict_emotion(file_path, model_path=model_path, model=loaded_model)
            pred_emotion = pred_res["predicted_emotion"]
            confidence = pred_res["confidence"]
            is_correct = (pred_emotion == true_emotion)

            records.append({
                "file": file_path,
                "actor": actor,
                "true_emotion": true_emotion,
                "predicted_emotion": pred_emotion,
                "confidence": round(confidence, 4),
                "correct": is_correct
            })

            y_true.append(true_emotion)
            y_pred.append(pred_emotion)

        except Exception as e:
            print(f"Error predicting {file_path}: {e}")

        if (idx + 1) % 50 == 0 or (idx + 1) == len(test_df):
            print(f"  Processed {idx + 1}/{len(test_df)} test files...")

    # Build DataFrame
    pred_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    pred_df.to_csv(output_csv, index=False)

    # Compute Summary Metrics
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 65)
    print("AUTOMATED BATCH PREDICTION SUMMARY")
    print("=" * 65)
    print(f"Total Evaluated:   {len(pred_df)} files")
    print(f"Correct Count:     {pred_df['correct'].sum()} / {len(pred_df)}")
    print(f"Test Accuracy:     {acc * 100:.2f}%")
    print(f"Macro F1-Score:    {macro_f1:.4f}")
    print(f"Weighted F1-Score: {weighted_f1:.4f}")
    print(f"Detailed CSV saved:{output_csv}")
    print("=" * 65 + "\n")

    return pred_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Automated Test Set Predictions")
    parser.add_argument("--model", default=None, help="Path to model (.keras)")
    parser.add_argument("--strategy", default="random_stratified", choices=["random_stratified", "speaker_independent"])
    parser.add_argument("--output", default="results/predictions.csv", help="Output CSV path")
    args = parser.parse_args()

    run_automated_test_predictions(
        model_path=args.model,
        strategy=args.strategy,
        output_csv=args.output
    )
