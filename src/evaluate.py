"""
Unified Model Evaluation Module
================================
Evaluates trained Keras SER models on test data.
Computes and saves:
- Accuracy, Precision, Recall, Macro F1, Weighted F1
- Per-class performance metrics
- Full text and JSON classification reports
- Confusion Matrix (array and visual heatmap image)
- Summary JSON for automated experiment tracking
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from tensorflow.keras.models import load_model

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import EMOTION_CLASSES, RESULTS_DIR


def evaluate_model_on_data(
    model_path: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str,
    version_name: str = "V1_baseline",
    dataset_name: str = "Test Set"
):
    """
    Evaluate a saved Keras model on test data and save all metrics and plots.
    
    Args:
        model_path: Path to the .keras model file
        X_test: Test features (N, 40, 300, C)
        y_test: Integer encoded true test labels (N,)
        output_dir: Path to directory where results will be saved
        version_name: Identifier string for the experiment version
        dataset_name: Description of test dataset
        
    Returns:
        dict: Evaluation metrics
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print(f"EVALUATING MODEL: {model_path}")
    print(f"Version:          {version_name}")
    print(f"Test Samples:     {len(y_test)}")
    print(f"Output Directory: {output_dir}")
    print("=" * 60)

    # 1. Load model
    model = load_model(model_path)

    # Ensure correct input dimensions
    if X_test.ndim == 3:
        X_test = X_test[..., np.newaxis]

    # 2. Evaluate loss and accuracy via Keras
    keras_loss, keras_acc = model.evaluate(X_test, y_test, verbose=0)

    # 3. Generate probability predictions
    y_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    # 4. Compute comprehensive scikit-learn metrics
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_precision = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    weighted_precision = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    weighted_recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

    # 5. Detailed Classification Report
    clf_report_text = classification_report(
        y_test,
        y_pred,
        target_names=EMOTION_CLASSES,
        digits=4,
        zero_division=0
    )
    clf_report_dict = classification_report(
        y_test,
        y_pred,
        target_names=EMOTION_CLASSES,
        output_dict=True,
        zero_division=0
    )

    # 6. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"Test Loss:        {keras_loss:.4f}")
    print(f"Test Accuracy:    {accuracy * 100:.2f}%")
    print(f"Macro F1-Score:   {macro_f1:.4f}")
    print(f"Weighted F1-Score:{weighted_f1:.4f}")
    print(f"Macro Precision:  {macro_precision:.4f}")
    print(f"Macro Recall:     {macro_recall:.4f}")

    print("\n--- CLASSIFICATION REPORT ---")
    print(clf_report_text)

    # 7. Save Classification Report
    report_txt_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_txt_path, "w") as f:
        f.write(f"MODEL EVALUATION REPORT: {version_name}\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Dataset: {dataset_name} ({len(y_test)} samples)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Test Accuracy:     {accuracy * 100:.2f}%\n")
        f.write(f"Test Loss:         {keras_loss:.4f}\n")
        f.write(f"Macro F1:          {macro_f1:.4f}\n")
        f.write(f"Weighted F1:       {weighted_f1:.4f}\n")
        f.write(f"Macro Precision:   {macro_precision:.4f}\n")
        f.write(f"Macro Recall:      {macro_recall:.4f}\n\n")
        f.write("Detailed Class Metrics:\n")
        f.write(clf_report_text)
        f.write("\n\nConfusion Matrix (Raw Counts):\n")
        f.write(str(cm))

    # 8. Save Metrics JSON
    metrics_summary = {
        "version": version_name,
        "model_path": str(model_path),
        "test_samples": int(len(y_test)),
        "test_loss": round(keras_loss, 4),
        "test_accuracy": round(accuracy, 4),
        "test_accuracy_pct": round(accuracy * 100, 2),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "weighted_precision": round(weighted_precision, 4),
        "weighted_recall": round(weighted_recall, 4),
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": {
            cls: {
                "precision": round(clf_report_dict[cls]["precision"], 4),
                "recall": round(clf_report_dict[cls]["recall"], 4),
                "f1_score": round(clf_report_dict[cls]["f1-score"], 4),
                "support": int(clf_report_dict[cls]["support"])
            }
            for cls in EMOTION_CLASSES if cls in clf_report_dict
        }
    }

    metrics_json_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_summary, f, indent=4)

    # 9. Plot and Save Confusion Matrix Heatmap
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_CLASSES,
        yticklabels=EMOTION_CLASSES
    )
    plt.title(f"Confusion Matrix - {version_name} (Acc: {accuracy*100:.2f}%, F1: {macro_f1:.4f})", fontsize=12)
    plt.xlabel("Predicted Emotion", fontsize=11)
    plt.ylabel("True Emotion", fontsize=11)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    print(f"\nArtifacts saved in {output_dir}:")
    print(f"  - {report_txt_path}")
    print(f"  - {metrics_json_path}")
    print(f"  - {cm_path}")
    print("=" * 60)

    return metrics_summary


if __name__ == "__main__":
    import argparse
    from src.data_split import get_dataset_splits

    parser = argparse.ArgumentParser(description="Evaluate SER Model")
    parser.add_argument("--model", default="models/best_cnn.keras", help="Model file path")
    parser.add_argument("--version", default="V1_baseline", help="Version name")
    parser.add_argument("--strategy", default="random_stratified", choices=["random_stratified", "speaker_independent"])
    parser.add_argument("--features", default="mfcc", choices=["mfcc", "mfcc_delta", "mfcc_deltas"], help="Feature representation")
    args = parser.parse_args()

    # Load data
    data_dir = Path("data")
    feature_file = data_dir / f"features_{args.features}.npz"
    if feature_file.exists():
        npz = np.load(feature_file)
        X = npz["X"]
        y = npz["y"]
        actors = npz["actors"]
    else:
        X = np.load("X.npy")
        y = np.load("y.npy")
        df = pd.read_csv("dataset.csv")
        actors = df["actor"].values

    if X.ndim == 3:
        X = X[..., np.newaxis]

    splits = get_dataset_splits(X, y, actors=actors, strategy=args.strategy)
    out_dir = os.path.join(RESULTS_DIR, args.version)

    evaluate_model_on_data(
        model_path=args.model,
        X_test=splits["X_test"],
        y_test=splits["y_test"],
        output_dir=out_dir,
        version_name=args.version
    )
