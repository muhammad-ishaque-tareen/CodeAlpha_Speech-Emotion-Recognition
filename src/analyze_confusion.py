"""
Confusion Matrix and Error Analysis Module
===========================================
Performs automated diagnostic analysis on the model's confusion matrix:
1. Identifies top misclassification pairs
2. Measures per-class confusion rates
3. Analyzes acoustic confusion patterns (e.g. high-arousal vs low-arousal)
4. Saves analysis to results/confusion_matrix_analysis.json and .txt
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import EMOTION_CLASSES, RESULTS_DIR


def analyze_confusion_matrix(metrics_json_path: str = "results/V7_final/metrics.json"):
    if not os.path.exists(metrics_json_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_json_path}")

    with open(metrics_json_path, "r") as f:
        data = json.load(f)

    cm = np.array(data["confusion_matrix"])
    total_samples = cm.sum()
    correct_samples = np.trace(cm)
    error_samples = total_samples - correct_samples

    print("=" * 65)
    print(f"CONFUSION MATRIX DIAGNOSTIC ANALYSIS ({data.get('version', 'V7')})")
    print("=" * 65)
    print(f"Total Evaluated Samples: {total_samples}")
    print(f"Correct Predictions:     {correct_samples} ({correct_samples/total_samples*100:.2f}%)")
    print(f"Misclassifications:      {error_samples} ({error_samples/total_samples*100:.2f}%)")

    # Extract all off-diagonal errors
    errors = []
    for i, true_cls in enumerate(EMOTION_CLASSES):
        for j, pred_cls in enumerate(EMOTION_CLASSES):
            if i != j and cm[i, j] > 0:
                errors.append({
                    "true_emotion": true_cls,
                    "predicted_as": pred_cls,
                    "count": int(cm[i, j]),
                    "pct_of_true_class": round(float(cm[i, j] / cm[i].sum() * 100), 2)
                })

    errors = sorted(errors, key=lambda x: x["count"], reverse=True)

    print("\n--- TOP MISCLASSIFICATION PAIRS ---")
    for rank, err in enumerate(errors[:10], 1):
        print(f"  {rank:2d}. True [{err['true_emotion']:<9}] -> Pred [{err['predicted_as']:<9}] : {err['count']:2d} times ({err['pct_of_true_class']:5.1f}% of true class)")

    # Per-class accuracy/confusion breakdown
    per_class_summary = {}
    print("\n--- PER-CLASS SENSITIVITY & TOP CONFUSIONS ---")
    for i, cls in enumerate(EMOTION_CLASSES):
        class_total = cm[i].sum()
        class_correct = cm[i, i]
        class_acc = class_correct / class_total if class_total > 0 else 0
        
        # Most common misclassification for this class
        row_errors = [(EMOTION_CLASSES[j], cm[i, j]) for j in range(len(EMOTION_CLASSES)) if i != j]
        row_errors = sorted(row_errors, key=lambda x: x[1], reverse=True)
        top_confusion = row_errors[0] if row_errors and row_errors[0][1] > 0 else ("None", 0)

        per_class_summary[cls] = {
            "support": int(class_total),
            "correct": int(class_correct),
            "accuracy_pct": round(float(class_acc * 100), 2),
            "primary_confusion": top_confusion[0],
            "confusion_count": int(top_confusion[1])
        }
        print(f"  {cls:<10} | Acc: {class_acc*100:5.1f}% ({class_correct:2d}/{class_total:2d}) | Main Confusion: -> {top_confusion[0]} ({top_confusion[1]} cases)")

    analysis_out = {
        "version": data.get("version", "V7"),
        "overall_accuracy_pct": round(float(correct_samples / total_samples * 100), 2),
        "total_test_samples": int(total_samples),
        "total_errors": int(error_samples),
        "top_misclassifications": errors,
        "per_class_summary": per_class_summary
    }

    # Save to disk
    json_path = os.path.join(RESULTS_DIR, "confusion_matrix_analysis.json")
    with open(json_path, "w") as f:
        json.dump(analysis_out, f, indent=4)

    txt_path = os.path.join(RESULTS_DIR, "confusion_matrix_analysis.txt")
    with open(txt_path, "w") as f:
        f.write("SPEECH EMOTION RECOGNITION - CONFUSION MATRIX DIAGNOSTIC ANALYSIS\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Model Version:       {data.get('version', 'V7')}\n")
        f.write(f"Total Test Samples:  {total_samples}\n")
        f.write(f"Overall Accuracy:    {correct_samples/total_samples*100:.2f}%\n")
        f.write(f"Total Errors:        {error_samples}\n\n")
        f.write("TOP 10 MISCLASSIFICATION PAIRS:\n")
        f.write("-" * 45 + "\n")
        for rank, err in enumerate(errors[:10], 1):
            f.write(f"{rank:2d}. True: {err['true_emotion']:<10} -> Pred: {err['predicted_as']:<10} | Count: {err['count']:2d} ({err['pct_of_true_class']}%)\n")
        f.write("\n\nPER-CLASS CONFUSION BREAKDOWN:\n")
        f.write("-" * 45 + "\n")
        for cls, info in per_class_summary.items():
            f.write(f"{cls:<10} | Acc: {info['accuracy_pct']:5.1f}% | Primary Confusion: -> {info['primary_confusion']} ({info['confusion_count']} times)\n")

    print(f"\nAnalysis reports saved to:")
    print(f"  - {json_path}")
    print(f"  - {txt_path}")
    print("=" * 65)

    return analysis_out


if __name__ == "__main__":
    analyze_confusion_matrix()
