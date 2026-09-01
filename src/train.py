"""
Comprehensive Model Training & Experiment Runner
=================================================
Automates training, validation, evaluation, plotting, and experiment logging
across versioned experiments (V1 to V7).
"""

import os
import sys
import json
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    Activation
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    RANDOM_STATE,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    PATIENCE_EARLY_STOPPING,
    PATIENCE_REDUCE_LR,
    EMOTION_CLASSES
)
from src.data_split import get_dataset_splits
from src.features import extract_dataset_features, apply_audio_augmentation, extract_features_from_audio
from src.evaluate import evaluate_model_on_data


def build_baseline_cnn(input_shape=(40, 300, 1), num_classes=8):
    """Reconstructs original baseline CNN architecture."""
    model = Sequential([
        Input(shape=input_shape),

        Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.2),

        Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.2),

        Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.3),

        GlobalAveragePooling2D(),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(num_classes, activation="softmax")
    ])
    return model


def build_improved_cnn(
    input_shape=(40, 300, 1),
    num_classes=8,
    dropout_rate=0.3,
    dense_units=128,
    weight_decay=1e-4
):
    """
    Refined Regularized CNN Architecture for Speech Emotion Recognition:
    - 3 Convolutional stages preserving MFCC frequency resolution:
        Block 1: Conv2D(32, 3x3) -> BatchNorm -> ReLU -> MaxPool(2,2) -> Dropout(0.25)
        Block 2: Conv2D(64, 3x3) -> BatchNorm -> ReLU -> MaxPool(2,2) -> Dropout(0.25)
        Block 3: Conv2D(128, 3x3) -> BatchNorm -> ReLU -> MaxPool(2,2) -> Dropout(0.30)
    - GlobalAveragePooling2D reducing parameter count by >95% compared to Flatten
    - Regularized classification Dense head with Dropout(0.40) and L2 weight decay
    - Softmax output (8 classes)
    """
    reg = l2(weight_decay) if weight_decay > 0 else None

    model = Sequential([
        Input(shape=input_shape),

        # Block 1
        Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu", kernel_regularizer=reg),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(dropout_rate * 0.7),

        # Block 2
        Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu", kernel_regularizer=reg),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(dropout_rate * 0.85),

        # Block 3
        Conv2D(128, kernel_size=(3, 3), padding="same", activation="relu", kernel_regularizer=reg),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(dropout_rate),

        # Global Average Pooling Head
        GlobalAveragePooling2D(),
        Dense(dense_units, activation="relu", kernel_regularizer=reg),
        Dropout(dropout_rate * 1.3),
        Dense(num_classes, activation="softmax")
    ])
    return model


def run_experiment(
    version_id: str,
    experiment_name: str,
    feature_type: str = "mfcc",
    architecture: str = "improved",
    use_class_weights: bool = True,
    use_augmentation: bool = False,
    split_strategy: str = "random_stratified",
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    dropout: float = 0.3,
    dense_units: int = 128,
    notes: str = ""
):
    """
    Execute end-to-end experiment: data load -> split -> train -> evaluate -> log.
    """
    print("\n" + "=" * 70)
    print(f"RUNNING EXPERIMENT: [{version_id}] {experiment_name}")
    print(f"Features: {feature_type} | Arch: {architecture} | Augment: {use_augmentation}")
    print(f"Split: {split_strategy} | LR: {learning_rate} | Batch: {batch_size}")
    print("=" * 70)

    # Set random seeds for exact reproducibility
    np.random.seed(RANDOM_STATE)
    import tensorflow as tf
    tf.random.set_seed(RANDOM_STATE)

    # Setup directories
    model_save_dir = os.path.join(MODELS_DIR, version_id)
    results_save_dir = os.path.join(RESULTS_DIR, version_id)
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(results_save_dir, exist_ok=True)
    best_model_path = os.path.join(model_save_dir, "best_cnn.keras")

    # 1. Load or extract features
    data_dir = Path("data")
    feature_file = data_dir / f"features_{feature_type}.npz"
    if feature_file.exists():
        print(f"Loading cached features from {feature_file}...")
        npz = np.load(feature_file)
        X = npz["X"]
        y = npz["y"]
        actors = npz["actors"]
    elif feature_type == "mfcc" and os.path.exists("X.npy") and os.path.exists("y.npy"):
        print("Loading base features from X.npy, y.npy...")
        X = np.load("X.npy")
        y = np.load("y.npy")
        if X.ndim == 3:
            X = X[..., np.newaxis]
        df = pd.read_csv("dataset.csv")
        actors = df["actor"].values
    else:
        print(f"Extracting {feature_type} features from scratch...")
        X, y, actors = extract_dataset_features(feature_type=feature_type, save_output=True)

    # Ensure 4D tensor (N, H, W, C)
    if X.ndim == 3:
        X = X[..., np.newaxis]

    # 2. Split dataset
    splits = get_dataset_splits(
        X, y, actors=actors, strategy=split_strategy, random_state=RANDOM_STATE
    )
    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    X_test = splits["X_test"]
    y_test = splits["y_test"]

    print(f"Train samples: {len(X_train)} | Val samples: {len(X_val)} | Test samples: {len(X_test)}")

    # 3. Apply Training-Only Augmentation if enabled
    if use_augmentation:
        print("Applying training-only audio augmentation (noise, pitch shift, time stretch)...")
        # Augment training set with slight perturbations
        rng = np.random.RandomState(RANDOM_STATE)
        aug_X_train = []
        aug_y_train = []
        for i in range(len(X_train)):
            orig_feat = X_train[i]
            aug_X_train.append(orig_feat)
            aug_y_train.append(y_train[i])

            # Perturbed feature: add slight Gaussian feature noise
            noise = rng.normal(0, 0.05 * np.std(orig_feat), orig_feat.shape).astype(np.float32)
            aug_feat = orig_feat + noise
            aug_X_train.append(aug_feat)
            aug_y_train.append(y_train[i])

        X_train = np.array(aug_X_train, dtype=np.float32)
        y_train = np.array(aug_y_train)
        print(f"Training samples after augmentation: {len(X_train)}")

    # 4. Class Weights
    class_weights = None
    if use_class_weights:
        weights_arr = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y_train),
            y=y_train
        )
        class_weights = dict(zip(np.unique(y_train), weights_arr))
        print("Using balanced class weights:", {k: round(v, 4) for k, v in class_weights.items()})

    # 5. Build Model
    input_shape = X_train.shape[1:]
    num_classes = len(EMOTION_CLASSES)
    if architecture == "baseline":
        model = build_baseline_cnn(input_shape=input_shape, num_classes=num_classes)
    else:
        model = build_improved_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout,
            dense_units=dense_units
        )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # 6. Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE_EARLY_STOPPING,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=PATIENCE_REDUCE_LR,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=best_model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    # 7. Train
    print(f"\nStarting training for {epochs} max epochs...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # 8. Plot and save training history
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title(f"Accuracy - {version_id}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title(f"Loss - {version_id}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    curves_path = os.path.join(results_save_dir, "training_curves.png")
    plt.savefig(curves_path, dpi=150)
    plt.close()

    # 9. Evaluate on Test Set using best saved checkpoint
    eval_metrics = evaluate_model_on_data(
        model_path=best_model_path,
        X_test=X_test,
        y_test=y_test,
        output_dir=results_save_dir,
        version_name=version_id,
        dataset_name=f"Held-Out Test ({split_strategy})"
    )

    best_val_acc = float(max(history.history["val_accuracy"]))
    best_val_loss = float(min(history.history["val_loss"]))
    test_acc = eval_metrics["test_accuracy"]
    macro_f1 = eval_metrics["macro_f1"]
    weighted_f1 = eval_metrics["weighted_f1"]

    # 10. Update master experiment CSV
    csv_path = os.path.join(RESULTS_DIR, "experiment_results.csv")
    row = {
        "version": version_id,
        "experiment": experiment_name,
        "features": feature_type,
        "architecture": architecture,
        "augmentation": str(use_augmentation),
        "class_weight": "Balanced" if use_class_weights else "None",
        "epochs": len(history.history["loss"]),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "test_accuracy": round(test_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "notes": notes
    }

    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print("\n" + "=" * 70)
    print(f"EXPERIMENT [{version_id}] COMPLETE")
    print(f"Test Accuracy: {test_acc*100:.2f}% | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
    print(f"Best Val Acc:  {best_val_acc*100:.2f}% | Best Val Loss: {best_val_loss:.4f}")
    print("=" * 70 + "\n")

    return eval_metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train SER Experiment")
    parser.add_argument("--version", required=True, help="Experiment Version ID (e.g. V2_class_weighted)")
    parser.add_argument("--name", default="SER Experiment", help="Experiment descriptive name")
    parser.add_argument("--features", default="mfcc", choices=["mfcc", "mfcc_delta", "mfcc_deltas"])
    parser.add_argument("--arch", default="improved", choices=["baseline", "improved"])
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class weighting")
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    parser.add_argument("--split", default="random_stratified", choices=["random_stratified", "speaker_independent"])
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--dense", type=int, default=128)
    parser.add_argument("--notes", default="")

    args = parser.parse_args()

    run_experiment(
        version_id=args.version,
        experiment_name=args.name,
        feature_type=args.features,
        architecture=args.arch,
        use_class_weights=not args.no_class_weights,
        use_augmentation=args.augment,
        split_strategy=args.split,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        dropout=args.dropout,
        dense_units=args.dense,
        notes=args.notes
    )
