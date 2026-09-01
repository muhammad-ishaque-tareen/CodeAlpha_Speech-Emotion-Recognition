"""
Data Splitting and Leakage Prevention Module
============================================
Provides two rigorous splitting strategies for Speech Emotion Recognition:
1. Strategy A: Standard Stratified Random Split (80/20 train/test, stratify=y)
2. Strategy B: Speaker-Independent Split (Group-based on Actor IDs to prevent identity leakage)
"""

import sys
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from pathlib import Path
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATASET_CSV, RANDOM_STATE, TEST_SIZE, VAL_SIZE, EMOTION_CLASSES


def get_dataset_splits(
    X: np.ndarray,
    y: np.ndarray,
    actors: np.ndarray = None,
    strategy: str = "speaker_independent",
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE
) -> Dict[str, Any]:
    """
    Split data into Train, Validation, and Test sets using either:
    - 'random_stratified' (Strategy A)
    - 'speaker_independent' (Strategy B)
    
    Args:
        X: Feature tensor (N, 40, 300, C)
        y: String labels or integer classes (N,)
        actors: Actor IDs or names (N,) - required for speaker_independent
        strategy: 'random_stratified' or 'speaker_independent'
        test_size: Proportion of test samples/groups (default: 0.20)
        val_size: Proportion of train samples/groups for validation (default: 0.20)
        random_state: Fixed random seed for reproducibility
        
    Returns:
        Dict containing X_train, y_train, X_val, y_val, X_test, y_test,
        label_encoder, and split metadata.
    """
    # Ensure labels are encoded consistently with standard EMOTION_CLASSES
    le = LabelEncoder()
    le.fit(EMOTION_CLASSES)
    y_encoded = le.transform(y) if isinstance(y[0], str) else y

    if strategy == "random_stratified":
        # 1. Split into Train+Val vs Test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y_encoded,
            test_size=test_size,
            random_state=random_state,
            stratify=y_encoded
        )

        # 2. Split Train+Val into Train vs Val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=val_size,
            random_state=random_state,
            stratify=y_train_val
        )

        split_info = {
            "strategy": "random_stratified",
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "total_samples": len(X)
        }

    elif strategy == "speaker_independent":
        if actors is None:
            # Try to load actors from dataset.csv
            df = pd.read_csv(DATASET_CSV)
            actors = df["actor"].values

        # 1. GroupSplit for Test set (e.g. 5 actors in test, 19 in train+val)
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(gss_test.split(X, y_encoded, groups=actors))

        X_train_val, y_train_val = X[train_val_idx], y_encoded[train_val_idx]
        actors_train_val = actors[train_val_idx]

        X_test, y_test = X[test_idx], y_encoded[test_idx]
        actors_test = actors[test_idx]

        # 2. GroupSplit for Validation set within train_val
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
        train_idx, val_idx = next(gss_val.split(X_train_val, y_train_val, groups=actors_train_val))

        X_train, y_train = X_train_val[train_idx], y_train_val[train_idx]
        actors_train = actors_train_val[train_idx]

        X_val, y_val = X_train_val[val_idx], y_train_val[val_idx]
        actors_val = actors_train_val[val_idx]

        split_info = {
            "strategy": "speaker_independent",
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "total_samples": len(X),
            "train_actors": sorted(list(set(actors_train))),
            "val_actors": sorted(list(set(actors_val))),
            "test_actors": sorted(list(set(actors_test)))
        }

    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "label_encoder": le,
        "split_info": split_info
    }


if __name__ == "__main__":
    # Test split logic on dataset.csv
    df = pd.read_csv(DATASET_CSV)
    y_dummy = df["emotion"].values
    actors_dummy = df["actor"].values
    X_dummy = np.zeros((len(df), 40, 300, 1), dtype=np.float32)

    print("=" * 60)
    print("TESTING SPLIT STRATEGIES")
    print("=" * 60)

    # Strategy A
    res_a = get_dataset_splits(X_dummy, y_dummy, strategy="random_stratified")
    print("\n[Strategy A: Random Stratified Split]")
    print(f"Train: {res_a['split_info']['train_samples']} samples")
    print(f"Val:   {res_a['split_info']['val_samples']} samples")
    print(f"Test:  {res_a['split_info']['test_samples']} samples")

    # Strategy B
    res_b = get_dataset_splits(X_dummy, y_dummy, actors=actors_dummy, strategy="speaker_independent")
    print("\n[Strategy B: Speaker-Independent Split]")
    print(f"Train: {res_b['split_info']['train_samples']} samples (Actors: {res_b['split_info']['train_actors']})")
    print(f"Val:   {res_b['split_info']['val_samples']} samples (Actors: {res_b['split_info']['val_actors']})")
    print(f"Test:  {res_b['split_info']['test_samples']} samples (Actors: {res_b['split_info']['test_actors']})")
    print("=" * 60)
