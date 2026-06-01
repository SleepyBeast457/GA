# ═══════════════════════════════════════════════════════════════════════════════
# data/loader.py
# Purpose : Load pre-extracted .npy feature files into train/val/test arrays.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Reads
-----
    Parquet splits  (config.PARQUET_TRAIN / PARQUET_VAL / PARQUET_TEST)
    .npy feature files in EFFNET_FEATURES_DIR/<label>/<stem>_<variant>.npy

Writes
------
    outputs/model/classes.npy   ← saved automatically every time this module
                                  is called; required by all inference scripts.

Returned arrays
---------------
    X : float32, shape (N, SEQUENCE_LENGTH, EFFNET_FEATURE_DIM) = (N, 30, 1280)
    y : int32,   shape (N,)  — integer class indices (LabelEncoder output)

Augmentation loading policy (no data leakage)
----------------------------------------------
    Training split  → load ALL variants (TRAIN_AUGMENTATIONS)
    Val / Test      → load ONLY "orig"  (EVAL_AUGMENTATIONS)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import (
    PARQUET_TRAIN, PARQUET_VAL, PARQUET_TEST,
    EFFNET_FEATURES_DIR,
    SEQUENCE_LENGTH, EFFNET_FEATURE_DIM,
    TRAIN_AUGMENTATIONS, EVAL_AUGMENTATIONS,
    MODEL_OUTPUT_DIR, CLASSES_NPY_PATH,
)


# ── Low-level loader ──────────────────────────────────────────────────────────

def load_split(
    parquet_path: str | Path,
    augmentations: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load EfficientNet feature vectors for all videos in one parquet split.

    For each row in the parquet file, it looks up the corresponding ``.npy``
    file(s) in ``EFFNET_FEATURES_DIR`` and stacks them into arrays.

    Args:
        parquet_path:  Path to the parquet file for this split.
        augmentations: List of variant names to load.  For training this
                       should be all four variants; for val/test just ``["orig"]``.

    Returns:
        X : float32 array of shape (N, SEQUENCE_LENGTH, EFFNET_FEATURE_DIM).
        y : string  array of shape (N,) with raw label strings.
            (These are converted to integer indices by ``get_all_splits``.)

    Warns:
        UserWarning: For each ``.npy`` file that is missing from disk.
    """
    df = pd.read_parquet(parquet_path)

    # Filter to INCLUDE-50 subset
    if "include_50" in df.columns:
        df = df[df["include_50"]].copy()

    X: list[np.ndarray] = []
    y: list[str]        = []
    missing = 0

    for _, row in df.iterrows():
        label = str(row["label"])
        stem  = Path(row["video_path"]).stem

        for variant in augmentations:
            npy_path = Path(EFFNET_FEATURES_DIR) / label / f"{stem}_{variant}.npy"

            if not npy_path.exists():
                missing += 1
                continue

            features = np.load(str(npy_path))   # (30, 1280)

            # Validate shape before appending
            if features.shape != (SEQUENCE_LENGTH, EFFNET_FEATURE_DIM):
                warnings.warn(
                    f"Unexpected shape {features.shape} for {npy_path.name} "
                    f"(expected ({SEQUENCE_LENGTH}, {EFFNET_FEATURE_DIM})). Skipping."
                )
                missing += 1
                continue

            X.append(features)
            y.append(label)

    if missing > 0:
        warnings.warn(
            f"{missing} feature file(s) missing or invalid. "
            "Run 02_extract_features.py to generate them."
        )

    return np.array(X, dtype=np.float32), np.array(y, dtype=str)


# ── High-level entry point ────────────────────────────────────────────────────

def get_all_splits(
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all three splits and return ready-to-use arrays with integer labels.

    This is the single function you should call from training and GA scripts.
    It also saves ``classes.npy`` automatically so inference scripts can
    reconstruct the label mapping without re-loading the dataset.

    Args:
        verbose: Print shape table and class info if True.

    Returns:
        X_train : float32 (N_train, 30, 1280)
        y_train : int32   (N_train,)
        X_val   : float32 (N_val,   30, 1280)
        y_val   : int32   (N_val,)
        X_test  : float32 (N_test,  30, 1280)
        y_test  : int32   (N_test,)
        classes : str     (NUM_CLASSES,)  — class name at each integer index
    """
    if verbose:
        print("\n  Loading training split  (all augmentations) …")
    X_train, y_train_str = load_split(PARQUET_TRAIN, TRAIN_AUGMENTATIONS)

    if verbose:
        print("  Loading validation split (orig only) …")
    X_val, y_val_str = load_split(PARQUET_VAL, EVAL_AUGMENTATIONS)

    if verbose:
        print("  Loading test split       (orig only) …")
    X_test, y_test_str = load_split(PARQUET_TEST, EVAL_AUGMENTATIONS)

    # ── Encode string labels → integers ──────────────────────────────────────
    encoder = LabelEncoder()
    encoder.fit(y_train_str)          # fit only on training labels

    y_train = encoder.transform(y_train_str).astype(np.int32)
    y_val   = encoder.transform(y_val_str).astype(np.int32)
    y_test  = encoder.transform(y_test_str).astype(np.int32)

    classes: np.ndarray = encoder.classes_

    # ── Save classes.npy (always, so inference scripts are never broken) ──────
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(CLASSES_NPY_PATH), classes)
    if verbose:
        print(f"\n  ✓  classes.npy saved → {CLASSES_NPY_PATH}")

    # ── Print shape table ─────────────────────────────────────────────────────
    if verbose:
        print("\n  ┌─────────────────────────────────────────────────────────┐")
        print("  │  Split     X shape                      y shape        │")
        print("  ├─────────────────────────────────────────────────────────┤")
        for name, X, y in [
            ("Train",      X_train, y_train),
            ("Validation", X_val,   y_val),
            ("Test",       X_test,  y_test),
        ]:
            print(f"  │  {name:<11} {str(X.shape):<28}   {str(y.shape):<14} │")
        print("  └─────────────────────────────────────────────────────────┘")
        print(f"\n  Classes ({len(classes)}): {list(classes[:5])} … "
              f"{list(classes[-3:])}")

    return X_train, y_train, X_val, y_val, X_test, y_test, classes
