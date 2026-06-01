#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 04_verify_data.py
# Purpose : STEP 4 — Load all extracted features and validate their shapes.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
1. Calls data.loader.get_all_splits() to load all three splits into memory.
2. Verifies that every array has the expected shape (N, 30, 1280).
3. Prints a detailed shape / dtype / memory table.
4. Saves classes.npy (this happens automatically inside get_all_splits).
5. Reports any label encoding issues or shape mismatches.

Run
---
    python 04_verify_data.py

This is a lightweight sanity check — it does NOT load TensorFlow or any GPU
resources.  Use it to confirm that feature extraction (step 2) completed
correctly before committing to the GA search (step 5).

Expected output (example)
--------------------------
    ┌──────────────────────────────────────────────────────────────┐
    │  Split     X shape                      y shape             │
    ├──────────────────────────────────────────────────────────────┤
    │  Train     (2400, 30, 1280)             (2400,)             │
    │  Validation (320, 30, 1280)             (320,)              │
    │  Test       (192, 30, 1280)             (192,)              │
    └──────────────────────────────────────────────────────────────┘
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from config import SEQUENCE_LENGTH, EFFNET_FEATURE_DIM, NUM_CLASSES
from data.loader import get_all_splits


def verify() -> None:
    """
    Load all splits and run shape / dtype / range assertions.

    Prints a summary table and raises ``AssertionError`` if any check fails.
    """
    print("\n" + "=" * 70)
    print("  STEP 4 — Data Verification")
    print("=" * 70 + "\n")

    X_train, y_train, X_val, y_val, X_test, y_test, classes = get_all_splits(verbose=True)

    # ── Shape checks ──────────────────────────────────────────────────────────
    print("\n  Running shape assertions …")

    for name, X, y in [
        ("Train",      X_train, y_train),
        ("Validation", X_val,   y_val),
        ("Test",       X_test,  y_test),
    ]:
        assert X.ndim == 3, f"{name} X: expected 3 dims, got {X.ndim}"
        assert X.shape[1] == SEQUENCE_LENGTH, (
            f"{name} X: expected seq_len={SEQUENCE_LENGTH}, got {X.shape[1]}"
        )
        assert X.shape[2] == EFFNET_FEATURE_DIM, (
            f"{name} X: expected feat_dim={EFFNET_FEATURE_DIM}, got {X.shape[2]}"
        )
        assert X.dtype == np.float32, f"{name} X: expected float32, got {X.dtype}"
        assert y.ndim  == 1, f"{name} y: expected 1-D, got {y.ndim}"
        assert len(X) == len(y), f"{name}: X and y length mismatch"
        print(f"  ✓  {name:<12} shape check passed")

    # ── Label checks ──────────────────────────────────────────────────────────
    print("\n  Running label checks …")
    all_y   = np.concatenate([y_train, y_val, y_test])
    n_cls   = len(classes)
    assert n_cls <= NUM_CLASSES, (
        f"Found {n_cls} classes but NUM_CLASSES={NUM_CLASSES}"
    )
    assert all_y.min() >= 0 and all_y.max() < n_cls, (
        f"Label range [{all_y.min()}, {all_y.max()}] out of bounds for {n_cls} classes"
    )
    print(f"  ✓  {n_cls} classes, label range [{all_y.min()}, {all_y.max()}]")

    # ── Value range ───────────────────────────────────────────────────────────
    print("\n  Checking feature value ranges …")
    for name, X in [("Train", X_train), ("Val", X_val), ("Test", X_test)]:
        fmin, fmax, fmean = X.min(), X.max(), X.mean()
        print(f"  {name:<8} min={fmin:.4f}  max={fmax:.4f}  mean={fmean:.4f}")

    # ── Memory usage ──────────────────────────────────────────────────────────
    print("\n  Memory footprint:")
    total_mb = 0.0
    for name, arr in [
        ("X_train", X_train), ("y_train", y_train),
        ("X_val",   X_val),   ("y_val",   y_val),
        ("X_test",  X_test),  ("y_test",  y_test),
    ]:
        mb = arr.nbytes / 1024 / 1024
        total_mb += mb
        print(f"    {name:<10} {str(arr.shape):<28}  {mb:7.1f} MB")
    print(f"    {'TOTAL':<10} {'':28}  {total_mb:7.1f} MB")

    print("\n" + "=" * 70)
    print("  Step 4 complete!  All checks passed.  Ready for GA search.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    verify()
