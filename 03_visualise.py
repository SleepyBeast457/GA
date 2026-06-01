#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 03_visualise.py
# Purpose : STEP 3 — Save individual augmentation images and post-aug statistics.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
For each of the 50 INCLUDE-50 classes (using the first training video):

1.  Saves ALL 30 sampled frames × 4 augmentation variants as individual PNGs:

        outputs/augmentation/per_class/<class_name>/orig/frame_00.png
                                                          frame_01.png
                                                          …
                                                          frame_29.png
                                                    /flip/frame_00.png  …
                                                    /bright/frame_00.png …
                                                    /crop/frame_00.png  …

2.  Saves post-augmentation exploration plots showing how many total samples
    (original + augmented copies) are used in each split:

        outputs/augmentation/post_aug_split_sizes.png
        outputs/augmentation/post_aug_per_class.png
        outputs/augmentation/post_aug_summary.csv

Run
---
    python 03_visualise.py

Prerequisites
-------------
    • Run 01_explore.py to confirm parquet files are accessible.
    • Python packages: opencv-python, matplotlib, pandas, numpy.
"""

import os
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    DATASET_ROOT, PARQUET_TRAIN, PARQUET_VAL, PARQUET_TEST,
    SEQUENCE_LENGTH,
    AUGMENTATION_DIR, AUGMENTATION_PC_DIR,
    EXPLORATION_DIR,
    TRAIN_AUGMENTATIONS, EVAL_AUGMENTATIONS,
    RANDOM_SEED,
)
from data.augmentation import get_all_augmentations
from data.extraction   import sample_frames


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe(label: str) -> str:
    """Return a filesystem-safe version of a class label string."""
    return "".join(c if c.isalnum() or c in " _-." else "_" for c in label).strip()


# ── Individual augmentation images ────────────────────────────────────────────

def save_augmentation_images(
    frames     : np.ndarray,
    class_label: str,
    out_dir    : Path,
    rng        : np.random.Generator,
) -> dict[str, Path]:
    """
    Save all 30 frames × 4 augmentation variants as individual PNG files.

    Directory structure created::

        out_dir / <class_name> / orig   / frame_00.png … frame_29.png
                               / flip   / frame_00.png … frame_29.png
                               / bright / frame_00.png … frame_29.png
                               / crop   / frame_00.png … frame_29.png

    Args:
        frames:      uint8 array (SEQUENCE_LENGTH, H, W, 3) — raw frames.
        class_label: String label (used as top-level subfolder name).
        out_dir:     Root per-class output directory.
        rng:         Seeded Generator for brightness augmentation.

    Returns:
        Dict mapping variant name → Path of its variant directory.
    """
    aug_dict  = get_all_augmentations(frames, TRAIN_AUGMENTATIONS, rng)
    class_dir = out_dir / _safe(class_label)
    variant_dirs: dict[str, Path] = {}

    for variant, aug_frames in aug_dict.items():
        variant_dir = class_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        variant_dirs[variant] = variant_dir

        for i, frame in enumerate(aug_frames):
            img_bgr  = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out_path = variant_dir / f"frame_{i:02d}.png"
            cv2.imwrite(str(out_path), img_bgr)

    return variant_dirs


# ── Post-augmentation statistics ──────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path, label: str) -> None:
    """Save a figure and print a confirmation line."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {label:<50} → {path.name}")


def plot_post_aug_split_sizes(
    df_train: pd.DataFrame,
    df_val  : pd.DataFrame,
    df_test : pd.DataFrame,
    out_dir : Path,
) -> None:
    """
    Bar chart: raw sample counts vs. augmented sample counts per split.

    Training is expanded by len(TRAIN_AUGMENTATIONS) = 4×.
    Val and test stay at 1× (no augmentation to avoid data leakage).

    Args:
        df_train: Training split DataFrame (INCLUDE-50 filtered).
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory where the PNG is saved.
    """
    raw   = [len(df_train), len(df_val), len(df_test)]
    aug   = [
        len(df_train) * len(TRAIN_AUGMENTATIONS),
        len(df_val)   * len(EVAL_AUGMENTATIONS),
        len(df_test)  * len(EVAL_AUGMENTATIONS),
    ]
    splits = ["Train", "Val", "Test"]
    x = np.arange(3)
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_raw = ax.bar(x - w / 2, raw, w, label="Raw (original only)",
                      color="#4C72B0", edgecolor="white")
    bars_aug = ax.bar(x + w / 2, aug, w, label=f"After augmentation (train ×{len(TRAIN_AUGMENTATIONS)})",
                      color="#55A868", edgecolor="white")

    for bar, v in list(zip(bars_raw, raw)) + list(zip(bars_aug, aug)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Number of samples")
    ax.set_title("INCLUDE-50  —  Sample Counts Before vs. After Augmentation", pad=10)
    ax.legend()
    ax.set_ylim(0, max(aug) * 1.15)
    plt.tight_layout()
    _save(fig, out_dir / "post_aug_split_sizes.png", "Post-aug split sizes bar chart")


def plot_post_aug_per_class(
    df_train: pd.DataFrame,
    df_val  : pd.DataFrame,
    df_test : pd.DataFrame,
    out_dir : Path,
) -> None:
    """
    Stacked horizontal bar chart showing augmented sample counts per class × split.

    Train bars represent raw_count × 4 (all four augmentation variants).
    Val / test bars represent raw_count × 1.

    Args:
        df_train: Training split DataFrame.
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory where the PNG is saved.
    """
    all_labels = sorted(df_train["label"].unique())

    train_counts = np.array([
        (df_train["label"] == l).sum() * len(TRAIN_AUGMENTATIONS) for l in all_labels
    ])
    val_counts = np.array([
        (df_val["label"] == l).sum()   * len(EVAL_AUGMENTATIONS)  for l in all_labels
    ])
    test_counts = np.array([
        (df_test["label"] == l).sum()  * len(EVAL_AUGMENTATIONS)  for l in all_labels
    ])

    y = np.arange(len(all_labels))
    fig, ax = plt.subplots(figsize=(10, max(8, len(all_labels) * 0.32)))

    ax.barh(y, train_counts, color="#4C72B0", label=f"Train (×{len(TRAIN_AUGMENTATIONS)} aug)")
    ax.barh(y, val_counts,   left=train_counts,
            color="#DD8452", label="Val (orig only)")
    ax.barh(y, test_counts,  left=train_counts + val_counts,
            color="#55A868", label="Test (orig only)")

    ax.set_yticks(y)
    ax.set_yticklabels(all_labels, fontsize=7)
    ax.set_xlabel("Total samples (after augmentation)")
    ax.set_title("INCLUDE-50  —  Augmented Sample Counts per Class × Split", pad=10)
    ax.legend(loc="lower right")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    _save(fig, out_dir / "post_aug_per_class.png", "Post-aug per-class stacked bar")


def save_post_aug_csv(
    df_train: pd.DataFrame,
    df_val  : pd.DataFrame,
    df_test : pd.DataFrame,
    out_dir : Path,
) -> None:
    """
    Save a CSV table with raw and augmented sample counts per class per split.

    Columns: label | train_raw | train_aug | val_raw | val_aug | test_raw | test_aug | total_aug

    Args:
        df_train: Training split DataFrame.
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory where ``post_aug_summary.csv`` is saved.
    """
    all_labels = sorted(df_train["label"].unique())
    rows = []
    for label in all_labels:
        tr_raw  = int((df_train["label"] == label).sum())
        va_raw  = int((df_val["label"]   == label).sum())
        te_raw  = int((df_test["label"]  == label).sum())
        tr_aug  = tr_raw * len(TRAIN_AUGMENTATIONS)
        va_aug  = va_raw * len(EVAL_AUGMENTATIONS)
        te_aug  = te_raw * len(EVAL_AUGMENTATIONS)
        rows.append({
            "label"     : label,
            "train_raw" : tr_raw,  "train_aug": tr_aug,
            "val_raw"   : va_raw,  "val_aug"  : va_aug,
            "test_raw"  : te_raw,  "test_aug" : te_aug,
            "total_aug" : tr_aug + va_aug + te_aug,
        })

    path = out_dir / "post_aug_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  ✓  post_aug_summary.csv ({len(rows)} rows)  → {path.name}")

    # Print totals to console
    df = pd.DataFrame(rows)
    print(f"\n  ── Augmented dataset totals ──────────────────────────────────────")
    print(f"  Train : {df['train_raw'].sum():>5} raw  →  {df['train_aug'].sum():>5} aug "
          f"(×{len(TRAIN_AUGMENTATIONS)} variants: {', '.join(TRAIN_AUGMENTATIONS)})")
    print(f"  Val   : {df['val_raw'].sum():>5} raw  →  {df['val_aug'].sum():>5} aug "
          f"(×{len(EVAL_AUGMENTATIONS)} variant: {', '.join(EVAL_AUGMENTATIONS)})")
    print(f"  Test  : {df['test_raw'].sum():>5} raw  →  {df['test_aug'].sum():>5} aug "
          f"(×{len(EVAL_AUGMENTATIONS)} variant: {', '.join(EVAL_AUGMENTATIONS)})")
    print(f"  TOTAL : {df['total_aug'].sum():>5} samples used for training pipeline")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_visualisation() -> None:
    """
    Save individual augmentation images for all 50 classes and
    generate post-augmentation exploration plots.

    Reads
    -----
        Parquet training split to find one representative video per class.
        Raw video files from DATASET_ROOT.

    Writes
    ------
        outputs/augmentation/per_class/<class>/<variant>/frame_XX.png
            30 frames × 4 variants = 120 images per class = 6 000 images total.

        outputs/augmentation/post_aug_split_sizes.png
        outputs/augmentation/post_aug_per_class.png
        outputs/augmentation/post_aug_summary.csv
    """
    AUGMENTATION_DIR.mkdir(parents=True, exist_ok=True)
    AUGMENTATION_PC_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(RANDOM_SEED)

    print("\n" + "=" * 70)
    print("  STEP 3 — Augmentation Visualisation")
    print("=" * 70)

    # ── Load all three splits for post-aug stats ──────────────────────────────
    print("\n  Loading parquet splits …")
    dfs = {}
    for name, path in [
        ("Train", PARQUET_TRAIN),
        ("Val",   PARQUET_VAL),
        ("Test",  PARQUET_TEST),
    ]:
        df = pd.read_parquet(path)
        if "include_50" in df.columns:
            df = df[df["include_50"]].copy()
        dfs[name] = df
        print(f"    {name:<6}: {len(df)} samples")

    df_train = dfs["Train"]
    df_val   = dfs["Val"]
    df_test  = dfs["Test"]

    all_labels = sorted(df_train["label"].unique())
    print(f"\n  Found {len(all_labels)} classes.  "
          f"Saving {SEQUENCE_LENGTH} frames × {len(TRAIN_AUGMENTATIONS)} variants "
          f"= {SEQUENCE_LENGTH * len(TRAIN_AUGMENTATIONS)} images per class …\n")

    n_ok, n_fail = 0, 0

    # ── Per-class individual frame images ─────────────────────────────────────
    for label in all_labels:
        rows      = df_train[df_train["label"] == label]
        video_rel = rows.iloc[0]["video_path"]
        video_path= os.path.join(DATASET_ROOT, video_rel)

        try:
            frames = sample_frames(video_path)
            if frames is None:
                raise ValueError("sample_frames returned None")

            variant_dirs = save_augmentation_images(frames, label, AUGMENTATION_PC_DIR, rng)
            n_ok += 1
            print(f"  ✓  {label}")

        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"  ✗  {label}: {exc}")
            n_fail += 1

    # ── Post-augmentation statistics ──────────────────────────────────────────
    print("\n  Generating post-augmentation statistics …")
    plot_post_aug_split_sizes(df_train, df_val, df_test, AUGMENTATION_DIR)
    plot_post_aug_per_class(df_train, df_val, df_test, AUGMENTATION_DIR)
    save_post_aug_csv(df_train, df_val, df_test, AUGMENTATION_DIR)

    print("\n" + "=" * 70)
    print(f"  Step 3 complete!")
    print(f"  Classes done: {n_ok}  |  Failed: {n_fail}")
    print(f"  Images saved: ~{n_ok * SEQUENCE_LENGTH * len(TRAIN_AUGMENTATIONS)} PNGs")
    print(f"  Output dir  : {AUGMENTATION_PC_DIR}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_visualisation()
