#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 06_train_final.py
# Purpose : STEP 6 — Train the BiLSTM with the best GA chromosome to convergence.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
1. Loads the best chromosome from outputs/ga/best_chromosome.json.
2. Loads all three data splits (train / val / test).
3. Builds a BiLSTM model with the GA-optimised hyper-parameters.
4. Trains for up to EPOCHS=100 epochs using:
       ModelCheckpoint  — saves best weights by val_accuracy
       ReduceLROnPlateau — halves LR when val_loss plateaus (patience=5)
       EarlyStopping    — stops when val_loss stalls for 12 epochs
5. Evaluates on the held-out test split.
6. Saves the following outputs to outputs/model/:
       best_effnet_bilstm.h5          ← best model weights
       classes.npy                    ← label array (saved by data loader)
       training_history.png           ← loss + accuracy curves
       confusion_matrix.png           ← 50 × 50 confusion matrix
       classification_report.txt      ← per-class precision / recall / F1
       per_class_metrics.png          ← bar chart of F1-score per class

Fallback
--------
If outputs/ga/best_chromosome.json does not exist (i.e. GA was not run),
the script falls back to the default hyper-parameters defined in config.py.

Run
---
    python 06_train_final.py

Prerequisites
-------------
    • Run 05_ga_search.py (or accept the config.py defaults).
    • Run 04_verify_data.py to confirm features are valid.
"""

import argparse
import os
import sys
import random
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, EarlyStopping,
)
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    BATCH_SIZE, EPOCHS, RANDOM_SEED, GPU_PROFILE, MIXED_PRECISION,
    MODEL_OUTPUT_DIR, MODEL_H5_PATH, GA_BEST_JSON_PATH,
)
from data.loader      import get_all_splits
from ga.chromosome    import load_chromosome
from models.bilstm    import build_model, model_from_chromosome


# ── Plotting helpers ──────────────────────────────────────────────────────────

def plot_training_history(history, out_dir) -> None:
    """
    Save a 2-panel figure: accuracy (left) and loss (right) vs epoch.

    Args:
        history: Keras History object returned by model.fit().
        out_dir: pathlib.Path directory where the PNG is saved.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train", color="#4C72B0", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   color="#DD8452", linewidth=2)
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train", color="#4C72B0", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val",   color="#DD8452", linewidth=2)
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    path = out_dir / "training_history.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓  Training history plot → {path.name}")


def plot_confusion_matrix(cm, class_names, test_acc, out_dir) -> None:
    """
    Save a colour-coded confusion matrix heatmap.

    Args:
        cm:          2-D numpy confusion matrix (true × predicted).
        class_names: List of class label strings.
        test_acc:    Test accuracy float [0, 1] (shown in title).
        out_dir:     Directory where the PNG is saved.
    """
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.3, ax=ax, annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(
        f"Confusion Matrix  —  EfficientNet + BiLSTM  (Test acc: {test_acc * 100:.1f} %)",
        fontsize=14,
    )
    ax.tick_params(axis="both", labelsize=7)
    plt.tight_layout()
    path = out_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  Confusion matrix → {path.name}")


def plot_per_class_f1(report_dict, class_names, out_dir) -> None:
    """
    Save a horizontal bar chart of F1-score per class.

    Bars are coloured by F1 value: green (≥0.9), orange (0.7–0.9), red (<0.7).

    Args:
        report_dict:  Dict returned by sklearn classification_report(..., output_dict=True).
        class_names:  List of class label strings.
        out_dir:      Directory where the PNG is saved.
    """
    f1_scores = [report_dict.get(name, {}).get("f1-score", 0.0) for name in class_names]
    colors    = [
        "#55A868" if f >= 0.9 else ("#DD8452" if f >= 0.7 else "#C44E52")
        for f in f1_scores
    ]

    fig, ax = plt.subplots(figsize=(8, max(6, len(class_names) * 0.28)))
    y_pos = np.arange(len(class_names))
    ax.barh(y_pos, f1_scores, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("F1-Score")
    ax.set_title("Per-Class F1-Score  —  EfficientNet + BiLSTM")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(0, 1.05)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)

    # Colour legend
    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="#55A868", label="F1 ≥ 0.90 (excellent)"),
        Patch(facecolor="#DD8452", label="F1 0.70–0.89 (good)"),
        Patch(facecolor="#C44E52", label="F1 < 0.70 (needs attention)"),
    ]
    ax.legend(handles=legend, fontsize=8, loc="lower right")

    plt.tight_layout()
    path = out_dir / "per_class_metrics.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  Per-class F1 bar chart → {path.name}")


def plot_split_accuracy(metrics: dict, out_dir: Path) -> None:
    """
    Save a grouped bar chart comparing accuracy and loss across train / val / test.

    Args:
        metrics: Dict with keys ``train_acc``, ``val_acc``, ``test_acc``,
                 ``train_loss``, ``val_loss``, ``test_loss``.
        out_dir: Directory where the PNG is saved.
    """
    splits = ["Train", "Val", "Test"]
    accs   = [metrics["train_acc"] * 100, metrics["val_acc"] * 100, metrics["test_acc"] * 100]
    losses = [metrics["train_loss"],       metrics["val_loss"],       metrics["test_loss"]]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy panel
    bars = axes[0].bar(splits, accs, color=colors, edgecolor="white")
    for bar, v in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f"{v:.2f} %", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy  per  Split")
    axes[0].set_ylim(0, 110)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Loss panel
    bars = axes[1].bar(splits, losses, color=colors, edgecolor="white")
    for bar, v in zip(bars, losses):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Loss  per  Split")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("EfficientNet + BiLSTM  —  Train / Val / Test Summary", fontsize=13, y=1.01)
    plt.tight_layout()
    path = out_dir / "split_accuracy_bar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  Split accuracy/loss bar chart → {path.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line flags."""
    parser = argparse.ArgumentParser(
        description="Step 6 — Train (or evaluate) the BiLSTM classifier."
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        default=False,
        help="Skip training and load the existing .h5 model for evaluation only. "
             "Use this to regenerate reports/plots after a crash mid-evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    """Full training and evaluation pipeline for the GA-optimised model."""
    args = parse_args()
    # ── Seeds ─────────────────────────────────────────────────────────────────
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    if MIXED_PRECISION:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
        print("  Mixed precision enabled (float16).")

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  STEP 6 — Final Model Training")
    print("=" * 70)

    # ── Load chromosome ───────────────────────────────────────────────────────
    if GA_BEST_JSON_PATH.exists():
        print(f"\n  Loading GA best chromosome from {GA_BEST_JSON_PATH.name} …")
        chromosome = load_chromosome(GA_BEST_JSON_PATH)
        print("  Chromosome:")
        for k, v in chromosome.items():
            print(f"    {k:<20} : {v}")
    else:
        print("\n  [WARNING] GA chromosome not found.  Using config.py defaults.")
        chromosome = None

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n  Loading data splits …")
    X_train, y_train, X_val, y_val, X_test, y_test, classes = get_all_splits(verbose=True)
    class_names = [str(c) for c in classes]

    # ── Build / Load model ────────────────────────────────────────────────────
    if args.eval_only:
        # Load the already-saved best model — skip all training
        if not MODEL_H5_PATH.exists():
            raise FileNotFoundError(
                f"--eval-only requested but no saved model found at {MODEL_H5_PATH}\n"
                "Run without --eval-only first to train the model."
            )
        print(f"\n  [--eval-only] Loading saved model from {MODEL_H5_PATH.name} …")
        model = tf.keras.models.load_model(str(MODEL_H5_PATH))
        history = None   # no history to plot
    else:
        print("\n  Building model …")
        if chromosome is not None:
            model = model_from_chromosome(chromosome)
        else:
            model = build_model()

        model.summary()

        # ── Callbacks ─────────────────────────────────────────────────────────
        callbacks = [
            ModelCheckpoint(
                str(MODEL_H5_PATH),
                save_best_only=True,
                monitor="val_accuracy",
                mode="max",
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1,
            ),
            EarlyStopping(
                monitor="val_loss",
                patience=12,
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        # ── Train ─────────────────────────────────────────────────────────────
        print(f"\n  Training for up to {EPOCHS} epochs  (batch size = {BATCH_SIZE}) …\n")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

    # ── Evaluate on ALL three splits ──────────────────────────────────────────
    print("\n  Evaluating on all splits …")
    train_loss, train_acc = model.evaluate(X_train, y_train, batch_size=BATCH_SIZE, verbose=0)
    val_loss,   val_acc   = model.evaluate(X_val,   y_val,   batch_size=BATCH_SIZE, verbose=0)
    test_loss,  test_acc  = model.evaluate(X_test,  y_test,  batch_size=BATCH_SIZE, verbose=0)

    print(f"\n  {'Split':<8} {'Accuracy':>12}  {'Loss':>10}")
    print(f"  {'-'*35}")
    print(f"  {'Train':<8} {train_acc*100:>11.2f} %  {train_loss:>10.4f}")
    print(f"  {'Val':<8} {val_acc*100:>11.2f} %  {val_loss:>10.4f}")
    print(f"  {'Test':<8} {test_acc*100:>11.2f} %  {test_loss:>10.4f}")

    # ── Predictions ───────────────────────────────────────────────────────────
    y_probs = model.predict(X_test, verbose=0)
    y_pred  = np.argmax(y_probs, axis=1)

    # ── Resolve labels present in the test set ────────────────────────────────
    # Some classes may have zero test samples (small dataset edge case).
    # sklearn requires target_names length == number of unique labels in
    # y_test ∪ y_pred, so we derive the exact set and filter class_names.
    test_labels      = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
    test_class_names = [class_names[i] for i in test_labels]

    absent = set(range(len(class_names))) - set(test_labels)
    if absent:
        absent_names = [class_names[i] for i in sorted(absent)]
        print(f"\n  ⚠  {len(absent)} class(es) absent from test split "
              f"(will not appear in report): {absent_names}")

    # ── Classification report ─────────────────────────────────────────────────
    report_str  = classification_report(
        y_test, y_pred,
        labels=test_labels,
        target_names=test_class_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test, y_pred,
        labels=test_labels,
        target_names=test_class_names,
        zero_division=0,
        output_dict=True,
    )

    report_path = MODEL_OUTPUT_DIR / "classification_report.txt"
    with open(report_path, "w") as fh:
        fh.write("Model : EfficientNet + BiLSTM  (GA-optimised)\n")
        fh.write(f"GPU profile  : {GPU_PROFILE}\n")
        fh.write(f"Train accuracy: {train_acc:.4f}  ({train_acc * 100:.2f} %)\n")
        fh.write(f"Val accuracy  : {val_acc:.4f}  ({val_acc   * 100:.2f} %)\n")
        fh.write(f"Test accuracy : {test_acc:.4f}  ({test_acc  * 100:.2f} %)\n\n")
        if chromosome:
            fh.write("Best GA chromosome:\n")
            for k, v in chromosome.items():
                fh.write(f"  {k:<20}: {v}\n")
            fh.write("\n")
        fh.write(report_str)
    print(f"  ✓  Classification report → {report_path.name}")
    print("\n" + report_str)

    # ── Save metrics JSON ─────────────────────────────────────────────────────────────────
    import json
    metrics = {
        "model"        : "EfficientNetB0 + BiLSTM (GA-optimised)",
        "gpu_profile"  : GPU_PROFILE,
        "chromosome"   : chromosome,
        "train_acc"    : float(train_acc),
        "val_acc"      : float(val_acc),
        "test_acc"     : float(test_acc),
        "train_loss"   : float(train_loss),
        "val_loss"     : float(val_loss),
        "test_loss"    : float(test_loss),
        "n_classes"    : len(class_names),
        "n_test_classes": len(test_class_names),
        "absent_classes": [class_names[i] for i in sorted(absent)] if absent else [],
        "per_class_f1" : {
            name: round(report_dict.get(name, {}).get("f1-score", 0.0), 4)
            for name in test_class_names
        },
    }
    metrics_path = MODEL_OUTPUT_DIR / "metrics_summary.json"
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"  ✓  Metrics JSON             → {metrics_path.name}")

    # ── Save plots ────────────────────────────────────────────────────────────────
    print("\n  Saving output plots …")
    if history is not None:
        plot_training_history(history, MODEL_OUTPUT_DIR)
    else:
        print("  (Skipping training history plot — eval-only mode)")
    plot_confusion_matrix(
        confusion_matrix(y_test, y_pred, labels=test_labels),
        test_class_names, test_acc, MODEL_OUTPUT_DIR,
    )
    plot_per_class_f1(report_dict, test_class_names, MODEL_OUTPUT_DIR)
    plot_split_accuracy(metrics, MODEL_OUTPUT_DIR)

    # ── Done ──────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  Step 6 complete!")
    print(f"  Train: {train_acc*100:.2f} %   Val: {val_acc*100:.2f} %   Test: {test_acc*100:.2f} %")
    print(f"  All outputs in: {MODEL_OUTPUT_DIR}")
    print(f"  Saved files:")
    for f in sorted(MODEL_OUTPUT_DIR.glob("*")):
        print(f"    {f.name}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
