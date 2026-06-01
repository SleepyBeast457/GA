# ═══════════════════════════════════════════════════════════════════════════════
# data/exploration.py
# Purpose : Load the INCLUDE-50 parquet splits and produce EDA outputs.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Reads
-----
    config.PARQUET_TRAIN / PARQUET_VAL / PARQUET_TEST

Writes
------
    outputs/exploration/
        bar_split_sizes.png
        bar_class_distribution.png
        bar_category_distribution.png
        pie_category_split.png
        heatmap_class_split.png
        dataset_summary.csv
    outputs/exploration/per_class/
        <class_name>_split_bar.png   (one file per class, 50 total)
"""

import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe on headless machines
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import seaborn as sns

from config import (
    PARQUET_TRAIN, PARQUET_VAL, PARQUET_TEST,
    EXPLORATION_DIR, EXPLORATION_PC_DIR,
)

# ── Plot style ────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
PALETTE = sns.color_palette("Set2", 20)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the three INCLUDE parquet files and filter each to INCLUDE-50.

    Returns:
        (df_train, df_val, df_test) — DataFrames containing only the 50
        word-sign classes flagged by the ``include_50`` column.

    Raises:
        FileNotFoundError: If any parquet file does not exist on disk.
    """
    for path in (PARQUET_TRAIN, PARQUET_VAL, PARQUET_TEST):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Parquet file not found: {path}")

    df_train = pd.read_parquet(PARQUET_TRAIN)
    df_val   = pd.read_parquet(PARQUET_VAL)
    df_test  = pd.read_parquet(PARQUET_TEST)

    # Filter to INCLUDE-50 subset
    for df, name in [(df_train, "train"), (df_val, "val"), (df_test, "test")]:
        if "include_50" not in df.columns:
            warnings.warn(
                f"'include_50' column not found in {name} split — "
                "processing all classes."
            )

    df_train = df_train[df_train["include_50"]].copy() if "include_50" in df_train.columns else df_train
    df_val   = df_val[df_val["include_50"]].copy()     if "include_50" in df_val.columns   else df_val
    df_test  = df_test[df_test["include_50"]].copy()   if "include_50" in df_test.columns  else df_test

    print(
        f"  INCLUDE-50 sizes →  "
        f"Train: {len(df_train):>5}  |  "
        f"Val:   {len(df_val):>4}  |  "
        f"Test:  {len(df_test):>4}"
    )
    return df_train, df_val, df_test


# ── Global plots ──────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path, label: str) -> None:
    """Save a matplotlib figure and print a confirmation line."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {label:45s} → {path.name}")


def plot_split_sizes(
    df_train: pd.DataFrame,
    df_val  : pd.DataFrame,
    df_test : pd.DataFrame,
    out_dir : Path,
) -> None:
    """
    Bar chart: number of samples in each dataset split.

    Args:
        df_train: Training split DataFrame.
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory where the PNG will be saved.
    """
    counts = [len(df_train), len(df_val), len(df_test)]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Train", "Validation", "Test"], counts,
                  color=colors, width=0.4, edgecolor="white", linewidth=0.8)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(n), ha="center", va="bottom", fontweight="bold")
    ax.set_title("INCLUDE-50  —  Sample Counts per Split", pad=12)
    ax.set_ylabel("Number of samples")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    _save(fig, out_dir / "bar_split_sizes.png", "Split sizes bar chart")


def plot_class_distribution(df_train: pd.DataFrame, out_dir: Path) -> None:
    """
    Horizontal bar chart of per-class training-sample counts, sorted descending.

    Args:
        df_train: Training split DataFrame.
        out_dir:  Directory where the PNG will be saved.
    """
    counts = df_train["label"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 14))
    ax.barh(counts.index, counts.values, color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.axvline(counts.mean(), color="red", linestyle="--", linewidth=1.2,
               label=f"Mean = {counts.mean():.1f}")
    ax.set_title("INCLUDE-50  —  Training Samples per Class", pad=10)
    ax.set_xlabel("Number of training samples")
    ax.legend()
    plt.tight_layout()
    _save(fig, out_dir / "bar_class_distribution.png", "Class distribution bar chart")


def plot_category_distribution(df_train: pd.DataFrame, out_dir: Path) -> None:
    """
    Bar chart of training-sample counts per parent category.

    Args:
        df_train: Training split DataFrame.
        out_dir:  Directory where the PNG will be saved.
    """
    cat_counts = df_train["parent_label"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(cat_counts)), cat_counts.values,
                  color=PALETTE[: len(cat_counts)], edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, cat_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(v), ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(cat_counts)))
    ax.set_xticklabels(cat_counts.index, rotation=40, ha="right", fontsize=9)
    ax.set_title("INCLUDE-50  —  Training Samples per Category", pad=10)
    ax.set_ylabel("Count")
    plt.tight_layout()
    _save(fig, out_dir / "bar_category_distribution.png", "Category distribution bar chart")


def plot_category_pie(df_train: pd.DataFrame, out_dir: Path) -> None:
    """
    Pie chart showing proportional category breakdown in the training set.

    Args:
        df_train: Training split DataFrame.
        out_dir:  Directory where the PNG will be saved.
    """
    cat_counts = df_train["parent_label"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        cat_counts.values, labels=cat_counts.index,
        autopct="%1.1f%%", colors=PALETTE[: len(cat_counts)],
        startangle=140, pctdistance=0.82,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for t in autotexts:
        t.set_fontsize(8)
    ax.set_title("INCLUDE-50  —  Training Category Distribution", pad=14)
    plt.tight_layout()
    _save(fig, out_dir / "pie_category_split.png", "Category pie chart")


def plot_class_split_heatmap(
    df_train: pd.DataFrame,
    df_val  : pd.DataFrame,
    df_test : pd.DataFrame,
    out_dir : Path,
) -> None:
    """
    Heatmap of sample count per class × split.

    Args:
        df_train: Training split DataFrame.
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory where the PNG will be saved.
    """
    df_all = pd.concat([
        df_train.assign(split="Train"),
        df_val.assign(split="Validation"),
        df_test.assign(split="Test"),
    ])
    heat = (
        df_all.pivot_table(index="label", columns="split",
                           values="video_path", aggfunc="count")
              .fillna(0)[["Train", "Validation", "Test"]]
    )
    fig, ax = plt.subplots(figsize=(6, 22))
    sns.heatmap(heat, annot=True, fmt=".0f", cmap="YlGnBu",
                linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.4},
                annot_kws={"size": 7})
    ax.set_title("INCLUDE-50  —  Samples per Class × Split", pad=10)
    ax.set_xlabel("Split")
    ax.set_ylabel("Class label")
    ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    _save(fig, out_dir / "heatmap_class_split.png", "Class × split heatmap")


# ── Per-class plots ───────────────────────────────────────────────────────────

def plot_per_class_splits(
    df_train : pd.DataFrame,
    df_val   : pd.DataFrame,
    df_test  : pd.DataFrame,
    out_dir  : Path,
) -> None:
    """
    Save one bar chart per class showing its train / val / test sample counts.

    Output files: ``<out_dir>/<class_name>_split_bar.png`` (50 files).

    Args:
        df_train: Training split DataFrame.
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory for per-class PNGs.
    """
    all_labels = sorted(df_train["label"].unique())
    print(f"  Saving per-class split bars ({len(all_labels)} files) …")

    for label in all_labels:
        n_train = (df_train["label"] == label).sum()
        n_val   = (df_val["label"]   == label).sum()
        n_test  = (df_test["label"]  == label).sum()

        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(["Train", "Val", "Test"],
                      [n_train, n_val, n_test],
                      color=["#4C72B0", "#DD8452", "#55A868"],
                      width=0.4, edgecolor="white")
        for bar, v in zip(bars, [n_train, n_val, n_test]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    str(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(f"Class: {label}", fontsize=11)
        ax.set_ylabel("Samples")
        ax.set_ylim(0, max(n_train, n_val, n_test) * 1.3 + 1)
        plt.tight_layout()

        # Sanitise class name for use as a filename
        safe_name = "".join(c if c.isalnum() or c in " _-." else "_" for c in label).strip()
        _save(fig, out_dir / f"{safe_name}_split_bar.png", f"  {label}")

    print(f"  ✓  {len(all_labels)} per-class plots saved to {out_dir}")


# ── Summary CSV ───────────────────────────────────────────────────────────────

def save_summary_csv(
    df_train : pd.DataFrame,
    df_val   : pd.DataFrame,
    df_test  : pd.DataFrame,
    out_dir  : Path,
) -> None:
    """
    Save a tidy CSV table with row counts per (parent_label, label, split).

    Args:
        df_train: Training split DataFrame.
        df_val:   Validation split DataFrame.
        df_test:  Test split DataFrame.
        out_dir:  Directory where ``dataset_summary.csv`` will be saved.
    """
    df_all = pd.concat([
        df_train.assign(split="Train"),
        df_val.assign(split="Validation"),
        df_test.assign(split="Test"),
    ])
    summary = (
        df_all.groupby(["parent_label", "label", "split"])
              .size()
              .reset_index(name="count")
              .sort_values(["parent_label", "label", "split"])
    )
    path = out_dir / "dataset_summary.csv"
    summary.to_csv(path, index=False)
    print(f"  ✓  dataset_summary.csv ({len(summary)} rows) → {path.name}")


# ── Public entry point ────────────────────────────────────────────────────────

def run_exploration() -> None:
    """
    Execute the full exploration pipeline:

    1. Load and filter the three parquet splits.
    2. Print summary statistics to stdout.
    3. Generate all global plots.
    4. Generate per-class split bar charts (50 files).
    5. Save dataset_summary.csv.
    """
    # Create output directories
    EXPLORATION_DIR.mkdir(parents=True, exist_ok=True)
    EXPLORATION_PC_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  STEP 1 — INCLUDE-50 Dataset Exploration")
    print("=" * 70)

    # ── Load ─────────────────────────────────────────────────────────────────
    print("\n[1/4] Loading parquet splits …")
    df_train, df_val, df_test = load_splits()

    # ── Print schema ─────────────────────────────────────────────────────────
    print("\n[2/4] Column schema (training split):")
    print(df_train.dtypes.to_string())

    all_labels = sorted(df_train["label"].unique())
    all_cats   = sorted(df_train["parent_label"].unique())
    class_counts = df_train["label"].value_counts().sort_index()

    print(f"\n  Unique word-signs  : {len(all_labels)}")
    print(f"  Parent categories  : {len(all_cats)}")
    print(f"  Samples/class range: {class_counts.min()} – {class_counts.max()} "
          f"(mean {class_counts.mean():.1f})")

    # ── Global plots ──────────────────────────────────────────────────────────
    print("\n[3/4] Generating global plots …")
    plot_split_sizes(df_train, df_val, df_test, EXPLORATION_DIR)
    plot_class_distribution(df_train, EXPLORATION_DIR)
    plot_category_distribution(df_train, EXPLORATION_DIR)
    plot_category_pie(df_train, EXPLORATION_DIR)
    plot_class_split_heatmap(df_train, df_val, df_test, EXPLORATION_DIR)
    save_summary_csv(df_train, df_val, df_test, EXPLORATION_DIR)

    # ── Per-class plots ───────────────────────────────────────────────────────
    print("\n[4/4] Generating per-class split bars …")
    plot_per_class_splits(df_train, df_val, df_test, EXPLORATION_PC_DIR)

    print("\n" + "=" * 70)
    print(f"  Step 1 complete!  All outputs in: {EXPLORATION_DIR}")
    print("=" * 70 + "\n")
