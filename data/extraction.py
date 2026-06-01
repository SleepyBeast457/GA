# ═══════════════════════════════════════════════════════════════════════════════
# data/extraction.py
# Purpose : Extract EfficientNetB0 features from raw ISL videos.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Reads
-----
    Parquet splits  (config.PARQUET_TRAIN / PARQUET_VAL / PARQUET_TEST)
    Video files     (DATASET_ROOT/<video_path>)

Writes
------
    EFFNET_FEATURES_DIR/<label>/<video_stem>_<variant>.npy
        Shape  : (SEQUENCE_LENGTH, EFFNET_FEATURE_DIM) = (30, 1280)
        dtype  : float32

    outputs/preprocessing/per_class/<label>_frames.png
        First-video-per-class frame strip (1 row × 30 columns of thumbnails)

Feature extraction strategy
----------------------------
Training split  → all variants in TRAIN_AUGMENTATIONS  ("orig", "flip", "bright", "crop")
Val / test      → "orig" only  (no augmentation = no data leakage in evaluation)

GPU memory
----------
The EfficientNetB0 model is loaded once and reused across all videos.
``EXTRACTION_BATCH`` from config controls how many videos are loaded into
GPU memory at once; on the 4 GB profile this is 1 (safest), on 12 GB it is 4.
"""

from __future__ import annotations

import os
import gc
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from config import (
    DATASET_ROOT, PARQUET_TRAIN, PARQUET_VAL, PARQUET_TEST,
    EFFNET_FEATURES_DIR, PREPROCESSING_DIR, PREPROCESSING_PC_DIR,
    IMAGE_SIZE, SEQUENCE_LENGTH, EFFNET_FEATURE_DIM,
    TRAIN_AUGMENTATIONS, EVAL_AUGMENTATIONS,
    RANDOM_SEED, MIXED_PRECISION, EXTRACTION_BATCH,
)
from data.augmentation import augment_frames


# ── Frame sampling ────────────────────────────────────────────────────────────

def sample_frames(video_path: str, seq_len: int = SEQUENCE_LENGTH) -> np.ndarray | None:
    """
    Uniformly sample ``seq_len`` frames from a video file.

    Frames are sampled at linearly spaced indices across the full video
    duration.  If the video has fewer frames than required, the last frame
    is repeated to pad up to ``seq_len``.

    Args:
        video_path: Absolute path to the video file.
        seq_len:    Number of frames to extract.

    Returns:
        uint8 numpy array of shape (seq_len, H, W, 3) in RGB order,
        or ``None`` if the video could not be read or has zero frames.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, seq_len, dtype=int)
    frames: list[np.ndarray] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            frames.append(frame)

    cap.release()

    # Pad with the last valid frame if necessary
    while len(frames) < seq_len and frames:
        frames.append(frames[-1].copy())

    if len(frames) != seq_len:
        return None

    return np.array(frames, dtype=np.uint8)


# ── Preprocessing visualisation ───────────────────────────────────────────────

def save_frame_images(
    frames    : np.ndarray,
    label     : str,
    video_stem: str,
    out_dir   : Path,
) -> None:
    """
    Save each sampled frame as an individual PNG under a per-class subfolder.

    Directory layout::

        out_dir / <safe_class_name> / <video_stem>_frame_00.png
                                    / <video_stem>_frame_01.png
                                    / …
                                    / <video_stem>_frame_29.png

    Args:
        frames:     uint8 array of shape (T, H, W, 3) in RGB order.
        label:      Class label string  (used as subfolder name).
        video_stem: Video filename without extension  (prefixed to each filename).
        out_dir:    Root directory for preprocessing outputs.
    """
    safe_label = "".join(c if c.isalnum() or c in " _-." else "_" for c in label).strip()
    class_dir  = out_dir / safe_label
    class_dir.mkdir(parents=True, exist_ok=True)

    for i, frame in enumerate(frames):
        img_bgr  = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out_path = class_dir / f"{video_stem}_frame_{i:02d}.png"
        cv2.imwrite(str(out_path), img_bgr)


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features_for_dataframe(
    df            : pd.DataFrame,
    model         : tf.keras.Model,
    augmentations : list[str],
    split_name    : str,
    rng           : np.random.Generator,
    save_strips   : bool = False,
) -> tuple[int, int]:
    """
    Extract and save EfficientNet feature vectors for all videos in ``df``.

    For each video:
    1. Sample ``SEQUENCE_LENGTH`` frames.
    2. For each augmentation variant, apply the augmentation and run
       the frame sequence through EfficientNetB0 to get (T, 1280) features.
    3. Save the array to disk as a ``.npy`` file.

    Skips videos where the feature file already exists (resume-friendly).

    Args:
        df:            DataFrame with columns ``label`` and ``video_path``.
        model:         Pre-loaded EfficientNetB0 (weights='imagenet', pooling='avg').
        augmentations: List of variant names to extract (e.g. ``["orig", "flip"]``).
        split_name:    Human-readable split name for progress logging.
        rng:           Seeded Generator passed through to augmentation functions.
        save_strips:   If True, save a frame-strip PNG for the first video per class.

    Returns:
        (n_done, n_errors) — counts of successfully processed and errored videos.
    """
    n_done, n_errors = 0, 0
    seen_classes: set[str] = set()   # track which classes have had a strip saved

    total = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        video_rel  = row["video_path"]
        video_path = os.path.join(DATASET_ROOT, video_rel)
        label      = str(row.get("label", "Unknown"))
        stem       = Path(video_rel).stem

        out_dir = Path(EFFNET_FEATURES_DIR) / label
        out_dir.mkdir(parents=True, exist_ok=True)

        # Check if ALL variants already extracted (resume support)
        all_exist = all(
            (out_dir / f"{stem}_{v}.npy").exists() for v in augmentations
        )
        if all_exist:
            n_done += 1
            continue

        try:
            raw_frames = sample_frames(video_path)
            if raw_frames is None:
                warnings.warn(f"[{split_name}] Cannot read frames: {video_rel}")
                n_errors += 1
                continue

            # Save individual frame images for the first occurrence of each class
            if save_strips and label not in seen_classes:
                PREPROCESSING_PC_DIR.mkdir(parents=True, exist_ok=True)
                save_frame_images(raw_frames, label, stem, PREPROCESSING_PC_DIR)
                seen_classes.add(label)

            # Extract features for each requested augmentation variant
            for variant in augmentations:
                out_path = out_dir / f"{stem}_{variant}.npy"
                if out_path.exists():
                    continue   # skip individual variant if already done

                aug_frames = augment_frames(raw_frames, variant, rng=rng)

                # Preprocess for EfficientNet (normalise pixel values)
                processed = preprocess_input(aug_frames.astype(np.float32))  # (T, H, W, 3)

                # Forward pass through the frozen backbone.
                # EXTRACTION_BATCH=1 on the 4 GB profile avoids OOM caused
                # by float16 intermediate tensors when batch_size=30.
                features = model.predict(processed, verbose=0,
                                         batch_size=EXTRACTION_BATCH)
                # features shape: (T, 1280)

                assert features.shape == (SEQUENCE_LENGTH, EFFNET_FEATURE_DIM), (
                    f"Unexpected feature shape {features.shape} for {video_rel}"
                )
                np.save(str(out_path), features.astype(np.float32))

            n_done += 1

        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"[{split_name}] Error processing {video_rel}: {exc}")
            n_errors += 1

        # Progress report every 50 videos
        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"    {split_name}: {i + 1}/{total}  "
                  f"(done={n_done}, errors={n_errors})")

    return n_done, n_errors


# ── Public entry point ────────────────────────────────────────────────────────

def run_extraction() -> None:
    """
    Run the complete feature extraction pipeline for all three splits.

    Processing order and augmentation sets:
    - **Train** : TRAIN_AUGMENTATIONS  (orig, flip, bright, crop)
    - **Val**   : EVAL_AUGMENTATIONS   (orig only)
    - **Test**  : EVAL_AUGMENTATIONS   (orig only)

    Mixed precision is applied if ``config.MIXED_PRECISION`` is True,
    halving VRAM usage on the 4 GB GPU profile.

    Intermediate outputs
    --------------------
    * ``.npy`` feature files in ``EFFNET_FEATURES_DIR/``
    * Frame-strip PNGs in ``outputs/preprocessing/per_class/``
      (one strip per class, from the first training video seen)
    """
    # ── Setup ─────────────────────────────────────────────────────────────────
    PREPROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    PREPROCESSING_PC_DIR.mkdir(parents=True, exist_ok=True)
    Path(EFFNET_FEATURES_DIR).mkdir(parents=True, exist_ok=True)

    # ── Mixed precision: DISABLE during extraction — EfficientNet float16
    # ── intermediate activations (e.g. [30,113,113,96] @ float16 = 68 MB)
    # ── exhaust the 4 GB VRAM when batch_size > 1.  We always save features
    # ── as float32 anyway, so there is no benefit to using float16 here.
    # ── Re-enable for BiLSTM training in 06_train_final.py if needed.
    if MIXED_PRECISION:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("float32")   # force float32 for extraction
        print("  Extraction runs in float32  (mixed precision disabled to prevent OOM).")
        print(f"  EfficientNet batch size: {EXTRACTION_BATCH} frame(s) per forward pass.")

    rng = np.random.default_rng(RANDOM_SEED)

    print("\n" + "=" * 70)
    print("  STEP 2 — EfficientNetB0 Feature Extraction")
    print("=" * 70)

    # ── Load backbone once ────────────────────────────────────────────────────
    print("\n  Loading EfficientNetB0 (frozen, ImageNet weights) …")
    model = EfficientNetB0(weights="imagenet", include_top=False, pooling="avg")
    model.trainable = False
    print(f"  Output dimension: {model.output_shape[-1]}")

    # ── Load and filter parquet files ─────────────────────────────────────────
    df_train = pd.read_parquet(PARQUET_TRAIN)
    df_val   = pd.read_parquet(PARQUET_VAL)
    df_test  = pd.read_parquet(PARQUET_TEST)

    for df in (df_train, df_val, df_test):
        if "include_50" in df.columns:
            df.query("include_50 == True", inplace=True)

    splits = [
        (df_train, TRAIN_AUGMENTATIONS, "Train",      True),   # save strips
        (df_val,   EVAL_AUGMENTATIONS,  "Validation", False),
        (df_test,  EVAL_AUGMENTATIONS,  "Test",       False),
    ]

    total_done = total_errors = 0

    for df, augmentations, name, save_strips in splits:
        print(f"\n  ── {name} split  ({len(df)} videos, "
              f"variants: {augmentations}) ──")
        done, errors = extract_features_for_dataframe(
            df, model, augmentations, name, rng, save_strips=save_strips,
        )
        total_done   += done
        total_errors += errors

    # ── Cleanup ───────────────────────────────────────────────────────────────
    del model
    gc.collect()
    tf.keras.backend.clear_session()

    print("\n" + "=" * 70)
    print(f"  Extraction complete!  Processed: {total_done}  Errors: {total_errors}")
    print(f"  Features saved to   : {EFFNET_FEATURES_DIR}")
    print(f"  Frame strips saved  : {PREPROCESSING_PC_DIR}")
    print("=" * 70 + "\n")
