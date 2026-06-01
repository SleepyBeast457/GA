# ═══════════════════════════════════════════════════════════════════════════════
# inference/video.py
# Purpose : Run ISL sign recognition on a single video file.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Reads
-----
    A video file (any format supported by OpenCV).
    outputs/model/best_effnet_bilstm.h5   — trained BiLSTM weights.
    outputs/model/classes.npy             — label array from LabelEncoder.

Workflow
--------
1.  Load EfficientNetB0 feature extractor (frozen, ImageNet weights).
2.  Load trained BiLSTM classifier from .h5 file.
3.  Sample SEQUENCE_LENGTH frames uniformly from the video.
4.  Pass frames through EfficientNetB0 → feature sequence (30, 1280).
5.  Pass feature sequence through BiLSTM → softmax probabilities.
6.  Return (predicted_label, confidence).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from config import (
    IMAGE_SIZE, SEQUENCE_LENGTH, EFFNET_FEATURE_DIM,
    MODEL_H5_PATH, CLASSES_NPY_PATH,
)
from data.extraction import sample_frames


# ── Model loading (cached at module level) ────────────────────────────────────
# Models are loaded lazily on first call to avoid import-time GPU allocation.
_feature_extractor: tf.keras.Model | None = None
_classifier       : tf.keras.Model | None = None
_classes          : np.ndarray | None     = None


def _load_models() -> tuple[tf.keras.Model, tf.keras.Model, np.ndarray]:
    """
    Load and cache the EfficientNetB0 extractor, BiLSTM classifier, and class labels.

    Returns:
        (feature_extractor, classifier, classes)

    Raises:
        FileNotFoundError: If the model or classes file is missing.
    """
    global _feature_extractor, _classifier, _classes

    if _feature_extractor is None:
        print("  Loading EfficientNetB0 feature extractor …")
        _feature_extractor = EfficientNetB0(
            weights="imagenet", include_top=False, pooling="avg"
        )
        _feature_extractor.trainable = False

    if _classifier is None:
        if not MODEL_H5_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_H5_PATH}\n"
                "Run 06_train_final.py first."
            )
        print(f"  Loading BiLSTM classifier from {MODEL_H5_PATH.name} …")
        _classifier = tf.keras.models.load_model(str(MODEL_H5_PATH))

    if _classes is None:
        if not CLASSES_NPY_PATH.exists():
            raise FileNotFoundError(
                f"Class labels not found: {CLASSES_NPY_PATH}\n"
                "Run 06_train_final.py first."
            )
        _classes = np.load(str(CLASSES_NPY_PATH), allow_pickle=True)
        print(f"  Loaded {len(_classes)} class labels.")

    return _feature_extractor, _classifier, _classes


# ── Public inference function ─────────────────────────────────────────────────

def run_inference(video_path: str) -> tuple[str, float]:
    """
    Predict the ISL sign in a single video file.

    Args:
        video_path: Absolute or relative path to the video file.

    Returns:
        (predicted_label, confidence)
            predicted_label : String class name (e.g. ``"48. Hello"``).
            confidence      : Softmax probability of the predicted class [0, 1].

    Raises:
        FileNotFoundError: If the video file or model files are missing.
        ValueError: If frames cannot be read from the video.
    """
    import os
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    feature_extractor, classifier, classes = _load_models()

    # ── Sample frames ─────────────────────────────────────────────────────────
    print(f"\n  Processing: {video_path}")
    frames = sample_frames(video_path, seq_len=SEQUENCE_LENGTH)
    if frames is None:
        raise ValueError(f"Could not read frames from: {video_path}")

    # ── EfficientNet feature extraction ───────────────────────────────────────
    processed = preprocess_input(frames.astype(np.float32))   # (30, 224, 224, 3)
    features  = feature_extractor.predict(processed, verbose=0)  # (30, 1280)
    features  = np.expand_dims(features, axis=0)                 # (1, 30, 1280)

    # ── BiLSTM classification ─────────────────────────────────────────────────
    probs     = classifier.predict(features, verbose=0)[0]       # (num_classes,)
    pred_idx  = int(np.argmax(probs))
    confidence= float(probs[pred_idx])

    predicted_label = str(classes[pred_idx])

    print(f"\n  {'─' * 30}")
    print(f"  PREDICTION : {predicted_label}")
    print(f"  CONFIDENCE : {confidence * 100:.2f} %")
    print(f"  {'─' * 30}\n")

    # Show top-5 predictions for reference
    top5_idx = np.argsort(probs)[::-1][:5]
    print("  Top-5 predictions:")
    for rank, idx in enumerate(top5_idx, 1):
        print(f"    {rank}. {classes[idx]:<30}  {probs[idx] * 100:5.2f} %")

    return predicted_label, confidence
