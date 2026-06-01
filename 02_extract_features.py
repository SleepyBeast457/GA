#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 02_extract_features.py
# Purpose : STEP 2 — Extract EfficientNetB0 feature vectors from raw videos.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
1. Loads EfficientNetB0 (frozen, ImageNet weights) once.
2. For every video in the INCLUDE-50 dataset:
   - Uniformly samples SEQUENCE_LENGTH (30) frames.
   - Applies spatial augmentation variants:
         Training split → orig, flip, bright, crop
         Val / Test     → orig only  (no leakage)
   - Runs each augmented frame sequence through EfficientNetB0.
   - Saves the (30, 1280) float32 array as a .npy file.
3. Saves one frame-strip PNG per class to outputs/preprocessing/per_class/
   (the raw sampled frames before any augmentation, for visual inspection).

Resume support
--------------
If a .npy file already exists it is skipped, so the script can be interrupted
and re-run safely without re-processing completed videos.

Run
---
    python 02_extract_features.py

GPU profile
-----------
Change GPU_PROFILE in config.py before running:
    "4GB"  →  RTX 3050  (smaller batches, float16)
    "12GB" →  RTX 3060  (larger batches, float32)

Prerequisites
-------------
    • Run 01_explore.py first (or at least verify parquet files exist).
    • Python packages: tensorflow, opencv-python, numpy.
    • CUDA-enabled GPU recommended (extraction is slow on CPU).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from data.extraction import run_extraction

if __name__ == "__main__":
    run_extraction()
