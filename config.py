# ═══════════════════════════════════════════════════════════════════════════════
# config.py
# Purpose : Single source of truth for all pipeline settings.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
All constants, paths, and hyper-parameters live here.
No os.makedirs() calls — directories are created by the scripts that need them.

GPU PROFILE
-----------
Change GPU_PROFILE to match the GPU you are running on today:
    "4GB"  →  RTX 3050  (smaller batches, mixed-precision float16, compact GA)
    "12GB" →  RTX 3060  (full batches, float32, larger GA search)
"""

import os
from pathlib import Path

# ── Project root (same folder as this file) ─────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

# ─────────────────────────────────────────────────────────────────────────────
# ❶  GPU PROFILE  ← change this one line when switching machines
# ─────────────────────────────────────────────────────────────────────────────
GPU_PROFILE = "4GB"   # "4GB"  →  RTX 3050 (today)
                      # "12GB" →  RTX 3060 (tomorrow)

_PROFILES = {
    # ── 4 GB RTX 3050 ────────────────────────────────────────────────────────
    "4GB": {
        "batch_size"       : 16,    # training mini-batch size
        "extraction_batch" : 1,     # videos processed per EfficientNet forward pass
        "ga_population"    : 10,    # number of individuals per GA generation
        "ga_generations"   : 5,     # number of GA generations
        "ga_eval_epochs"   : 5,     # training epochs used to score each individual
        "mixed_precision"  : True,  # float16 activations halve VRAM usage
    },
    # ── 12 GB RTX 3060 ───────────────────────────────────────────────────────
    "12GB": {
        "batch_size"       : 32,
        "extraction_batch" : 4,
        "ga_population"    : 20,
        "ga_generations"   : 10,
        "ga_eval_epochs"   : 10,
        "mixed_precision"  : False,
    },
}

# Resolve active profile
_p = _PROFILES[GPU_PROFILE]
BATCH_SIZE        : int  = _p["batch_size"]
EXTRACTION_BATCH  : int  = _p["extraction_batch"]
GA_POPULATION     : int  = _p["ga_population"]
GA_GENERATIONS    : int  = _p["ga_generations"]
GA_EVAL_EPOCHS    : int  = _p["ga_eval_epochs"]
MIXED_PRECISION   : bool = _p["mixed_precision"]

# ─────────────────────────────────────────────────────────────────────────────
# ❷  DATASET PATHS
# ─────────────────────────────────────────────────────────────────────────────
# Root of the INCLUDE dataset on disk — edit this to your local path.
DATASET_ROOT = r"D:\Projects\DATASETS\INCLUDE"

PARQUET_TRAIN = os.path.join(DATASET_ROOT, "train-00000-of-00001.parquet")
PARQUET_VAL   = os.path.join(DATASET_ROOT, "val-00000-of-00001.parquet")
PARQUET_TEST  = os.path.join(DATASET_ROOT, "test-00000-of-00001.parquet")

# Pre-extracted EfficientNet features are stored beside the dataset.
# Structure: EFFNET_FEATURES_DIR/<label>/<video_stem>_<variant>.npy
EFFNET_FEATURES_DIR = os.path.join(DATASET_ROOT, "efficientnet_features")

# ─────────────────────────────────────────────────────────────────────────────
# ❸  OUTPUT DIRECTORIES  (created at runtime by each runner script)
# ─────────────────────────────────────────────────────────────────────────────
OUTPUTS_DIR         = PROJECT_ROOT / "outputs"
EXPLORATION_DIR     = OUTPUTS_DIR / "exploration"
EXPLORATION_PC_DIR  = EXPLORATION_DIR / "per_class"   # PC = per-class
AUGMENTATION_DIR    = OUTPUTS_DIR / "augmentation"
AUGMENTATION_PC_DIR = AUGMENTATION_DIR / "per_class"
PREPROCESSING_DIR   = OUTPUTS_DIR / "preprocessing"
PREPROCESSING_PC_DIR= PREPROCESSING_DIR / "per_class"
GA_OUTPUT_DIR       = OUTPUTS_DIR / "ga"
MODEL_OUTPUT_DIR    = OUTPUTS_DIR / "model"

# ─────────────────────────────────────────────────────────────────────────────
# ❹  MODEL FILES (written by 06_train_final.py, read by inference scripts)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_H5_PATH      = MODEL_OUTPUT_DIR / "best_effnet_bilstm.h5"
CLASSES_NPY_PATH   = MODEL_OUTPUT_DIR / "classes.npy"
GA_BEST_JSON_PATH  = GA_OUTPUT_DIR   / "best_chromosome.json"

# ─────────────────────────────────────────────────────────────────────────────
# ❺  FEATURE EXTRACTION SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE         = (224, 224)   # EfficientNetB0 expected input (H, W)
EFFNET_FEATURE_DIM = 1280         # global-avg-pool output dimension
SEQUENCE_LENGTH    = 30           # frames sampled per video (pad/truncate)

# Augmentation variants applied during extraction.
# Training split gets all four; val/test only get "orig" (no data leakage).
TRAIN_AUGMENTATIONS = ["orig", "flip", "bright", "crop"]
EVAL_AUGMENTATIONS  = ["orig"]

# Brightness augmentation range
BRIGHT_ALPHA_RANGE = (0.7, 1.3)   # contrast multiplier  [alpha·pixel + beta]
BRIGHT_BETA_RANGE  = (-30, 30)    # brightness offset
CROP_FRACTION      = 0.10         # fraction of frame edge to crop (10 %)

# ─────────────────────────────────────────────────────────────────────────────
# ❻  MODEL DEFAULTS  (used when no GA chromosome is available)
# ─────────────────────────────────────────────────────────────────────────────
NUM_CLASSES     = 50
EPOCHS          = 100
LSTM1_UNITS     = 256
LSTM2_UNITS     = 128
DENSE_UNITS     = 128
DROPOUT1        = 0.4
DROPOUT2        = 0.4
DROPOUT3        = 0.3
LEARNING_RATE   = 1e-3

# ─────────────────────────────────────────────────────────────────────────────
# ❼  GENETIC ALGORITHM SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
GA_MUTATION_RATE  = 0.15   # probability of randomly resetting a single gene
GA_CROSSOVER_RATE = 0.80   # probability that two parents produce crossed children
GA_TOURNAMENT_K   = 3      # competitors drawn per tournament-selection round
GA_ELITISM_N      = 2      # top-N individuals carried unchanged to next generation

# ─────────────────────────────────────────────────────────────────────────────
# ❽  REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42   # applied to Python random, NumPy, and TensorFlow

# ─────────────────────────────────────────────────────────────────────────────
# ❾  REAL-TIME INFERENCE THRESHOLDS
# ─────────────────────────────────────────────────────────────────────────────
CONF_THRESHOLD       = 0.50   # min softmax confidence to display a prediction
ENTROPY_THRESHOLD    = 3.5    # max Shannon entropy  (ln(50) ≈ 3.91 = fully flat)
MIN_HAND_FRAMES      = 10     # of last 30 buffer slots, need this many with hands
MOTION_THRESHOLD     = 0.0    # 0.0 = disabled — allow static signs (ISL has many)
NO_HAND_STREAK_RESET = 15     # consecutive no-hand frames before clearing display
MP_DETECT_CONF       = 0.60   # MediaPipe hand detection confidence
MP_TRACK_CONF        = 0.50   # MediaPipe hand tracking confidence