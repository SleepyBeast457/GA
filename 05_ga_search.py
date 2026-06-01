#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 05_ga_search.py
# Purpose : STEP 5 — Genetic Algorithm hyperparameter search for BiLSTM.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
1. Loads the pre-extracted feature arrays (train + val splits only).
2. Runs a Genetic Algorithm to search the BiLSTM hyperparameter space:

       Gene            Search space
       lstm1_units     {64, 128, 256, 512}
       lstm2_units     {32,  64, 128, 256}
       dense_units     {64, 128, 256}
       dropout1        {0.2, 0.3, 0.4, 0.5, 0.6}
       dropout2        {0.2, 0.3, 0.4, 0.5, 0.6}
       learning_rate   {1e-4, 5e-4, 1e-3, 5e-3}

3. Each individual is evaluated by training for GA_EVAL_EPOCHS epochs and
   recording the best validation accuracy as its fitness score.
4. Tournament selection + uniform crossover + point mutation evolve the
   population across GA_GENERATIONS generations, with elitism (top-2 kept).
5. Saves:
       outputs/ga/best_chromosome.json   ← best hyper-parameters found
       outputs/ga/ga_log.csv             ← full per-generation log
       outputs/ga/fitness_curve.png      ← best & mean fitness plot

GPU profile (set in config.py)
-------------------------------
    "4GB"  →  10 pop × 5 gen =  50 training runs  (~1–2 hours on RTX 3050)
    "12GB" →  20 pop × 10 gen = 200 training runs  (~3–5 hours on RTX 3060)

Run
---
    python 05_ga_search.py

Prerequisites
-------------
    • Run 02_extract_features.py to generate .npy feature files.
    • Run 04_verify_data.py to confirm feature files are valid.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import random
import numpy as np
import tensorflow as tf

from config import RANDOM_SEED, GPU_PROFILE, GA_POPULATION, GA_GENERATIONS
from data.loader import get_all_splits
from ga.search   import run_ga_search


def main() -> None:
    """Load data and launch the GA hyperparameter search."""
    # ── Global seeds ──────────────────────────────────────────────────────────
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    print(f"\n  GPU profile     : {GPU_PROFILE}")
    print(f"  Population size : {GA_POPULATION}")
    print(f"  Generations     : {GA_GENERATIONS}")
    print(f"  Total training runs : {GA_POPULATION * (GA_GENERATIONS + 1)}")

    # ── Load data ─────────────────────────────────────────────────────────────
    # We only need train and val for fitness evaluation;
    # test split is reserved for final evaluation in step 6.
    X_train, y_train, X_val, y_val, _, _, _ = get_all_splits(verbose=True)

    # ── Run GA ────────────────────────────────────────────────────────────────
    best_chromosome = run_ga_search(X_train, y_train, X_val, y_val)

    print("\n  ── Best chromosome found ───────────────────────────────────────")
    for gene, value in best_chromosome.items():
        print(f"     {gene:<20} : {value}")
    print("\n  Run 06_train_final.py to train the full model with these settings.\n")


if __name__ == "__main__":
    main()
