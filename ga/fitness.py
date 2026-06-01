# ═══════════════════════════════════════════════════════════════════════════════
# ga/fitness.py
# Purpose : Evaluate the fitness of a single GA individual (chromosome).
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Fitness function
----------------
    fitness(chromosome) = validation accuracy after GA_EVAL_EPOCHS quick epochs

The model described by the chromosome is built, trained for a small number of
epochs, and its validation accuracy is returned as the fitness score.

GPU memory management
---------------------
After each evaluation ``tf.keras.backend.clear_session()`` and
``gc.collect()`` are called to release all Keras graph objects and free VRAM.
This is critical on the 4 GB GPU profile where VRAM is shared across all
individuals in a generation.
"""

import gc
import time
import warnings

import numpy as np
import tensorflow as tf

from config import BATCH_SIZE, GA_EVAL_EPOCHS, RANDOM_SEED
from ga.chromosome import chromosome_to_str
from models.bilstm import model_from_chromosome


def evaluate_fitness(
    chromosome  : dict,
    X_train     : np.ndarray,
    y_train     : np.ndarray,
    X_val       : np.ndarray,
    y_val       : np.ndarray,
    eval_epochs : int = GA_EVAL_EPOCHS,
    batch_size  : int = BATCH_SIZE,
    seed        : int = RANDOM_SEED,
    verbose     : bool = False,
) -> float:
    """
    Train the model described by ``chromosome`` for ``eval_epochs`` epochs and
    return the best validation accuracy achieved.

    Args:
        chromosome:  Dictionary of hyper-parameters (from ga.chromosome).
        X_train:     Training features  (N_train, 30, 1280).
        y_train:     Training labels    (N_train,).
        X_val:       Validation features (N_val, 30, 1280).
        y_val:       Validation labels   (N_val,).
        eval_epochs: Number of training epochs (short for speed).
        batch_size:  Mini-batch size (from GPU profile in config).
        seed:        TensorFlow random seed for reproducible weight init.
        verbose:     If True, print Keras training progress per epoch.

    Returns:
        Best validation accuracy as a float in [0, 1].
        Returns 0.0 if model construction or training fails.

    Notes:
        Keras session is cleared after each call to free GPU memory.
        Any exception during training is caught and logged, returning 0.0
        so the GA can continue with other individuals.
    """
    # Set seeds for reproducible weight initialisation across individuals
    tf.random.set_seed(seed)

    t_start = time.perf_counter()

    try:
        # Build the model for this chromosome
        model = model_from_chromosome(chromosome)

        # Quick training — no callbacks, no checkpointing
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=eval_epochs,
            batch_size=batch_size,
            verbose=1 if verbose else 0,
        )

        # Best val accuracy over all eval epochs
        best_val_acc = float(max(history.history["val_accuracy"]))

    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"  Fitness evaluation failed: {exc}")
        best_val_acc = 0.0

    finally:
        # ── Critical: release all Keras graph objects and free VRAM ──────────
        tf.keras.backend.clear_session()
        gc.collect()

    elapsed = time.perf_counter() - t_start
    return best_val_acc
