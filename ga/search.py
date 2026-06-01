# ═══════════════════════════════════════════════════════════════════════════════
# ga/search.py
# Purpose : Main Genetic Algorithm loop for BiLSTM hyperparameter search.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Algorithm overview
------------------
1.  Seed all random sources (Python, NumPy, TensorFlow).
2.  Initialise a random population of ``GA_POPULATION`` chromosomes.
3.  Evaluate fitness of every individual (val accuracy after quick training).
4.  For each generation:
        a.  Log stats (best / mean / worst fitness, best chromosome string).
        b.  Carry elite individuals unchanged.
        c.  Fill remaining slots via tournament selection → crossover → mutation.
        d.  Evaluate fitnesses of new population.
5.  Save best chromosome to ``outputs/ga/best_chromosome.json``.
6.  Save GA log to ``outputs/ga/ga_log.csv``.
7.  Save fitness evolution plot to ``outputs/ga/fitness_curve.png``.

Reads
-----
    X_train, y_train, X_val, y_val  (passed in from the caller / runner script)

Writes
------
    outputs/ga/best_chromosome.json
    outputs/ga/ga_log.csv
    outputs/ga/fitness_curve.png
"""

import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    GA_POPULATION, GA_GENERATIONS, GA_EVAL_EPOCHS,
    GA_ELITISM_N, GA_CROSSOVER_RATE, GA_MUTATION_RATE,
    BATCH_SIZE, RANDOM_SEED, GA_OUTPUT_DIR,
    GA_BEST_JSON_PATH,
)
from ga.chromosome import (
    random_chromosome, chromosome_to_str, save_chromosome,
)
from ga.fitness   import evaluate_fitness
from ga.operators import build_next_generation


# ── Seeding helper ────────────────────────────────────────────────────────────

def _seed_all(seed: int) -> np.random.Generator:
    """
    Set random seeds for Python stdlib, NumPy, and TensorFlow.

    Args:
        seed: Integer seed value.

    Returns:
        A seeded ``numpy.random.Generator`` for use throughout the GA.
    """
    random.seed(seed)
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    return rng


# ── Fitness evaluation with logging ──────────────────────────────────────────

def _evaluate_population(
    population  : list[dict],
    X_train     : np.ndarray,
    y_train     : np.ndarray,
    X_val       : np.ndarray,
    y_val       : np.ndarray,
    generation  : int,
) -> list[float]:
    """
    Evaluate fitness for every individual in ``population``.

    Args:
        population: List of chromosome dictionaries.
        X_train:    Training feature array.
        y_train:    Training labels.
        X_val:      Validation feature array.
        y_val:      Validation labels.
        generation: Current generation index (for logging only).

    Returns:
        List of fitness scores (floats in [0, 1]) aligned with ``population``.
    """
    fitnesses = []
    n = len(population)

    for i, chromosome in enumerate(population):
        print(f"\n    Gen {generation:02d}  Individual {i + 1:02d}/{n}  "
              f"[{chromosome_to_str(chromosome)}]")

        t0 = time.perf_counter()
        acc = evaluate_fitness(
            chromosome, X_train, y_train, X_val, y_val,
            eval_epochs=GA_EVAL_EPOCHS, batch_size=BATCH_SIZE,
        )
        elapsed = time.perf_counter() - t0

        fitnesses.append(acc)
        print(f"    → fitness = {acc:.4f}  ({elapsed:.1f}s)")

    return fitnesses


# ── Fitness curve plot ────────────────────────────────────────────────────────

def _plot_fitness_curve(
    best_per_gen : list[float],
    mean_per_gen : list[float],
    out_path     : Path,
) -> None:
    """
    Save a line plot of best and mean fitness per generation.

    Args:
        best_per_gen: Best fitness value in each generation.
        mean_per_gen: Mean fitness value in each generation.
        out_path:     Destination PNG path.
    """
    gens = list(range(len(best_per_gen)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gens, best_per_gen, "o-", color="#4C72B0", linewidth=2,
            markersize=6, label="Best fitness")
    ax.plot(gens, mean_per_gen, "s--", color="#DD8452", linewidth=1.5,
            markersize=5, label="Mean fitness")
    ax.fill_between(gens, mean_per_gen, best_per_gen,
                    alpha=0.12, color="#4C72B0")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Genetic Algorithm  —  Fitness Evolution")
    ax.legend()
    ax.set_ylim(
        max(0.0, min(mean_per_gen) - 0.05),
        min(1.0, max(best_per_gen) + 0.05),
    )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  ✓  Fitness curve saved → {out_path.name}")


# ── Main GA loop ──────────────────────────────────────────────────────────────

def run_ga_search(
    X_train : np.ndarray,
    y_train : np.ndarray,
    X_val   : np.ndarray,
    y_val   : np.ndarray,
) -> dict:
    """
    Execute the full Genetic Algorithm search and return the best chromosome.

    Args:
        X_train: Training feature array  (N_train, 30, 1280).
        y_train: Training labels         (N_train,).
        X_val:   Validation feature array (N_val, 30, 1280).
        y_val:   Validation labels        (N_val,).

    Returns:
        Best chromosome dictionary (highest validation accuracy found).

    Side effects:
        Saves ``best_chromosome.json``, ``ga_log.csv``, and
        ``fitness_curve.png`` to ``GA_OUTPUT_DIR``.
    """
    GA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = _seed_all(RANDOM_SEED)

    print("\n" + "=" * 70)
    print("  STEP 5 — Genetic Algorithm Hyperparameter Search")
    print("=" * 70)
    print(f"\n  Population size : {GA_POPULATION}")
    print(f"  Generations     : {GA_GENERATIONS}")
    print(f"  Eval epochs     : {GA_EVAL_EPOCHS}")
    print(f"  Mutation rate   : {GA_MUTATION_RATE}")
    print(f"  Crossover rate  : {GA_CROSSOVER_RATE}")
    print(f"  Elitism N       : {GA_ELITISM_N}")

    # ── Initialise population ─────────────────────────────────────────────────
    print(f"\n[Gen 00] Initialising random population ({GA_POPULATION} individuals) …")
    population = [random_chromosome(rng) for _ in range(GA_POPULATION)]

    # ── Log structures ────────────────────────────────────────────────────────
    log_rows: list[dict] = []
    best_per_gen: list[float] = []
    mean_per_gen: list[float] = []

    global_best_fitness  = -1.0
    global_best_chrom    = None

    # ── Generation loop ───────────────────────────────────────────────────────
    for gen in range(GA_GENERATIONS + 1):   # gen 0 = initial population eval
        header = f"[Gen {gen:02d}]" if gen > 0 else "[Gen 00] Initial evaluation"
        print(f"\n{'─' * 70}")
        print(f"  {header}")

        # Evaluate
        fitnesses = _evaluate_population(
            population, X_train, y_train, X_val, y_val, generation=gen,
        )

        best_idx      = int(np.argmax(fitnesses))
        best_fitness  = fitnesses[best_idx]
        mean_fitness  = float(np.mean(fitnesses))
        worst_fitness = float(np.min(fitnesses))

        best_per_gen.append(best_fitness)
        mean_per_gen.append(mean_fitness)

        # Update global best
        if best_fitness > global_best_fitness:
            global_best_fitness = best_fitness
            global_best_chrom   = dict(population[best_idx])
            print(f"\n  ★  New global best!  fitness={global_best_fitness:.4f}")
            print(f"     {chromosome_to_str(global_best_chrom)}")
            save_chromosome(global_best_chrom, GA_BEST_JSON_PATH)

        # Log this generation
        log_rows.append({
            "generation"    : gen,
            "best_fitness"  : best_fitness,
            "mean_fitness"  : mean_fitness,
            "worst_fitness" : worst_fitness,
            "best_chromosome": chromosome_to_str(population[best_idx]),
            **{f"best_{k}": population[best_idx][k] for k in population[best_idx]},
        })

        print(f"\n  Gen {gen:02d} summary:")
        print(f"    Best  : {best_fitness:.4f}  ({chromosome_to_str(population[best_idx])})")
        print(f"    Mean  : {mean_fitness:.4f}")
        print(f"    Worst : {worst_fitness:.4f}")

        # Build next generation (skip after last generation)
        if gen < GA_GENERATIONS:
            population = build_next_generation(
                population, fitnesses, rng,
                population_size=GA_POPULATION,
                elitism_n=GA_ELITISM_N,
                crossover_rate=GA_CROSSOVER_RATE,
                mutation_rate=GA_MUTATION_RATE,
            )

    # ── Save log CSV ──────────────────────────────────────────────────────────
    log_path = GA_OUTPUT_DIR / "ga_log.csv"
    pd.DataFrame(log_rows).to_csv(log_path, index=False)
    print(f"\n  ✓  GA log saved → {log_path.name}")

    # ── Save fitness curve ────────────────────────────────────────────────────
    _plot_fitness_curve(
        best_per_gen, mean_per_gen,
        GA_OUTPUT_DIR / "fitness_curve.png",
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  GA Search complete!")
    print(f"  Best validation accuracy : {global_best_fitness:.4f} "
          f"({global_best_fitness * 100:.2f} %)")
    print(f"  Best chromosome          : {chromosome_to_str(global_best_chrom)}")
    print(f"  Saved to                 : {GA_BEST_JSON_PATH}")
    print("=" * 70 + "\n")

    return global_best_chrom
