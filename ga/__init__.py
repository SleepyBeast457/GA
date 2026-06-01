# ═══════════════════════════════════════════════════════════════════════════════
# ga/__init__.py
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
ga package — Genetic Algorithm for BiLSTM hyperparameter optimisation.

Submodules
----------
chromosome : Chromosome representation, crossover, mutation, serialisation.
operators  : Tournament selection, elitism, next-generation construction.
fitness    : Fitness evaluation (quick-train + val accuracy).
search     : Main GA loop.
"""

from ga.chromosome import (
    random_chromosome, crossover, mutate,
    chromosome_to_str, save_chromosome, load_chromosome,
    SEARCH_SPACE,
)
from ga.fitness   import evaluate_fitness
from ga.search    import run_ga_search

__all__ = [
    "random_chromosome", "crossover", "mutate",
    "chromosome_to_str", "save_chromosome", "load_chromosome",
    "SEARCH_SPACE",
    "evaluate_fitness",
    "run_ga_search",
]
