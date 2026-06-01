# ═══════════════════════════════════════════════════════════════════════════════
# ga/operators.py
# Purpose : Selection operators for the Genetic Algorithm.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Implements the population-level selection mechanisms used by ``ga/search.py``.

Operators
---------
tournament_select : Draw k individuals at random; return the fittest one.
select_elite      : Return the top-N individuals (elitism).
build_next_generation : Compose a full next-generation population.
"""

import numpy as np

from ga.chromosome import crossover, mutate, GENE_NAMES
from config import GA_TOURNAMENT_K, GA_CROSSOVER_RATE, GA_MUTATION_RATE


def tournament_select(
    population : list[dict],
    fitnesses  : list[float],
    rng        : np.random.Generator,
    k          : int = GA_TOURNAMENT_K,
) -> dict:
    """
    Tournament selection: sample ``k`` individuals and return the winner.

    The winner is the individual with the highest fitness among the ``k``
    randomly chosen competitors.  This operator applies selection pressure
    while maintaining diversity (unlike pure greedy selection).

    Args:
        population: List of chromosome dictionaries.
        fitnesses:  Corresponding fitness scores (higher = better).
        rng:        Seeded numpy Generator.
        k:          Tournament size (number of competitors).

    Returns:
        A copy of the winning chromosome.
    """
    # Draw k unique indices (without replacement if possible)
    k = min(k, len(population))
    indices = rng.choice(len(population), size=k, replace=False)

    best_idx = indices[int(np.argmax([fitnesses[i] for i in indices]))]
    return dict(population[best_idx])   # return a copy, not the original


def select_elite(
    population : list[dict],
    fitnesses  : list[float],
    n          : int,
) -> list[dict]:
    """
    Return the top-``n`` chromosomes sorted by descending fitness.

    Elitism guarantees that the best solution found so far is never lost
    between generations.

    Args:
        population: List of chromosome dictionaries.
        fitnesses:  Corresponding fitness scores.
        n:          Number of elite individuals to keep.

    Returns:
        List of ``n`` chromosome copies (best first).
    """
    sorted_pairs = sorted(zip(fitnesses, population), key=lambda x: x[0], reverse=True)
    return [dict(chrom) for _, chrom in sorted_pairs[:n]]


def build_next_generation(
    population     : list[dict],
    fitnesses      : list[float],
    rng            : np.random.Generator,
    population_size: int,
    elitism_n      : int,
    crossover_rate : float = GA_CROSSOVER_RATE,
    mutation_rate  : float = GA_MUTATION_RATE,
) -> list[dict]:
    """
    Construct a new population from the current one.

    Steps
    -----
    1. Copy the top ``elitism_n`` individuals unchanged (elitism).
    2. Fill the remaining slots via tournament selection → crossover → mutation.

    Args:
        population:      Current generation chromosomes.
        fitnesses:       Corresponding fitness values.
        rng:             Seeded numpy Generator.
        population_size: Target size of the new population.
        elitism_n:       Number of elite individuals to carry over.
        crossover_rate:  Probability that crossover occurs between two parents.
        mutation_rate:   Per-gene mutation probability.

    Returns:
        New population list of length ``population_size``.
    """
    next_gen = select_elite(population, fitnesses, elitism_n)

    while len(next_gen) < population_size:
        parent_a = tournament_select(population, fitnesses, rng)
        parent_b = tournament_select(population, fitnesses, rng)

        child_a, child_b = crossover(parent_a, parent_b, rng, crossover_rate)
        child_a = mutate(child_a, rng, mutation_rate)
        child_b = mutate(child_b, rng, mutation_rate)

        next_gen.append(child_a)
        if len(next_gen) < population_size:
            next_gen.append(child_b)

    return next_gen[:population_size]
