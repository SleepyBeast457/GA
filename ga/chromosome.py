# ═══════════════════════════════════════════════════════════════════════════════
# ga/chromosome.py
# Purpose : Chromosome (individual) representation for the BiLSTM GA search.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
A chromosome is a plain Python dictionary that maps each hyper-parameter
name (gene) to a discrete value drawn from its predefined search space.

Search space
------------
    lstm1_units   : int   — {64, 128, 256, 512}
    lstm2_units   : int   — {32,  64, 128, 256}
    dense_units   : int   — {64, 128, 256}
    dropout1      : float — {0.2, 0.3, 0.4, 0.5, 0.6}
    dropout2      : float — {0.2, 0.3, 0.4, 0.5, 0.6}
    learning_rate : float — {1e-4, 5e-4, 1e-3, 5e-3}

All operations (random init, crossover, mutation) accept an explicit
``numpy.random.Generator`` for full reproducibility.
"""

import json
from pathlib import Path

import numpy as np

from config import GA_MUTATION_RATE


# ── Search space definition ───────────────────────────────────────────────────

SEARCH_SPACE: dict[str, list] = {
    "lstm1_units"   : [64, 128, 256, 512],
    "lstm2_units"   : [32,  64, 128, 256],
    "dense_units"   : [64, 128, 256],
    "dropout1"      : [0.2, 0.3, 0.4, 0.5, 0.6],
    "dropout2"      : [0.2, 0.3, 0.4, 0.5, 0.6],
    "learning_rate" : [1e-4, 5e-4, 1e-3, 5e-3],
}

# Ordered list of gene names — used to keep operations consistent
GENE_NAMES: list[str] = list(SEARCH_SPACE.keys())


# ── Chromosome operations ─────────────────────────────────────────────────────

def random_chromosome(rng: np.random.Generator) -> dict:
    """
    Create a chromosome by independently sampling one value per gene.

    Args:
        rng: Seeded numpy Generator.

    Returns:
        Dictionary mapping each gene name to a randomly selected value
        from its search space.
    """
    return {
        gene: SEARCH_SPACE[gene][rng.integers(len(SEARCH_SPACE[gene]))]
        for gene in GENE_NAMES
    }


def crossover(
    parent_a  : dict,
    parent_b  : dict,
    rng       : np.random.Generator,
    crossover_rate: float = 1.0,
) -> tuple[dict, dict]:
    """
    Uniform crossover: each gene is inherited independently from either parent.

    With probability ``crossover_rate`` the children are genuinely crossed;
    otherwise the children are clones of their respective parents.

    Args:
        parent_a:       First parent chromosome.
        parent_b:       Second parent chromosome.
        rng:            Seeded numpy Generator.
        crossover_rate: Probability that crossover actually occurs.

    Returns:
        (child_a, child_b) — two new chromosomes.
    """
    if rng.random() > crossover_rate:
        # No crossover — children are copies of parents
        return dict(parent_a), dict(parent_b)

    child_a, child_b = {}, {}
    for gene in GENE_NAMES:
        if rng.random() < 0.5:
            child_a[gene] = parent_a[gene]
            child_b[gene] = parent_b[gene]
        else:
            child_a[gene] = parent_b[gene]
            child_b[gene] = parent_a[gene]

    return child_a, child_b


def mutate(
    chromosome    : dict,
    rng           : np.random.Generator,
    mutation_rate : float = GA_MUTATION_RATE,
) -> dict:
    """
    Point mutation: reset each gene independently with probability
    ``mutation_rate``.

    Args:
        chromosome:    Original chromosome (not modified in-place).
        rng:           Seeded numpy Generator.
        mutation_rate: Probability per gene of being re-sampled randomly.

    Returns:
        New chromosome with zero or more genes mutated.
    """
    mutated = dict(chromosome)
    for gene in GENE_NAMES:
        if rng.random() < mutation_rate:
            mutated[gene] = SEARCH_SPACE[gene][rng.integers(len(SEARCH_SPACE[gene]))]
    return mutated


# ── Human-readable representation ────────────────────────────────────────────

def chromosome_to_str(chromosome: dict) -> str:
    """
    Return a compact one-line string representing the chromosome.

    Example output::

        lstm1=256 lstm2=128 dense=128 d1=0.4 d2=0.3 lr=1e-03

    Args:
        chromosome: Chromosome dictionary.

    Returns:
        Formatted string (no newlines).
    """
    lr = chromosome["learning_rate"]
    return (
        f"lstm1={chromosome['lstm1_units']:>3}  "
        f"lstm2={chromosome['lstm2_units']:>3}  "
        f"dense={chromosome['dense_units']:>3}  "
        f"d1={chromosome['dropout1']:.1f}  "
        f"d2={chromosome['dropout2']:.1f}  "
        f"lr={lr:.0e}"
    )


# ── Serialisation ─────────────────────────────────────────────────────────────

def save_chromosome(chromosome: dict, path: Path) -> None:
    """
    Serialise a chromosome to a JSON file.

    Args:
        chromosome: Chromosome dictionary.
        path:       Destination file path (will be created/overwritten).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(chromosome, fh, indent=2)
    print(f"  ✓  Chromosome saved → {path}")


def load_chromosome(path: Path) -> dict:
    """
    Load a chromosome from a JSON file produced by ``save_chromosome``.

    Args:
        path: Path to the JSON file.

    Returns:
        Chromosome dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Chromosome file not found: {path}\n"
            "Run 05_ga_search.py first."
        )
    with open(path) as fh:
        return json.load(fh)
