from dataclasses import dataclass
from typing import Iterator
from utils import square_matrix
import numpy as np


DEFAULT_SIZES = [3, 7, 24, 50, 100]
DEFAULT_Q_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0, 1.05, 1.2, 1.8]
DEFAULT_SEEDS = list(range(42, 62))


@dataclass
class ExperimentCase:
    size: int
    seed: int
    q: float
    A: np.ndarray
    b: np.ndarray
    x_exact: np.ndarray
    x0: np.ndarray


def apply_diagonal(A: np.ndarray, q: float) -> np.ndarray:
    """Return a new matrix with positive diagonal and row ratios exactly q."""
    A = square_matrix(A)
    if not np.isscalar(q) or not np.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and strictly positive.")
    matrix = A.copy()
    np.fill_diagonal(matrix, 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        row_sums = np.abs(matrix).sum(axis=1)
        diagonal = row_sums / q
    if np.any(row_sums == 0):
        raise ValueError("Every row must have a nonzero off-diagonal entry.")
    if np.any(diagonal == 0) or not np.all(np.isfinite(diagonal)):
        raise ValueError("The requested diagonal is not representable as finite nonzero floats.")
    np.fill_diagonal(matrix, diagonal)
    return matrix


def diagonal_dominance_index(A: np.ndarray) -> float:
    A = square_matrix(A)
    diagonal = np.abs(np.diag(A))
    if np.any(diagonal == 0):
        raise ValueError("A must not have zero diagonal entries.")
    off_diagonal = A.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    return float(np.max(np.abs(off_diagonal).sum(axis=1) / diagonal))


def prepare_experiments(
    size: int, *, q_values=None, seeds=None,
) -> Iterator[ExperimentCase]:
    """Yield dense systems with a fixed off-diagonal matrix across q."""
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("Experiment size must be an integer >= 2.")
    q_values = list(DEFAULT_Q_VALUES if q_values is None else q_values)
    seeds = list(DEFAULT_SEEDS if seeds is None else seeds)
    if not q_values or not seeds:
        raise ValueError("Provide at least one q value and one seed.")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Seeds must be nonnegative integers.")
        base = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(size, size))
        np.fill_diagonal(base, 0.0)
        for q in q_values:
            A = apply_diagonal(base, q)
            x_exact, x0 = np.ones(size), np.zeros(size)
            yield ExperimentCase(size, int(seed), float(q), A, A @ x_exact, x_exact, x0)
