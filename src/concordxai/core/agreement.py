"""Agreement metrics of Krishna et al. (2024) between two explanations.

Each metric compares two attribution vectors for the same features and returns
a value between 0 and 1 (rank correlation: between -1 and 1).
"""

from __future__ import annotations
#to be implemented
import numpy as np


def feature_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    """Fraction of the top-k features (by absolute value) shared by a and b."""
    raise NotImplementedError


def rank_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    """Fraction of the top-k features at the same rank in a and b."""
    raise NotImplementedError


def sign_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    """Fraction of shared top-k features with the same sign in a and b."""
    raise NotImplementedError


def signed_rank_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    """Fraction of top-k features with the same rank and the same sign."""
    raise NotImplementedError


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation between the rankings of all features."""
    raise NotImplementedError


def pairwise_rank_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of feature pairs that a and b order the same way."""
    raise NotImplementedError
