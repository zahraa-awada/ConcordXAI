"""The six agreement metrics of Krishna et al.

How ties are handled (the same rule for every metric):
- Features are ranked by |attribution|, most important first. Tied features share a rank,
  the average of the positions they occupy (feature_ranks). Every metric uses these ranks.
- Rank correlation is the Spearman correlation of these ranks.
- Pairwise rank agreement compares the order of each pair in both explanations; a tie only
  matches a tie.
- The top-k metrics need exactly k features. Only when a tie straddles the k-th place must it
  be broken: the tied features are taken in column order (_top_k), the same order for both
  explanations, so an explanation always agrees fully with itself. top_k_is_tied reports this
  case. Inside the top k, "same position" means the same shared rank.
"""

import numpy as np
from scipy.stats import rankdata

def _validate_inputs(a: np.ndarray, b: np.ndarray, k: int = None):

    a = np.asarray(a,dtype= float)
    b = np.asarray(b , dtype =float)


    if a.ndim !=1 or b.ndim != 1:
        raise ValueError("Both inputs must be one-dimensional arrays.")


    if len(a )!=len(b):
        raise ValueError("Both arrays must have the same length.")


    if len(a)==0:
        raise ValueError("Arrays cannot be empty.")


    if not np.all(np.isfinite(a )) or not np.all(np.isfinite(b)):
        raise ValueError("Arrays cannot contain NaN or infinite values.")
    if k is not None:
        if not isinstance(k, (int, np.integer)) or isinstance(k, ( bool, np.bool_)):
            raise ValueError("k must be an integer.")
        if k <=0 or k>len(a ):
            raise ValueError("k must be between 1 and the number of features")
    return a, b


# Rank of each feature by |value| (1 = most important). Tied features share the average of their
# positions, e.g. [0.9, 0.5, 0.5, 0.1] -> [1, 2.5, 2.5, 4].
def feature_ranks(values: np.ndarray) -> np.ndarray:
    return rankdata(-np.abs(np.asarray(values, dtype=float)), method="average")


# Positions of the k features with the largest |value|, most important first.
# A tie at the k-th place is broken by column order (kind="stable"), the same way for every explanation.
def _top_k(values: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.abs(values), kind="stable")[:k]


# True when a tie straddles the k-th place, so which features enter the top k was decided by
# column order rather than by the values (e.g. fewer than k features with a non-zero attribution).
def top_k_is_tied(values: np.ndarray, k: int) -> bool:
    sizes = np.sort(np.abs(np.asarray(values, dtype=float)))[::-1]
    return 0 < k < len(sizes) and sizes[k - 1] == sizes[k]


def feature_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    a, b = _validate_inputs(a, b, k)
    top_a, top_b = _top_k(a, k), _top_k(b, k)

    common_features = len(set(top_a) & set(top_b))

    return common_features / k


# Top-k features of both explanations that hold the same (shared) rank in both.
def _same_rank(a: np.ndarray, b: np.ndarray, k: int) -> list[int]:
    ranks_a, ranks_b = feature_ranks(a), feature_ranks(b)
    common = set(_top_k(a, k)) & set(_top_k(b, k))
    return [i for i in common if ranks_a[i] == ranks_b[i]]


def rank_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    a, b = _validate_inputs(a, b, k)
    return len(_same_rank(a, b, k)) / k

def sign_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    a, b = _validate_inputs(a, b, k)
    top_a, top_b = _top_k(a, k), _top_k(b, k)

    common_features = set(top_a) & set(top_b)

    same_sign = sum(
        np.sign(a[i]) == np.sign(b[i])
        for i in common_features
    )

    return same_sign / k


def signed_rank_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    a, b = _validate_inputs(a, b, k)
    same_rank_and_sign = [i for i in _same_rank(a, b, k) if np.sign(a[i]) == np.sign(b[i])]
    return len(same_rank_and_sign) / k


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation between the (shared) ranks of all features."""
    a, b = _validate_inputs(a, b)

    if len(a) < 2:
        return 0.0

    ranks_a, ranks_b = feature_ranks(a), feature_ranks(b)
    # All features tied in one explanation: there is no ranking to correlate.
    if np.all(ranks_a == ranks_a[0]) or np.all(ranks_b == ranks_b[0]):
        return 0.0

    return float(np.corrcoef(ranks_a, ranks_b)[0, 1])


def pairwise_rank_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of feature pairs that a and b order the same way (above, below, or tied)."""
    a, b = _validate_inputs(a, b)

    n = len(a)
    if n < 2:
        return 0.0

    ranks_a, ranks_b = feature_ranks(a), feature_ranks(b)
    i, j = np.triu_indices(n, k=1)
    # -1, 0 or +1 per pair: three possible answers, so a tie only matches a tie
    # and the result does not depend on the column order.
    order_a = np.sign(ranks_a[i] - ranks_a[j])
    order_b = np.sign(ranks_b[i] - ranks_b[j])

    return float(np.mean(order_a == order_b))
