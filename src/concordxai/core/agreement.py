import numpy as np 
from scipy.stats import spearmanr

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


# Positions of the k features with the largest |value|, most important first.
# Tied features are kept in column order (kind="stable"), so ties are always broken the same way.
def _top_k(values: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.abs(values), kind="stable")[:k]


def feature_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    a, b = _validate_inputs(a, b, k)
    top_a, top_b = _top_k(a, k), _top_k(b, k)

    common_features = len(set(top_a) & set(top_b))

    return common_features / k


def rank_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:

    a, b = _validate_inputs(a, b , k)
    top_a, top_b = _top_k(a, k), _top_k(b, k)
    same_rank = np.sum(top_a == top_b)

    return same_rank / k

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
    top_a, top_b = _top_k(a, k), _top_k(b, k)
    same_rank_and_sign = np.sum(
        ( top_a == top_b) &
        (np.sign(a[top_a]) == np.sign(b[top_b]))
    ) 
    return same_rank_and_sign / k



def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation between the rankings of all features."""
    a, b = _validate_inputs(a, b)

    if len(a) < 2:
        return 0.0
    
    # Ranks use |values|, so check |values| for "all the same" (e.g. [1, -1, 1] or all zeros).
    if np.all(np.abs(a) == abs(a[0])) or np.all(np.abs(b) == abs(b[0])):
        return 0.0

    correlation, _ = spearmanr(np.abs(a), np.abs(b))

    return float(correlation)

def pairwise_rank_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of feature pairs that a and b order the same way."""
    a, b = _validate_inputs(a, b)

    n = len(a)
    same_order = 0

    for i in range(n):
        for j in range(i + 1, n):

            order_a = abs(a[i]) > abs(a[j])
            order_b = abs(b[i]) > abs(b[j])

            if order_a == order_b:
                same_order += 1

    total_pairs = n * (n - 1) / 2

    if total_pairs == 0:
        return 0.0

    return same_order / total_pairs
