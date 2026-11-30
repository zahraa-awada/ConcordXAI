import numpy as np
import pytest

from concordxai.core.agreement import _top_k, feature_agreement, rank_agreement, signed_rank_agreement


# Tied features are taken in column order: with [0, 1, 1, 1] the top 2 are always f1 then f2.
def test_top_k_breaks_ties_by_column_order():
    assert list(_top_k(np.array([0.0, 1.0, 1.0, 1.0]), 2)) == [1, 2]
    assert list(_top_k(np.array([0.0, -1.0, 1.0, 1.0]), 2)) == [1, 2]  # |-1| ties with 1


# Two identical explanations with ties (e.g. many zero permutation importances) must agree fully.
@pytest.mark.parametrize("metric", [feature_agreement, rank_agreement, signed_rank_agreement])
def test_identical_explanations_with_ties_agree_fully(metric):
    values = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.2])
    assert metric(values, values.copy(), k=3) == pytest.approx(1.0)
