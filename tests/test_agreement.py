import numpy as np
import pytest

from concordxai.core.agreement import (
    _top_k,
    feature_ranks,
    top_k_is_tied,
    feature_agreement,
    rank_agreement,
    sign_agreement,
    signed_rank_agreement,
    rank_correlation,
    pairwise_rank_agreement
)



# Tied features are taken in column order.
def test_top_k_breaks_ties_by_column_order():
    assert list(_top_k(np.array([0.0, 1.0, 1.0, 1.0]), 2)) == [1, 2]
    assert list(_top_k(np.array([0.0, -1.0, 1.0, 1.0]), 2)) == [1, 2]


# Identical explanations must have full agreement.
@pytest.mark.parametrize(
    "metric",
    [feature_agreement, rank_agreement, signed_rank_agreement]
)
def test_identical_explanations_with_ties_agree_fully(metric):
    values = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.2])
    assert metric(values, values.copy(), k=3) == pytest.approx(1.0)


# Different top features should produce zero feature agreement.
def test_different_top_feature_agreement():
    explanation_a = np.array([0.9, 0.1, 0.2])
    explanation_b = np.array([0.1, 0.9, 0.2])

    assert feature_agreement(
        explanation_a, explanation_b, k=1
    ) == pytest.approx(0.0)


# Two explanations sharing one of their top two features have 50% agreement.
def test_partial_feature_agreement():
    explanation_a = np.array([0.9, 0.8, 0.2, 0.1])
    explanation_b = np.array([0.7, 0.1, 0.9, 0.2])

    assert feature_agreement(
        explanation_a, explanation_b, k=2
    ) == pytest.approx(0.5)


# The same top features in reversed positions have zero rank agreement.
def test_reversed_rank_agreement():
    explanation_a = np.array([0.9, 0.8, 0.2, 0.1])
    explanation_b = np.array([0.8, 0.9, 0.2, 0.1])

    assert rank_agreement(
        explanation_a, explanation_b, k=2
    ) == pytest.approx(0.0)


# The same feature positions should produce full rank agreement.
def test_identical_rank_agreement():
    explanation_a = np.array([0.9, 0.8, 0.2, 0.1])
    explanation_b = np.array([0.7, 0.6, 0.3, 0.1])

    assert rank_agreement(
        explanation_a, explanation_b, k=2
    ) == pytest.approx(1.0)


# Features with the same signs should produce full sign agreement.
def test_sign_agreement_same_signs():
    explanation_a = np.array([0.9, -0.8, 0.2])
    explanation_b = np.array([0.7, -0.6, 0.1])

    assert sign_agreement(
        explanation_a, explanation_b, k=2
    ) == pytest.approx(1.0)


# Features with opposite signs should produce zero sign agreement.
def test_sign_agreement_opposite_signs():
    explanation_a = np.array([0.9, -0.8, 0.2])
    explanation_b = np.array([-0.7, 0.6, 0.1])

    assert sign_agreement(
        explanation_a, explanation_b, k=2
    ) == pytest.approx(0.0)


# Same feature ranking but one different sign gives partial signed rank agreement.
def test_partial_signed_rank_agreement():
    explanation_a = np.array([0.9, -0.8, 0.2])
    explanation_b = np.array([0.7, 0.6, 0.1])

    assert signed_rank_agreement(
        explanation_a, explanation_b, k=2
    ) == pytest.approx(0.5)


# Identical rankings should have a Spearman correlation of 1.
def test_rank_correlation_identical():
    explanation_a = np.array([0.9, 0.7, 0.4, 0.1])
    explanation_b = np.array([0.8, 0.6, 0.3, 0.2])

    assert rank_correlation(
        explanation_a, explanation_b
    ) == pytest.approx(1.0)


# Reversed rankings should have a Spearman correlation of -1.
def test_rank_correlation_reversed():
    explanation_a = np.array([0.9, 0.7, 0.4, 0.1])
    explanation_b = np.array([0.1, 0.4, 0.7, 0.9])

    assert rank_correlation(
        explanation_a, explanation_b
    ) == pytest.approx(-1.0)


# Constant explanations have no ranking variation, so correlation is zero.
def test_rank_correlation_constant_values():
    explanation_a = np.array([0.5, 0.5, 0.5])
    explanation_b = np.array([0.9, 0.6, 0.2])

    assert rank_correlation(
        explanation_a, explanation_b
    ) == pytest.approx(0.0)

# Values whose sizes are all the same (only the signs differ, or all zeros after clipping)
# also have no ranking, so the correlation is zero instead of NaN.
@pytest.mark.parametrize("constant", [[1.0, -1.0, 1.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
def test_rank_correlation_constant_sizes(constant):
    result = rank_correlation(np.array(constant), np.array([0.9, 0.6, 0.3, 0.1]))
    assert result == pytest.approx(0.0)

# Identical rankings should have full pairwise agreement.
def test_pairwise_rank_agreement_identical():
    explanation_a = np.array([0.9, 0.7, 0.4, 0.1])
    explanation_b = np.array([0.8, 0.6, 0.3, 0.2])

    assert pairwise_rank_agreement(
        explanation_a, explanation_b
    ) == pytest.approx(1.0)


# One reversed pair out of six produces 5/6 pairwise agreement.
def test_pairwise_rank_agreement_partial():
    explanation_a = np.array([4.0, 3.0, 2.0, 1.0])
    explanation_b = np.array([4.0, 2.0, 3.0, 1.0])

    assert pairwise_rank_agreement(
        explanation_a, explanation_b
    ) == pytest.approx(5 / 6)


# Arrays with different lengths must be rejected.
def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        feature_agreement(
            np.array([0.9, 0.5]),
            np.array([0.8, 0.4, 0.2])
        )


# Two-dimensional arrays must be rejected.
def test_two_dimensional_arrays_rejected():
    with pytest.raises(ValueError):
        feature_agreement(
            np.array([[0.9, 0.5]]),
            np.array([[0.8, 0.4]])
        )


# Empty arrays must be rejected.
def test_empty_arrays_rejected():
    with pytest.raises(ValueError):
        feature_agreement(
            np.array([]),
            np.array([])
        )


# NaN and infinite values must be rejected.
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_non_finite_values_rejected(invalid_value):
    with pytest.raises(ValueError):
        feature_agreement(
            np.array([0.9, invalid_value]),
            np.array([0.8, 0.5])
        )


# Invalid k values must be rejected.
@pytest.mark.parametrize("k", [0, -1, 4, 1.5, True])
def test_invalid_k_rejected(k):
    with pytest.raises(ValueError):
        feature_agreement(
            np.array([0.9, 0.5, 0.2]),
            np.array([0.8, 0.4, 0.1]),
            k=k
        )




def test_feature_agreement_k_equals_all_features():
    explanation_a = np.array([0.9, 0.5, 0.2])
    explanation_b = np.array([0.1, 0.8, 0.4])

    assert feature_agreement(explanation_a, explanation_b, k=3) == 1.0



    # Test rank agreement when k includes all features
def test_rank_agreement_k_equals_all_features():
    a = np.array([0.9, 0.5, 0.2])
    b = np.array([0.8, 0.4, 0.1])

    assert rank_agreement(a, b, k=3) == 1.0


# Test feature agreement when all feature importances are zero
def test_feature_agreement_all_zero_values():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])

    assert feature_agreement(a, b, k=2) == 1.0


# Test sign agreement when both explanations contain zero values
def test_sign_agreement_zero_values():
    a = np.array([0.8, 0.0, -0.5])
    b = np.array([0.7, 0.0, -0.3])

    assert sign_agreement(a, b, k=3) == 1.0


# Test signed rank agreement when both explanations contain zero values
def test_signed_rank_agreement_zero_values():
    a = np.array([0.9, 0.0, -0.5])
    b = np.array([0.8, 0.0, -0.4])

    assert signed_rank_agreement(a, b, k=3) == 1.0


# Test rank correlation with tied feature importance values
def test_rank_correlation_with_ties():
    a = np.array([0.8, 0.8, 0.2])
    b = np.array([0.7, 0.7, 0.1])

    assert rank_correlation(a, b) == pytest.approx(1.0)


# Test pairwise rank agreement with tied feature importance values
def test_pairwise_rank_agreement_with_ties():
    a = np.array([0.8, 0.8, 0.2])
    b = np.array([0.7, 0.7, 0.1])

    assert pairwise_rank_agreement(a, b) == 1.0


# ---- ties: one rule for every metric ----

# Tied features share the average of their positions; signs do not matter.
def test_feature_ranks_share_average_position():
    assert list(feature_ranks(np.array([0.9, 0.5, -0.5, 0.1]))) == [1, 2.5, 2.5, 4]


# The bug this rule fixes: the result must not depend on the column order.
# A is above B in a, tied with B in b -> the pair disagrees, whichever column comes first.
def test_pairwise_tie_does_not_depend_on_column_order():
    a, b = np.array([0.3, 0.1]), np.array([0.0, 0.0])
    assert pairwise_rank_agreement(a, b) == 0.0
    assert pairwise_rank_agreement(a[::-1], b[::-1]) == 0.0


# A tie only matches a tie.
def test_pairwise_tie_matches_only_tie():
    a = np.array([0.0, 0.0, 0.5])
    assert pairwise_rank_agreement(a, a.copy()) == 1.0
    assert pairwise_rank_agreement(a, np.array([0.1, 0.0, 0.5])) == pytest.approx(2 / 3)


# Every metric, on any column order, gives the same result (ties included).
@pytest.mark.parametrize("metric", [feature_agreement, rank_agreement, sign_agreement,
                                    signed_rank_agreement, rank_correlation, pairwise_rank_agreement])
def test_metrics_do_not_depend_on_column_order_without_boundary_tie(metric):
    a = np.array([0.9, 0.0, 0.4, 0.0, 0.7, 0.0])
    b = np.array([0.8, 0.0, 0.0, 0.3, 0.6, 0.0])
    order = np.array([5, 3, 1, 4, 0, 2])
    kwargs = {"k": 2} if metric not in (rank_correlation, pairwise_rank_agreement) else {}
    assert metric(a, b, **kwargs) == pytest.approx(metric(a[order], b[order], **kwargs))


# Rank agreement uses the shared ranks: features tied for 1st-2nd in a but ordered in b
# are not "in the same position".
def test_rank_agreement_tie_inside_top_k():
    a = np.array([0.5, 0.5, 0.1])
    b = np.array([0.6, 0.4, 0.1])
    assert feature_agreement(a, b, k=2) == 1.0
    assert rank_agreement(a, b, k=2) == 0.0
    assert rank_agreement(a, a.copy(), k=2) == 1.0


# All six metrics agree fully on identical explanations, ties included.
@pytest.mark.parametrize("metric", [feature_agreement, rank_agreement, sign_agreement,
                                    signed_rank_agreement, pairwise_rank_agreement, rank_correlation])
def test_identical_with_many_zero_ties(metric):
    values = np.array([0.5, 0.0, 0.0, 0.0, 0.3, 0.0, 0.2])
    kwargs = {"k": 5} if metric not in (rank_correlation, pairwise_rank_agreement) else {}
    assert metric(values, values.copy(), **kwargs) == pytest.approx(1.0)


# Rank correlation is still the usual Spearman correlation (average ranks for ties).
def test_rank_correlation_matches_scipy_with_ties():
    from scipy.stats import spearmanr
    a = np.array([0.9, 0.0, 0.4, 0.0, 0.7, 0.0])
    b = np.array([0.8, 0.0, 0.0, 0.3, 0.6, 0.1])
    assert rank_correlation(a, b) == pytest.approx(spearmanr(a, b)[0])


# A tie straddling place k is reported; a tie elsewhere is not.
def test_top_k_is_tied():
    values = np.array([0.5, 0.3, 0.0, 0.0, 0.0])
    assert top_k_is_tied(values, 3)              # places 3-5 tie at 0
    assert not top_k_is_tied(values, 2)
    assert not top_k_is_tied(values, 5)          # k = all features: nothing left out
    assert top_k_is_tied(np.array([0.5, -0.5, 0.1]), 1)


# Test rank correlation with a single feature
def test_rank_correlation_single_feature():
    a = np.array([0.8])
    b = np.array([0.5])

    assert rank_correlation(a, b) == 0.0


# Test pairwise rank agreement with a single feature
def test_pairwise_rank_agreement_single_feature():
    a = np.array([0.8])
    b = np.array([0.5])

    assert pairwise_rank_agreement(a, b) == 0.0
