import numpy as np
import pytest
from importlib.metadata import version
import concordxai
from concordxai.core import Explanation


def test_version():
    assert concordxai.__version__ == version("concordxai")


def test_local_explanation_global_importance():
    exp = Explanation(
        method="shap",
        values=[[1.0, -2.0, 0.5], [-3.0, 2.0, 0.5]],
        feature_names=["income", "debt", "age"],
        signed=True,
        seed=42,
    )
    assert exp.is_local
    np.testing.assert_allclose(exp.global_importance(), [2.0, 2.0, 0.5])


def test_global_explanation():
    exp = Explanation(method="permutation", values=[0.2, 0.05], feature_names=["a", "b"], signed=False)
    assert not exp.is_local
    np.testing.assert_allclose(exp.global_importance(), [0.2, 0.05])


def test_mismatched_feature_names_rejected():
    with pytest.raises(ValueError):
        Explanation(method="lime", values=[[1.0, 2.0]], feature_names=["only_one"], signed=True)


# With global_rows, the global importance averages only those rows (repeats count twice).
def test_global_rows_select_the_rows_for_global_importance():
    values = [[1.0, 0.0], [3.0, 2.0], [-5.0, 4.0]]
    exp = Explanation(method="shap", values=values, feature_names=["a", "b"], signed=True, global_rows=[1, 1, 2])
    np.testing.assert_allclose(exp.global_importance(), [(3 + 3 + 5) / 3, (2 + 2 + 4) / 3])
    np.testing.assert_allclose(exp.values, values)  # the local values are unchanged


@pytest.mark.parametrize("values, rows, message", [
    ([1.0, 2.0], [0], "only applies to local"),
    ([[1.0, 2.0]], [1], "row positions"),
    ([[1.0, 2.0]], [], "row positions"),
])
def test_global_rows_are_checked(values, rows, message):
    with pytest.raises(ValueError, match=message):
        Explanation(method="shap", values=values, feature_names=["a", "b"], signed=True, global_rows=rows)