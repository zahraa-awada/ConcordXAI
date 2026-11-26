import numpy as np
import pytest

import concordxai
from concordxai.core import Explanation


def test_version():
    assert concordxai.__version__ == "0.1.0"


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
