"""
Tests use small hand-made explanations and pytest's tmp_path (a temporary folder deleted after the tests).
Each test writes a file and reads it back to check what was saved.
"""

import json

import numpy as np
import pandas as pd
import pytest

from concordxai.core.explanation import Explanation
from concordxai.core.stability import NoiseComparison, Summary
from concordxai.io.export import (
    correlated_pairs_table,
    results_table,
    performance_table,
    agreement_table,
    environment_info,
    explanation_table,
    export_agreement,
    export_explanations,
    export_figure,
    export_global_importance,
    export_json,
    export_metadata,
    export_stability,
    file_hash,
)

FEATURES = ["age", "income"]


def local_exp(seed=0):
    return Explanation(method="shap", values=[[1.0, -2.0], [3.0, -4.0]], feature_names=FEATURES, signed=True, seed=seed)


def global_exp(seed=0):
    return Explanation(method="permutation", values=[0.5, 0.1], feature_names=FEATURES, signed=False, seed=seed)


def noise_result():
    s = Summary(mean=0.9, std=0.05, min=0.85, max=0.95, n=3)
    cross = Summary(mean=0.3, std=0.1, min=0.2, max=0.4, n=9)
    return NoiseComparison(method_a="shap", method_b="lime", self_a=s, self_b=s, cross=cross, p_value=0.01, min_p=0.008)


# A local explanation gives one row per person; a global one a single row without a row number.
def test_explanation_table_local_and_global():
    local = explanation_table(local_exp())
    assert list(local.columns) == ["method", "seed", "row", "age", "income"]
    assert list(local["row"]) == [0, 1]
    assert list(local["income"]) == [-2.0, -4.0]

    glob = explanation_table(global_exp())
    assert len(glob) == 1
    assert pd.isna(glob["row"][0])


# Local and global explanations are saved in one CSV, and the signs are kept.
def test_export_explanations(tmp_path):
    path = export_explanations([local_exp(0), local_exp(1), global_exp()], tmp_path / "explanations.csv")
    table = pd.read_csv(path)
    assert len(table) == 2 + 2 + 1
    assert list(table["method"].unique()) == ["shap", "permutation"]
    assert table["income"].min() == -4.0


# The global table has one row per run with the mean |value| per feature.
def test_export_global_importance(tmp_path):
    path = export_global_importance([local_exp(), global_exp()], tmp_path / "global.csv")
    table = pd.read_csv(path)
    assert list(table.columns) == ["method", "seed", "age", "income"]
    assert table.loc[0, "age"] == 2.0      # mean of |1| and |3|
    assert table.loc[0, "income"] == 3.0   # mean of |-2| and |-4|
    assert table.loc[1, "age"] == 0.5


# Explanations with different features cannot share one table, and an empty list is rejected.
def test_export_rejects_bad_explanations(tmp_path):
    other = Explanation(method="lime", values=[1.0, 2.0], feature_names=["a", "b"], signed=True)
    with pytest.raises(ValueError):
        export_explanations([local_exp(), other], tmp_path / "x.csv")
    with pytest.raises(ValueError):
        export_global_importance([], tmp_path / "x.csv")


# The stability CSV has the labels, the numbers and the verdict (effect 0.9 - 0.3, p 0.01 -> real disagreement).
def test_export_stability(tmp_path):
    path = export_stability([noise_result()], tmp_path / "stability.csv", metric="rank", level="global")
    row = pd.read_csv(path).iloc[0]
    assert (row["metric"], row["level"], row["method_a"], row["method_b"]) == ("rank", "global", "shap", "lime")
    assert row["cross_mean"] == 0.3
    assert row["effect"] == pytest.approx(0.6)
    assert row["threshold"] == pytest.approx(0.8)
    assert bool(row["beyond_noise"]) is True and bool(row["meaningful"]) is True
    assert row["verdict"] == "Beyond noise"


# Global importance has no sign, so the global table leaves out sign_agreement and signed_rank_agreement.
METRIC_COLUMNS = ["feature_agreement", "rank_agreement", "rank_correlation", "pairwise_rank_agreement"]
LOCAL_METRIC_COLUMNS = [
    "feature_agreement", "rank_agreement", "sign_agreement",
    "signed_rank_agreement", "rank_correlation", "pairwise_rank_agreement",
]


def global_run(method, values):
    return Explanation(method=method, values=values, feature_names=["f0", "f1", "f2"], signed=False, seed=0)


# 3 methods give 3 pairs. Identical rankings agree perfectly; reversed rankings (k=2) are checked by hand:
#   a = [3, 2, 1] -> top 2 = f0, f1      c = [1, 2, 3] -> top 2 = f2, f1
#   shared top features: f1 only -> 1/2;  same position: f1 is 2nd in both -> 1/2
#   every pair of features is ordered the opposite way -> pairwise 0, Spearman -1
def test_agreement_table_known_answers():
    runs = [global_run("shap", [3, 2, 1]), global_run("lime", [3, 2, 1]), global_run("permutation", [1, 2, 3])]
    table = agreement_table(runs, k=2)
    assert list(table.columns) == ["method_a", "method_b", "level", "k"] + METRIC_COLUMNS
    assert [(r.method_a, r.method_b) for r in table.itertuples()] == [
        ("shap", "lime"), ("shap", "permutation"), ("lime", "permutation")
    ]

    same = table.iloc[0]
    assert all(same[m] == pytest.approx(1.0) for m in METRIC_COLUMNS)

    reversed_ = table.iloc[1]
    assert reversed_["feature_agreement"] == 0.5
    assert reversed_["rank_agreement"] == 0.5
    assert reversed_["pairwise_rank_agreement"] == 0.0
    assert reversed_["rank_correlation"] == pytest.approx(-1.0)


# At the local level only SHAP and LIME have per-person values, so the pairs with permutation are skipped.
def test_agreement_table_local_skips_permutation():
    shap = Explanation(method="shap", values=[[3, 2, 1], [1, 2, 3]], feature_names=["f0", "f1", "f2"], signed=True)
    lime = Explanation(method="lime", values=[[3, 2, 1], [3, 2, 1]], feature_names=["f0", "f1", "f2"], signed=True)
    table = agreement_table([shap, lime, global_run("permutation", [1, 2, 3])], k=2, level="local")
    assert len(table) == 1
    assert list(table.columns) == ["method_a", "method_b", "level", "k"] + LOCAL_METRIC_COLUMNS
    row = table.iloc[0]
    assert (row["method_a"], row["method_b"], row["level"]) == ("shap", "lime", "local")
    # person 1 agrees fully (1), person 2 is reversed (0) -> average 0.5
    assert row["pairwise_rank_agreement"] == pytest.approx(0.5)


# Two runs of the same method, a single explanation, or no comparable pair are rejected.
def test_agreement_table_rejects_bad_inputs():
    with pytest.raises(ValueError):
        agreement_table([global_run("shap", [3, 2, 1]), global_run("shap", [1, 2, 3])])
    with pytest.raises(ValueError):
        agreement_table([global_run("shap", [3, 2, 1])])
    with pytest.raises(ValueError):
        agreement_table([global_run("shap", [3, 2, 1]), global_run("permutation", [1, 2, 3])], level="local")


def test_export_agreement(tmp_path):
    runs = [global_run("shap", [3, 2, 1]), global_run("permutation", [1, 2, 3])]
    table = pd.read_csv(export_agreement(runs, tmp_path / "agreement.csv", k=2))
    assert len(table) == 1
    assert table.loc[0, "k"] == 2
    assert table.loc[0, "rank_correlation"] == pytest.approx(-1.0)


# A plot is saved in each format; the first bytes of the file show it really is that format.
@pytest.mark.parametrize("suffix, start", [(".png", b"\x89PNG"), (".pdf", b"%PDF"), (".svg", b"<?xml")])
def test_export_figure_formats(tmp_path, suffix, start):
    from concordxai.core.plots import plot_importance

    path = export_figure(plot_importance([local_exp()]), tmp_path / "figures" / f"importance{suffix}")
    assert path.is_file()
    assert path.read_bytes().startswith(start)


# An unknown extension is rejected before anything is written.
def test_export_figure_rejects_unknown_format(tmp_path):
    from concordxai.core.plots import plot_importance

    with pytest.raises(ValueError):
        export_figure(plot_importance([local_exp()]), tmp_path / "importance.jpg")
    assert not (tmp_path / "importance.jpg").exists()


# Folders that do not exist yet are created.
def test_export_creates_folders(tmp_path):
    path = export_explanations([local_exp()], tmp_path / "results" / "run1" / "explanations.csv")
    assert path.is_file()


# Same content gives the same hash, different content a different one.
def test_file_hash(tmp_path):
    a, b, c = tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"
    a.write_text("same")
    b.write_text("same")
    c.write_text("different")
    assert file_hash(a) == file_hash(b)
    assert file_hash(a) != file_hash(c)
    assert len(file_hash(a)) == 64


# The Python version and the main packages are recorded.
def test_environment_info():
    info = environment_info()
    assert info["python"]
    assert info["packages"]["numpy"] == np.__version__
    assert "shap" in info["packages"]  # recorded even if not installed (then None)


# numpy values, paths and dataclasses (like Summary) can be written to JSON.
def test_export_json_handles_special_values(tmp_path):
    data = {
        "array": np.array([1.0, 2.0]),
        "number": np.float64(0.5),
        "flag": np.bool_(True),
        "file": tmp_path / "model.joblib",
        "summary": Summary(mean=0.9, std=0.05, min=0.85, max=0.95, n=3),
    }
    saved = json.loads(export_json(data, tmp_path / "data.json").read_text(encoding="utf-8"))
    assert saved["array"] == [1.0, 2.0]
    assert saved["number"] == 0.5 and saved["flag"] is True
    assert saved["file"].endswith("model.joblib")
    assert saved["summary"]["mean"] == 0.9


# The metadata file holds the settings, the versions and the fingerprint of each input file.
def test_export_metadata(tmp_path):
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"fake model")
    settings = {"seeds": [0, 1, 2], "k": 5}
    saved = json.loads(export_metadata(tmp_path / "meta.json", settings, {"model": model_file}).read_text(encoding="utf-8"))
    assert saved["settings"] == settings
    assert saved["input_files"]["model"]["name"] == "model.joblib"
    assert saved["input_files"]["model"]["sha256"] == file_hash(model_file)
    assert "created" in saved and "environment" in saved


# One row per feature, a value and a rank per method, most important first.
def test_results_table():
    shap = [Explanation(method="shap", values=[[3.0, -1.0, 0.5]], feature_names=["a", "b", "c"], signed=True, seed=s)
            for s in (0, 1)]
    perm = [Explanation(method="permutation", values=[0.2, 0.5, 0.0], feature_names=["a", "b", "c"], signed=False)]
    table = results_table({"shap": shap, "permutation": perm})
    assert list(table.columns) == ["feature", "shap", "shap_rank", "permutation", "permutation_rank", "mean_rank"]
    assert list(table["feature"]) == ["a", "b", "c"]  # mean ranks 1.5, 1.5, 3
    assert list(table["shap_rank"]) == [1, 2, 3]
    assert list(table["permutation_rank"]) == [2, 1, 3]


# Methods explaining different features cannot share one table.
def test_results_table_rejects_different_features():
    a = Explanation(method="shap", values=[1.0, 2.0], feature_names=["x", "y"], signed=True)
    b = Explanation(method="lime", values=[1.0, 2.0], feature_names=["x", "z"], signed=True)
    with pytest.raises(ValueError):
        results_table({"shap": [a], "lime": [b]})


# The two diagnostics as tables the GUI can show.
def test_diagnostics_tables():
    pairs = correlated_pairs_table([("a", "b", 0.95), ("a", "c", -0.85)])
    assert list(pairs.columns) == ["feature_a", "feature_b", "correlation"] and len(pairs) == 2
    perf = performance_table({"accuracy": 0.9, "majority_baseline": 0.6})
    assert list(perf["measure"]) == ["accuracy", "majority_baseline"]