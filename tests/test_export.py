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
    environment_info,
    explanation_table,
    export_explanations,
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
    return NoiseComparison(method_a="shap", method_b="lime", self_a=s, self_b=s, cross=cross, noise_floor=0.8)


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


# The stability CSV has the labels, the numbers and the verdict (cross 0.3 < floor 0.8 -> real disagreement).
def test_export_stability(tmp_path):
    path = export_stability([noise_result()], tmp_path / "stability.csv", metric="rank", level="global")
    row = pd.read_csv(path).iloc[0]
    assert (row["metric"], row["level"], row["method_a"], row["method_b"]) == ("rank", "global", "shap", "lime")
    assert row["cross_mean"] == 0.3
    assert row["gap"] == pytest.approx(0.5)
    assert bool(row["beyond_noise"]) is True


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
