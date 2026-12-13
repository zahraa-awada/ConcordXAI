import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from concordxai.io import (
    check_compatibility,
    guess_label_column,
    load_dataset,
    load_model,
    prepare_data,
    read_columns,
    sample_rows,
)


# Small fake dataset and a model trained on it
@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["age", "income", "debt"])
    y = (X["income"] - X["debt"] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    return model, X, y


# Saves the model and the dataset (with label column) to a temporary folder
@pytest.fixture
def files(tmp_path, data):
    model, X, y = data
    model_path = tmp_path / "model.joblib"
    csv_path = tmp_path / "data.csv"
    joblib.dump(model, model_path)
    X.assign(label=y).to_csv(csv_path, index=False)
    return model_path, csv_path


# ---- load_model ----

def test_load_model(files):
    model = load_model(files[0])
    assert hasattr(model, "predict_proba")


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.joblib")


def test_load_model_wrong_extension(tmp_path):
    path = tmp_path / "model.txt"
    path.write_text("hello")
    with pytest.raises(ValueError):
        load_model(path)


def test_load_model_without_predict_proba(tmp_path, data):
    _, X, y = data
    path = tmp_path / "reg.joblib"
    joblib.dump(LinearRegression().fit(X, y), path)
    with pytest.raises(TypeError):
        load_model(path)



def test_load_model_not_fitted(tmp_path):
    path = tmp_path / "unfitted.joblib"
    joblib.dump(LogisticRegression(), path)
    with pytest.raises(ValueError):
        load_model(path)


# ---- .skops support ----

def test_load_model_skops(tmp_path, data):
    sio = pytest.importorskip("skops.io")
    path = tmp_path / "model.skops"
    sio.dump(data[0], path)
    assert hasattr(load_model(path), "predict_proba")


def test_load_model_skops_untrusted_type_refused(tmp_path):
    sio = pytest.importorskip("skops.io")
    path = tmp_path / "bad.skops"
    sio.dump(np.random.default_rng(0).normal, path)
    with pytest.raises(ValueError, match="untrusted"):
        load_model(path)


# ---- load_dataset / read_columns ----

def test_load_dataset_splits_label(files):
    X, y = load_dataset(files[1], target="label")
    assert list(X.columns) == ["age", "income", "debt"]
    assert len(X) == len(y) == 200


def test_load_dataset_missing_label(files):
    with pytest.raises(ValueError):
        load_dataset(files[1], target="not_a_column")


def test_load_dataset_label_optional_and_missing(tmp_path, data):
    _, X, _ = data
    path = tmp_path / "train_no_label.csv"
    X.to_csv(path, index=False)
    X_loaded, y = load_dataset(path, target="label", label_required=False)
    assert y is None
    assert list(X_loaded.columns) == ["age", "income", "debt"]


def test_load_dataset_label_optional_but_present(files):
    X, y = load_dataset(files[1], target="label", label_required=False)
    assert y is not None and "label" not in X.columns


def test_read_columns(files):
    assert read_columns(files[1]) == ["age", "income", "debt", "label"]


# A column named target/label/class/y (any capitals) is picked first, otherwise the last column.
@pytest.mark.parametrize("columns, expected", [
    (["age", "Target", "debt"], "Target"),
    (["y", "age", "label"], "label"),  # "label" comes before "y" in the list of known names
    (["age", "income", "outcome"], "outcome"),
])
def test_guess_label_column(columns, expected):
    assert guess_label_column(columns) == expected


def test_guess_label_column_empty():
    with pytest.raises(ValueError):
        guess_label_column([])


# ---- check_compatibility ----

def test_columns_reordered_to_match_model(data):
    model, X, y = data
    out = check_compatibility(model, X[["debt", "age", "income"]], y)
    assert list(out.columns) == ["age", "income", "debt"]


def test_missing_column_rejected(data):
    model, X, _ = data
    with pytest.raises(ValueError, match="missing"):
        check_compatibility(model, X.drop(columns=["age"]))


def test_extra_column_rejected(data):
    model, X, _ = data
    with pytest.raises(ValueError, match="not trained on"):
        check_compatibility(model, X.assign(id=1))


def test_non_numeric_rejected(data):
    model, X, _ = data
    with pytest.raises(TypeError):
        check_compatibility(model, X.assign(age="old"))


def test_missing_values_rejected(data):
    model, X, _ = data
    X = X.copy()
    X.loc[0, "income"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        check_compatibility(model, X)


def test_unknown_labels_rejected(data):
    model, X, y = data
    with pytest.raises(ValueError, match="not classes"):
        check_compatibility(model, X, y.map({0: "no", 1: "yes"}))


# ---- sample_rows / prepare_data ----

def test_sample_rows_reproducible(data):
    _, X, _ = data
    a = sample_rows(X, 20, seed=5)
    b = sample_rows(X, 20, seed=5)
    assert len(a) == 20 and a.index.equals(b.index)


def test_sample_rows_more_than_available(data):
    _, X, _ = data
    assert len(sample_rows(X, 1000, seed=0)) == len(X)


def test_prepare_data_sizes(data):
    _, X, y = data
    d = prepare_data(X, y, n_background=30, n_explain=10, seed=0)
    assert len(d["X_background"]) == 30
    assert len(d["X_explain"]) == 10
    assert len(d["X_test"]) == len(d["y_test"]) == 200
    assert d["X_train"] is X


def test_prepare_data_with_training_set(data):
    _, X, y = data
    X_train, X_test, y_test = X.iloc[:120], X.iloc[120:], y.iloc[120:]
    d = prepare_data(X_test, y_test, X_train=X_train, n_background=20, n_explain=10, seed=0)
    assert d["X_train"] is X_train
    assert d["X_background"].index.isin(X_train.index).all()  # SHAP reference from train
    assert d["X_explain"].index.isin(X_test.index).all()      # explained rows from test
    assert d["X_test"] is X_test and d["y_test"] is y_test    # permutation on test


def test_prepare_data_reproducible(data):
    _, X, y = data
    a = prepare_data(X, y, n_background=20, n_explain=10, seed=3)
    b = prepare_data(X, y, n_background=20, n_explain=10, seed=3)
    assert a["X_background"].index.equals(b["X_background"].index)
    assert a["X_explain"].index.equals(b["X_explain"].index)
