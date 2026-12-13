"""Loading the trained model and the dataset, checking they fit together, and
preparing the pieces of data each explainer needs.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle", ".skops"}


class UntrustedModelError(ValueError):
    """A .skops file contains types that are not trusted, so it is not loaded."""


# Opens a .skops file only if it contains no untrusted types (needs the optional skops package).
def _load_skops(path: Path):
    try:
        import skops.io as sio
    except ImportError as e:
        raise ImportError(
            'Loading .skops files needs the optional dependency skops: pip install "concordxai[skops]"'
        ) from e
    untrusted = sio.get_untrusted_types(file=path)
    if untrusted:
        raise UntrustedModelError(
            f"Refusing to load {path.name}: it contains untrusted types {sorted(untrusted)}."
        )
    return sio.load(path, trusted=[])


# Opens a saved scikit-learn model and checks it can be explained.
#  users should only load files they trust.
def load_model(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.suffix.lower() not in MODEL_EXTENSIONS:
        raise ValueError(f"Model file must be one of {sorted(MODEL_EXTENSIONS)}, got '{path.suffix}'.")

    try:
        if path.suffix.lower() == ".skops":
            model = _load_skops(path)
        else:
            model = joblib.load(path)
    except (ImportError, UntrustedModelError):
        raise
    except Exception as e:  # corrupted file, missing library, not a model file...
        raise ValueError(f"Could not load the model from {path.name}: {e}") from e

    # The explainers call predict_proba, so a model without it cannot be explained.
    if not hasattr(model, "predict_proba"):
        raise TypeError("The model must have a predict_proba method (a scikit-learn classifier).")
    # classes_ only exists after the model has been trained (fit).
    if not hasattr(model, "classes_"):
        raise ValueError("The model has not been trained. Load a fitted model.")
    return model


# Reads a CSV file and splits it into the features (X) and the label column (y).
# label_required=True  -> the label column must be in the file (test set).
# label_required=False -> the label column may be missing (training set); then y is None
#                         and every column is treated as a feature.
def load_dataset(
    path: str | Path, target: str, label_required: bool = True
) -> tuple[pd.DataFrame, pd.Series | None]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Dataset must be a .csv file, got '{path.suffix}'.")

    data = pd.read_csv(path)
    if data.empty:
        raise ValueError("The dataset is empty.")
    if target not in data.columns:
        if label_required:
            raise ValueError(f"Label column '{target}' not found. Available columns: {list(data.columns)}")
        return data, None

    y = data[target]
    if y.isna().any():
        raise ValueError(f"The label column '{target}' has missing values.")
    X = data.drop(columns=[target])
    return X, y


# Lists the column names of a CSV without loading the whole file,
# so the GUI can show them in a dropdown for choosing the label column.
def read_columns(path: str | Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


LABEL_NAMES = ("target", "label", "class", "y")


# Best guess for the label column: one named target, label, class or y (any capitals), otherwise the last column.
def guess_label_column(columns: list[str]) -> str:
    if not columns:
        raise ValueError("The dataset has no columns.")
    by_lower = {c.lower(): c for c in columns}
    for name in LABEL_NAMES:
        if name in by_lower:
            return by_lower[name]
    return columns[-1]


# Checks the dataset fits the model: same features, numeric, no missing values,
# and (if y is given) labels the model knows. Returns X with its columns in the
# same order the model was trained with.
def check_compatibility(model, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Data must be a pandas DataFrame with one column per feature.")

    # Models trained on a DataFrame remember the column names in feature_names_in_.
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        missing = [c for c in expected if c not in X.columns]
        extra = [c for c in X.columns if c not in expected]
        if missing:
            raise ValueError(f"The dataset is missing columns the model needs: {missing}")
        if extra:
            raise ValueError(f"The dataset has columns the model was not trained on: {extra}")
        X = X[expected]  # same order as during training
    # Models trained on a numpy array only remember how many columns there were.
    elif hasattr(model, "n_features_in_") and X.shape[1] != model.n_features_in_:
        raise ValueError(f"The model expects {model.n_features_in_} features, the dataset has {X.shape[1]}.")

    # SHAP and LIME work on numbers only.
    non_numeric = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        raise TypeError(f"These columns are not numeric: {non_numeric}. Encode them before loading.")

    with_nan = [c for c in X.columns if X[c].isna().any()]
    if with_nan:
        raise ValueError(f"These columns have missing values: {with_nan}")

    # The labels must be classes the model can predict, e.g. not "yes"/"no" for a model trained on 0/1.
    if y is not None:
        if len(y) != len(X):
            raise ValueError("X and y have different numbers of rows.")
        unknown = sorted(set(np.unique(y)) - set(model.classes_), key=str)
        if unknown:
            raise ValueError(f"The labels {unknown} are not classes of the model {list(model.classes_)}.")

    return X


# Picks n random rows (all rows if there are fewer than n). Same seed gives the same rows.
def sample_rows(X: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive.")
    if n >= len(X):
        return X.copy()
    return X.sample(n=n, random_state=seed)


# Builds the pieces of data each explainer needs.
# The test set (unseen, labelled data) is required; the training set is optional.
# If a training set is given it is used as SHAP's and LIME's reference data,
# otherwise the test set is used for everything.
#   X_train      -> LIME learns what normal feature values look like (all rows of the reference data)
#   X_background -> SHAP's "average person" reference (small sample of the reference data, SHAP is slow)
#   X_explain    -> rows whose predictions SHAP and LIME explain (small sample of the test set)
#   X_test, y_test -> permutation importance and model performance (all rows of the test set)
def prepare_data(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train: pd.DataFrame | None = None,
    n_background: int = 100,
    n_explain: int = 50,
    seed: int = 0,
) -> dict[str, pd.DataFrame | pd.Series]:
    reference = X_test if X_train is None else X_train
    return {
        "X_train": reference,
        "X_background": sample_rows(reference, n_background, seed),
        "X_explain": sample_rows(X_test, n_explain, seed + 1),
        "X_test": X_test,
        "y_test": y_test,
    }