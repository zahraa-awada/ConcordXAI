"""What the GUI knows about the current analysis: the loaded model and data, the settings and the runs.

Kept apart from the widgets so it can be tested without opening a window.
The tabs read from one Analysis object; only the Load and Settings tabs change it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from concordxai.core.diagnostics import model_performance
from concordxai.core.explainers import explain_lime, explain_permutation, explain_shap
from concordxai.core.explanation import Explanation
from concordxai.io.loading import check_compatibility, load_dataset, load_model, prepare_data, sample_rows

log = logging.getLogger(__name__)  # written to the log file once logging_config.setup_logging() runs

METHODS = ["shap", "lime", "permutation"]
METHOD_NAMES = {"shap": "SHAP", "lime": "LIME", "permutation": "Permutation"}

# progress(done, total, text): called before each run so the window can update its progress bar.
Progress = Callable[[int, int, str], None]


# Seconds left, from how long the finished runs took. A method not started yet is assumed to take as
# long as the average finished run (SHAP, the slowest, runs first, so this errs on the long side).
def remaining_seconds(durations: dict[str, list[float]], remaining: dict[str, int]) -> float | None:
    finished = [d for ds in durations.values() for d in ds]
    if not finished:
        return None
    overall = sum(finished) / len(finished)
    return sum(n * (sum(durations[m]) / len(durations[m]) if durations.get(m) else overall)
               for m, n in remaining.items())


# "about 40 s left", "about 3 min left", "about 1 h 5 min left".
def format_remaining(seconds: float) -> str:
    if seconds < 60:
        return f"about {max(5, round(seconds / 5) * 5)} s left"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min left"
    return f"about {minutes // 60} h {minutes % 60} min left"


# Each method draws its data samples from its own stream, so that SHAP and LIME with the same seed do not share the same bootstrap rows.
DATA_STREAMS = {"shap": 1_000, "lime": 2_000, "permutation": 3_000}


# n row positions drawn with replacement from range(n).
def bootstrap_rows(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=n)


# One function per method that runs it with a given seed.
# vary_data=False -> only the explainer's own randomness changes between seeds: the same background
#                    rows, explained rows and test set every time.
# vary_data=True  -> each seed also draws new data, so the noise baseline includes the variation that
#                    comes from the choice of data:
#                      SHAP         a new background sample (seed 0 keeps the default one)
#                      SHAP, LIME   a bootstrap of the explained rows for the global importance
#                                   (the explained rows themselves stay fixed for the local comparison)
#                      Permutation  a bootstrap of the test set
def seed_explainers(model, data: dict, class_index: int, n_repeats: int = 10,
                    vary_data: bool = True) -> dict[str, Callable[[int], Explanation]]:
    n_background, n_explain = len(data["X_background"]), len(data["X_explain"])

    def background(seed: int) -> pd.DataFrame:
        return sample_rows(data["X_train"], n_background, seed) if vary_data and seed else data["X_background"]

    def with_rows(explanation: Explanation, method: str, seed: int) -> Explanation:
        if vary_data:
            explanation.global_rows = bootstrap_rows(n_explain, DATA_STREAMS[method] + seed)
            explanation.settings["vary_data"] = True
        return explanation

    def shap_run(seed: int) -> Explanation:
        e = explain_shap(model, background(seed), data["X_explain"], seed, class_index)
        return with_rows(e, "shap", seed)

    def lime_run(seed: int) -> Explanation:
        e = explain_lime(model, data["X_train"], data["X_explain"], seed, class_index)
        return with_rows(e, "lime", seed)

    def permutation_run(seed: int) -> Explanation:
        X, y = data["X_test"], data["y_test"]
        if vary_data:
            rows = bootstrap_rows(len(X), DATA_STREAMS["permutation"] + seed)
            X, y = X.iloc[rows], y.iloc[rows]
        e = explain_permutation(model, X, y, seed, n_repeats=n_repeats)
        if vary_data:
            e.settings["vary_data"] = True
        return e

    return {"shap": shap_run, "lime": lime_run, "permutation": permutation_run}


class Cancelled(Exception):
    """The user pressed Cancel during a run."""

# Everything chosen on the Settings tab.
@dataclass
class Settings:
    methods: list[str] = field(default_factory=lambda: list(METHODS))
    n_seeds: int = 5          # runs per method, for the noise baseline
    n_background: int = 50    # rows SHAP compares against
    n_explain: int = 25       # rows explained by SHAP and LIME
    k: int = 5                # top features used by the top-k agreement metrics
    n_repeats: int = 10       # permutation repeats
    class_index: int = 1      # column of predict_proba that SHAP and LIME explain
    vary_data: bool = True    # each seed also draws new data samples (see seed_explainers)

    # Raises ValueError with a message the user can act on.
    def check(self, n_features: int, n_classes: int) -> None:
        unknown = [m for m in self.methods if m not in METHODS]
        if unknown:
            raise ValueError(f"Unknown methods: {unknown}.")
        if len(self.methods) < 2:
            raise ValueError("Choose at least 2 methods to compare.")
        if self.n_seeds < 2:
            raise ValueError("Use at least 2 seeds: the noise baseline compares a method with itself.")
        if not 1 <= self.k <= n_features:
            raise ValueError(f"Top features (k) must be between 1 and {n_features}, the number of features.")
        for name, value in [("Background size", self.n_background), ("Rows to explain", self.n_explain),
                            ("Permutation repeats", self.n_repeats)]:
            if value < 1:
                raise ValueError(f"{name} must be at least 1.")
        if not 0 <= self.class_index < n_classes:
            raise ValueError("Choose a class of the model to explain.")


class Analysis:
    def __init__(self) -> None:
        self.unload()

    # Forgets the model, the data and the results (e.g. when the user changes the inputs after a check).
    def unload(self) -> None:
        self.model = None
        self.model_path: Path | None = None
        self.test_path: Path | None = None
        self.train_path: Path | None = None
        self.target: str | None = None
        self.X: pd.DataFrame | None = None        # test features, in the model's column order
        self.y: pd.Series | None = None           # test labels
        self.X_train: pd.DataFrame | None = None  # optional training features
        self.performance: dict[str, float] = {}
        self.settings: Settings | None = None     # settings of the last finished run
        self.data: dict = {}                      # pieces of data the explainers used
        self.runs: dict[str, list[Explanation]] = {}

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def has_results(self) -> bool:
        return bool(self.runs)

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns) if self.X is not None else []

    @property
    def classes(self) -> list:
        return list(self.model.classes_) if self.model is not None else []

    # Loads and checks everything. Nothing is replaced unless every check passes,
    # so a failed load keeps the previous model and data. Earlier runs are cleared.
    def load(self, model_path: str | Path, test_path: str | Path, target: str,
             train_path: str | Path | None = None) -> None:
        model = load_model(model_path)
        X, y = load_dataset(test_path, target)
        X = check_compatibility(model, X, y)
        X_train = None
        if train_path:
            X_train, _ = load_dataset(train_path, target, label_required=False)
            X_train = check_compatibility(model, X_train)
        performance = model_performance(model, X, y)

        self.model, self.X, self.y, self.X_train, self.target = model, X, y, X_train, target
        self.model_path, self.test_path = Path(model_path), Path(test_path)
        self.train_path = Path(train_path) if train_path else None
        self.performance = performance
        self.settings, self.data, self.runs = None, {}, {}
        log.info("Loaded %s and %s (label %s, %d rows, %d features)", self.model_path.name, self.test_path.name,
                 target, len(X), X.shape[1])

    # Numbers shown on the Load tab after a successful check.
    def summary(self) -> dict[str, str]:
        counts = self.y.value_counts().sort_index()
        return {
            "Test rows": str(len(self.X)),
            "Training rows": str(len(self.X_train)) if self.X_train is not None else "not given",
            "Features": f"{self.X.shape[1]} (all numeric, no missing values)",
            "Classes": " · ".join(f"{c}: {n}" for c, n in counts.items()),
        }

    def default_settings(self) -> Settings:
        return Settings(k=min(5, len(self.feature_names)), class_index=1 if len(self.classes) > 1 else 0)

    # Runs every chosen method once per seed. Checks `cancelled` before each run;
    # a run already started is finished first (SHAP and LIME cannot be stopped half-way).
    def run(self, settings: Settings, progress: Progress | None = None,
            cancelled: Callable[[], bool] = lambda: False) -> dict[str, list[Explanation]]:
        if not self.loaded:
            raise ValueError("Load a model and a dataset first.")
        settings.check(len(self.feature_names), len(self.classes))
        data = prepare_data(self.X, self.y, self.X_train, n_background=settings.n_background,
                            n_explain=settings.n_explain, seed=0)
        explainers = seed_explainers(self.model, data, settings.class_index, settings.n_repeats,
                                     settings.vary_data)

        log.info("Run started: %s", settings)
        started = time.perf_counter()
        total = len(settings.methods) * settings.n_seeds
        done = 0
        runs: dict[str, list[Explanation]] = {}
        durations: dict[str, list[float]] = {m: [] for m in settings.methods}  # seconds per finished run
        for m in settings.methods:
            runs[m] = []
            for seed in range(settings.n_seeds):
                if cancelled():
                    log.info("Run cancelled")
                    raise Cancelled
                if progress:
                    text = f"Running {METHOD_NAMES[m]} — seed {seed + 1} of {settings.n_seeds}"
                    left = remaining_seconds(durations, {k: settings.n_seeds - len(runs.get(k, []))
                                                         for k in settings.methods})
                    if left is not None:  # known after the first run
                        text += f" · {format_remaining(left)}"
                    progress(done, total, text)
                start = time.perf_counter()
                runs[m].append(explainers[m](seed))
                durations[m].append(time.perf_counter() - start)
                done += 1
        if progress:
            progress(total, total, "Finished")

        self.settings, self.data, self.runs = settings, data, runs
        log.info("Run finished in %.0f s", time.perf_counter() - started)
        return runs

    # One line for the status bar, e.g. "3 methods × 5 seeds · 25 rows explained".
    def run_description(self) -> str:
        s = self.settings
        text = f"{len(s.methods)} methods × {s.n_seeds} seeds"
        if "X_explain" in self.data and ({"shap", "lime"} & set(s.methods)):
            text += f" · {len(self.data['X_explain'])} rows explained"
        return text