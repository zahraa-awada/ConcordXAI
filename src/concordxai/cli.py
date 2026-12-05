"""Command-line interface. Two ways to use it:

    concordxai --model model.joblib --test test.csv --label diagnosis [--train train.csv] [--out results]
        runs the whole analysis without questions (same steps and outputs as the GUI's Export,
        including analysis.py) and prints each pair's verdict. See `concordxai --help` for the settings.

    concordxai
        starts an interactive session that walks through the analysis step by step:

    Step 1  Load       dataset, label column, model, compatibility check, correlated features
    Step 2  Model      how good the model is (accuracy, F1, majority baseline)
    Step 3  Explain    SHAP, LIME and permutation, each run with several seeds
    Step 4  Agreement  agreement between the methods, and whether it is beyond seed noise

After each step the results are printed, and the tables (CSV) and plots (PNG) are saved in the results folder.
"""

from __future__ import annotations

import argparse
import logging
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Callable

import pandas as pd

from concordxai import __version__
from concordxai.logging_config import setup_logging
from concordxai.report import export_all, noise_results
from concordxai.session import Analysis, Settings
from concordxai.core import plots
from concordxai.core.diagnostics import correlated_pairs, model_performance
from concordxai.core.explainers import explain_lime, explain_permutation, explain_shap
from concordxai.core.stability import noise_baseline
from concordxai.io.export import (
    ALL_FEATURE_METRICS,
    TOP_K_METRICS,
    agreement_table,
    export_explanations,
    export_figure,
    export_global_importance,
    export_metadata,
    export_table,
    metrics_for,
    stability_table,
)
from concordxai.io.loading import (
    check_compatibility,
    guess_label_column,
    load_dataset,
    load_model,
    prepare_data,
    read_columns,
)

METHODS = ["shap", "lime", "permutation"]
METRICS = metrics_for("local")  # all six
SIGNLESS = {"sign_agreement": "feature_agreement", "signed_rank_agreement": "rank_agreement"}
ERRORS = (ValueError, TypeError, FileNotFoundError, IndexError)


# ---- asking the user ----

# Asks a question. Pressing Enter gives the default (shown in brackets).
def _ask(question: str, default: object = None) -> str:
    hint = f" [{default}]" if default is not None else ""
    answer = input(f"{question}{hint}: ").strip().strip('"').strip("'")  # paths dragged in on Windows have quotes
    return answer if answer or default is None else str(default)


# Asks again until `check` accepts the answer. `check` turns the answer into a value or raises an error.
def _ask_until_ok(question: str, check: Callable[[str], object], default: object = None):
    while True:
        try:
            return check(_ask(question, default))
        except ERRORS as e:
            print(f"  Error: {e}")


def _whole_number(low: int, high: int | None = None) -> Callable[[str], int]:
    def check(answer: str) -> int:
        if not answer.isdigit() or int(answer) < low or (high is not None and int(answer) > high):
            raise ValueError(f"Type a whole number between {low} and {high}." if high else
                             f"Type a whole number of at least {low}.")
        return int(answer)
    return check


# Accepts the number or the name of an option.
def _one_of(options: list[str]) -> Callable[[str], str]:
    def check(answer: str) -> str:
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if answer in options:
            return answer
        raise ValueError("Type the number or the name of one of the options.")
    return check


def _methods(answer: str) -> list[str]:
    chosen = [m.strip().lower() for m in answer.replace(",", " ").split()]
    unknown = [m for m in chosen if m not in METHODS]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}. Choose from {METHODS}.")
    chosen = list(dict.fromkeys(chosen))  # drop repeats, keep order
    if len(chosen) < 2:
        raise ValueError("Choose at least 2 methods to compare.")
    return chosen


def _numbered(options: list[str]) -> None:
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")


# Asks whether to go on to the next step. Returns False if the user wants to stop.
def _go_on(next_step: str) -> bool:
    return _ask(f"\nPress Enter to continue to {next_step}, or q to quit", "").lower() not in ("q", "quit")


def _name(method: str) -> str:
    return plots.NAMES.get(method, method)


def _title(text: str) -> None:
    print(f"\n=== {text} ===")


def _show_table(table: pd.DataFrame) -> None:
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _save(fig, out: Path, name: str) -> None:
    print(f"  Saved {export_figure(fig, out / 'figures' / f'{name}.png')}")


# ---- the four steps ----

def step_load(out: Path) -> dict:
    _title("Step 1: Load the dataset and the model")

    def dataset(path: str) -> tuple[Path, list[str]]:
        if Path(path).suffix.lower() != ".csv":
            raise ValueError("The dataset must be a .csv file.")
        return Path(path), read_columns(path)

    data_path, columns = _ask_until_ok("Dataset (CSV file)", dataset)
    print("Columns in the dataset:")
    _numbered(columns)
    target = _ask_until_ok("Which column is the label? (number or name)", _one_of(columns),
                           default=guess_label_column(columns))
    X, y = load_dataset(data_path, target)
    print(f"  {len(X)} rows, {X.shape[1]} features, label '{target}'")

    # Loads the model and checks it fits the dataset; any problem is shown and the question asked again.
    def model_for_data(path: str):
        model = load_model(path)
        return Path(path), model, check_compatibility(model, X, y)

    model_path, model, X = _ask_until_ok("Model file (.joblib or .pkl)", model_for_data)
    print(f"  OK: {type(model).__name__} with classes {list(model.classes_)}")

    pairs = correlated_pairs(X)
    if pairs:
        print("\nStrongly correlated features (|correlation| >= 0.8). The methods may split the credit between them,")
        print("which looks like disagreement:")
        for a, b, r in pairs:
            print(f"  {a} - {b}: {r:+.2f}")
        export_table(pd.DataFrame(pairs, columns=["feature_a", "feature_b", "correlation"]),
                     out / "correlated_features.csv")
    else:
        print("\nNo strongly correlated features (|correlation| >= 0.8).")

    return {"data_path": data_path, "model_path": model_path, "target": target, "model": model, "X": X, "y": y}


def step_model(session: dict, out: Path) -> None:
    _title("Step 2: Model results")
    performance = model_performance(session["model"], session["X"], session["y"])
    for name, value in performance.items():
        print(f"  {name.replace('_', ' '):<18} {value:.3f}")
    if performance["accuracy"] <= performance["majority_baseline"] + 0.05:
        print("  Warning: the model is barely better than always guessing the most common class,")
        print("  so its explanations (and their agreement) mean little.")
    export_table(pd.DataFrame([performance]), out / "model_performance.csv")
    session["performance"] = performance


def step_explain(session: dict, out: Path) -> None:
    _title("Step 3: Explain the model")
    model, X, y = session["model"], session["X"], session["y"]

    print(f"Methods: {', '.join(METHODS)}")
    methods = _ask_until_ok("Methods to run", _methods, default=" ".join(METHODS))
    n_seeds = _ask_until_ok("Number of seeds (each method is run once per seed)", _whole_number(2), default=3)
    n_rows = len(X)
    if "shap" in methods or "lime" in methods:
        n_rows = _ask_until_ok("Rows to explain with SHAP and LIME (more = slower)", _whole_number(1), default=50)

    data = prepare_data(X, y, n_explain=n_rows, seed=0)
    class_index = 1 if len(model.classes_) > 1 else 0
    print(f"  Explaining the probability of class {model.classes_[class_index]!r}")
    explainers = {
        "shap": lambda seed: explain_shap(model, data["X_background"], data["X_explain"], seed, class_index),
        "lime": lambda seed: explain_lime(model, data["X_train"], data["X_explain"], seed, class_index),
        "permutation": lambda seed: explain_permutation(model, data["X_test"], data["y_test"], seed),
    }

    seeds = list(range(n_seeds))
    runs = {}
    for m in methods:
        runs[m] = []
        for seed in seeds:
            print(f"  Running {_name(m)}, seed {seed} ...", flush=True)
            runs[m].append(explainers[m](seed))

    all_runs = [r for m in methods for r in runs[m]]
    print(f"  Saved {export_explanations(all_runs, out / 'explanations.csv')}")
    print(f"  Saved {export_global_importance(all_runs, out / 'global_importance.csv')}")

    print("\nTop 5 features per method (mean over seeds):")
    for m in methods:
        mean = pd.DataFrame([r.global_importance() for r in runs[m]], columns=X.columns).mean()
        print(f"  {_name(m):<12} {', '.join(mean.nlargest(5).index)}")

    print("\nPlots:")
    for m in methods:
        _save(plots.plot_importance(runs[m]), out, f"importance_{m}")
    if "shap" in methods:
        _save(plots.plot_shap_beeswarm(runs["shap"], data["X_explain"]), out, "shap_beeswarm")
    _save(plots.plot_importance_comparison(runs), out, "importance_comparison")
    _save(plots.plot_rank_dots(runs), out, "rank_dots")
    _save(plots.plot_rank_heatmap(runs), out, "rank_heatmap")

    session.update(methods=methods, seeds=seeds, n_rows=n_rows, class_index=class_index, runs=runs)


def step_agreement(session: dict, out: Path) -> None:
    _title("Step 4: Agreement between the methods")
    runs, methods = session["runs"], session["methods"]
    n_features = session["X"].shape[1]

    k = _ask_until_ok("k, the number of top features the top-k metrics look at",
                      _whole_number(1, n_features), default=min(5, n_features))
    print("Metric for the seed-noise check (sign metrics are used at the local level only):")
    _numbered(METRICS)
    chosen = _ask_until_ok("Metric (number or name)", _one_of(METRICS), default=1)

    # Global compares the overall rankings (every method). Local compares row by row (SHAP and LIME only).
    levels = ["global"] + (["local"] if "shap" in methods and "lime" in methods else [])
    for level in levels:
        # Global values have no sign, so a sign metric is replaced by the same metric without signs.
        metric_name = chosen if chosen in metrics_for(level) else SIGNLESS[chosen]
        metric = partial(TOP_K_METRICS[metric_name], k=k) if metric_name in TOP_K_METRICS \
            else ALL_FEATURE_METRICS[metric_name]
        print(f"\n--- {level.capitalize()} agreement ---")

        # Agreement table: one run per method (the first seed).
        table = agreement_table([runs[m][0] for m in methods], k=k, level=level)
        _show_table(table.drop(columns=["level", "k"]))
        export_table(table, out / f"agreement_{level}.csv")

        # Seed-noise check: is the disagreement bigger than each method's disagreement with itself?
        pairs = [(a, b) for a, b in combinations(methods, 2)
                 if level == "global" or (runs[a][0].is_local and runs[b][0].is_local)]
        results = [noise_baseline(runs[a], runs[b], metric, level) for a, b in pairs]
        print(f"\nCompared with seed noise ({metric_name}):")
        for r in results:
            verdict = "REAL disagreement (beyond noise)" if r.beyond_noise else "within noise"
            print(f"  {_name(r.method_a)} vs {_name(r.method_b)}: agreement {r.cross.mean:.2f}, "
                  f"noise floor {r.noise_floor:.2f} -> {verdict}")
        export_table(stability_table(results, metric_name, level), out / f"stability_{level}.csv")

        print("\nPlots:")
        for name in metrics_for(level):
            _save(plots.plot_agreement_heatmap(table, name), out, f"agreement_{level}_{name}")
        _save(plots.plot_noise_baseline(runs, metric, metric_name, level), out, f"noise_baseline_{level}")
        if level == "local":
            shap_lime = next(r for r in results if {r.method_a, r.method_b} == {"shap", "lime"})
            _save(plots.plot_local_agreement(runs["shap"][0], runs["lime"][0], metric, metric_name,
                                             shap_lime.noise_floor), out, f"local_agreement_{metric_name}")

    session.update(k=k, metric=chosen)


# Settings, package versions and fingerprints of the input files, so the analysis can be reproduced.
def save_metadata(session: dict, out: Path) -> None:
    keys = ["target", "methods", "seeds", "n_rows", "class_index", "k", "metric", "performance"]
    settings = {key: session[key] for key in keys if key in session}
    path = export_metadata(out / "metadata.json", settings,
                           {"model": session["model_path"], "dataset": session["data_path"]})
    print(f"\nSaved {path}")


def run_session(out: Path) -> int:
    print(f"ConcordXAI {__version__}: agreement between SHAP, LIME and permutation importance")
    print(f"Results will be saved in: {out.resolve()}")
    session: dict = {}
    try:
        session.update(step_load(out))
        steps = [
            ("step 2 (model results)", step_model),
            ("step 3 (explain the model, this can take a few minutes)", step_explain),
            ("step 4 (agreement)", step_agreement),
        ]
        for next_step, step in steps:
            if not _go_on(next_step):
                break
            step(session, out)
        else:
            print("\nDone.")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    if "model_path" in session:
        save_metadata(session, out)
    return 0


# ---- without questions: everything comes from the flags ----

# --class accepts a class name ("malignant") or its position in the model's classes (0, 1, ...).
def _class_index(analysis: Analysis, answer: str | None) -> int:
    if answer is None:
        return analysis.default_settings().class_index
    names = [str(c) for c in analysis.classes]
    if answer in names:
        return names.index(answer)
    if answer.isdigit() and int(answer) < len(names):
        return int(answer)
    raise ValueError(f"Unknown class '{answer}'. The model's classes are: {', '.join(names)}.")


def _progress(done: int, total: int, text: str) -> None:
    print(f"  [{done}/{total}] {text}", flush=True)


def run_batch(args: argparse.Namespace) -> int:
    log = logging.getLogger("concordxai.cli")  # by name: __name__ is "__main__" with `python -m concordxai.cli`
    out = Path(args.out)
    try:
        analysis = Analysis()
        analysis.load(args.model, args.test, args.label, args.train)
        print(f"Loaded {Path(args.model).name} and {Path(args.test).name}: "
              + ", ".join(f"{name} {value:.3f}" for name, value in analysis.performance.items()))
        defaults = analysis.default_settings()
        settings = Settings(
            methods=_methods(args.methods) if args.methods else defaults.methods,
            n_seeds=args.seeds, n_background=args.background, n_explain=args.explain,
            k=args.k if args.k is not None else defaults.k, n_repeats=args.repeats,
            class_index=_class_index(analysis, args.class_name))
        print(f"Explaining class {analysis.classes[settings.class_index]} with "
              f"{', '.join(_name(m) for m in settings.methods)} ({settings.n_seeds} seeds each)")
        analysis.run(settings, progress=_progress)
        written = export_all(analysis, out, script=True)
    except ERRORS as e:
        log.warning("Command-line run failed: %s", e)
        print(f"Error: {e}")
        return 1
    print(f"\nSaved {len(written)} files to {out.resolve()}")
    for r in noise_results(analysis):
        verdict = "beyond noise" if r.beyond_noise else "within noise"
        print(f"{_name(r.method_a)} - {_name(r.method_b)}: {verdict} "
              f"(rank correlation {r.cross.mean:.2f}, noise floor {r.noise_floor:.2f})")
    return 0


def main(argv: list[str] | None = None) -> int:
    logger = setup_logging()
    logger.info("Starting ConcordXAI CLI")
    defaults = Settings()
    parser = argparse.ArgumentParser(
        prog="concordxai",
        description="Measure agreement between SHAP, LIME and permutation importance. With --model, --test "
                    "and --label the analysis runs without questions; without them, an interactive session "
                    "walks through it step by step.",
    )
    parser.add_argument("--version", action="version", version=f"concordxai {__version__}")
    parser.add_argument("--out", default="concordxai_results", help="folder for the results (default: concordxai_results)")
    batch = parser.add_argument_group("run without questions")
    batch.add_argument("--model", help="trained scikit-learn classifier (.joblib or .pkl)")
    batch.add_argument("--test", help="test data (CSV) with the label column")
    batch.add_argument("--label", help="name of the label column")
    batch.add_argument("--train", help="training data (CSV), optional: reference data for SHAP and LIME")
    batch.add_argument("--methods", help="comma-separated, e.g. shap,lime (default: all three)")
    batch.add_argument("--class", dest="class_name", help="class to explain: name or index (default: the second class)")
    batch.add_argument("--seeds", type=int, default=defaults.n_seeds, help=f"runs per method (default: {defaults.n_seeds})")
    batch.add_argument("--background", type=int, default=defaults.n_background,
                       help=f"rows SHAP compares against (default: {defaults.n_background})")
    batch.add_argument("--explain", type=int, default=defaults.n_explain,
                       help=f"rows explained by SHAP and LIME (default: {defaults.n_explain})")
    batch.add_argument("--k", type=int, help="top features for the top-k metrics (default: 5)")
    batch.add_argument("--repeats", type=int, default=defaults.n_repeats,
                       help=f"permutation repeats (default: {defaults.n_repeats})")
    args = parser.parse_args(argv)

    given = [name for name in ("model", "test", "label") if getattr(args, name)]
    if given and len(given) < 3:
        parser.error("--model, --test and --label are needed together")
    if given:
        return run_batch(args)
    return run_session(Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())