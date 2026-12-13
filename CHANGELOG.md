# Changelog

All notable changes to ConcordXAI are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-13

### Added
- "Vary the data across seeds" setting (on by default; `--fixed-data` turns it off).
- Effect size in the noise baseline, with a "Beyond noise, small" verdict below 0.1 (1/k for top-k metrics).
- Support for loading `.skops` model files, with checks that reject untrusted types; available through the optional `skops` dependency.
- Warning when the model's ROC AUC is below 0.7.
- Warning when the top-k features include a tie.
- `examples/simulation/`, which checks how often the noise verdict is wrong.

### Changed
- The noise verdict uses a permutation test (p <= 0.05) instead of mean − 2 SD.
- Tied attributions get average ranks, and in agreement a tie only matches a tie.

## [0.1.0] - 2026-12-07

First public release.

### Added
- Desktop application (ttkbootstrap) with eight steps: Load, Settings, Results, Agreement, Noise, Local, Diagnostics and Export.
- Input checks for a trained scikit-learn classifier and its test and training data (CSV), with messages in plain language.
- SHAP (Kernel SHAP), LIME and permutation importance, each repeated over several random seeds, with an estimate of the remaining time.
- The six agreement metrics of Krishna et al. at the global level (four unsigned metrics) and the instance level (all six, SHAP vs LIME).
- Seed-noise baseline: each method's agreement with itself across seeds, a noise floor and a verdict for every pair of methods.
- Diagnostics: strongly correlated features and model performance against the majority baseline.
- Export: PDF report, CSV tables, PNG figures, metadata (settings, package versions, SHA-256 fingerprints) and a Python script that re-runs the analysis.
- Command line: `concordxai` runs interactively, or without questions with `--model`, `--test` and `--label`.
- Application log in `~/.concordxai/logs/`.
- Three examples in `examples/` (breast cancer, credit default, student dropout) with the script that builds them.
- Tests and continuous integration on Windows and Linux with Python 3.10 and 3.12.