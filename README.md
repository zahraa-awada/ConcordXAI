# ConcordXAI

ConcordXAI measures how much SHAP, LIME and permutation importance agree when
they explain the same trained scikit-learn model on tabular data. It reports
the standard agreement metrics of Krishna et al. and compares the agreement
between methods with each method's own variation across random seeds.

> Status: early development (v0.1.0). Not ready for use yet.

## Project layout

```
src/concordxai/
    core/        analysis code: explainers, agreement metrics, stability, diagnostics (no GUI imports)
    io/          loading models and data, exporting reports and scripts
    gui/         desktop interface (ttkbootstrap), only calls the core
    cli.py       command-line interface (`concordxai`)
    __main__.py  `python -m concordxai` starts the GUI
tests/           pytest tests for the core
examples/        example datasets and scripts
docs/            user and developer documentation
paper/           SoftwareX manuscript (LaTeX)
.github/workflows/  CI: tests on Windows and Linux
CITATION.cff     how to cite the software
CHANGELOG.md     changes per version
```

## Development setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev,gui]"
pytest
```

## License

MIT, see `LICENSE`.
