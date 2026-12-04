# ConcordXAI

ConcordXAI measures how much SHAP, LIME and permutation importance agree when they explain the
same trained scikit-learn classifier on tabular data. It reports the agreement metrics of
Krishna et al. and compares the agreement between methods with each method's own variation
across random seeds.

> Status: early development (v0.1.0).

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,gui]"
python -m concordxai            # starts the desktop application
pytest                          # runs the tests
```

## Examples

`examples/` holds three ready-to-load cases. Each folder contains `model.joblib`, `test.csv` and `train.csv`.

| Folder | Dataset | Model | Label | Class to explain |
|---|---|---|---|---|
| `breast_cancer/` | Breast Cancer Wisconsin (Diagnostic) | Random forest | `diagnosis` | malignant |
| `credit/` | Default of Credit Card Clients | Gradient boosting | `default` | 1 |
| `dropout/` | Students' Dropout and Academic Success | Logistic regression | `Target` | Dropout |

They are built from the raw data in `examples/data/raw/` (stratified 70/30 split, seed 42):

    pip install python-calamine xlrd
    python examples/train_examples.py

The datasets come from the UCI Machine Learning Repository and are redistributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Wolberg et al. (1993,
[doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B)), Yeh (2009,
[doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H)) and Realinho et al. (2021,
[doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89)).

## License

MIT, see `LICENSE`.