# ConcordXAI

ConcordXAI is a desktop application that checks whether SHAP, LIME and permutation importance
agree when they explain the same trained scikit-learn classifier on tabular data. It measures their
agreement with the six metrics of Krishna et al., compares it with each method's own variation across
random seeds to tell real disagreement from noise, and points to likely causes such as correlated
features or a weak model. No programming is needed.

![The Noise step of ConcordXAI](https://raw.githubusercontent.com/zahraa-awada/ConcordXAI/main/docs/images/noise.png)

## Installation

Python 3.10 or later, on Windows or Linux:

```bash
pip install concordxai
```

For safer loading of supported model files in the `.skops` format, install the optional dependency:

```bash
pip install "concordxai[skops]"
```

Or from the source code:

```bash
git clone https://github.com/zahraa-awada/ConcordXAI.git
cd ConcordXAI
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # runs the tests
```
```

## Usage

### Desktop application

```bash
python -m concordxai
```
For safer loading of supported model files in the `.skops` format, install the optional dependency:

```bash
pip install "concordxai[skops]"

The window guides you through eight steps:

1. **Load**:a trained scikit-learn classifier (`.joblib`, `.pkl` or `.skops`), the test data (CSV with the label column) and, optionally, the training data.
2. **Settings**: the methods, the number of seeds and the other settings, then **Run**.
3. **Results**: what each method finds on its own.
4. **Agreement**: how far the methods agree, per pair.
5. **Noise**: whether the disagreement is beyond the methods' own seed-to-seed noise.
6. **Local**: SHAP and LIME compared row by row.
7. **Diagnostics**: correlated features and model performance, two known causes of disagreement.
8. **Export**: a PDF report, CSV tables, figures, metadata and a Python script that re-runs the analysis.

The [user guide](docs/user_guide.md) shows each step with a screenshot.

### Command line

The same analysis runs without the window:

```bash
concordxai --model model.joblib --test test.csv --label diagnosis --train train.csv --out results
```

It saves the same outputs as the Export step and prints the verdict for each pair of methods.
`concordxai --help` lists the settings (`--seeds`, `--k`, `--class`, `--methods`, ...).
Without arguments, `concordxai` asks for each input step by step.

### Re-running an analysis

Each export includes `analysis.py`. Running `python analysis.py` repeats the analysis with the same
inputs, settings and seeds, and saves the results in `concordxai_rerun/` next to the script.
## Examples

`examples/` holds three ready-to-load cases, used in the paper. Each folder contains `model.joblib`,
`test.csv` and `train.csv`.

| Folder | Dataset | Model | Label | Class to explain |
|---|---|---|---|---|
| `breast_cancer/` | Breast Cancer Wisconsin (Diagnostic) | Random forest | `diagnosis` | malignant |
| `credit/` | Default of Credit Card Clients | Gradient boosting | `default` | 1 |
| `dropout/` | Students' Dropout and Academic Success | Logistic regression | `Target` | Dropout |

For example:

```bash
concordxai --model examples/breast_cancer/model.joblib --test examples/breast_cancer/test.csv --train examples/breast_cancer/train.csv --label diagnosis
```

The files are built from the raw data in `examples/data/raw/` (stratified 70/30 split, seed 42):

```bash
pip install -e ".[examples]"
python examples/train_examples.py
```

The datasets come from the UCI Machine Learning Repository and are redistributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
 Wolberg et al. (1993, [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B)),
Yeh (2009, [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H)) 
and Realinho et al. (2021, [doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89)).

## Troubleshooting

ConcordXAI writes a log of what it did and of any errors to `~/.concordxai/logs/concordxai.log`
(on Windows: `C:\Users\<you>\.concordxai\logs\concordxai.log`). Please attach it when reporting a
problem in the [issues](https://github.com/zahraa-awada/ConcordXAI/issues).

Model files saved with joblib or pickle can run code when opened, so only load models from sources you trust. The `.skops` format provides safer model loading by checking for untrusted types before loading; files containing untrusted types are refused.

## Citation

If you use ConcordXAI, please cite it. GitHub's "Cite this repository" button gives the reference
from [`CITATION.cff`](CITATION.cff).

## Contact

For questions about ConcordXAI, contact Seifedine Kadry (seifedine.kadry@lau.edu.lb), or open an [issue](https://github.com/zahraa-awada/ConcordXAI/issues).

## License

MIT, see [`LICENSE`](LICENSE).