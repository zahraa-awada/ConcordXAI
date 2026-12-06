# ConcordXAI user guide

This guide walks through one analysis in the desktop application, using the Breast Cancer example in
`examples/breast_cancer/`. Start the application with:

```bash
python -m concordxai
```

The step bar at the top lists the eight steps. Steps that need a finished run stay grey until then,
and each one can be opened at any time.

## 1. Load

![Load step](images/load.png)

Choose the trained model (`model.joblib`), the test data (`test.csv`) and, optionally, the training
data (`train.csv`), then the label column (`diagnosis`). Press **Check**. ConcordXAI checks that the
model is trained and gives probabilities, that the data has the model's features, all numeric with
no missing values, and that the labels are classes the model knows. If something is wrong, it says
what to fix. Otherwise it shows a summary of the data and the model's accuracy next to the majority
baseline, the accuracy of always predicting the most common class.

## 2. Settings

Choose the methods to compare and the settings, then press **Run**:

| Setting | Meaning | Default |
|---|---|---|
| Seeds | how many times each method is run, for the noise baseline | 5 |
| Background size | rows SHAP compares each explained row against | 50 |
| Rows to explain | rows explained by SHAP and LIME | 25 |
| Top features (k) | features compared by the top-k metrics | 5 |
| Permutation repeats | shuffles per feature in permutation importance | 10 |
| Class to explain | the class whose probability SHAP and LIME explain | the second class |

The run happens in the background with an estimate of the remaining time, and it can be cancelled.

## 3. Results

![Results step](images/results.png)

What each method finds on its own: a sortable table with each feature's importance and rank under
every method, and a plot of the chosen method (bar chart, SHAP summary plot or a single row).

## 4. Agreement

![Agreement step](images/agreement.png)

How far the methods agree, for each pair. Left: each feature's rank under every method. A long grey
line marks a feature the methods rank differently. Right: a heatmap of the chosen metric and a table
of all metrics.

## 5. Noise

![Noise step](images/noise.png)

Is the disagreement real, or could changing the random seed alone explain it? Each method is compared
with itself across seeds (its noise) and with the other method. The dashed line is the noise floor,
the lowest agreement the noisier method normally reaches with itself. Agreement below it means the
methods disagree beyond noise. A sentence under the table states the verdict for each pair.

## 6. Local

![Local step](images/local.png)

SHAP and LIME compared one explained row at a time, with all six metrics, and the distribution of a
metric across all rows.

## 7. Diagnostics

Two known causes of disagreement: pairs of strongly correlated features, which affect permutation
importance, and a model that barely beats the majority baseline, whose explanations say little
about the data. Both are available as soon as the inputs are loaded.

## 8. Export

Choose what to save and the output folder, then press **Export**:

- **PDF report**: summary, tables and figures in one file
- **Tables (CSV)**: every result, including the raw attributions of each run
- **Figures (PNG)**: the plots as shown in the steps
- **Metadata (JSON)**: settings, package versions and fingerprints of the input files
- **Python script**: `analysis.py`, which re-runs the analysis without the window (`python analysis.py`)

## The metrics

| Metric | Fraction of... | Used |
|---|---|---|
| Feature agreement | top-k features that both methods select | global, local |
| Rank agreement | top-k positions held by the same feature | global, local |
| Sign agreement | top-k features selected by both with the same sign | local |
| Signed rank agreement | top-k positions held by the same feature with the same sign | local |
| Rank correlation | Spearman correlation between the ranks of all features (-1 to 1) | global, local |
| Pairwise rank agreement | pairs of features ordered the same way | global, local |

The two sign metrics are only used locally, since global importances are all positive.