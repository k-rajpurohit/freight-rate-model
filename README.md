# Freight Rate Prediction

Predicts the posted rate for a truck load from its lane, equipment, weight, date and market index.
LightGBM on log rate-per-mile, validated forward in time. Full write-up: `reports/report.docx`.

## Results

Forward validation (train on earlier months, score each of June to October):

| Model | MAPE | Median APE |
|---|---|---|
| Median $/mile by equipment and distance band (baseline) | 4.47% | 3.95% |
| **LightGBM: lane + time + market index (chosen)** | **1.67%** | **1.44%** |

On loads touching 8 cities held out of training entirely: 1.9 to 2.0%.

## Setup

Python 3.11. Put the assessment data files in `data/`:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

The data files are not committed, because they belong to Spotter.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/validate.py      # forward-in-time model comparison -> reports/validation_*.csv
python src/train.py         # final model -> validation_predictions.csv, fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python src/make_report.py   # optional: rebuilds reports/report.docx
```

`score.py` is Spotter's scorer, unchanged. It validates both files and writes
`scorer_results/candidate_december.png`.

## Code map

| File | What it does |
|---|---|
| `src/features.py` | Cleaning (sign-flipped weights, missing market index, city coordinate lookup), feature building, corrupted-label check |
| `src/validate.py` | Expanding-window folds by month, model comparison, unseen-city check, feature importance |
| `src/train.py` | Fits the final model on all clean development loads and writes both prediction files |
| `src/eda.py`, `src/eda2.py` | Exploratory checks behind the data-quality findings |
| `src/make_report.py` | Builds the DOCX report from saved results |

## Key decisions

- **Split by time, not at random.** Every load to predict is from Nov to Dec 2025; the development data ends on 31 Oct.
- **Target is log rate-per-mile.** Rates scale with distance; the log keeps errors proportional.
- **1.41% of labels removed as corrupted** (2 to 6 times, or under half of, the typical $/mile for similar loads). Keeping them doubles the error.
- **No city names as features.** 8 validation cities never appear in training; coordinates and distance carry over.
- **quote_signal excluded.** It is close to noise and made forward error worse.
- **market_index used together with elapsed time and days-to-quarter-end.** On its own, its level misleads the model across months.
