# Global Fishing Effort 2024: an end-to-end ML pipeline

Machine Learning and Data Analytics (6COSC017C-n), Coursework 1.
Student ID: **18503**

Repository: https://github.com/ShoafzalDataAnalyst/fishing-effort-ml
Live app: https://fishing-effort-ml.streamlit.app

## Project goal

Using AIS-derived apparent fishing effort for 2024, this project:

1. predicts whether any fishing occurs in a grid cell and month,
2. predicts how much fishing occurs (log fishing hours) where it does,
3. classifies the fishing gear type,
4. clusters fishing grounds,

and audits how uneven AIS coverage biases the results.

## Data

| Item | Detail |
|---|---|
| Name | Global AIS-based Apparent Fishing Effort Dataset, Version 3.0 |
| Publisher | Global Fishing Watch |
| Source | https://doi.org/10.5281/zenodo.14982712 (https://zenodo.org/records/14982712) |
| Used files | `fleet-monthly-csvs-10-v3-2024.zip` (13,838,619 rows, 10 columns) and `fishing-vessels-v3.csv` (94,457 vessels in 2024, 22 columns) |
| Licence | CC BY-NC 4.0 (non-commercial use only) |

Citation: Global Fishing Watch. 2025. Global AIS-based Apparent Fishing Effort Dataset, Version 3.0. https://doi.org/10.5281/zenodo.14982712

The code in this repository is MIT licensed. The data is **not** covered by the MIT licence; it remains CC BY-NC 4.0 and must be attributed to Global Fishing Watch.

The raw data is too large for Git. The notebooks and the app use a stratified working sample that `src/make_sample.py` builds from the raw files (see below).

## Setup

Python 3.11 or newer. `requirements.txt` is the single dependency file and holds exact versions, so the saved models load the same way everywhere (scikit-learn refuses some models saved by another version).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the app (no raw data needed)

The repository contains the working sample, the trained models and the results, so the app runs straight after setup:

```bash
streamlit run app/Home.py
```

Pages: 1 Explore data, 2 Preprocessing choices, 3 Train a model, 4 Model performance, 5 Predict fishing, 6 Identify gear.

## Reproduce from scratch

1. Download `fleet-monthly-csvs-10-v3-2024.zip` and `fishing-vessels-v3.csv` from the Zenodo record above into `data/raw/` (about 13.8 million rows; not committed).
2. Build the sample (random seed 42):
   ```bash
   python src/make_sample.py --per-gear 20000
   ```
   This writes `data/processed/fishing_sample.parquet` (about 320,000 rows) and `fishing_app_sample.parquet` (50,000 rows for the app). CSV copies are git-ignored.
3. Run the notebooks in order: `01_eda`, `02_preprocessing`, `03_modelling` (saves `models/*.joblib` and `reports/cv_results.json`), `04_evaluation` (saves `reports/test_results.json` and the figures). Setting the environment variable `CW_FAST=1` runs a small, quick version for checking that everything executes.
4. Print the results tables: `python src/results_table.py`.
5. To refresh the pinned versions after changing the environment: `python src/pin_versions.py`.

## Repository structure

```
data/raw/          raw downloads (not committed)
data/processed/    working sample (parquet, committed)
notebooks/         01 EDA, 02 preprocessing, 03 modelling, 04 evaluation
src/               make_sample.py, features.py (shared preprocessing), plotstyle.py, results_table.py, pin_versions.py
app/               Home.py and pages/ (multi-page Streamlit app)
models/            saved pipelines (each under 50 MB)
reports/           cv_results.json, test_results.json, figures/
```

## Design decisions

- **Two-part target.** 68.2% of rows have zero fishing and hours are very right-skewed, so the project predicts `any_fishing` (classifier) and `log1p(fishing_hours)` among fishing rows (regressor).
- **Geographic block split.** Whole 10 x 10 degree blocks are held out (80/20, seed 42) and tuning uses GroupKFold by block, because neighbouring cells are near-copies. The test blocks are used once, in notebook 04.
- **No leakage.** Imputing, scaling and encoding sit inside scikit-learn pipelines, so they are fitted on training rows only. The gear classifier excludes the vessel columns, which are flag x gear averages and would reveal the label.
- **Two feature sets.** Set A is deployable (location, season, gear, flag, vessel summaries). Set B adds total vessel hours and `mmsi_present`; it is an upper bound only, because total hours already contain the fishing hours.
- **Dropped columns.** `mean_engine_kw` and `mean_tonnage_gt` (Spearman 0.90 to 0.94 with length).

## Results

Cross-validation on the training blocks (set A):

| Task | Result | Reference point |
|---|---|---|
| Occurrence | ROC-AUC about 0.73, PR-AUC about 0.52 | random guessing PR-AUC 0.31 |
| Hours | RMSE about 1.25, R-squared about 0.13 | predicting the mean gives R-squared 0 |
| Gear (16 classes) | macro-F1 about 0.36 | chance 0.0625 |
| Clusters | silhouette 0.379 at K = 5 | ARI with gear 0.03 (clusters are regional) |

Held-out test results and cross-validation tables (generated by `python src/results_table.py`):

### Test results (held-out geographic blocks, used once)

| Task | Model | Metric | Value |
|---|---|---|---|
| Occurrence | Set A (deployable) | ROC-AUC / PR-AUC | 0.720 / 0.562 |
| Occurrence | Set A (deployable) | F1 at 0.5 / F1 at tuned threshold | 0.396 / 0.577 |
| Occurrence | Set B (+ hours, mmsi_present) | ROC-AUC / PR-AUC | 0.896 / 0.823 |
| Occurrence | Set B (+ hours, mmsi_present) | F1 at 0.5 / F1 at tuned threshold | 0.747 / 0.757 |
| Hours | baseline | RMSE / MAE / R-squared | 1.330 / 1.086 / -0.002 |
| Hours | A | RMSE / MAE / R-squared | 1.215 / 0.975 / 0.165 |
| Hours | B | RMSE / MAE / R-squared | 0.646 / 0.429 / 0.763 |
| Gear (16 classes) | Hist gradient boosting | macro-F1 (95% CI) / accuracy | 0.391 (0.333 to 0.480) / 0.370 |

### Cross-validation on training blocks (occurrence, set A)

| Model | ROC-AUC | PR-AUC | F1 at 0.5 |
|---|---|---|---|
| Dummy (prior) | 0.500 | 0.308 | 0.000 |
| Logistic regression | 0.705 | 0.470 | 0.540 |
| Random forest | 0.722 | 0.506 | 0.319 |
| Hist gradient boosting | 0.725 | 0.517 | 0.348 |

### Cross-validation on training blocks (hours, set A)

| Model | RMSE | MAE | R-squared |
|---|---|---|---|
| Dummy (mean) | 1.361 | 1.113 | -0.035 |
| Ridge regression | 1.277 | 1.035 | 0.087 |
| Random forest | 1.268 | 1.014 | 0.099 |
| Hist gradient boosting | 1.246 | 1.004 | 0.130 |

## Known limitations

- 2024 data is provisional (vessel classifications may change).
- AIS reception is uneven across regions and changed in 2022, so "no fishing" can mean "no coverage".
- Flag states are partly inferred from the first digits of the vessel identifier and can be wrong.
- Apparent fishing effort is an estimate, not a catch measurement.
- The working sample is stratified by gear type (about 20,000 rows each) and does not keep the natural gear mix.
- Predictions are for grid cells and months, not individual vessels. Gear classification is weak (macro-F1 about 0.36) and should not be used operationally.
- Set B scores are inflated by construction and are shown only as an upper bound.

## Weekly milestones

See the commit history. Each week's work is committed with a message describing the milestone.

## Use of AI tools

I used an AI assistant (Claude, by Anthropic) during this coursework. It was used for:

- **Exploratory data analysis:** drafting the code for the EDA notebook and its figures.
- **Dashboard building:** drafting the code for the multi-page Streamlit app.
- **Machine learning algorithms:** drafting the preprocessing, modelling and evaluation code, including the pipelines, cross-validation, tuning and the clustering code.
- **Supporting work:** debugging errors, drafting this README, and suggesting a structure for the report.

I ran all the notebooks and the app myself on my own machine, checked the outputs and results, and I can explain the code and the design decisions. The report text is my own writing. All figures in the README and the report come from my notebook outputs and the files in `reports/`.

## Licence

Code: MIT. Data: CC BY-NC 4.0, attribution to Global Fishing Watch (see above).