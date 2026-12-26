# Credit Risk Scoring

Predicting whether a loan applicant will default, using decision trees, random forests and XGBoost. This is the Module 6 project from [DataTalksClub's Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Problem

A bank receives loan applications and needs to estimate the risk: will this applicant pay the loan back (`ok`) or default? The model takes the applicant's profile (seniority, job, income, assets, debt, loan amount, price, and so on) and returns the probability of default. A threshold of 0.5 turns that probability into a yes/no decision.

## Dataset

- [Credit Scoring](https://github.com/gastonstat/CreditScoring) dataset; the copy used here is `CreditScoring.csv` from the [mlbookcamp-code](https://github.com/alexeygrigorev/mlbookcamp-code/tree/master/chapter-06-trees) repository.
- A copy is included as `data.csv`: 4,455 rows, 14 columns.
- Target: `status` (`ok` = 0, `default` = 1). About 28% of the rows are defaults. One row has an unknown status and is dropped, leaving 4,454.
- Features: 13 columns after dropping the target (seniority, home, time, age, marital, records, job, expenses, income, assets, debt, amount, price). The categorical columns are stored as numeric codes and get mapped to strings; missing values in `income`, `assets` and `debt` are stored as `99999999` and become NaN.

## Approach

1. Clean: lowercase column names, decode `status` / `home` / `marital` / `records` / `job` codes, replace `99999999` with NaN, drop the unknown-status row.
2. Split 60/20/20 with `random_state=11`: 2,672 training, 891 validation, 891 test rows.
3. Decision tree: fit an unlimited `DecisionTreeClassifier` (training AUC 1.0, validation 0.6499, overfitting), then limit `max_depth=2` (0.6685) and tune `max_depth` and `min_samples_leaf` on a grid; the heatmap picks `max_depth=6`, `min_samples_leaf=15` (validation AUC 0.7857).
4. Random forest: tune `n_estimators` (10 to 200), `max_depth` (5, 10, 15) and `min_samples_leaf` (1, 3, 5, 10, 50) on validation AUC; 200 trees, `max_depth=10`, `min_samples_leaf=3` gives 0.8246.
5. XGBoost: `DMatrix` + `xgb.train`, monitor train and validation AUC over 200 rounds (parsed from the training log), then tune `eta`, `max_depth` and `min_child_weight` one at a time; `eta=0.1`, `max_depth=3`, `min_child_weight=1`, 175 rounds gives 0.8351.
6. Final: compare the three tuned models on validation, refit the winner on training + validation (3,563 rows), score the test set once.

Tree and forest features: rows as dicts with missing values filled with 0, `DictVectorizer` one-hot encoding. The final XGBoost model keeps the NaNs, since XGBoost handles missing values natively.

## Results

| Model | Validation AUC |
|---|---:|
| Decision tree, unlimited | 0.6499 |
| Decision tree, `max_depth=2` | 0.6685 |
| Tuned decision tree (`max_depth=6`, `min_samples_leaf=15`) | 0.7857 |
| Random forest (200 trees, `max_depth=10`, `min_samples_leaf=3`) | 0.8246 |
| XGBoost (`eta=0.1`, `max_depth=3`, `min_child_weight=1`, 175 rounds) | **0.8351** |

XGBoost wins. Refit on training + validation and scored once on the test set, it reaches a test ROC AUC of **0.8291**.

## Project structure

```
credit-risk-scoring/
├── notebook.ipynb     # data prep, tree learning, tuning, final model
├── data.csv           # the dataset (4,455 × 14)
├── pyproject.toml     # dependencies
├── uv.lock
├── .python-version
├── .gitignore
└── README.md
```

## How to run

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`.

```bash
uv sync
```

Open `notebook.ipynb` in VS Code (or Jupyter), pick the `.venv` kernel and run all cells. `data.csv` is in the repository, so nothing needs downloading.

## Implementation notes

- scikit-learn 1.10 breaks ties between equally good tree splits randomly when `random_state` is not set; the tree fits use `random_state=1` so the numbers are the same on every run.
- Values differ slightly from the lesson texts (for example the unlimited tree gets 0.6499 validation AUC here vs 0.6548 in the lesson) because of the scikit-learn version; the conclusions are the same.
- `xgboost` 3.5.0: `xgb.DMatrix` needs `feature_names=list(dv.get_feature_names_out())`. The parameter sweeps use the loop form with `evals_result` from the lesson notes.
- No deployment in this module: the notebook is the deliverable.

## Credits

- Course and project: [DataTalksClub Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- Dataset: [Credit Scoring](https://github.com/gastonstat/CreditScoring), via [mlbookcamp-code](https://github.com/alexeygrigorev/mlbookcamp-code/tree/master/chapter-06-trees)
