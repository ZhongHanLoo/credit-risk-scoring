# Credit Risk Scoring

I compared decision trees, random forests and XGBoost to rank loan applications by default risk. XGBoost reached **0.8305 ROC AUC on 891 test applications**. The biggest improvement came earlier: limiting the depth and leaf size of a single tree raised validation AUC from 0.6499 to 0.7857.

[Read the executed notebook](notebook.ipynb)

## What changed the ranking?

The unrestricted tree scored 1.0000 on training data but only 0.6499 on validation. I tried limiting depth first. Depth 5 looked best until I also varied the minimum number of applications per leaf. With at least 15 applications per leaf, depth 6 came out ahead.

![Validation ROC AUC: decision tree 0.7857, random forest 0.8246, XGBoost 0.8351.](validation.png)

Averaging 200 trees improved the ranking further. XGBoost led the forest by 0.0105 AUC on validation. To check how much that gap depended on the applications in the sample, I resampled the same rows for both models 2,000 times. The middle 95% of differences ran from −0.0030 to +0.0234. Some samples favoured the forest. This check holds the models fixed and does not account for tuning on the same validation set.

The chart compares the configurations I kept, not the peaks of every sweep. For example, XGBoost reached 0.8367 with a minimum child weight of 30 at round 159. I retained the guided settings (learning rate 0.1, depth 3, child weight 1, 175 rounds). The notebook shows the alternatives alongside each choice.

## Data and evaluation

The [Credit Scoring dataset](https://github.com/gastonstat/CreditScoring) contains 4,455 applications. I excluded one unknown outcome, leaving 1,254 defaults and 3,200 repayments. I used the other 13 fields as predictors and split the rows into 2,672 for training, 891 for validation and 891 for testing (seed 11).

I refitted XGBoost on the 3,563 training and validation records. Missing amounts were filled with zero in both validation and final fitting. This treats unreported amounts and actual zeros alike.

Zero fill makes an unreported amount look like a real zero. One test row also matches a development row on all 13 raw inputs. AUC measures ranking here. It does not establish that the scores are calibrated probabilities or that a particular lending threshold is appropriate.

## How to run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands in the project directory:

```bash
uv sync --locked
uv run python -m nbconvert --execute --to notebook notebook.ipynb --output replay.ipynb --ExecutePreprocessor.kernel_name=python3
```

Alternatively, select the `.venv` kernel in VS Code and run `notebook.ipynb` from the top. The notebook reads the included `data.csv` and regenerates `validation.png`.

## Acknowledgements

This guided project follows [DataTalksClub ML Zoomcamp, Module 6: Decision Trees and Ensemble Learning](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/06-trees). The [course data copy](https://github.com/alexeygrigorev/mlbookcamp-code/tree/master/chapter-06-trees) is included here.
