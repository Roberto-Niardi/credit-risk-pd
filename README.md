# Credit-card default probability

This project estimates next-month payment-default risk for 30,000 Taiwanese credit-card customers and evaluates how a risk team could prioritise a limited manual-review queue.

At a cutoff chosen on validation, the model flagged **10.2% of test customers** (509 of 5,000) and identified **32.4% of observed defaults** (365 of 1,126).

[One-page executive summary](reports/Credit_Risk_PD_Executive_Summary.pdf)

## Held-out test results

| Model | ROC AUC | Average precision | Log loss | Brier |
|---|---:|---:|---:|---:|
| Training prevalence | 0.500 | 0.225 | 0.534 | 0.175 |
| L2 logistic | 0.771 | 0.554 | 0.438 | 0.136 |
| Gradient boosting | **0.788** | **0.570** | **0.427** | **0.134** |

Validation selected sigmoid-calibrated gradient boosting by log loss. Test precision at the review cutoff above was 71.7%.

## Reproduce the analysis

Create an environment with Python 3.12 or later and install `requirements.txt`. The reference run used Python 3.12 and scikit-learn 1.10. On Windows PowerShell, from the extracted project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m credit_pd
.\.venv\Scripts\python.exe render_reports.py
```

On macOS or Linux, use `.venv/bin/python` in the same commands. The first run downloads the official UCI workbook if the default data path is empty. To reuse a local copy, pass `--data "path/to/default_of_credit_card_clients.xls"` to `python -m credit_pd`. The original bytes are checked against the workbook SHA-256, so renaming the file is fine. Run outputs go to `results/`. The report command reads that directory and writes the two PDFs to `reports/`.

## Experimental design

- Uniform random split without replacement into 20,000 training, 5,000 validation and 5,000 test rows. NumPy's seed is 42.
- Within training, five stratified folds select hyperparameters by log loss. The logistic penalty, tree size and minimum leaf size use small explicit grids. Sigmoid calibration candidates learn from out-of-fold predictions on training with the chosen hyperparameters.
- Validation log loss selects each family's raw or sigmoid variant and the overall model. Validation scores set cutoffs for four review capacities, with tied scores kept together. The 10% capacity is the reference for the subgroup diagnostic.
- The run records the chosen model, variants, settings and cutoffs before scoring the test set. Fixed-prediction client bootstrap intervals use 1,000 draws for test ROC AUC and Brier score.
- The model uses 21 features, including repayment histories and amounts. Sex and marital status are used only for the test subgroup diagnostic.

## Results and review materials

- [Validation report](reports/Credit_Risk_PD_Validation_Report.pdf).
- [Data dictionary and coding decisions](data_dictionary.md).
- [Logistic regression log loss by fold and alpha](results/logistic_cv_log_loss.csv).
- [Validation and test metrics, with bootstrap intervals](results/metrics.json).
- [Frozen selection and thresholds](results/frozen_protocol.json).
- Review thresholds and metrics on [validation](results/review_thresholds_validation.csv) and [test](results/review_thresholds_test.csv).
- [ROC](results/roc.png), [calibration](results/calibration.png) and [default rates by risk band](results/risk_bands.png).
- [Risk-band data](results/risk_bands.csv), [subgroup review diagnostics](results/group_diagnostic.csv) and [training data audit](results/training_audit.json).

This is a historical, same-cohort validation. The dataset provides one next-month outcome per customer and supports an illustrative review queue. The report discusses the scope of the evidence and the trade-off between the selected booster and the more interpretable logistic model.

## Review thresholds

The evaluation uses review capacities of 5%, 10%, 20% and 30% on validation. Each cutoff fills as much of the available capacity as possible while keeping equal scores together. The same cutoffs apply on test, where the actual review share depends on the distribution of predicted probabilities.

| Validation capacity | PD cutoff | Test reviews | Defaults found | Precision | Recall | False-positive rate |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 68.13% | 252 | 193 | 76.6% | 17.1% | 1.5% |
| 10% | 58.25% | 509 | 365 | 71.7% | 32.4% | 3.7% |
| 20% | 32.99% | 990 | 572 | 57.8% | 50.8% | 10.8% |
| 30% | 23.05% | 1,485 | 726 | 48.9% | 64.5% | 19.6% |

Moving from the 10% to the 20% validation capacity finds 207 additional defaults on test for 481 additional reviews. The two CSVs also report true positives, false positives, false negatives and true negatives. To reproduce cutoff selection through validation, run `python -m credit_pd --development-only`.

## Sensitivity to the logistic penalty

The expanded grid uses alpha values 0, 0.1, 1, 3, 5, 10, 20, 30 and 100. The original five training folds and preprocessing are shared across all values. The reported test evaluation was frozen before this training-only comparison. Alpha 10 remains the training-CV minimum.

At alpha zero, full one-hot blocks and the intercept make the design rank deficient. Some rare indicators also occur with just one outcome in the data used to fit a fold. The alpha-zero losses record the numerical predictions returned by the solver at its stopping tolerance. They should be interpreted as a numerical comparison with an unpenalized fit.

To reproduce the table from the project directory on PowerShell:

```powershell
.\.venv\Scripts\python.exe -m credit_pd --logistic-cv-only
```

## Source and attribution

Yeh, I.-C. (2009). *Default of Credit Card Clients* [dataset]. UCI Machine Learning Repository. [DOI and source](https://doi.org/10.24432/C55S3H). The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project downloads the source and transparently applies the transformations in the data dictionary.

Portfolio project for Roberto Niardi. Implementation and report were produced with AI assistance.
