# Data dictionary

I-Cheng Yeh's [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) contains 30,000 Taiwanese credit-card customers and payment histories from April to September 2005. The [UCI source page](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients) documents the variables and the [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/). The output represents the dataset's next-month default-payment label.

| Columns | Meaning | Role and treatment |
|---|---|---|
| `ID` | Customer identifier | Schema and uniqueness check |
| `default payment next month` | 1 for observed default payment in the following month, 0 otherwise | Binary target |
| `LIMIT_BAL` | Credit limit in New Taiwan dollars | Numeric predictor |
| `AGE` | Age in years | Numeric predictor |
| `EDUCATION` | 1 graduate school, 2 university, 3 high school, 4 other | Categorical predictor. Pooled observed codes 0, 5 and 6 into an `undocumented` level, preserving code 4 separately |
| `PAY_0`, `PAY_2`–`PAY_6` | Repayment status, September back to April | Categorical predictors. The source documents −1 for duly paid and positive codes for months late, with 9 covering nine or more. Codes −2 and 0 retain their literal labels |
| `BILL_AMT1`–`BILL_AMT6` | Monthly statement balances in New Taiwan dollars, September back to April | Numeric predictors. Signed balances are retained |
| `PAY_AMT1`–`PAY_AMT6` | Amount paid in New Taiwan dollars, September back to April | Numeric predictors. Zero is a valid amount |
| `SEX` | 1 male, 2 female, as labelled in the source | Subgroup diagnostic only |
| `MARRIAGE` | 1 married, 2 single, 3 other. The source gives no definition for code 0 | Subgroup diagnostic only. Codes remain literal |

The logistic pipeline standardizes the numeric features within each training fold. Both models learn one-hot columns within training and map an unseen level to an all-zero indicator block. The L2 logistic uses all indicators so the penalty treats the category columns symmetrically. The boosting pipeline passes numeric features directly to the trees.

The loader checks the workbook digest, schema, unique IDs, complete integer values and key amount ranges. `results/training_audit.json` records category counts, signed bill amounts and repeated predictor vectors among distinct customer IDs in the training partition.
