"""Define candidate models and choose their settings using development data."""

import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC, SEED

LOGISTIC_ALPHAS = (0.0, 0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 30.0, 100.0)


def make_pipeline(model, scale_numeric):
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler() if scale_numeric else "passthrough", NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def training_folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def logistic_search(folds, *, refit=True):
    pipeline = make_pipeline(LogisticRegression(solver="lbfgs", max_iter=1000), scale_numeric=True)
    return GridSearchCV(
        pipeline, {"model__alpha": LOGISTIC_ALPHAS}, scoring="neg_log_loss",
        cv=folds, refit=refit, error_score="raise",
    )


def logistic_cv_table(search):
    scores = search.cv_results_
    table = pd.DataFrame({"alpha": scores["param_model__alpha"]})
    for fold in range(search.n_splits_):
        table[f"fold_{fold + 1}_log_loss"] = -scores[f"split{fold}_test_score"]
    table["mean_log_loss"] = -scores["mean_test_score"]
    unpenalized_loss = table.loc[table["alpha"].eq(0.0), "mean_log_loss"].item()
    table["delta_vs_alpha_0"] = table["mean_log_loss"] - unpenalized_loss
    return table


def develop_candidates(x_train, y_train, x_val, y_val):
    folds = training_folds()
    candidates = {"prevalence": DummyClassifier(strategy="prior").fit(x_train, y_train)}
    details = {}
    searches = {
        "logistic": logistic_search(folds),
        "boosting": GridSearchCV(
            make_pipeline(
                HistGradientBoostingClassifier(
                    learning_rate=0.07, early_stopping=False, random_state=SEED,
                ),
                scale_numeric=False,
            ),
            {
                "model__max_leaf_nodes": [7, 15],
                "model__max_iter": [100, 200],
                "model__min_samples_leaf": [50, 150],
                "model__l2_regularization": [1.0],
            },
            scoring="neg_log_loss", cv=folds, error_score="raise",
        ),
    }
    for name, search in searches.items():
        fit = search.fit(x_train, y_train)
        base = fit.best_estimator_
        calibrated = CalibratedClassifierCV(
            clone(base), method="sigmoid", cv=folds, ensemble=False,
        ).fit(x_train, y_train)
        losses = {
            "raw": float(log_loss(y_val, base.predict_proba(x_val)[:, 1])),
            "sigmoid": float(log_loss(y_val, calibrated.predict_proba(x_val)[:, 1])),
        }
        variant = min(losses, key=losses.get)
        candidates[name] = base if variant == "raw" else calibrated
        details[name] = {
            "training_cv_log_loss": float(-fit.best_score_),
            "settings": fit.best_params_,
            "validation_variants_log_loss": losses,
            "variant": variant,
        }
    return candidates, details, logistic_cv_table(searches["logistic"])
