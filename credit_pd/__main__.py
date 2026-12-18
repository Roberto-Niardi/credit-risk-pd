"""Run the experiment and write aggregate evaluation artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from .data import (
    FEATURES, GROUPS, SEED, TARGET, WORKBOOK, audit_training,
    load_workbook, predictors, split_indices,
)
from .evaluation import (
    bootstrap_intervals, group_policy_table, probability_metrics, review_cost_scenarios,
    review_metrics, review_threshold, review_threshold_table, risk_bands,
)
from .modeling import develop_candidates, logistic_cv_table, logistic_search, training_folds

LABELS = {"prevalence": "Training prevalence", "logistic": "L2 logistic", "boosting": "Gradient boosting"}
COLORS = {"prevalence": "#7d8893", "logistic": "#126c85", "boosting": "#a44926"}
REFERENCE_CAPACITY = 0.10
REVIEW_CAPACITIES = (0.05, REFERENCE_CAPACITY, 0.20, 0.30)


def save_plot(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_figures(output, y, probabilities, metrics, bands, selected):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#25333d", "axes.titleweight": "bold",
    })
    fig, ax = plt.subplots(figsize=(6.1, 4.0), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color=COLORS["prevalence"], label="Chance · 0.500")
    for name in ("logistic", "boosting"):
        fpr, tpr, _ = roc_curve(y, probabilities[name])
        ax.plot(fpr, tpr, color=COLORS[name], label=f"{LABELS[name]} · {metrics[name]['roc_auc']:.3f}")
    ax.set(xlabel="False-positive rate", ylabel="Default recall", title="ROC on the held-out test set")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.2)
    save_plot(fig, output, "roc")

    fig, ax = plt.subplots(figsize=(6.1, 4.0), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#929da6", label="Ideal calibration")
    largest = 0.0
    for name, probability in probabilities.items():
        observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
        largest = max(largest, float(max(observed)), float(max(predicted)))
        ax.plot(predicted, observed, "o-" if name != "prevalence" else "o",
                color=COLORS[name], label=LABELS[name], markersize=4.5)
    upper = min(1.0, 0.1 * np.ceil((largest + 0.035) / 0.1))
    ax.set(xlim=(0, upper), ylim=(0, upper), aspect="equal", xlabel="Mean predicted default probability",
           ylabel="Observed default fraction", title="Calibration on the held-out test set")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    save_plot(fig, output, "calibration")

    fig, ax = plt.subplots(figsize=(6.6, 3.7), layout="constrained")
    ax.bar(bands.band - 0.19, bands.predicted, 0.38, color="#126c85", label="Mean predicted")
    ax.bar(bands.band + 0.19, bands.observed, 0.38, color="#c37449", label="Observed")
    ax.set(xticks=bands.band, xlabel="Validation-defined risk band (low to high)",
           ylabel="Default probability / fraction", title=f"Test risk bands · {LABELS[selected]}")
    ax.legend(frameon=False)
    ax.yaxis.grid(alpha=0.2)
    ax.set_axisbelow(True)
    save_plot(fig, output, "risk_bands")


def run(data_path, output, draws, *, development_only=False):
    frame, checksum = load_workbook(data_path)
    splits = split_indices(len(frame))
    train = frame.iloc[splits["train"]]
    val = frame.iloc[splits["validation"]]
    x_train, y_train = predictors(train), train[TARGET].to_numpy()
    x_val, y_val = predictors(val), val[TARGET].to_numpy()
    audit = audit_training(train)
    print("Training and validating three models...", flush=True)
    with threadpool_limits(limits=2):
        models, tuning, logistic_cv = develop_candidates(x_train, y_train, x_val, y_val)
        val_predictions = {name: model.predict_proba(x_val)[:, 1] for name, model in models.items()}
        val_metrics = {name: probability_metrics(y_val, p) for name, p in val_predictions.items()}
        selected = min(val_metrics, key=lambda name: val_metrics[name]["log_loss"])
        selected_val = val_predictions[selected]
        thresholds = {
            capacity: review_threshold(selected_val, capacity)
            for capacity in REVIEW_CAPACITIES
        }
        threshold = thresholds[REFERENCE_CAPACITY]
        frozen = {
            "selected": selected, "selection_metric": "validation log loss",
            "capacity_target": REFERENCE_CAPACITY, "score_threshold": threshold, "tuning": tuning,
            "validation_policy": review_metrics(y_val, selected_val, threshold),
            "review_thresholds": [
                {"validation_capacity": capacity, "score_threshold": value}
                for capacity, value in thresholds.items()
            ],
        }
        output.mkdir(parents=True, exist_ok=True)
        logistic_cv.to_csv(output / "logistic_cv_log_loss.csv", index=False)
        review_threshold_table(y_val, selected_val, thresholds).to_csv(
            output / "review_thresholds_validation.csv", index=False,
        )
        cost_scenarios = review_cost_scenarios(y_val, selected_val, threshold)
        cost_scenarios.to_csv(output / "review_cost_scenarios.csv", index=False)
        (output / "frozen_protocol.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
        if development_only:
            print(f"Selected {selected}. Wrote validation thresholds to {output / 'review_thresholds_validation.csv'}.",
                  flush=True)
            return
        print(f"Frozen: {selected}; scoring the held-out test...", flush=True)
        test = frame.iloc[splits["test"]]
        x_test, y_test = predictors(test), test[TARGET].to_numpy()
        test_predictions = {name: model.predict_proba(x_test)[:, 1] for name, model in models.items()}
        review_threshold_table(y_test, test_predictions[selected], thresholds).to_csv(
            output / "review_thresholds_test.csv", index=False,
        )
        test_metrics = {name: probability_metrics(y_test, p) for name, p in test_predictions.items()}
        summary = {
            "workbook_sha256": checksum, "split_seed": SEED,
            "split_sizes": {name: len(index) for name, index in splits.items()},
            "split_defaults": {
                "train": int(sum(y_train)), "validation": int(sum(y_val)), "test": int(sum(y_test)),
            },
            "predictors": FEATURES, "audit_only_columns": GROUPS,
            "bootstrap_draws": draws, "validation": val_metrics, "test": test_metrics,
            "test_ci_95": bootstrap_intervals(y_test, test_predictions, draws=draws),
            "test_policy": review_metrics(y_test, test_predictions[selected], threshold),
        }
    bands = risk_bands(y_test, test_predictions[selected], val_predictions[selected])
    bands.to_csv(output / "risk_bands.csv", index=False)
    group_policy_table(test, y_test, test_predictions[selected], threshold, GROUPS).to_csv(
        output / "group_diagnostic.csv", index=False,
    )
    for name, content in [("metrics.json", summary), ("training_audit.json", audit)]:
        (output / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    create_figures(output, y_test, test_predictions, test_metrics, bands, selected)
    print(json.dumps({"selected": selected, "validation": val_metrics, "test": test_metrics,
                      "test_policy": summary["test_policy"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data") / WORKBOOK)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--logistic-cv-only", action="store_true",
                       help="Evaluate the logistic alpha grid on the five training folds.")
    modes.add_argument("--development-only", action="store_true",
                       help="Run training and validation, including selection of review thresholds.")
    args = parser.parse_args()
    if args.logistic_cv_only:
        frame, _ = load_workbook(args.data)
        train = frame.iloc[split_indices(len(frame))["train"]]
        with threadpool_limits(limits=2):
            search = logistic_search(training_folds(), refit=False)
            search.fit(predictors(train), train[TARGET].to_numpy())
        scores = logistic_cv_table(search)
        args.output.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.output / "logistic_cv_log_loss.csv", index=False)
        print(scores.to_string(index=False), flush=True)
        return
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive.")
    run(args.data, args.output, args.bootstrap, development_only=args.development_only)


if __name__ == "__main__":
    main()
