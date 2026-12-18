"""Probability metrics and a validation-defined review policy."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def probability_metrics(y, probability):
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Expected finite probabilities in [0, 1].")
    if np.ptp(probability) == 0:
        auc, ap = 0.5, float(np.mean(y))
    else:
        auc = float(roc_auc_score(y, probability))
        ap = float(average_precision_score(y, probability))
    return {
        "roc_auc": auc,
        "average_precision": ap,
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "brier": float(brier_score_loss(y, probability)),
    }


def review_threshold(probability, capacity=0.10):
    """Keep the largest whole-score group within the review capacity."""
    scores, counts = np.unique(probability, return_counts=True)
    within_capacity = np.cumsum(counts[::-1]) <= np.floor(capacity * len(probability))
    if not within_capacity.any():
        return float(np.nextafter(scores[-1], np.inf))
    return float(scores[::-1][within_capacity][-1])


def review_metrics(y, probability, threshold):
    y = np.asarray(y, dtype=bool)
    flagged = probability >= threshold
    tp = int(np.sum(flagged & y))
    fp = int(np.sum(flagged & ~y))
    positives, negatives = int(y.sum()), int((~y).sum())
    return {
        "n": len(y), "defaults": positives, "flagged": int(flagged.sum()),
        "tp": tp, "fp": fp, "fn": positives - tp, "tn": negatives - fp,
        "flag_rate": float(flagged.mean()),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "fpr": fp / negatives if negatives else None,
    }


def review_threshold_table(y, probability, thresholds):
    """Evaluate score thresholds previously fixed on validation."""
    return pd.DataFrame([
        {
            "validation_capacity": capacity,
            "score_threshold": threshold,
            **review_metrics(y, probability, threshold),
        }
        for capacity, threshold in thresholds.items()
    ])


def review_cost_scenarios(
    y, probability, capacity_threshold, *,
    gross_benefit=500.0, review_cost=20.0, intervention_cost=100.0,
    intervention_rates=(0.05, 0.10, 0.25, 0.50, 0.75, 1.0),
):
    """Compare break-even and fixed-capacity rules on historical outcomes."""
    y = np.asarray(y)
    probability = np.asarray(probability)
    if not np.isfinite([gross_benefit, review_cost, intervention_cost]).all():
        raise ValueError("Cost and benefit assumptions must be finite.")
    if gross_benefit <= 0 or min(review_cost, intervention_cost) < 0:
        raise ValueError("Gross benefit must be positive and costs nonnegative.")

    reference = probability >= capacity_threshold
    reference_reviews = int(reference.sum())
    reference_defaults = int(y[reference].sum())
    rows = []
    for q in intervention_rates:
        if not 0 <= q <= 1:
            raise ValueError("Intervention rates must be in [0, 1].")
        expected_cost = review_cost + q * intervention_cost
        benefit_if_default = q * gross_benefit
        threshold = expected_cost / benefit_if_default if q else np.inf
        review = probability > threshold
        reviews = int(review.sum())
        defaults = int(y[review].sum())
        rows.append({
            "intervention_rate": q,
            "gross_benefit_eur": gross_benefit,
            "review_cost_eur": review_cost,
            "intervention_cost_eur": intervention_cost,
            "expected_cost_per_review_eur": expected_cost,
            "pd_threshold": threshold if q else None,
            "customers": len(y),
            "reviews": reviews,
            "review_rate": float(review.mean()),
            "defaults_flagged": defaults,
            "net_benefit_eur": benefit_if_default * defaults - expected_cost * reviews,
            "capacity_reviews": reference_reviews,
            "capacity_defaults_flagged": reference_defaults,
            "capacity_net_benefit_eur": (
                benefit_if_default * reference_defaults - expected_cost * reference_reviews
            ),
        })
    return pd.DataFrame(rows)


def bootstrap_intervals(y, probabilities, *, draws=1000, seed=2026):
    """Paired client resampling with fixed fitted predictions."""
    y = np.asarray(y)
    if np.unique(y).size != 2:
        raise ValueError("Bootstrap intervals require both outcome classes.")
    names = list(probabilities)
    samples = np.empty((draws, len(names), 2))
    rng = np.random.default_rng(seed)
    completed = 0
    while completed < draws:
        index = rng.integers(len(y), size=len(y))
        sample_y = y[index]
        if np.ptp(sample_y) == 0:
            continue
        for position, name in enumerate(names):
            p = probabilities[name][index]
            samples[completed, position] = [
                0.5 if np.ptp(p) == 0 else roc_auc_score(sample_y, p),
                np.mean((sample_y - p) ** 2),
            ]
        completed += 1
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        name: {
            metric: intervals[:, position, m].tolist()
            for m, metric in enumerate(["roc_auc", "brier"])
        }
        for position, name in enumerate(names)
    }


def risk_bands(y, probability, validation_probability):
    # Reuse the validation boundaries and put tied scores in the same band.
    boundaries = np.unique(np.quantile(validation_probability, np.arange(1, 10) / 10))
    cuts = np.r_[-np.inf, boundaries, np.inf]
    band = np.searchsorted(boundaries, probability, side="right") + 1
    frame = pd.DataFrame({"band": band, "probability": probability, "observed": np.asarray(y)})
    result = frame.groupby("band").agg(
        n=("observed", "size"), defaults=("observed", "sum"),
        predicted=("probability", "mean"), observed=("observed", "mean"),
    ).reset_index()
    result["lower_inclusive"] = [max(0.0, cuts[i - 1]) for i in result.band]
    result["upper_boundary"] = [min(1.0, cuts[i]) for i in result.band]
    return result


def group_policy_table(frame, y, probability, threshold, group_columns):
    rows = []
    for column in group_columns:
        for code in sorted(frame[column].unique()):
            mask = frame[column].to_numpy() == code
            rows.append({
                "attribute": column, "code": int(code),
                **review_metrics(np.asarray(y)[mask], probability[mask], threshold),
            })
    return pd.DataFrame(rows)
