import unittest

import numpy as np
import pandas as pd

from credit_pd.data import FEATURES, GROUPS, TARGET, predictors, split_indices
from credit_pd.evaluation import (
    bootstrap_intervals, probability_metrics, review_cost_scenarios, review_metrics,
    review_threshold, review_threshold_table, risk_bands,
)


class DataTests(unittest.TestCase):
    def test_split_is_deterministic_exact_and_disjoint(self):
        splits = split_indices(30_000)
        again = split_indices(30_000)
        self.assertEqual([len(s) for s in splits.values()], [20_000, 5_000, 5_000])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(30_000))
        for name in splits:
            np.testing.assert_array_equal(splits[name], again[name])

    def test_predictors_exclude_audit_fields_and_preserve_opaque_codes(self):
        frame = pd.DataFrame({name: [1, 0, 5] for name in [*FEATURES, *GROUPS, "ID", TARGET]})
        feature_frame = predictors(frame)
        self.assertEqual(list(feature_frame.columns), FEATURES)
        self.assertEqual(feature_frame.EDUCATION.tolist(), ["1", "undocumented", "undocumented"])
        self.assertEqual(feature_frame.PAY_0.tolist(), ["1", "0", "5"])
        self.assertEqual(frame.EDUCATION.tolist(), [1, 0, 5])


class EvaluationTests(unittest.TestCase):
    def test_known_probability_metrics(self):
        y = np.array([0, 0, 1, 1])
        values = probability_metrics(y, np.full(4, 0.5))
        self.assertAlmostEqual(values["roc_auc"], 0.5)
        self.assertAlmostEqual(values["average_precision"], 0.5)
        self.assertAlmostEqual(values["brier"], 0.25)
        self.assertAlmostEqual(values["log_loss"], np.log(2))
        self.assertAlmostEqual(probability_metrics(y, y.astype(float))["roc_auc"], 1.0)

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            probability_metrics(np.array([0, 1]), np.array([-0.1, 0.5]))

    def test_threshold_keeps_tied_scores_together(self):
        probability = np.array([0.9, 0.7, 0.7, 0.5, 0.4])
        threshold = review_threshold(probability, capacity=0.4)
        self.assertEqual(threshold, 0.9)
        self.assertEqual(int((probability >= threshold).sum()), 1)
        self.assertGreater(review_threshold(np.full(10, 0.5)), 0.5)

    def test_review_metrics_use_correct_denominators(self):
        y = np.array([1, 0, 0, 1, 0])
        probability = np.array([0.8, 0.7, 0.6, 0.4, 0.1])
        row = review_metrics(y, probability, 0.6)
        self.assertEqual([row["tp"], row["fp"], row["fn"], row["tn"]], [1, 2, 1, 1])
        self.assertAlmostEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["precision"], 1 / 3)
        self.assertAlmostEqual(row["fpr"], 2 / 3)

    def test_threshold_table_uses_the_validation_cutoff_at_a_new_review_rate(self):
        validation = np.array([0.9, 0.8, 0.6, 0.4, 0.2])
        thresholds = {0.4: review_threshold(validation, capacity=0.4)}
        probability = np.array([0.95, 0.85, 0.82, 0.4, 0.1])
        y = np.array([1, 0, 1, 1, 0])
        row = review_threshold_table(y, probability, thresholds).iloc[0]
        self.assertEqual(row["score_threshold"], 0.8)
        self.assertEqual(row["validation_capacity"], 0.4)
        self.assertEqual(row["flagged"], 3)
        self.assertAlmostEqual(row["flag_rate"], 0.6)
        self.assertAlmostEqual(row["recall"], 2 / 3)

    def test_cost_policy_uses_strict_break_even_and_charges_all_reviews(self):
        y = np.array([1, 0, 0, 1])
        probability = np.array([0.60, 0.50, 0.36, 0.10])
        row = review_cost_scenarios(y, probability, 0.60, intervention_rates=(0.25,)).iloc[0]
        self.assertAlmostEqual(row["pd_threshold"], 0.36)
        self.assertEqual(row["reviews"], 2)
        self.assertEqual(row["defaults_flagged"], 1)
        self.assertEqual(row["net_benefit_eur"], 125 - 2 * 45)
        self.assertEqual(row["capacity_net_benefit_eur"], 125 - 45)

    def test_cost_policy_with_no_intervention_leaves_review_cost_only(self):
        y = np.array([1, 0])
        probability = np.array([1.0, 0.0])
        row = review_cost_scenarios(y, probability, 0.5, intervention_rates=(0.0,)).iloc[0]
        self.assertIsNone(row["pd_threshold"])
        self.assertEqual(row["reviews"], 0)
        self.assertEqual(row["net_benefit_eur"], 0)
        self.assertEqual(row["capacity_net_benefit_eur"], -20)

    def test_risk_bands_use_validation_cuts_and_cover_test(self):
        validation = np.linspace(0.2, 0.8, 101)
        p = np.array([0.0, 0.2, 0.9, 1.0])
        bands = risk_bands(np.array([0, 0, 1, 1]), p, validation)
        self.assertEqual(bands.band.tolist(), [1, 10])
        self.assertEqual(bands.n.tolist(), [2, 2])

    def test_bootstrap_perfect_scores_have_degenerate_intervals(self):
        y = np.array([0, 1] * 5)
        ci = bootstrap_intervals(y, {"perfect": y.astype(float)}, draws=20)
        self.assertEqual(ci["perfect"], {"roc_auc": [1.0, 1.0], "brier": [0.0, 0.0]})


if __name__ == "__main__":
    unittest.main()
