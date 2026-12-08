import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

from cmi_weather.model_evaluation import attach_nws, chart_temperature, persistence, reference_scores
from cmi_weather.modeling import (FAMILY_CANDIDATES, WEATHER, eligible_training_mask,
                                  fit_model, forecast, horizon_frame, predictors)


class ConstantTemperature:
    def __init__(self, temperature=12.):
        self.temperature = temperature

    def predict(self, values):
        return np.full(len(values), self.temperature)


class UnorderedClasses:
    classes_ = np.array(["rainy", "sunny", "snowy", "cloudy"])

    def __init__(self, probabilities=(.7, .2, .08, .02)):
        self.probabilities = probabilities

    def predict_proba(self, values):
        return np.tile(self.probabilities, (len(values), 1))


class ModelContracts(unittest.TestCase):
    def test_unknown_evening_label_is_purged_at_year_boundary(self):
        data = pd.DataFrame({"target_date": ["2025-12-28", "2025-12-29", "2025-12-30", "2025-12-31"]})
        self.assertEqual(eligible_training_mask(data, "2026-01-01", 1).tolist(), [True, True, True, False])
        self.assertEqual(eligible_training_mask(data, "2026-01-01", 2).tolist(), [True, True, False, False])

    def test_forecasts_use_local_dates_and_named_probs_across_dst(self):
        inputs = pd.DataFrame({"issue_date": ["2026-03-07", "2026-10-31"],
                               "last_observation_utc": ["2026-03-08T01:45:00Z", "2026-11-01T00:45:00Z"],
                               "test_feature": [5, 6]})
        info = {"train_last_target": "2025-12-29", "features": ["test_feature"]}
        bundle = {"version": "unit", "temperature_unit": "F", "metadata": {2: {"temperature": info, "weather": info}},
                  "models": {2: {"temperature": ConstantTemperature(), "weather": UnorderedClasses()}}}
        result = forecast(bundle, inputs, 2)
        self.assertEqual(result.target_date.tolist(), ["2026-03-09", "2026-11-02"])
        self.assertEqual(result.temp_f.tolist(), [12.0, 12.0])
        self.assertEqual(result.weather.tolist(), ["rainy", "rainy"])
        self.assertTrue((result.p_rainy == .7).all())
        np.testing.assert_allclose(result[[f"p_{w}" for w in WEATHER]].sum(axis=1), 1)
        inputs.loc[1, "last_observation_utc"] = "2026-11-01T00:46:00Z"
        with self.assertRaisesRegex(ValueError, "cutoff"):
            horizon_frame(inputs, 1)

    def test_named_families_route_both_tasks_without_changing_the_default(self):
        inputs = pd.DataFrame({"issue_date": ["2026-03-07"], "last_observation_utc": ["2026-03-08T01:45Z"],
                               "test_feature": [2.]})
        info = {"train_last_target": "2025-12-30", "features": ["test_feature"]}
        baseline_temp, advanced_temp = ConstantTemperature(45.), ConstantTemperature(49.)
        baseline_wx, advanced_wx = UnorderedClasses(), UnorderedClasses((.2, .7, .08, .02))
        bundle = {"version": "unit", "temperature_unit": "F", "family_candidates": FAMILY_CANDIDATES,
                  "metadata": {1: {"weather": info, "temperature": info}},
                  "candidate_models": {1: {"linear_regression": baseline_temp, "logistic_regression": baseline_wx,
                                           "random_forest_regression": advanced_temp,
                                           "random_forest_classifier": advanced_wx}},
                  "models": {1: {"temperature": advanced_temp, "weather": baseline_wx}}}
        default = forecast(bundle, inputs, 1)
        for family, expected in [("baseline", [45., "rainy", .7]), ("advanced", [49., "sunny", .2])]:
            actual = forecast(bundle, inputs, 1, family=family)
            self.assertEqual(actual.columns.tolist(), default.columns.tolist())
            self.assertEqual(actual.loc[0, ["temp_f", "weather", "p_rainy"]].tolist(), expected)
        self.assertEqual(default.loc[0, ["temp_f", "weather"]].tolist(), [49., "rainy"])
        with self.assertRaisesRegex(ValueError, "Unknown model family"):
            forecast(bundle, inputs, 1, "invalid")
        info["train_last_target"] = "2026-03-07"
        with self.assertRaisesRegex(ValueError, "uses labels through"):
            forecast(bundle, inputs, 1, "baseline")

    def test_family_algorithms_and_collinear_linear_regression(self):
        expected = {"temperature": (LinearRegression, RandomForestRegressor),
                    "weather": (LogisticRegression, RandomForestClassifier)}
        for task, estimators in expected.items():
            for family, estimator_type in zip(("baseline", "advanced"), estimators):
                name = FAMILY_CANDIDATES[family][task]
                self.assertIsInstance(predictors(task)[name].named_steps["model"], estimator_type)
        x = np.arange(30, dtype=float)
        features = pd.DataFrame({"a": x, "b": x + 1e-13 * np.sin(x)})
        pipe = fit_model(predictors("temperature")["linear_regression"], features, 4. + 2*x, "temperature")
        self.assertEqual(pipe.named_steps["rank_reduction"].n_components_, 1)
        np.testing.assert_allclose(pipe.predict(pd.DataFrame({"a": [29.], "b": [31.]})), [64.])

    def test_chart_temperature_offsets_apply_only_to_absolute_values(self):
        np.testing.assert_allclose(chart_temperature(np.array([32., 68.]), "C"), [0, 20])
        self.assertAlmostEqual(chart_temperature(5.4, "C", difference=True), 3.)
        self.assertEqual(chart_temperature(0., "C", difference=True), 0.)
        self.assertEqual(chart_temperature(32., "F"), 32.)
        self.assertEqual(chart_temperature(5.4, "F", difference=True), 5.4)

    def test_reference_cannot_use_late_issues_or_different_hour_sets(self):
        joined = pd.DataFrame({
            "target_date": ["2026-01-02", "2026-01-03", "2026-01-04"],
            "issue_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "temp_hours": [24, 23, 24], "actual_temp_f": [1, 2, 3], "temp_f": [2, 2, 6],
            "persistence_temp_f": [-2, 2, 5]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nws.csv"
            pd.DataFrame({"target_date": joined.target_date, "valid_hours": [24, 22, 24],
                          "issue_time": ["2026-01-02T01:57Z", "2026-01-03T01:57Z", "2026-01-04T02:05Z"],
                          "nws_temp_f": [1.5, 4.1, 8.0]}).to_csv(path, index=False)
            report = reference_scores(attach_nws(joined, path))
        self.assertEqual(report["nws_paired_days"], 1)
        means = report["all_three_on_identical_days_and_hours"]
        self.assertEqual([means[k]["mae_f"] for k in ("model", "persistence", "NWS")], [1., 3., .5])

    def test_persistence_uses_last_complete_day_before_issue(self):
        actuals = pd.DataFrame({"target_date": ["2025-12-29", "2025-12-30", "2025-12-31"],
                                "temp_f": [-3, np.nan, 20]})
        self.assertEqual(persistence(["2025-12-31", "2026-01-01"], actuals).tolist(), [-3, 20])


if __name__ == "__main__":
    unittest.main()
